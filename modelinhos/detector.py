from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from dadinhos.samples import Annotation, Sample
from torchvision.models import WeightsEnum

from modelinhos.augment.default import (
    Augmentation,
    encode_image,
)
from modelinhos.containers import Collate, to_preds
from modelinhos.data import SampleDataset
from modelinhos.engine import Engine
from modelinhos.loss.loss import DetectionLoss
from modelinhos.models.load import Weights, from_scratch
from modelinhos.preprocess.image import rgb_normalized_image_encoder
from modelinhos.preprocess.labels import DoNothingEncoder, SampleEncoder
from modelinhos.tasks.standard import (
    STANDARD_SPECS,
    PerBatchEncoded,
    Specs,
)


class DetectionModel(torch.nn.Module):
    """Adapts a (boxes, classes) two-headed model to the pipeline's
    PerBatchEncoded container."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> PerBatchEncoded:
        return to_preds(self.model(x))

    def save(self, path: Path) -> None:
        """The one weights format: the raw model's state dict as a plain
        .pt -- what every Engine.save and checkpoint writes."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)


do_nothing_rgb = encode_image(rgb_normalized_image_encoder())


def no_augment(resolution: tuple[int, int]) -> Augmentation:
    return do_nothing_rgb


class Detector:
    """The stable public API: samples in, samples out, regardless of
    which model family or training engine sits behind it. Converts
    between Sample objects (relative xyxy boxes, string labels) and
    whatever the engine's dataset/decode expect. Compose via
    build_detector()."""

    def __init__(
        self,
        engine: Engine,
        label_encoder: SampleEncoder | None = None,
        train_augment: Augmentation = do_nothing_rgb,
        valid_augment: Augmentation = do_nothing_rgb,
        specs: Specs = STANDARD_SPECS,
    ):
        self._engine = engine
        self.label_encoder = label_encoder or DoNothingEncoder()
        self.train_augment = train_augment
        self.valid_augment = valid_augment
        self.specs = specs

    def fit(
        self, samples: list[Sample], valid_samples: list[Sample] | None = None
    ) -> "Detector":
        encoded = self.label_encoder.fit_transform(samples)
        # train_augment is a train-only concern: the validation dataset
        # below and transform() go through valid_augment instead.
        dataset = SampleDataset(
            encoded,
            self.specs,
            augment=self.train_augment,
        )

        valid_dataset = None
        if valid_samples is not None:
            val_encoded = self.label_encoder.transform(valid_samples)
            valid_dataset = SampleDataset(
                val_encoded,
                self.specs,
                augment=self.valid_augment,
            )

        self._engine.fit(dataset, valid_dataset)
        return self

    def transform(self, samples: list[Sample]) -> list[Sample]:
        encoded = self.label_encoder.transform(samples)
        dataset = SampleDataset(
            encoded,
            self.specs,
            augment=self.valid_augment,
        )
        preds = self._engine.predict(dataset)
        return self.label_encoder.inverse_transform(preds)

    def transform_single(self, frame: np.ndarray) -> list[Sample]:
        image, _ = self.valid_augment(frame, [])
        preds = self._engine.predict_single(
            torch.from_numpy(image).unsqueeze(0)
        )
        return self.label_encoder.inverse_transform(preds)

    def save(self, path: Path) -> None:
        self._engine.save(path)


@dataclass(frozen=True)
class Baked:
    """What a recipe produces once the label space and geometry are
    known: the framework-agnostic, tensor-level pieces every training
    engine consumes. The loss owns the codec -- decoding raw model
    output is loss.decode."""

    model: DetectionModel
    loss: DetectionLoss
    collate: Collate
    train_augment: Augmentation
    valid_augment: Augmentation


@dataclass(frozen=True)
class DetectionRecipe:
    """The internally consistent definition of how detection works for one
    model family: the anchors must be the ones the loss encodes against,
    which must match the head layout build_model produces, which must see
    pixels the way both augmentations encode them. Everything here is
    fixed before any data is seen; the label space (n_classes) and geometry
    (resolution) arrive at bake() time. Presets live next to their model
    definitions in modelinhos/models/."""

    # The checkpoint this family is best started from -- what
    # build_detector warm-starts from when no weights are given, and,
    # where the head layout and label space match, the source for
    # restore (inference of the existing model). Any torchvision-style
    # WeightsEnum (BlazeNet_Weights included). bake() never reads it:
    # at that level weights stay explicit.
    pretraining: WeightsEnum
    # (resolution, n_classes) -> nn.Module, freshly initialized; weight
    # loading is not its concern -- bake() applies the Weights loader to
    # its result
    build_model: Callable
    anchors: Callable  # (resolution) -> priors tensor
    # (priors, score_thresh) -> DetectionLoss: the returned loss carries
    # the bound matcher, which analysis (modelinhos.infos) reuses -- the
    # recipe is the single owner of the matching configuration.
    loss: Callable[..., DetectionLoss]
    # (resolution) -> Augmentation, whose last stage encodes the image
    # for the model (augment.encode_image). train_augment is applied to
    # the training dataset only, valid_augment to validation and
    # inference, so the two must end in the same image encoder. Neither
    # augments by default.
    train_augment: Callable[[tuple[int, int]], Augmentation] = no_augment
    valid_augment: Callable[[tuple[int, int]], Augmentation] = no_augment
    # State-dict prefixes where build_model departs from the pretraining
    # checkpoint's layout (new or reshaped modules): the parameters
    # warm_start is expected to leave fresh. Empty when the model
    # mirrors the checkpoint.
    diff: tuple[str, ...] = ()

    def bake(
        self,
        n_classes: int,
        resolution: tuple[int, int],
        weights: Weights = from_scratch,
        th: float = 0.4,
    ) -> Baked:
        """Tie the pieces together for one label space and geometry.
        Model and priors are built independently (anchors only matter to
        the loss), and the DetectionLoss instance is created exactly
        once -- it serves both backprop and decoding."""
        model = weights(
            self.build_model(
                resolution=resolution,
                n_classes=n_classes,
            )
        )
        priors = self.anchors(resolution)
        loss: DetectionLoss = self.loss(priors=priors, score_thresh=th)
        return Baked(
            model=DetectionModel(model),
            loss=loss,
            collate=Collate(),
            train_augment=self.train_augment(resolution),
            valid_augment=self.valid_augment(resolution),
        )


@dataclass(frozen=True)
class ReferencedDetectionRecipe(DetectionRecipe):
    # (weights, frames, th) -> list[Sample]: the torchvision-native
    # upstream this recipe mirrors (see torchvision_reference), used as
    # the ground truth in parity tests -- typically called with
    # recipe.pretraining.
    reference: Callable = lambda x: x


EngineBuilder = Callable[[Baked], Engine]


def build_detector(
    resolution: tuple[int, int],
    lencoder: SampleEncoder,
    arch: DetectionRecipe,
    engine: EngineBuilder,
    weights: Weights,
    th: float = 0.4,
) -> Detector:
    """Compose the three independent choices -- architecture (recipe),
    label space (lencoder) and training backend (engine) -- into a
    Detector. The classification head is sized from lencoder.n_classes,
    so the encoder must be fit before building. weights is explicit:
    typically warm_start(arch.pretraining, fresh=arch.diff) for
    training, restore(...) to load a trained model, or from_scratch."""
    baked = arch.bake(
        n_classes=lencoder.n_classes,
        resolution=resolution,
        weights=weights,
        th=th,
    )
    return Detector(
        engine=engine(baked),
        label_encoder=lencoder,
        train_augment=baked.train_augment,
        valid_augment=baked.valid_augment,
    )


def torchvision_reference(build_model: Callable) -> Callable:
    """Wrap a torchvision-native detection model constructor into a plain
    predict function -- (weights, frames, th) -> list[Sample]. The
    reference path needs none of the Detector machinery: torchvision
    models resize and normalize internally (GeneralizedRCNNTransform)
    and name their own classes via weights.meta. Their pixel-space boxes
    are normalized by each frame's size on the way out, so reference
    predictions are relative like everything else. Used as
    DetectionRecipe.reference for parity tests."""
    encode = rgb_normalized_image_encoder(lambda x: x)

    def predict(
        weights,
        frames: list[np.ndarray],
        th: float = 0.4,
        batch_size: int = 8,
    ) -> list[Sample[Annotation]]:
        model = build_model(weights=weights)
        # eval() is load-bearing: torchvision models in train mode demand
        # targets inside forward() and would raise without them.
        model.eval()
        categories = weights.meta["categories"]
        results: list[Sample[Annotation]] = []
        with torch.no_grad():
            for start in range(0, len(frames), batch_size):
                batch = frames[start : start + batch_size]
                predictions = model([encode(frame) for frame in batch])
                results.extend(
                    Sample(
                        file_name="fake-file.png",
                        annotations=[
                            Annotation(
                                bbox=tuple(
                                    (
                                        box
                                        / np.array(
                                            [
                                                frame.shape[1],
                                                frame.shape[0],
                                            ]
                                            * 2
                                        )
                                    ).tolist()
                                ),  # type: ignore
                                label=categories[int(label)],
                                score=float(score),
                            )
                            for box, score, label in zip(
                                pred["boxes"].cpu().numpy(),
                                pred["scores"].cpu().numpy(),
                                pred["labels"].cpu().numpy(),
                            )
                            if score > th
                        ],
                    )
                    for frame, pred in zip(batch, predictions)
                )
        return results

    return predict
