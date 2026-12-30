from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from dadinhos.samples import Sample

from modelinhos.augment.default import Augmentation, imagenet_rgb
from modelinhos.datasets import DetectionDataset
from modelinhos.engine import Engine
from modelinhos.models.load import Weights
from modelinhos.preprocess.labels import DoNothingEncoder, SampleEncoder
from modelinhos.recipe import Baked, DetectionRecipe
from modelinhos.tasks.standard import STANDARD_SPECS, Specs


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
        train_augment: Augmentation = imagenet_rgb,
        valid_augment: Augmentation = imagenet_rgb,
        specs: Specs = STANDARD_SPECS,
    ):
        self._engine = engine
        self.label_encoder = label_encoder or DoNothingEncoder()
        self.train_augment = train_augment
        self.valid_augment = valid_augment
        self.specs = specs

    def fit(
        self,
        samples: list[Sample],
        valid_samples: list[Sample] | None = None,
    ) -> "Detector":
        encoded = self.label_encoder.fit_transform(samples)
        # train_augment is a train-only concern: the validation dataset
        # below and transform() go through valid_augment instead.
        dataset = DetectionDataset(
            encoded,
            self.specs,
            augment=self.train_augment,
        )

        valid_dataset = None
        if valid_samples is not None:
            val_encoded = self.label_encoder.transform(valid_samples)
            valid_dataset = DetectionDataset(
                val_encoded,
                self.specs,
                augment=self.valid_augment,
            )

        self._engine.fit(dataset, valid_dataset)
        return self

    def transform(self, samples: list[Sample]) -> list[Sample]:
        encoded = self.label_encoder.transform(samples)
        dataset = DetectionDataset(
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
