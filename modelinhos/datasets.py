import random
from collections.abc import Callable

import cv2
import numpy as np
import torch
from dadinhos.samples import Annotation, Sample

from modelinhos.augment.default import Augmentation
from modelinhos.containers import anno2tensors, to_sample
from modelinhos.preprocess.labels import LabelEncoder
from modelinhos.tasks.standard import (
    STANDARD_SPECS,
    PerImage,
    Specs,
    TrainAnnotation,
)


def opencv_read(file_name: str) -> np.ndarray:
    image = cv2.imread(file_name)
    if image is None:
        raise OSError(f"File not found {file_name=}")
    return image


class DetectionDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        samples: list[Sample[TrainAnnotation]],
        specs: Specs,
        augment: Augmentation,
        read_image: Callable[[str], np.ndarray] = opencv_read,
    ):
        self.samples = samples
        self.specs = specs
        self.read_image = read_image
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, PerImage]:
        sample = self.samples[idx]
        bgr = self.read_image(sample.file_name)
        # Every __getitem__ re-rolls the augmentation, epoch to epoch
        image, annotations = self.augment(bgr, sample.annotations)
        batch = anno2tensors(annotations, self.specs)
        return torch.from_numpy(image), batch


def materialize(
    samples: list[Sample[Annotation]],
    augment: Augmentation,
    draws: int = 1,
    seed: int = 0,
) -> list[Sample[Annotation]]:
    lencoder = LabelEncoder()
    dataset = DetectionDataset(
        lencoder.fit_transform(samples),
        specs=STANDARD_SPECS,
        augment=augment,
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out = []
    for _ in range(draws):
        for i, sample in enumerate(samples):
            _, per_image = dataset[i]
            (augmented,) = to_sample([per_image])
            out.append(
                Sample(
                    file_name=sample.file_name,
                    annotations=augmented.annotations,
                )
            )
    return lencoder.inverse_transform(out)
