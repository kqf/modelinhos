"""Augmentations:
    Transforms applied between reading a frame and batching it.

The contract:
    framework-free
    HWC BGR uint8 image
    relative-coordinate TrainAnnotations in, same out
    augmentations compose,
    default processing is the also an augmentation step
    any stage can be reviewed by inverse transform the TrainAnnotations
"""

from collections.abc import Callable
from typing import Protocol

import numpy as np
import torch

from modelinhos.preprocess.image import (
    rgb_normalized_image_encoder,
)
from modelinhos.tasks.standard import TrainAnnotation


class Augmentation(Protocol):
    def __call__(
        self,
        image: np.ndarray,
        annotations: list[TrainAnnotation],
    ) -> tuple[np.ndarray, list[TrainAnnotation]]: ...


def compose(*stages: Augmentation) -> Augmentation:
    """Chain augmentations left to right into one."""

    def f(
        image: np.ndarray,
        annotations: list[TrainAnnotation],
    ) -> tuple[np.ndarray, list[TrainAnnotation]]:
        for stage in stages:
            image, annotations = stage(image, annotations)
        return image, annotations

    return f


def encode_image(
    encoder: Callable[[np.ndarray], torch.Tensor],
) -> Augmentation:
    """Adapt an image encoder (see preprocess.image) into an
    Augmentation: pixels are encoded, annotations pass through. Goes last
    in the pipeline."""

    def f(
        image: np.ndarray,
        annotations: list[TrainAnnotation],
    ) -> tuple[np.ndarray, list[TrainAnnotation]]:
        return encoder(image).numpy(), annotations

    return f


do_nothing_bgr = encode_image(rgb_normalized_image_encoder())


def no_augment(resolution: tuple[int, int]) -> Augmentation:
    """The DetectionRecipe default: augment nothing."""
    return do_nothing_bgr
