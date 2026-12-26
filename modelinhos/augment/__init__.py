"""Augmentations: joint (image, annotations) transforms applied between
reading a frame and batching it. The contract is framework-free -- HWC
BGR uint8 image plus relative-coordinate TrainAnnotations in, same out
-- so augmentations compose, and any stage can be reviewed by running it
in a loop and plotting the result (inverse-transform the
TrainAnnotations back to Annotations first). The image encoder is an
augmentation too (see encode_image): the last stage of every pipeline,
the one that leaves the image as the float CHW array the model consumes.
One adapter module per framework (albumentations / torchvision), same
optionality convention as the engines: importing
modelinhos.augment.albumentations requires albumentations, importing
this package does not.
"""

from collections.abc import Callable
from typing import Protocol

import numpy as np
import torch

from modelinhos.preprocess.image import rgb_normalized_image_encoder
from modelinhos.tasks.standard import TrainAnnotation


class Augmentation(Protocol):
    """Joint (image, annotations) transform; any plain function with this
    shape satisfies it. A callback Protocol rather than a Callable alias
    -- same convention as Engine/SampleEncoder, and the pinned pre-commit
    mypy (v0.921) collapses Callable-typed dataclass fields to their
    return type on attribute access."""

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
