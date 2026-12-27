"""Augmentations:
    Transforms applied between reading a frame and batching it.

The contract:
    framework-free
    HWC BGR uint8 image
    relative-coordinate TrainAnnotations in, same out
    augmentations compose,
    the last step encodes the pixels for the model: CHW float32
    any stage can be reviewed by inverse transform the TrainAnnotations
"""

from typing import Protocol

import cv2
import numpy as np

from modelinhos.tasks.standard import TrainAnnotation


class Augmentation(Protocol):
    def __call__(
        self,
        image: np.ndarray,
        annotations: list[TrainAnnotation],
    ) -> tuple[np.ndarray, list[TrainAnnotation]]: ...


def to_rgb(
    frame: np.ndarray,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """HWC BGR uint8 -> normalized CHW RGB float32."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb -= np.array(mean, dtype=np.float32)
    rgb /= np.array(std, dtype=np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def to_gray(frame: np.ndarray) -> np.ndarray:
    """HWC BGR uint8 -> CHW float32: raw intensities, repeated 3 times."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.stack([gray] * 3)


def imagenet_rgb(
    image: np.ndarray,
    annotations: list[TrainAnnotation],
) -> tuple[np.ndarray, list[TrainAnnotation]]:
    """Augment nothing, normalize with the ImageNet statistics."""
    return to_rgb(image), annotations


def centered_rgb(
    image: np.ndarray,
    annotations: list[TrainAnnotation],
) -> tuple[np.ndarray, list[TrainAnnotation]]:
    """Augment nothing, scale pixels to [-1, 1]: SSDLite and BlazeFace."""
    half = (0.5, 0.5, 0.5)
    return to_rgb(image, mean=half, std=half), annotations


def no_augment(resolution: tuple[int, int]) -> Augmentation:
    """Recipe default: imagenet_rgb at any resolution, no resizing."""
    return imagenet_rgb


def no_centered_augment(resolution: tuple[int, int]) -> Augmentation:
    """centered_rgb at any resolution, no resizing."""
    return centered_rgb
