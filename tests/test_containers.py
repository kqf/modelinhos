import numpy as np
import torch
from dadinhos.samples import Sample

from modelinhos.containers import Collate
from modelinhos.datasets import DetectionDataset
from modelinhos.tasks.standard import STANDARD_SPECS, TrainAnnotation


def dummy_dataset(*n_boxes: int) -> DetectionDataset:
    """One blank image per argument, with that many boxes on it."""
    box = TrainAnnotation(
        bboxes=(0.2, 0.2, 0.7, 0.7), labels=(1,), scores=(1.0,)
    )
    return DetectionDataset(
        [Sample(file_name="fake.png", annotations=[box] * n) for n in n_boxes],
        specs=STANDARD_SPECS,
        augment=lambda image, annotations: (image, annotations),
        read_image=lambda _: np.zeros((4, 4, 3), dtype=np.uint8),
    )


def test_standard_specs_match_what_annotations_produce():
    # The given specs must agree with what a real annotated image
    # yields, or an empty image would not stack with an annotated one.
    _, per_image = dummy_dataset(2)[0]
    assert {
        name: (column.dtype, column.shape[1])
        for name, column in vars(per_image).items()
    } == STANDARD_SPECS


def test_annotation_free_batches_keep_the_dataset_dtypes():
    # Nothing to infer dtypes from: this used to yield float32 label ids
    # in (0, 1) boxes, which the loss then either cast away or choked on.
    _, batch = Collate().collate([dummy_dataset(0)[0]])
    assert batch.labels.dtype == torch.int64
    assert batch.labels.shape == (1, 0, 1)
    assert batch.bboxes.dtype == torch.float32
    assert batch.bboxes.shape == (1, 0, 4)
