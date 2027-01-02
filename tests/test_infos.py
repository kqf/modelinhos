import pathlib

import cv2
import numpy as np
import pytest
from dadinhos.samples import Annotation, Sample

from modelinhos.datasets import materialize
from modelinhos.infos import anchor_advice, matchability, summarize
from modelinhos.models.blazenet import (
    BLAZEFACE_B,
    BLAZEFACE_F,
    RETINANET_B,
    RETINANET_F,
)
from modelinhos.models.retinanet import RETINANET, TORCHVISION_RETINANET
from modelinhos.models.ssdlite import SSDLARGE, SSDLITE, TORCHVISION_SSDLITE
from modelinhos.preprocess.labels import LabelEncoder
from modelinhos.tasks.standard import TrainAnnotation


@pytest.fixture
def samples(tmp_path: pathlib.Path) -> list[Sample]:
    files = [str(tmp_path / name) for name in ("a.png", "b.png")]
    for file_name in files:
        cv2.imwrite(file_name, np.zeros((4, 4, 3), dtype=np.uint8))

    return [
        # ~111px scale at 640x480: inside every recipe's anchor bracket
        Sample(
            file_name=files[0],
            annotations=[
                Annotation(
                    bbox=(0.1, 0.4, 0.3, 0.6),
                    label="person",
                    score=float("nan"),
                ),
                # ~2px scale: far below any anchor floor, matchable by nothing
                Annotation(
                    bbox=(0.5, 0.5, 0.503, 0.503),
                    label="tie",
                    score=float("nan"),
                ),
            ],
        ),
        Sample(file_name=files[1], annotations=[]),
    ]


@pytest.mark.parametrize(
    "recipe",
    [
        SSDLITE,
        TORCHVISION_SSDLITE,
        SSDLARGE,
        RETINANET,
        TORCHVISION_RETINANET,
        BLAZEFACE_B,
        BLAZEFACE_F,
        RETINANET_B,
        RETINANET_F,
    ],
)
def test_summarize(recipe, resolution=(640, 480), n_classes=2):
    print()
    print(
        summarize(
            recipe,
            (1, 3, *resolution),
            n_classes=n_classes,
            warmup=1,
            repeats=3,
        ).to_string()
    )


@pytest.mark.parametrize(
    "recipe",
    [
        SSDLITE,
        TORCHVISION_SSDLITE,
        RETINANET,
        TORCHVISION_RETINANET,
        RETINANET_B,
        RETINANET_F,
    ],
)
def test_matchability(samples, recipe, resolution=(640, 480)):
    matched = matchability(
        samples,
        recipe,
        resolution,
        lencoder=LabelEncoder(
            l2i={
                "__background__": 0,
                "person": 1,
                "tie": 2,
            }
        ),
    )
    print()
    print(matched.to_string())
    print()
    print(anchor_advice(matched, recipe, resolution).to_string())

    counts = matched.set_index("label").matched
    assert counts["person"] > 0
    assert counts["tie"] == 0
    # Some background got collected for the image with a positive --
    # exact counts are the matcher's business (mining vs all-unmatched)
    assert (matched.negatives > 0).all()


def test_materialize(samples, draws=2):
    def flip(image, annotations):
        return image[:, ::-1].copy(), [
            TrainAnnotation(
                bboxes=(
                    1 - annotation.bboxes[2],
                    annotation.bboxes[1],
                    1 - annotation.bboxes[0],
                    annotation.bboxes[3],
                ),
                labels=annotation.labels,
                scores=annotation.scores,
            )
            for annotation in annotations
        ]

    virtual = materialize(
        samples,
        flip,
        draws=draws,
    )

    # A virtual split is draws re-rolls over the whole input
    assert len(virtual) == draws * len(samples)
    files = [s.file_name for s in samples]
    assert [s.file_name for s in virtual] == files * draws
    boxes = [a.bbox for s in virtual for a in s.annotations]
    flipped = [
        pytest.approx((0.7, 0.4, 0.9, 0.6)),
        pytest.approx((0.497, 0.5, 0.5, 0.503)),
    ]
    assert boxes == flipped * draws
    # Labels survive the encode/augment/decode round-trip as strings
    labels = {a.label for s in virtual for a in s.annotations}
    assert labels == {"person", "tie"}
