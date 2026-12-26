import numpy as np
import pytest
from dadinhos.samples import Annotation, Sample

from modelinhos.augment.infos import materialize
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
def test_matchability(
    recipe,
    resolution=(640, 480),
    # ~111px scale at 640x480: inside every recipe's anchor bracket
    person=(0.4, 0.4, 0.6, 0.6),
    # ~2px scale: far below any anchor floor, matchable by nothing
    tie=(0.5, 0.5, 0.503, 0.503),
):
    samples = [
        Sample(
            file_name="a.png",
            annotations=[
                Annotation(bbox=person, label="person", score=float("nan")),
                Annotation(bbox=tie, label="tie", score=float("nan")),
            ],
        ),
        Sample(file_name="b.png", annotations=[]),
    ]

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


def test_materialize(draws=2):
    samples = [
        Sample(
            file_name="a.png",
            annotations=[
                Annotation(
                    bbox=(0.1, 0.2, 0.4, 0.6),
                    label="person",
                    score=float("nan"),
                ),
            ],
        ),
        Sample(file_name="b.png", annotations=[]),
    ]

    def flip(image, annotations):
        return image[:, ::-1], [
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
        read_image=lambda file_name: np.zeros((4, 4, 3), dtype=np.uint8),
    )

    # A virtual split is draws re-rolls over the whole input
    assert len(virtual) == draws * len(samples)
    boxes = [a.bbox for s in virtual for a in s.annotations]
    assert boxes == [pytest.approx((0.6, 0.2, 0.9, 0.6))] * draws
    # Labels survive the encode/augment/decode round-trip as strings
    assert {a.label for s in virtual for a in s.annotations} == {"person"}
