import random

import numpy as np
import torch
from dadinhos.samples import Annotation, Sample

from modelinhos.augment.default import Augmentation
from modelinhos.containers import to_sample
from modelinhos.datasets import DetectionDataset
from modelinhos.preprocess.labels import LabelEncoder
from modelinhos.tasks.standard import STANDARD_SPECS

# TODO:
# 1. Fix me ~> move to augmentation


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
