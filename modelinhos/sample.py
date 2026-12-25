from dataclasses import dataclass

from dadinhos.samples import RelativeXYXY


@dataclass(frozen=True)
class TrainAnnotation:
    bboxes: RelativeXYXY
    labels: tuple[int, ...]
    scores: tuple[float, ...]
