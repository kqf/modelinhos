from dataclasses import dataclass
from pathlib import Path

from dadinhos.samples import Annotation, RelativeXYXY, Sample, load_samples


@dataclass(frozen=True)
class TrainAnnotation:
    bboxes: RelativeXYXY
    labels: tuple[int, ...]
    scores: tuple[float, ...]


def read_samples(path: Path) -> list[Sample[Annotation]]:
    # Image paths are stored relative to the annotation file.
    # TODO: Move this to sample logic
    path = Path(path)
    samples = load_samples(path)
    for sample in samples:
        sample.file_name = str(path.parent / sample.file_name)
    return samples
