import pathlib

from dadinhos.samples import Sample

from modelinhos.preprocess.labels import LabelEncoder


def test_lencoder_saves_and_loads(data: list[Sample], tmp_path: pathlib.Path):
    lencoder = LabelEncoder().fit(data)
    lencoder.save(tmp_path / "labels.json")
    # To upload it to mlflow, call this inside of an active run:
    # mlflow.log_artifact(str(tmp_path / "labels.json")) ~
    # and to get the local path back at inference time:
    # mlflow.artifacts.download_artifacts(f"runs:/{run_id}/labels.json") ~
    assert LabelEncoder.load(tmp_path / "labels.json").i2l == lencoder.i2l
