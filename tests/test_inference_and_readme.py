import json
from pathlib import Path

import pytest

from mental_health.constants import DATASET_URL, DEFAULT_HUB_ID
from mental_health.inference import (
    ModelNotAvailableError,
    predict,
    resolve_model_source,
)
from mental_health.recorded import RECORDED_TEST_ACCURACY, RECORDED_TEST_MACRO_F1


def test_blank_text_does_not_load_a_model(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("model load should not run")

    monkeypatch.setattr("mental_health.inference.load_bundle", fail)
    with pytest.raises(ValueError):
        predict("   ")
    with pytest.raises(ValueError):
        predict("http://example.com")


def test_missing_local_weights_use_the_published_hub_id(tmp_path, monkeypatch):
    monkeypatch.setattr("mental_health.inference.default_local_dir", lambda: tmp_path)
    monkeypatch.delenv("MH_MODEL_PATH", raising=False)
    monkeypatch.delenv("HUGGING_FACE_MODEL_ID", raising=False)
    assert resolve_model_source() == DEFAULT_HUB_ID
    (tmp_path / "model.safetensors").write_bytes(b"not-a-real-weight")
    assert Path(resolve_model_source()).resolve() == tmp_path.resolve()


def test_tokenizer_only_directory_is_an_error(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ModelNotAvailableError):
        resolve_model_source(str(tmp_path))


def test_hub_id_is_passed_through():
    assert resolve_model_source("recklessme/mh_3class_distil_final") == DEFAULT_HUB_ID


def test_requirement_pins_agree():
    def pins(path):
        found = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            name, version = line.split("==")
            found[name.lower()] = version
        return found

    runtime = pins("requirements.txt")
    dev = pins("requirements-dev.txt")
    for name, version in dev.items():
        if name in {"pytest", "httpx"}:
            continue
        assert runtime[name] == version

    import tomllib

    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    declared = {}
    for dep in project["project"]["dependencies"]:
        name, version = dep.split("==")
        declared[name.lower()] = version
    assert declared == runtime


def test_readme_quotes_notebook_metrics_and_dataset():
    readme = Path("README.md").read_text(encoding="utf-8")
    assert str(RECORDED_TEST_ACCURACY) in readme
    assert str(RECORDED_TEST_MACRO_F1) in readme
    assert DATASET_URL in readme
    assert DEFAULT_HUB_ID in readme
    assert "notebook/03_model_training_BERT.ipynb" in readme
