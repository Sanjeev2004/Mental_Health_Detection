import json

from fastapi.testclient import TestClient

import app.api as api


def _fake_prediction(text, model_source=None):
    if not str(text).strip():
        raise ValueError("Text is empty.")
    return {
        "label": "Normal",
        "label_id": "normal",
        "confidence": 0.5,
        "probabilities": {
            "Normal": 0.5,
            "Stress/Anxiety": 0.3,
            "Depressed": 0.2,
        },
        "model": "test-double",
        "cleaned_text": text.strip(),
    }


def test_health():
    client = TestClient(api.app)
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["endpoint"] == "/predict"
    assert "disclaimer" in body


def test_predict_uses_the_shared_function(monkeypatch):
    monkeypatch.setattr(api, "predict_text", _fake_prediction)
    client = TestClient(api.app)
    response = client.post("/predict", json={"text": "hello"})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "Normal"
    assert set(body["probabilities"]) == {"Normal", "Stress/Anxiety", "Depressed"}


def test_blank_text_is_rejected(monkeypatch):
    monkeypatch.setattr(api, "predict_text", _fake_prediction)
    client = TestClient(api.app)
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert client.post("/predict", json={"text": "   "}).status_code == 400


def test_cli_json(monkeypatch, capsys):
    from mental_health.cli import main

    monkeypatch.setattr("mental_health.cli.predict", _fake_prediction)
    code = main(["--text", "hello", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["label"] == "Normal"


def test_cli_requires_text(monkeypatch):
    from io import StringIO

    from mental_health.cli import main

    buffer = StringIO("")
    buffer.isatty = lambda: True
    monkeypatch.setattr("sys.stdin", buffer)
    assert main([]) == 2


def test_cli_file(monkeypatch, capsys, tmp_path):
    from mental_health.cli import main

    monkeypatch.setattr("mental_health.cli.predict", _fake_prediction)
    notes = tmp_path / "notes.txt"
    notes.write_text("one\n\ntwo\n", encoding="utf-8")
    assert main(["--file", str(notes), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["cleaned_text"] for item in payload] == ["one", "two"]
