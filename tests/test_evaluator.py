from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import app
from app.config import settings


client = TestClient(app)


def wait_for_completion(run_id: str, timeout_s: int = 30) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        resp = client.get(f"/runs/{run_id}")
        assert resp.status_code == 200
        status = resp.json()["status"]
        if status == "completed":
            return
        if status == "failed":
            raise AssertionError("Run failed")
        time.sleep(0.2)
    raise AssertionError("Timed out waiting for run completion")


def test_schema_validation_and_groundedness():
    # Given
    question = "What was Company X’s 2023 revenue and YoY growth vs 2022?"

    # When
    create = client.post("/runs", json={"question": question})
    assert create.status_code == 200
    run_id = create.json()["id"]

    wait_for_completion(run_id)

    answer_resp = client.get(f"/answer/{run_id}")
    assert answer_resp.status_code == 200
    payload = answer_resp.json()

    # Then: schema shape
    assert payload["id"] == run_id
    assert payload["status"] == "completed"
    assert "answer" in payload
    answer = payload["answer"]
    assert isinstance(answer["question"], str)
    assert isinstance(answer["answer_text"], str)
    assert isinstance(answer["facts"], list)

    # Groundedness: facts have source refs that point to local corpus files
    for fact in answer["facts"]:
        assert "metric" in fact
        srcs = fact.get("source_refs", [])
        assert isinstance(srcs, list)
        if not srcs:
            continue
        for src in srcs:
            path = Path(src["path"]) if isinstance(src["path"], str) else None
            assert path and path.exists(), f"Missing cited file: {path}"
            # Ensure the cited file is under data root
            assert str(settings.data_root) in str(path.resolve()), "Cited source must be in local data root"


