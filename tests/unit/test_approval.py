import hashlib
import json
from pathlib import Path
from weather_forecast_mlops.modeling.production import approve_candidate

def test_explicit_approval_preserves_checksum(tmp_path):
    artifact = tmp_path / "candidate.joblib"
    artifact.write_bytes(b"synthetic-test-only")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    (tmp_path / "candidate.json").write_text(json.dumps({
        "status": "candidate", "artifact_sha256": digest,
        "model": "xgboost", "features": [],
    }))
    approved = approve_candidate(tmp_path)
    assert approved["status"] == "approved"
    assert (tmp_path / "approved.joblib").read_bytes() == artifact.read_bytes()
