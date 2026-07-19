from ai_detail_pipeline.providers.subprocess import _worker_environment


def test_worker_environment_does_not_inherit_api_provider_secrets(monkeypatch) -> None:
    monkeypatch.setenv("PATH", "safe-path")
    monkeypatch.setenv("MESHDETAIL_PROPRIETARY_API_KEY", "must-not-leak")

    environment = _worker_environment({"TRELLIS_MODEL": "/models/pinned"})

    assert environment["PATH"] == "safe-path"
    assert environment["TRELLIS_MODEL"] == "/models/pinned"
    assert "MESHDETAIL_PROPRIETARY_API_KEY" not in environment
