import pytest

import src.models.set_alias as sa


class FakeClient:
    def __init__(self):
        self.calls = []

    def get_model_version(self, name, version):
        if version not in {"1", "2"}:
            raise sa.MlflowException("not found")

    def set_registered_model_alias(self, name, alias, version):
        self.calls.append((name, alias, version))


@pytest.fixture
def fake(monkeypatch):
    c = FakeClient()
    monkeypatch.setattr(sa, "MlflowClient", lambda: c)
    monkeypatch.setattr(sa.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(sa, "docker_mlflow_running", lambda: True)
    return c


def test_tracking_uri_onceligi(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(sa, "docker_mlflow_running", lambda: True)
    assert sa.resolve_tracking_uri() == sa.DOCKER_URI
    monkeypatch.setattr(sa, "docker_mlflow_running", lambda: False)
    assert sa.resolve_tracking_uri() == sa.LOCAL_URI
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://env")
    assert sa.resolve_tracking_uri() == "http://env"
    assert sa.resolve_tracking_uri("http://arg") == "http://arg"


def test_gecis_basarili(fake, monkeypatch):
    monkeypatch.setattr(sa, "reload_api", lambda url: "2")
    assert sa.main(["--version", "2"]) == 0
    assert fake.calls == [("telco-churn", "champion", "2")]


def test_olmayan_surum_alias_degistirmez(fake):
    assert sa.main(["--version", "9"]) == 1
    assert fake.calls == []


@pytest.mark.parametrize("loaded", ["1", None])
def test_api_gecmediyse_hata_kodu(fake, monkeypatch, loaded):
    monkeypatch.setattr(sa, "reload_api", lambda url: loaded)
    assert sa.main(["--version", "2"]) == 1
