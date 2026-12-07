"""juniper-recurrence#247 (R3b): the opt-in input ``alignment`` on ``POST /v1/train``, ``POST /v1/crossval`` and the ``train`` CLI.

juniper-recurrence-model 0.8.0 (#261, R3a) added ``LMURegressor(alignment=...)``: ``"previous"`` (the default,
and the only drive before it) holds each interval's starting observation, so the state read at a window's last
step leaves out the window's last row; ``"current"`` holds the interval's ending observation. R3b exposes it at
the edge. These pin:

* the shared builder passes it to the model on every rung, and the default stays ``"previous"``;
* the Overtoad's ruling of 2026-12-04: every readout ACCEPTS ``"current"`` (no refusal), and the linear readout
  with a GCV-selected ridge -- explicit or the service default -- logs one WARNING per request;
* the request schemas and the published OpenAPI carry the field, and refuse an unknown value with 422;
* the field changes the fit (the route's numbers equal a directly built model's, and differ between the two
  alignments), every fold of a cross-validation gets it, and the diagnostics block reports it;
* the CLI flag and the experiment YAML's ``train:`` key reach the fit, the print and the saved model.

The data path is the suite's fake juniper-data client, so the real ``LMURegressor`` runs end to end.
"""

from __future__ import annotations

import importlib.util as _importlib_util
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient
from juniper_recurrence_model import LMURegressor, LMUSerializer
from juniper_recurrence_model.data import sequence_data_from_arrays
from pydantic import ValidationError

from juniper_recurrence import main as cli
from juniper_recurrence._readout import CURRENT_ALIGNMENT_GCV_WARNING, build_lmu_regressor, readout_diagnostics
from juniper_recurrence.app import build_app
from juniper_recurrence.schemas import CrossValRequest, TrainRequest
from juniper_recurrence.settings import Settings

_READOUT_LOGGER = "juniper_recurrence._readout"
_BUILD = dict(d=4, theta=2.0, readout=None, ridge=None, rff_features=None, rff_gamma=None, default_ridge=0.0)
_DESCRIPTOR = {"dataset_id": "ds-1", "name": None, "split": "train", "n_windows": 12, "lookback": 5, "n_features": 2, "output_dim": 1, "has_target_dt": True, "has_seq_lengths": True}


def _build(**kwargs) -> LMURegressor:
    params = dict(_BUILD)
    params.update(kwargs)
    return build_lmu_regressor(**params)


def _force_torch_present(monkeypatch) -> None:
    """Report ``torch`` as installed to the builder's probe; the MLP spec itself is torch-free (see test_readout.py)."""
    real = _importlib_util.find_spec
    sentinel = object()
    monkeypatch.setattr("juniper_recurrence._readout.importlib.util.find_spec", lambda name, *a, **k: sentinel if name == "torch" else real(name, *a, **k))


def _alignment_warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == _READOUT_LOGGER and r.levelno == logging.WARNING and r.getMessage() == CURRENT_ALIGNMENT_GCV_WARNING]


def _client(**settings_kwargs) -> TestClient:
    return TestClient(build_app(Settings(**settings_kwargs)))


@pytest.fixture
def fake_pool_data(monkeypatch) -> dict[str, np.ndarray]:
    """A 40-window artifact, enough for three folds under the W5.2 default embargo (as test_readout_diagnostics.py)."""
    rng = np.random.default_rng(7)
    n_windows, lookback, n_features = 40, 5, 2
    windows = rng.standard_normal((n_windows, lookback, n_features)).astype("float32")
    dt = np.zeros((n_windows, lookback), dtype="float32")
    dt[:, 1:] = rng.uniform(0.5, 2.0, size=(n_windows, lookback - 1)).astype("float32")
    y = rng.standard_normal((n_windows,)).astype("float32")
    target_dt = rng.uniform(0.5, 2.0, size=(n_windows,)).astype("float32")
    arrays = {"X_train": windows, "y_reg_train": y, "dt_train": dt, "target_dt_train": target_dt, "seq_lengths_train": np.full((n_windows,), lookback, dtype="int64")}

    class _FakeDataClient:
        def __init__(self, **kwargs) -> None:
            pass

        def download_artifact_npz(self, dataset_id):
            return arrays

        def close(self) -> None:
            pass

    monkeypatch.setattr("juniper_recurrence.data.JuniperDataClient", _FakeDataClient)
    monkeypatch.setattr("juniper_recurrence.data.validate_npz_contract", lambda arrays, **kw: "sequence")
    return arrays


# --- the shared builder ------------------------------------------------------------------------


@pytest.mark.parametrize("alignment", ["previous", "current"])
@pytest.mark.parametrize("readout", [None, "linear", "rff", "mlp"])
def test_every_rung_builds_the_requested_alignment(monkeypatch, readout, alignment) -> None:
    _force_torch_present(monkeypatch)
    assert _build(readout=readout, alignment=alignment).alignment == alignment


def test_an_omitted_alignment_is_the_previous_drive() -> None:
    assert _build().alignment == "previous"


def test_an_unknown_alignment_is_refused_by_the_model() -> None:
    # The routes' schema refuses it first (422); the CLI's YAML path reaches the model, whose own check refuses it.
    with pytest.raises(ValueError, match="alignment must be one of"):
        _build(alignment="next")


@pytest.mark.parametrize(
    ("readout", "ridge", "default_ridge", "alignment", "warned"),
    [
        (None, "gcv", 0.0, "current", 1),
        ("linear", "gcv", 0.0, "current", 1),
        (None, None, "gcv", "current", 1),  # the service default (Settings().default_ridge since 0.7.0)
        (None, 0.5, "gcv", "current", 0),  # a fixed penalty
        (None, 0.0, "gcv", "current", 0),
        ("rff", None, 0.0, "current", 0),  # RFF defaults to GCV, but the ruling names the linear readout
        ("rff", "gcv", 0.0, "current", 0),
        ("mlp", None, 0.0, "current", 0),
        (None, "gcv", 0.0, "previous", 0),
        (None, None, "gcv", "previous", 0),
    ],
    ids=["linear-gcv", "explicit-linear-gcv", "default-gcv", "fixed-0.5", "fixed-0", "rff-default", "rff-gcv", "mlp", "previous-gcv", "previous-default"],
)
def test_the_warning_is_for_current_with_a_linear_gcv_readout_only(monkeypatch, caplog, readout, ridge, default_ridge, alignment, warned) -> None:
    _force_torch_present(monkeypatch)
    caplog.set_level(logging.WARNING, logger=_READOUT_LOGGER)
    model = _build(readout=readout, ridge=ridge, default_ridge=default_ridge, alignment=alignment)
    assert model.alignment == alignment  # warned or not, the pairing is built: no rung refuses "current"
    assert len(_alignment_warnings(caplog)) == warned


def test_warn_alignment_false_builds_the_same_model_silently(caplog) -> None:
    caplog.set_level(logging.WARNING, logger=_READOUT_LOGGER)
    model = _build(ridge="gcv", alignment="current", warn_alignment=False)
    assert model.alignment == "current"
    assert _alignment_warnings(caplog) == []


def test_the_diagnostics_block_reports_the_fitted_alignment(synthetic_npz_arrays) -> None:
    sequence = sequence_data_from_arrays(synthetic_npz_arrays, "train")
    for alignment in ("previous", "current"):
        model = _build(ridge=0.5, alignment=alignment)
        model.fit(sequence.X, sequence.y, **sequence.fit_kwargs())
        assert readout_diagnostics(model).alignment == alignment


# --- the request schemas and the published contract ---------------------------------------------


@pytest.mark.parametrize("request_model", [TrainRequest, CrossValRequest])
def test_the_requests_default_to_previous_and_take_current_with_every_readout(request_model) -> None:
    extra = {"n_folds": 3} if request_model is CrossValRequest else {}
    assert request_model(dataset={"dataset_id": "x"}, **extra).alignment == "previous"
    for readout in (None, "linear", "rff", "mlp"):
        assert request_model(dataset={"dataset_id": "x"}, readout=readout, alignment="current", **extra).alignment == "current"
    with pytest.raises(ValidationError):
        request_model(dataset={"dataset_id": "x"}, alignment="next", **extra)


def test_openapi_publishes_the_field_on_both_requests_and_in_the_diagnostics_block() -> None:
    components = _client(api_keys=None).app.openapi()["components"]["schemas"]
    for name in ("TrainRequest", "CrossValRequest"):
        field = components[name]["properties"]["alignment"]
        assert field["enum"] == ["previous", "current"]
        assert field["default"] == "previous"
        assert "alignment" not in components[name].get("required", [])
        assert "#247" in field["description"]
    assert components["ReadoutDiagnostics"]["properties"]["alignment"]["enum"] == ["previous", "current"]


# --- POST /v1/train ------------------------------------------------------------------------------


def _direct_metrics(arrays: dict[str, np.ndarray], alignment: str) -> dict[str, float]:
    sequence = sequence_data_from_arrays(arrays, "train")
    model = LMURegressor(d=4, theta=3.0, ridge=0.5, alignment=alignment)
    return model.fit(sequence.X, sequence.y, **sequence.fit_kwargs()).final_metrics


def test_train_fits_the_requested_alignment(fake_data) -> None:
    client = _client(api_keys=None)
    bodies = {}
    for alignment in ("previous", "current"):
        resp = client.post("/v1/train", json={"dataset": {"dataset_id": "ds-1"}, "d": 4, "theta": 3.0, "ridge": 0.5, "alignment": alignment})
        assert resp.status_code == 200, resp.text
        bodies[alignment] = resp.json()
        assert bodies[alignment]["diagnostics"]["alignment"] == alignment
        # The route's numbers are a directly built model's at that alignment: the field reaches the fit, not just the echo.
        assert bodies[alignment]["final_metrics"] == pytest.approx(_direct_metrics(fake_data, alignment), rel=1e-12, abs=1e-12)
    assert bodies["current"]["final_metrics"]["mse"] != bodies["previous"]["final_metrics"]["mse"]
    assert client.get("/v1/model").json()["topology"]["meta"]["alignment"] == "current"  # the model the service now holds


def test_a_train_request_that_omits_the_field_fits_the_previous_drive(fake_data) -> None:
    body = _client(api_keys=None).post("/v1/train", json={"dataset": {"dataset_id": "ds-1"}, "d": 4, "theta": 3.0, "ridge": 0.5}).json()
    assert body["diagnostics"]["alignment"] == "previous"
    assert body["final_metrics"] == pytest.approx(_direct_metrics(fake_data, "previous"), rel=1e-12, abs=1e-12)


def test_train_refuses_an_unknown_alignment_with_422(fake_data) -> None:
    resp = _client(api_keys=None).post("/v1/train", json={"dataset": {"dataset_id": "ds-1"}, "d": 4, "alignment": "next"})
    assert resp.status_code == 422


def test_train_accepts_current_under_the_default_gcv_and_warns_once(fake_data, caplog) -> None:
    caplog.set_level(logging.WARNING, logger=_READOUT_LOGGER)
    resp = _client(api_keys=None).post("/v1/train", json={"dataset": {"dataset_id": "ds-1"}, "d": 4, "theta": 3.0, "alignment": "current"})
    assert resp.status_code == 200, resp.text
    diag = resp.json()["diagnostics"]
    assert (diag["readout"], diag["ridge_mode"], diag["alignment"]) == ("linear", "gcv", "current")
    assert len(_alignment_warnings(caplog)) == 1


# --- POST /v1/crossval ---------------------------------------------------------------------------


def test_crossval_gives_every_fold_the_alignment_and_warns_once(fake_pool_data, caplog) -> None:
    caplog.set_level(logging.WARNING, logger=_READOUT_LOGGER)
    client = _client(api_keys=None)
    aggregates = {}
    for alignment in ("previous", "current"):
        resp = client.post("/v1/crossval", json={"dataset": {"dataset_id": "ds-1"}, "n_folds": 3, "d": 4, "ridge": "gcv", "alignment": alignment})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert [fold["diagnostics"]["alignment"] for fold in body["folds"]] == [alignment] * 3
        aggregates[alignment] = body["eval_aggregate"]
    # One request with "current" built four models (the up-front check and three folds) and logged one warning.
    assert len(_alignment_warnings(caplog)) == 1
    assert aggregates["current"]["mse"] != aggregates["previous"]["mse"]


def test_a_crossval_request_that_omits_the_field_uses_the_previous_drive(fake_pool_data) -> None:
    body = _client(api_keys=None).post("/v1/crossval", json={"dataset": {"dataset_id": "ds-1"}, "n_folds": 3, "d": 4}).json()
    assert {fold["diagnostics"]["alignment"] for fold in body["folds"]} == {"previous"}


def test_crossval_refuses_an_unknown_alignment_with_422(fake_pool_data) -> None:
    resp = _client(api_keys=None).post("/v1/crossval", json={"dataset": {"dataset_id": "ds-1"}, "n_folds": 3, "alignment": "next"})
    assert resp.status_code == 422


# --- the train CLI -------------------------------------------------------------------------------


def _patch_cli_data(monkeypatch, arrays) -> None:
    sequence = sequence_data_from_arrays(arrays, "train")
    monkeypatch.setattr("juniper_recurrence.data.load_sequence_data", lambda **kwargs: (sequence, _DESCRIPTOR))


def test_cli_alignment_reaches_the_fit_the_print_and_the_saved_model(monkeypatch, synthetic_npz_arrays, tmp_path, capsys) -> None:
    _patch_cli_data(monkeypatch, synthetic_npz_arrays)
    out = tmp_path / "model.npz"
    rc = cli.main(["train", "--dataset", "ds-1", "--d", "4", "--theta", "3.0", "--ridge", "0.5", "--alignment", "current", "--out", str(out)])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "  alignment: current" in printed
    loaded = LMUSerializer().load(out)
    assert loaded.alignment == "current"
    assert f"  mse: {_direct_metrics(synthetic_npz_arrays, 'current')['mse']:.6f}" in printed


def test_cli_refuses_an_unknown_alignment_flag(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["train", "--dataset", "ds-1", "--alignment", "next"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_cli_logs_the_warning_for_current_with_gcv(monkeypatch, synthetic_npz_arrays, caplog, capsys) -> None:
    _patch_cli_data(monkeypatch, synthetic_npz_arrays)
    caplog.set_level(logging.WARNING, logger=_READOUT_LOGGER)
    assert cli.main(["train", "--dataset", "ds-1", "--d", "4", "--ridge", "gcv", "--alignment", "current"]) == 0
    assert len(_alignment_warnings(caplog)) == 1
    assert "  alignment: current" in capsys.readouterr().out


def _experiment_yaml(tmp_path, monkeypatch, train_block: str):
    path = tmp_path / "experiment.yaml"
    path.write_text(f"schema_version: 1\ntrain: {train_block}\n", encoding="utf-8")
    monkeypatch.setenv("JUNIPER_RECURRENCE_CONFIG_FILE", str(path))


def test_the_experiment_yaml_seeds_alignment_and_the_flag_beats_it(monkeypatch, synthetic_npz_arrays, tmp_path, capsys) -> None:
    _patch_cli_data(monkeypatch, synthetic_npz_arrays)
    _experiment_yaml(tmp_path, monkeypatch, "{alignment: current}")
    assert cli.main(["train", "--dataset", "ds-1", "--d", "4", "--ridge", "0.5"]) == 0
    assert "  alignment: current" in capsys.readouterr().out
    assert cli.main(["train", "--dataset", "ds-1", "--d", "4", "--ridge", "0.5", "--alignment", "previous"]) == 0
    assert "  alignment: previous" in capsys.readouterr().out


def test_an_unknown_alignment_in_the_experiment_yaml_exits_2(monkeypatch, synthetic_npz_arrays, tmp_path, capsys) -> None:
    # A YAML value skips argparse's choices; the model's own check refuses it, and the CLI reports it as a usage error.
    _patch_cli_data(monkeypatch, synthetic_npz_arrays)
    _experiment_yaml(tmp_path, monkeypatch, "{alignment: sideways}")
    assert cli.main(["train", "--dataset", "ds-1", "--d", "4"]) == 2
    assert "alignment must be one of" in capsys.readouterr().err
