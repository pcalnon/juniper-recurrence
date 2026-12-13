"""Extra coverage: timeout / generic-request-error mapping, full predict & crossval bodies,
readiness polling (success + timeout), and the api-key file-read-error fallback."""

from __future__ import annotations

import json

import pytest
import requests
import responses

from juniper_recurrence_client import (
    JuniperRecurrenceClient,
    JuniperRecurrenceClientError,
    JuniperRecurrenceTimeoutError,
)
from juniper_recurrence_client.constants import API_KEY_ENV_VAR, API_KEY_FILE_ENV_VAR, API_KEY_HEADER_NAME

BASE_URL = "http://recurrence.test:8211"


def _client(**kwargs: object) -> JuniperRecurrenceClient:
    kwargs.setdefault("retries", 0)
    return JuniperRecurrenceClient(base_url=BASE_URL, **kwargs)


@responses.activate
def test_timeout_maps_to_timeout_error() -> None:
    responses.add(responses.GET, f"{BASE_URL}/v1/model", body=requests.exceptions.Timeout("slow"))
    with pytest.raises(JuniperRecurrenceTimeoutError):
        _client().get_model()


@responses.activate
def test_generic_request_exception_maps_to_client_error() -> None:
    responses.add(responses.GET, f"{BASE_URL}/v1/dataset", body=requests.exceptions.RequestException("boom"))
    with pytest.raises(JuniperRecurrenceClientError):
        _client().get_dataset()


@responses.activate
def test_predict_full_aux_body() -> None:
    responses.add(responses.POST, f"{BASE_URL}/v1/predict", json={"predictions": [], "shape": [0, 1]}, status=200)
    _client().predict(X=[[[1.0]]], dt=[[0.0]], target_dt=[1.0], seq_lengths=[1])
    sent = json.loads(responses.calls[0].request.body)
    assert sent["target_dt"] == [1.0] and sent["seq_lengths"] == [1]


@responses.activate
def test_crossval_passes_hyperparams() -> None:
    responses.add(responses.POST, f"{BASE_URL}/v1/crossval", json={"task_type": "regression", "n_folds": 2, "folds": [], "eval_aggregate": {}, "eval_std": {}, "dataset": {}}, status=200)
    _client().crossval(generator="equities_seq", n_folds=2, d=8, theta=1.5, ridge=0.2)
    sent = json.loads(responses.calls[0].request.body)
    assert sent["dataset"]["generator"] == "equities_seq"
    assert sent["d"] == 8 and sent["theta"] == 1.5 and sent["ridge"] == 0.2


@responses.activate
def test_train_forwards_gcv_ridge() -> None:
    responses.add(responses.POST, f"{BASE_URL}/v1/train", json={"final_metrics": {}, "n_epochs": 1, "stopped_reason": None, "dataset": {}}, status=200)
    _client().train(name="equities", ridge="gcv")
    sent = json.loads(responses.calls[0].request.body)
    assert sent["ridge"] == "gcv"


@responses.activate
def test_crossval_forwards_gcv_ridge() -> None:
    responses.add(responses.POST, f"{BASE_URL}/v1/crossval", json={"task_type": "regression", "n_folds": 2, "folds": [], "eval_aggregate": {}, "eval_std": {}, "dataset": {}}, status=200)
    _client().crossval(generator="equities_seq", n_folds=2, ridge="gcv")
    sent = json.loads(responses.calls[0].request.body)
    assert sent["ridge"] == "gcv"


@responses.activate
def test_train_forwards_readout_rff() -> None:
    responses.add(responses.POST, f"{BASE_URL}/v1/train", json={"final_metrics": {}, "n_epochs": 1, "stopped_reason": None, "dataset": {}}, status=200)
    _client().train(name="equities", readout="rff", rff_features=64, rff_gamma="median")
    sent = json.loads(responses.calls[0].request.body)
    assert sent["readout"] == "rff" and sent["rff_features"] == 64 and sent["rff_gamma"] == "median"


@responses.activate
def test_crossval_forwards_readout_rff() -> None:
    responses.add(responses.POST, f"{BASE_URL}/v1/crossval", json={"task_type": "regression", "n_folds": 2, "folds": [], "eval_aggregate": {}, "eval_std": {}, "dataset": {}}, status=200)
    _client().crossval(generator="equities_seq", n_folds=2, readout="rff", rff_features=128, rff_gamma=0.5)
    sent = json.loads(responses.calls[0].request.body)
    assert sent["readout"] == "rff" and sent["rff_features"] == 128 and sent["rff_gamma"] == 0.5


@responses.activate
def test_train_forwards_readout_mlp() -> None:
    responses.add(responses.POST, f"{BASE_URL}/v1/train", json={"final_metrics": {}, "n_epochs": 1, "stopped_reason": None, "dataset": {}}, status=200)
    _client().train(name="equities", readout="mlp", mlp_hidden=64, mlp_weight_decay=1e-3, mlp_lr=5e-3, mlp_max_epochs=50, mlp_patience=5)
    sent = json.loads(responses.calls[0].request.body)
    assert sent["readout"] == "mlp"
    assert sent["mlp_hidden"] == 64 and sent["mlp_weight_decay"] == 1e-3 and sent["mlp_lr"] == 5e-3
    assert sent["mlp_max_epochs"] == 50 and sent["mlp_patience"] == 5


@responses.activate
def test_crossval_forwards_readout_mlp() -> None:
    responses.add(responses.POST, f"{BASE_URL}/v1/crossval", json={"task_type": "regression", "n_folds": 2, "folds": [], "eval_aggregate": {}, "eval_std": {}, "dataset": {}}, status=200)
    _client().crossval(generator="equities_seq", n_folds=2, readout="mlp", mlp_hidden=32, mlp_max_epochs=80)
    sent = json.loads(responses.calls[0].request.body)
    assert sent["readout"] == "mlp" and sent["mlp_hidden"] == 32 and sent["mlp_max_epochs"] == 80


@responses.activate
def test_wait_for_ready_polls_until_ready() -> None:
    responses.add(responses.GET, f"{BASE_URL}/v1/health/ready", json={"status": "starting"}, status=200)
    responses.add(responses.GET, f"{BASE_URL}/v1/health/ready", json={"status": "ready"}, status=200)
    assert _client().wait_for_ready(timeout=2.0, poll_interval=0.01) is True


@responses.activate
def test_wait_for_ready_times_out() -> None:
    responses.add(responses.GET, f"{BASE_URL}/v1/health/ready", json={"status": "starting"}, status=200)
    assert _client().wait_for_ready(timeout=0.03, poll_interval=0.01) is False


def test_api_key_file_read_error_falls_back_to_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # _FILE points at a missing path -> OSError on read -> fall back to the plain env var.
    monkeypatch.setenv(API_KEY_FILE_ENV_VAR, str(tmp_path / "does-not-exist"))
    monkeypatch.setenv(API_KEY_ENV_VAR, "env-key")
    client = JuniperRecurrenceClient(base_url=BASE_URL)
    assert client.session.headers[API_KEY_HEADER_NAME] == "env-key"


@responses.activate
def test_dataset_ref_forwards_params() -> None:
    # A ``params`` mapping on a name/generator dataset selection is forwarded verbatim inside the
    # DatasetRef body (the ``if params is not None`` arm of ``_dataset_ref``).
    responses.add(responses.POST, f"{BASE_URL}/v1/train", json={"final_metrics": {}, "n_epochs": 1, "stopped_reason": None, "dataset": {}}, status=200)
    _client().train(generator="equities_seq", params={"window": 32, "horizon": 4})
    sent = json.loads(responses.calls[0].request.body)
    assert sent["dataset"]["params"] == {"window": 32, "horizon": 4}
    assert sent["dataset"]["generator"] == "equities_seq"


@responses.activate
def test_crossval_forwards_mlp_regularization() -> None:
    # The MLP regularization knobs unique to ``crossval`` (weight-decay / lr / patience) are
    # forwarded verbatim; ``train`` covers them separately, so this pins the crossval body arms.
    responses.add(responses.POST, f"{BASE_URL}/v1/crossval", json={"task_type": "regression", "n_folds": 2, "folds": [], "eval_aggregate": {}, "eval_std": {}, "dataset": {}}, status=200)
    _client().crossval(generator="equities_seq", n_folds=2, readout="mlp", mlp_weight_decay=1e-4, mlp_lr=2e-3, mlp_patience=7)
    sent = json.loads(responses.calls[0].request.body)
    assert sent["mlp_weight_decay"] == 1e-4 and sent["mlp_lr"] == 2e-3 and sent["mlp_patience"] == 7


@responses.activate
def test_on_request_hook_exception_is_suppressed() -> None:
    # A raising instrumentation hook must never crash the request path: the exception is caught
    # and logged in the ``finally`` block, and the call still returns its parsed result.
    def boom(method: str, url: str, status: object, duration_ms: float, error: object) -> None:
        raise RuntimeError("instrumentation failed")

    responses.add(responses.GET, f"{BASE_URL}/v1/model", json={"topology": {}, "metrics": {}}, status=200)
    out = _client(on_request=boom).get_model()
    assert out == {"topology": {}, "metrics": {}}


@responses.activate
def test_is_ready_false_on_client_error() -> None:
    # ``is_ready`` swallows a typed client error from ``/v1/health/ready`` (here a 404) and
    # reports not-ready, rather than propagating the exception to the caller.
    responses.add(responses.GET, f"{BASE_URL}/v1/health/ready", json={"detail": "no route"}, status=404)
    assert _client().is_ready() is False


@responses.activate
def test_train_timeout_override_reaches_transport() -> None:
    # APD-RCLIENT-002: a per-call ``timeout`` on the synchronous ``train`` overrides the
    # client-wide value for that request alone — asserted at the transport layer, where
    # ``requests`` would actually enforce it.
    responses.add(responses.POST, f"{BASE_URL}/v1/train", json={"final_metrics": {}, "n_epochs": 1, "stopped_reason": None, "dataset": {}}, status=200)
    _client(timeout=30).train(name="equities", timeout=120)
    assert responses.calls[0].request.req_kwargs["timeout"] == 120


@responses.activate
def test_crossval_timeout_override_reaches_transport() -> None:
    # APD-RCLIENT-002: same override on ``crossval``, whose n_folds sequential fits make it
    # the longest-running synchronous call in the API.
    responses.add(responses.POST, f"{BASE_URL}/v1/crossval", json={"task_type": "regression", "n_folds": 2, "folds": [], "eval_aggregate": {}, "eval_std": {}, "dataset": {}}, status=200)
    _client(timeout=30).crossval(generator="equities_seq", n_folds=2, timeout=240)
    assert responses.calls[0].request.req_kwargs["timeout"] == 240


@responses.activate
def test_train_without_override_keeps_client_timeout() -> None:
    # Absent the kwarg, the client-wide constructor value still governs — the override is
    # additive, not a new default.
    responses.add(responses.POST, f"{BASE_URL}/v1/train", json={"final_metrics": {}, "n_epochs": 1, "stopped_reason": None, "dataset": {}}, status=200)
    _client(timeout=45).train(name="equities")
    assert responses.calls[0].request.req_kwargs["timeout"] == 45


@responses.activate
def test_train_timeout_none_means_client_default_not_no_timeout() -> None:
    # An explicit ``timeout=None`` falls back to the client-wide value; it must NOT reach the
    # transport as ``None``, which ``requests`` would treat as "wait forever".
    responses.add(responses.POST, f"{BASE_URL}/v1/train", json={"final_metrics": {}, "n_epochs": 1, "stopped_reason": None, "dataset": {}}, status=200)
    _client(timeout=45).train(name="equities", timeout=None)
    assert responses.calls[0].request.req_kwargs["timeout"] == 45


@responses.activate
def test_timeout_error_reports_effective_timeout() -> None:
    # The timeout error message reports the value that actually governed the request — the
    # per-call override — not the client-wide ``self.timeout`` it previously interpolated.
    responses.add(responses.POST, f"{BASE_URL}/v1/train", body=requests.exceptions.Timeout("slow"))
    with pytest.raises(JuniperRecurrenceTimeoutError, match=r"after 120s"):
        _client(timeout=30).train(name="equities", timeout=120)


_TRAIN_OK = {"final_metrics": {}, "n_epochs": 1, "stopped_reason": None, "dataset": {}}
_CROSSVAL_OK = {"task_type": "regression", "n_folds": 2, "folds": [], "eval_aggregate": {}, "eval_std": {}, "dataset": {}}


@responses.activate
def test_train_forwards_alignment() -> None:
    # The memory's input alignment, which juniper-recurrence 0.9.0 takes on POST /v1/train (#247, #267).
    responses.add(responses.POST, f"{BASE_URL}/v1/train", json=_TRAIN_OK, status=200)
    _client().train(name="equities", alignment="current")
    sent = json.loads(responses.calls[0].request.body)
    assert sent["alignment"] == "current"


@responses.activate
def test_crossval_forwards_alignment() -> None:
    responses.add(responses.POST, f"{BASE_URL}/v1/crossval", json=_CROSSVAL_OK, status=200)
    _client().crossval(generator="equities_seq", n_folds=2, alignment="current")
    sent = json.loads(responses.calls[0].request.body)
    assert sent["alignment"] == "current"


@responses.activate
def test_an_explicit_previous_alignment_is_sent() -> None:
    # Given, it is sent even when it equals the service's default: the caller asked for it by name.
    responses.add(responses.POST, f"{BASE_URL}/v1/train", json=_TRAIN_OK, status=200)
    responses.add(responses.POST, f"{BASE_URL}/v1/crossval", json=_CROSSVAL_OK, status=200)
    _client().train(name="equities", alignment="previous")
    _client().crossval(generator="equities_seq", n_folds=2, alignment="previous")
    assert [json.loads(call.request.body)["alignment"] for call in responses.calls] == ["previous", "previous"]


@responses.activate
def test_alignment_is_omitted_by_default() -> None:
    # Omitted, the key is not sent, so the service's own default applies (as with every earlier client).
    responses.add(responses.POST, f"{BASE_URL}/v1/train", json=_TRAIN_OK, status=200)
    responses.add(responses.POST, f"{BASE_URL}/v1/crossval", json=_CROSSVAL_OK, status=200)
    _client().train(name="equities")
    _client().crossval(generator="equities_seq", n_folds=2)
    assert all("alignment" not in json.loads(call.request.body) for call in responses.calls)
    assert len(responses.calls) == 2
