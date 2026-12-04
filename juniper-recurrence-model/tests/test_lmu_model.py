"""Tests for the fixed-order LMU regressor (WS-4 model layer, PR-1).

Covers the model mechanics: the batched rollout's parity with the single-sequence oracle,
recovery of a target linear in the memory state, determinism, the overfit-tiny guarantee,
the bare ``predict(X)`` (uniform-dt) path the conformance kit uses, regression-only metrics
(RK-6), a renderable topology, and a lossless serializer round-trip. The full juniper-model-core
conformance suite and the R-Δt-3 / §9.1a Δt guardrails land in PR-2.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import types
from typing import Any, ClassVar

import numpy as np
import pytest
from juniper_model_core.validation import legal_event_order, validate_metrics, validate_topology

from juniper_recurrence_model import LinearReadoutSpec, LMURegressor, LMUSerializer, RFFReadoutSpec, VariableStepLMUMemory
from juniper_recurrence_model.model import _accepts_constant_columns, _constant_memory_columns, _drive_scale
from juniper_recurrence_model.readouts import _GCV_GRID, LinearReadout, _ridge_solve


def _toy_3d(n: int = 32, n_steps: int = 8, n_features: int = 3, seed: int = 0):
    """A small (n, T, F) batch with strictly-positive irregular integer gaps ``dt``."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_steps, n_features))
    dt = np.zeros((n, n_steps))
    dt[:, 1:] = rng.integers(1, 4, size=(n, n_steps - 1)).astype(float)
    return X, dt, rng


def test_batched_rollout_matches_single_seq_oracle():
    """The batched eigenbasis rollout matches per-(sample, feature) VariableStepLMUMemory.rollout()."""
    mem = VariableStepLMUMemory(d=12, theta=5.0)
    X, dt, _ = _toy_3d(n=6, n_steps=10, n_features=4, seed=11)
    batch = mem.rollout_batch(X, dt)  # (6, 10, 4, 12)
    assert batch.shape == (6, 10, 4, 12)
    for i in range(X.shape[0]):
        for f in range(X.shape[2]):
            oracle = mem.rollout(X[i, :, f], dt[i])  # (10, 12)
            assert np.allclose(batch[i, :, f, :], oracle, rtol=1e-6, atol=1e-9)


def test_rollout_batch_treats_zero_gap_as_held_step():
    """dt == 0 is a no-op step (padding-safe): the memory is unchanged across it."""
    mem = VariableStepLMUMemory(d=8, theta=4.0)
    X = np.ones((1, 4, 1))
    dt = np.array([[0.0, 1.0, 0.0, 1.0]])  # step 2 has a zero gap
    out = mem.rollout_batch(X, dt)
    assert np.allclose(out[0, 2, 0, :], out[0, 1, 0, :])  # held across the zero gap


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_rollout_batch_rejects_nonfinite_dt(bad):
    """A NaN/Inf gap must fail loudly — it slips past a bare ``dt < 0`` guard (audit MODEL-01)."""
    mem = VariableStepLMUMemory(d=8, theta=4.0)
    X, dt, _ = _toy_3d(n=2, n_steps=5, n_features=1, seed=3)
    dt[0, 2] = bad
    with pytest.raises(ValueError, match="finite"):
        mem.rollout_batch(X, dt)


def test_rollout_batch_rejects_nonfinite_input():
    """A NaN in the drive ``u`` is rejected rather than silently producing NaN output."""
    mem = VariableStepLMUMemory(d=8, theta=4.0)
    X, dt, _ = _toy_3d(n=2, n_steps=5, n_features=1, seed=4)
    X[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        mem.rollout_batch(X, dt)


def test_fit_predict_recovers_linear_over_memory():
    """A target linear in the final-step memory state is recovered with high R²."""
    mem = VariableStepLMUMemory(d=16, theta=10.0)
    X, dt, rng = _toy_3d(n=200, n_steps=12, n_features=3, seed=1)
    memory_state = mem.rollout_batch(X, dt)[:, -1].reshape(X.shape[0], -1)  # (n, F*d)
    weight = rng.normal(size=(memory_state.shape[1], 1))
    y = memory_state @ weight + 0.01 * rng.normal(size=(X.shape[0], 1))

    model = LMURegressor(d=16, theta=10.0)
    result = model.fit(X, y, dt=dt)
    assert result.n_epochs >= 1
    assert model.metrics()["r2"] > 0.99
    preds = model.predict(X, dt=dt)
    assert preds.shape == (X.shape[0], 1)
    assert tuple(model.input_shape) == (12, 3)
    assert tuple(model.output_shape) == (1,)


def test_fit_emits_legal_event_order():
    X, dt, rng = _toy_3d(seed=2)
    y = rng.normal(size=(X.shape[0], 1))
    events: list = []
    LMURegressor(d=10, theta=6.0).fit(X, y, dt=dt, on_event=events.append)
    assert legal_event_order(events)
    assert [e.type for e in events] == ["training_start", "epoch_end", "training_end"]


def test_fit_without_val_reports_single_epoch_and_no_val_metrics():
    """The closed-form linear readout reads as a single converged solve, and with no validation data
    the events carry no ``val_metrics`` — the DP-3 A2 readback is opt-in on X_val/y_val."""
    X, dt, rng = _toy_3d(seed=5)
    y = rng.normal(size=(X.shape[0], 1))
    events: list = []
    result = LMURegressor(d=10, theta=6.0).fit(X, y, dt=dt, on_event=events.append)
    assert result.n_epochs == 1
    assert result.stopped_reason == "converged"
    assert all("val_metrics" not in e.payload for e in events)


def test_fit_with_val_emits_val_metrics_and_keeps_single_epoch_for_linear():
    """X_val/y_val flow through fit: the events gain a ``val_metrics`` payload with the regression
    keys, while the closed-form linear readout still reports n_epochs == 1 / "converged" (the
    crossval invariant). y_val is passed 1-D here to exercise the reshape branch."""
    X, dt, rng = _toy_3d(n=48, seed=6)
    y = rng.normal(size=(X.shape[0], 1))
    x_val, dt_val, rng_val = _toy_3d(n=16, seed=7)
    y_val = rng_val.normal(size=x_val.shape[0])  # 1-D validation targets
    events: list = []
    result = LMURegressor(d=10, theta=6.0).fit(X, y, dt=dt, X_val=x_val, y_val=y_val, dt_val=dt_val, on_event=events.append)
    assert result.n_epochs == 1
    assert result.stopped_reason == "converged"
    end = next(e for e in events if e.type == "training_end")
    assert set(end.payload["val_metrics"]) == {"mse", "rmse", "mae", "r2", "loss"}
    assert "val_metrics" in next(e for e in events if e.type == "epoch_end").payload


def test_fit_val_block_consumes_val_timing():
    """The optional ``dt_val`` kwarg makes the validation block Δt-faithful: the real val gaps yield
    different val_metrics than the uniform-grid fallback, proving the kwarg is consumed, not dropped.
    y_val is passed 2-D here to cover the non-reshape branch."""
    X, dt, rng = _toy_3d(n=48, seed=8)
    y = rng.normal(size=(X.shape[0], 1))
    x_val, dt_val, rng_val = _toy_3d(n=16, seed=9)
    y_val = rng_val.normal(size=(x_val.shape[0], 1))  # 2-D validation targets

    def _val_mse(**val_kwargs):
        events: list = []
        LMURegressor(d=10, theta=6.0).fit(X, y, dt=dt, X_val=x_val, y_val=y_val, on_event=events.append, **val_kwargs)
        return next(e for e in events if e.type == "training_end").payload["val_metrics"]["mse"]

    with_timing = _val_mse(dt_val=dt_val)
    uniform_fallback = _val_mse()  # no dt_val -> uniform-grid val block
    assert not np.isclose(with_timing, uniform_fallback)


def test_determinism():
    X, dt, rng = _toy_3d(n=40, n_steps=8, n_features=3, seed=3)
    y = rng.normal(size=(40, 1))
    first = LMURegressor(d=10, theta=6.0)
    first.fit(X, y, dt=dt)
    second = LMURegressor(d=10, theta=6.0)
    second.fit(X, y, dt=dt)
    assert np.array_equal(first.predict(X, dt=dt), second.predict(X, dt=dt))


def test_overfit_tiny():
    """With F*d >> n the closed-form readout memorises a tiny set (near-zero MSE)."""
    X, dt, rng = _toy_3d(n=5, n_steps=6, n_features=4, seed=4)  # F*d = 4*16 = 64 >> 5
    y = rng.normal(size=(5, 1))
    model = LMURegressor(d=16, theta=8.0)
    model.fit(X, y, dt=dt)
    assert model.metrics()["mse"] < 1e-6


def test_predict_without_dt_uses_uniform_grid():
    """Bare predict(X) (no dt) works — the conformance kit calls predict this way."""
    X, dt, rng = _toy_3d(n=20, n_steps=8, n_features=3, seed=5)
    y = rng.normal(size=(20, 1))
    model = LMURegressor(d=12, theta=6.0)
    model.fit(X, y, dt=dt)
    preds = model.predict(X)  # no dt supplied
    assert preds.shape == (20, 1)
    assert np.all(np.isfinite(preds))


def test_target_dt_is_used_as_readout_feature_when_supplied():
    """Supplying target_dt at fit widens the readout; predict must then be consistent."""
    X, dt, rng = _toy_3d(n=30, n_steps=8, n_features=3, seed=6)
    target_dt = rng.integers(1, 5, size=30).astype(float)
    y = rng.normal(size=(30, 1))
    model = LMURegressor(d=10, theta=6.0)
    model.fit(X, y, dt=dt, target_dt=target_dt)
    assert model._uses_target_dt is True
    # readout coef has one extra row (target_dt) beyond F*d + bias
    assert model._coef.shape[0] == 3 * 10 + 1 + 1
    preds = model.predict(X, dt=dt, target_dt=target_dt)
    assert preds.shape == (30, 1)


def test_metrics_are_regression_only():
    X, dt, rng = _toy_3d(seed=7)
    y = rng.normal(size=(X.shape[0], 1))
    model = LMURegressor(d=8, theta=5.0)
    model.fit(X, y, dt=dt)
    validate_metrics("regression", model.metrics())  # raises if a classification key leaked
    assert "accuracy" not in model.metrics()
    assert model.task_type == "regression"


def test_topology_is_valid_and_renderable():
    X, dt, rng = _toy_3d(seed=8)
    y = rng.normal(size=(X.shape[0], 1))
    model = LMURegressor(d=8, theta=5.0)
    model.fit(X, y, dt=dt)
    topology = model.describe_topology()
    validate_topology(topology)  # raises if malformed
    assert topology["model_type"] == "lmu"
    assert topology["meta"]["task_type"] == "regression"
    assert any(node["kind"] == "memory" for node in topology["nodes"])


def test_serializer_roundtrip_lossless():
    X, dt, rng = _toy_3d(n=30, n_steps=8, n_features=3, seed=9)
    y = rng.normal(size=(30, 1))
    model = LMURegressor(d=12, theta=7.0)
    model.fit(X, y, dt=dt)
    before = model.predict(X, dt=dt)
    serializer = LMUSerializer()
    with tempfile.TemporaryDirectory() as tmp:
        path = str(pathlib.Path(tmp) / "model")
        serializer.save(model, path)
        restored = serializer.load(path)
    after = restored.predict(X, dt=dt)
    assert np.array_equal(before, after)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LMURegressor(d=8, theta=5.0).predict(np.zeros((2, 4, 3)))


def test_fit_accepts_1d_targets():
    """A 1-D y is treated as a single regression target: (n,) -> (n, 1)."""
    X, dt, rng = _toy_3d(n=24, seed=20)
    y = rng.normal(size=24)
    model = LMURegressor(d=8, theta=5.0)
    model.fit(X, y, dt=dt)
    assert tuple(model.output_shape) == (1,)
    assert model.predict(X, dt=dt).shape == (24, 1)


def test_fit_rejects_dense_many_to_many():
    """Dense (n, T, output) targets are a deferred increment -> NotImplementedError."""
    X, dt, rng = _toy_3d(n=10, n_steps=6, seed=21)
    y = rng.normal(size=(10, 6, 1))
    with pytest.raises(NotImplementedError):
        LMURegressor(d=8, theta=5.0).fit(X, y, dt=dt)


def test_ridge_readout_path():
    """ridge > 0 uses the regularised normal-equation solve and still fits/predicts."""
    X, dt, rng = _toy_3d(n=60, n_steps=8, n_features=3, seed=22)
    memory_state = VariableStepLMUMemory(10, 6.0).rollout_batch(X, dt)[:, -1].reshape(60, -1)
    y = memory_state @ rng.normal(size=(memory_state.shape[1], 1))
    model = LMURegressor(d=10, theta=6.0, ridge=1e-3)
    model.fit(X, y, dt=dt)
    assert model.metrics()["r2"] > 0.9
    assert model.predict(X, dt=dt).shape == (60, 1)


def test_readout_mask_and_seq_lengths_select_last_valid_step():
    """seq_lengths and an equivalent readout_mask pick the same last-valid step."""
    X, dt, rng = _toy_3d(n=12, n_steps=8, n_features=2, seed=23)
    y = rng.normal(size=(12, 1))
    seq_lengths = np.full(12, 5)
    model = LMURegressor(d=8, theta=5.0)
    model.fit(X, y, dt=dt, seq_lengths=seq_lengths)
    via_lengths = model.predict(X, dt=dt, seq_lengths=seq_lengths)
    mask = np.zeros((12, 8), dtype=bool)
    mask[:, :5] = True
    via_mask = model.predict(X, dt=dt, readout_mask=mask)
    assert np.allclose(via_lengths, via_mask)


def test_predict_rejects_wrong_feature_count():
    X, dt, rng = _toy_3d(n=10, n_features=3, seed=24)
    y = rng.normal(size=(10, 1))
    model = LMURegressor(d=8, theta=5.0)
    model.fit(X, y, dt=dt)
    with pytest.raises(ValueError):
        model.predict(np.zeros((4, 8, 5)))  # 5 features != the 3 seen at fit


def test_rollout_batch_accepts_2d_single_channel():
    mem = VariableStepLMUMemory(d=6, theta=4.0)
    u = np.ones((3, 5))
    dt = np.tile(np.array([0.0, 1.0, 1.0, 1.0, 1.0]), (3, 1))
    assert mem.rollout_batch(u, dt).shape == (3, 5, 1, 6)


def test_rollout_batch_input_validation():
    mem = VariableStepLMUMemory(d=6, theta=4.0)
    with pytest.raises(ValueError):
        mem.rollout_batch(np.zeros((2, 3, 4, 1)), np.zeros((2, 3)))  # 4-D u
    with pytest.raises(ValueError):
        mem.rollout_batch(np.zeros((2, 5, 1)), np.zeros((2, 4)))  # dt shape mismatch
    with pytest.raises(ValueError):
        mem.rollout_batch(np.zeros((2, 5, 1)), -np.ones((2, 5)))  # negative dt


def test_serializer_rejects_non_lmu_and_unfitted():
    from juniper_model_core.conformance import ReferenceLinearModel

    serializer = LMUSerializer()
    with tempfile.TemporaryDirectory() as tmp:
        target = str(pathlib.Path(tmp) / "m")
        with pytest.raises(TypeError):
            serializer.save(ReferenceLinearModel(), target)  # not an LMURegressor
        with pytest.raises(RuntimeError):
            serializer.save(LMURegressor(d=8, theta=5.0), target)  # unfitted


def test_shuffle_dt_degrades_predictions():
    """R-Δt-3: shuffling the per-step gaps must degrade predictions — proof the model *uses*
    the timing, not just its presentation. The target is generated from the true-dt memory;
    predicting with the same gaps reordered mismodels the memory and inflates the error."""
    rng = np.random.default_rng(31)
    n, n_steps, n_features, d, theta = 300, 16, 2, 16, 3.0
    X = rng.normal(size=(n, n_steps, n_features))
    dt = np.zeros((n, n_steps))
    dt[:, 1:] = rng.uniform(0.2, 1.5, size=(n, n_steps - 1))  # irregular gaps, comparable to theta
    memory_state = VariableStepLMUMemory(d, theta).rollout_batch(X, dt)[:, -1].reshape(n, -1)
    y = memory_state @ rng.normal(size=(memory_state.shape[1], 1)) + 0.01 * rng.normal(size=(n, 1))

    model = LMURegressor(d=d, theta=theta)
    model.fit(X, y, dt=dt)

    def _mse(pred):
        return float(np.mean((pred - y) ** 2))

    err_true = _mse(model.predict(X, dt=dt))
    dt_shuffled = dt.copy()
    for i in range(n):  # reorder each row's gaps (same multiset; dt[:, 0] stays 0)
        dt_shuffled[i, 1:] = dt[i, rng.permutation(n_steps - 1) + 1]
    err_shuffled = _mse(model.predict(X, dt=dt_shuffled))

    assert err_true < 0.05, f"true-dt fit should be good; got MSE {err_true}"
    assert err_shuffled > 10.0 * err_true, f"shuffling dt should degrade predictions ({err_shuffled} vs {err_true})"


def test_data_driven_theta_resolves_from_dt_at_fit():
    """theta=None (default) resolves to the median per-window elapsed time at fit; the fixed
    memory is built lazily then, not in __init__."""
    X, dt, rng = _toy_3d(n=30, n_steps=8, n_features=2, seed=40)
    y = rng.normal(size=(30, 1))
    model = LMURegressor()  # theta defaults to None (data-driven)
    assert model.theta is None and model._memory is None
    model.fit(X, y, dt=dt)
    assert model.theta is not None and model.theta > 0
    assert abs(model.theta - float(np.median(np.sum(dt, axis=1)))) < 1e-9
    assert model.predict(X, dt=dt).shape == (30, 1)


def test_data_driven_theta_falls_back_to_window_length_without_dt():
    rng = np.random.default_rng(41)
    X = rng.normal(size=(20, 7, 2))
    y = rng.normal(size=(20, 1))
    model = LMURegressor()  # theta=None and no dt supplied
    model.fit(X, y)
    assert model.theta == 7.0  # falls back to the window length T


# ----- DP-3 P1: readout-spec refactor + GCV + backcompat -----------------------------


def test_gcv_ridge_selects_persists_and_roundtrips():
    """ridge='gcv' selects a penalty at fit, writes it back to model.ridge + meta, and round-trips."""
    X, dt, rng = _toy_3d(n=200, n_steps=10, n_features=3, seed=50)
    memory_state = VariableStepLMUMemory(12, 8.0).rollout_batch(X, dt)[:, -1].reshape(200, -1)
    y = memory_state @ rng.normal(size=(memory_state.shape[1], 1)) + 0.1 * rng.normal(size=(200, 1))
    model = LMURegressor(d=12, theta=8.0, ridge="gcv")
    model.fit(X, y, dt=dt)
    assert isinstance(model.ridge, float) and model.ridge > 0.0  # "gcv" -> the selected λ
    before = model.predict(X, dt=dt)
    serializer = LMUSerializer()
    with tempfile.TemporaryDirectory() as tmp:
        path = str(pathlib.Path(tmp) / "m")
        serializer.save(model, path)
        restored = serializer.load(path)
    assert np.array_equal(before, restored.predict(X, dt=dt))  # lossless
    assert restored.ridge == model.ridge  # selected λ persisted for retraining fidelity


def test_a_null_model_gcv_fit_abstains_through_the_roundtrip(tmp_path):
    """juniper-recurrence#246: a null-model fit predicts the train mean, before and after save -> load.

    ``model.ridge`` keeps the best grid point (the ceiling: the λ → ∞ limit has no finite value), so
    it is the persisted coefficients, not the persisted penalty, that carry the abstention.
    """
    X, dt, _ = _toy_3d(n=120, n_steps=6, n_features=2, seed=24)
    y = np.random.default_rng(24).normal(size=(120, 1))
    model = LMURegressor(d=8, theta=5.0, ridge="gcv")
    model.fit(X, y, dt=dt)
    assert model._readout.null_model_ is True, "this fixture must select the null model, or the assertions below prove nothing"
    assert model.ridge == float(_GCV_GRID[-1])
    expected = np.full((120, 1), y.mean(axis=0))
    np.testing.assert_array_equal(model.predict(X, dt=dt), expected)
    LMUSerializer().save(model, tmp_path / "m")
    restored = LMUSerializer().load(tmp_path / "m")
    np.testing.assert_array_equal(restored.predict(X, dt=dt), expected)
    assert restored.ridge == model.ridge


def test_a_null_model_fit_abstains_on_the_target_dt_side_channel_too():
    """The ``extra`` (target_dt) weights are zeroed with the memory block's: no target_dt moves the prediction."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6, 2))
    dt = np.zeros((120, 6))
    dt[:, 1:] = rng.integers(1, 4, size=(120, 5)).astype(float)
    rng = np.random.default_rng(1000)
    y = rng.normal(size=(120, 1))
    target_dt = rng.integers(1, 6, size=120).astype(float)
    model = LMURegressor(d=8, theta=5.0, ridge="gcv")
    model.fit(X, y, dt=dt, target_dt=target_dt)
    assert model._readout.null_model_ is True, "this fixture must select the null model, or the assertion below proves nothing"
    far = np.full(120, 1.0e9)  # a horizon far outside the training range
    np.testing.assert_array_equal(model.predict(X, dt=dt, target_dt=far), np.full((120, 1), y.mean(axis=0)))


# ----- juniper-recurrence#245: memory columns constant on the training fold -----------------


def _unit_spread(n: int = 10) -> np.ndarray:
    unit = np.random.default_rng(0).normal(size=n)
    return (unit - unit.mean()) / unit.std()  # population std exactly 1, so ``s * unit`` has std ``s``


def test_constant_memory_columns_judges_each_column_against_its_features_scale():
    """Column (f, k) is constant when its train std is at most 1e-8 of ``scale[f]``, with column ``f·d + k``.

    d = 3 != F = 2 with an asymmetric pattern, so an order-major map (column % F) gives another mask; the 0.97e-6
    column sits inside the threshold by the population std and outside it by the sample std (ddof=1).
    """
    scale = np.array([100.0, 1.0])
    stds = [0.5e-6, 0.97e-6, 2e-6, 0.5e-8, 2e-8, 2e-8]  # (f0, k0..k2), (f1, k0..k2)
    block = 7.0 + np.stack([s * _unit_spread() for s in stds], axis=1)
    assert _constant_memory_columns(block, scale, 3).tolist() == [True, True, False, True, False, False]


def test_constant_memory_columns_maps_several_banks_and_skips_a_layout_it_cannot_map():
    """Two F·d banks side by side (a subclass's memories at two thetas) map bank by bank; any other width marks nothing."""
    scale = np.array([100.0, 1.0])
    bank = np.stack([s * _unit_spread() for s in (0.5e-6, 2e-6, 0.5e-8, 2e-8)], axis=1)  # d = 2
    assert _constant_memory_columns(np.concatenate([bank, bank[:, ::-1]], axis=1), scale, 2).tolist() == [True, False, True, False, True, True, False, False]
    assert not _constant_memory_columns(np.zeros((10, 6)), scale, 2).any()  # 6 is not a multiple of F·d = 4
    assert _constant_memory_columns(np.zeros((10, 2)), np.array([0.0]), 2).all()  # a zero feature's exact zeros: 0 <= 0


def test_drive_scale_counts_only_the_steps_that_reach_the_memory():
    """The state read at idx integrates u[k] over dt[k + 1] for k < idx: the readout step's own drive, the steps after
    it and a step followed by a zero gap never enter, so none of them sets the scale."""
    X = np.ones((2, 5, 2))
    X[0, 0, 0] = 100.0  # step 0 enters (over dt[1]): it is feature 0's scale
    X[0, 2, 1] = -50.0  # followed by a zero gap (dt[0, 3] = 0): never enters
    X[1, 4, 0] = 1e6  # the readout step's own drive: never enters
    X[1, 3, 1] = 7.0  # enters over dt[4]
    dt = np.ones((2, 5))
    dt[:, 0] = 0.0
    dt[0, 3] = 0.0
    np.testing.assert_array_equal(_drive_scale(X, dt, np.array([4, 4])), [100.0, 7.0])
    np.testing.assert_array_equal(_drive_scale(X, dt, np.array([4, 3])), [100.0, 1.0])  # window 1 read at step 3
    np.testing.assert_array_equal(_drive_scale(X, None, np.array([4, 4])), [100.0, 50.0])  # unit spacing: every k < idx enters


def _constant_feature_fold(n: int = 160, n_steps: int = 24, seed: int = 31):
    """Feature 1 is a level that never moves over the training windows (a 52-week low with no new low).

    theta = 2 is far below each window's span, so its memory columns vary across windows only by rounding
    (train std about 1e-14 of the level); feature 0 carries the signal.
    """
    rng = np.random.default_rng(seed)
    X = np.empty((n, n_steps, 3))
    X[:, :, 0] = rng.normal(size=(n, n_steps))
    X[:, :, 1] = 150.0
    X[:, :, 2] = rng.normal(size=(n, n_steps))
    dt = np.zeros((n, n_steps))
    dt[:, 1:] = rng.choice([1.0, 1.0, 1.0, 3.0], size=(n, n_steps - 1))
    y = X[:, -4:, 0].mean(axis=1, keepdims=True) + 0.1 * rng.normal(size=(n, 1))
    moved = X[:10].copy()
    moved[:, -3:, 1] = 120.0  # the level moves in the evaluation rows
    return X, dt, y, moved


class _PreGuardLinearReadout(LinearReadout):
    """A readout written against the protocol before juniper-recurrence#245: its ``fit`` takes no ``constant_columns``."""

    def fit(self, M, extra, y, *, M_val=None, extra_val=None, y_val=None, random_seed=None):  # noqa: N803 - the protocol's own names
        super().fit(M, extra, y, M_val=M_val, extra_val=extra_val, y_val=y_val, random_seed=random_seed)


@dataclasses.dataclass(frozen=True)
class _PreGuardSpec:
    ridge: Any = "gcv"
    kind: ClassVar[str] = "linear"

    def make(self) -> _PreGuardLinearReadout:
        return _PreGuardLinearReadout(ridge=self.ridge)


class _MaskDroppingLinearReadout(LinearReadout):
    """Takes ``constant_columns`` (through ``**kwargs``) and drops it: accepting the mask is not holding the columns."""

    def fit(self, M, extra, y, **kwargs):  # noqa: N803 - the protocol's own names
        kwargs.pop("constant_columns", None)
        super().fit(M, extra, y, **kwargs)


@dataclasses.dataclass(frozen=True)
class _MaskDroppingSpec:
    ridge: Any = "gcv"
    kind: ClassVar[str] = "linear"

    def make(self) -> _MaskDroppingLinearReadout:
        return _MaskDroppingLinearReadout(ridge=self.ridge)


def test_a_feature_constant_on_the_training_fold_cannot_move_predictions(tmp_path, caplog):
    """The study's C.3 mechanism 1, end to end: a train-constant level that moves in eval leaves predictions alone."""
    X, dt, y, moved = _constant_feature_fold()
    unguarded = LMURegressor(d=8, theta=2.0, readout=_PreGuardSpec())
    unguarded.fit(X, y, dt=dt)  # an old-style readout is fitted, unguarded, not broken
    assert np.max(np.abs(unguarded.predict(moved, dt=dt[:10]) - unguarded.predict(X[:10], dt=dt[:10]))) > 1e6, "the fixture must be the dangerous shape, or the assertions below prove nothing"
    model = LMURegressor(d=8, theta=2.0, ridge="gcv")
    with caplog.at_level("INFO", logger="juniper_recurrence_model.model"):
        model.fit(X, y, dt=dt)
    assert "8 of 24 memory column(s) are constant on the training fold" in caplog.text
    assert model._readout.null_model_ is False
    held = np.arange(24) // 8 == 1  # feature 1's columns
    assert np.isinf(model._readout._std[held]).all() and np.isfinite(model._readout._std[~held]).all()
    np.testing.assert_array_equal(model.predict(moved, dt=dt[:10]), model.predict(X[:10], dt=dt[:10]))
    LMUSerializer().save(model, tmp_path / "m")
    restored = LMUSerializer().load(tmp_path / "m")
    np.testing.assert_array_equal(restored.predict(moved, dt=dt[:10]), model.predict(moved, dt=dt[:10]))


class _OpaqueCallable:
    """A callable whose signature ``inspect`` cannot read."""

    __signature__ = "not a signature"

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        pass


class _ForwardingReadout:
    def fit(self, M, extra, y, **kwargs):  # noqa: N803 - the protocol's own names; forwards whatever it is given
        pass


def test_only_a_readout_whose_fit_takes_the_mask_is_given_it():
    assert _accepts_constant_columns(LinearReadout()) is True
    assert _accepts_constant_columns(_PreGuardLinearReadout()) is False
    assert _accepts_constant_columns(_ForwardingReadout()) is True
    assert _accepts_constant_columns(types.SimpleNamespace(fit=_OpaqueCallable())) is False


class _TwoBankLMU(LMURegressor):
    """A subclass whose memory block is two F·d banks side by side, at theta and 3·theta (the juniper-ml LMU equities
    study harness's ``theta_multipliers`` builds its block this way)."""

    def _memory_block(self, X, dt, readout_mask, seq_lengths):  # noqa: N803 - the parent's own names
        X = np.asarray(X, dtype=float)
        n, n_steps, n_features = X.shape
        if dt is None:
            dt = np.zeros((n, n_steps))
            dt[:, 1:] = 1.0
        wide = VariableStepLMUMemory(self.d, 3.0 * self.theta).rollout_batch(X, dt)
        second = wide[np.arange(n), self._readout_index(n, n_steps, readout_mask, seq_lengths)].reshape(n, n_features * self.d)
        return np.concatenate([super()._memory_block(X, dt, readout_mask, seq_lengths), second], axis=1)


def test_a_subclass_that_concatenates_memories_is_guarded_bank_by_bank():
    X, dt, y, moved = _constant_feature_fold()
    model = _TwoBankLMU(d=8, theta=2.0, ridge="gcv")
    model.fit(X, y, dt=dt)
    held = np.zeros(48, dtype=bool)
    held[8:16] = held[32:40] = True  # feature 1's columns in each bank
    assert (np.isinf(model._readout._std) == held).all()
    np.testing.assert_array_equal(model.predict(moved, dt=dt[:10]), model.predict(X[:10], dt=dt[:10]))


@pytest.mark.parametrize("padding", ["seq_lengths", "zero_gaps_only", "readout_mask"])
def test_a_padded_sentinel_never_sets_a_features_scale(padding):
    """Steps past the readout step never reach the state it reads, so they may hold any value: the fit equals the
    zero-padded fit. Padding marked by zero gaps alone is never integrated; padding past ``seq_lengths`` or after the
    last ``readout_mask`` step keeps positive gaps here, so only the readout index keeps it out of the scale."""
    rng = np.random.default_rng(4)
    n, n_steps, used = 120, 20, 14
    X = rng.normal(size=(n, n_steps, 2)) * 1e-3 + 1.0  # feature 1 moves by about 1e-3 of its level, and drives y
    X[:, :, 0] = rng.normal(size=(n, n_steps))
    dt = np.zeros((n, n_steps))
    dt[:, 1 : used if padding == "zero_gaps_only" else n_steps] = 1.0
    y = X[:, 10:13, 1].mean(axis=1, keepdims=True) * 1000.0 + 0.01 * rng.normal(size=(n, 1))
    mask = np.zeros((n, n_steps), dtype=bool)
    mask[:, :used] = True
    timing = {"dt": dt, **({"seq_lengths": np.full(n, used)} if padding == "seq_lengths" else {}), **({"readout_mask": mask} if padding == "readout_mask" else {})}
    fits = []
    for pad in (0.0, -9.0e5):
        padded = X.copy()
        padded[:, used:, :] = pad
        model = LMURegressor(d=4, theta=4.0, ridge="gcv")
        model.fit(padded, y, **timing)
        fits.append(model)
    assert np.isfinite(fits[1]._readout._std).all(), "the sentinel set feature 1's scale and flagged its columns"
    np.testing.assert_array_equal(fits[1]._readout.coef, fits[0]._readout.coef)
    assert fits[1].metrics()["r2"] > 0.9


def test_the_rff_rung_is_guarded_through_the_model():
    X, dt, y, moved = _constant_feature_fold()
    model = LMURegressor(d=8, theta=2.0, readout=RFFReadoutSpec(n_features_out=32))
    model.fit(X, y, dt=dt)
    held = np.arange(24) // 8 == 1  # feature 1's columns
    assert np.isinf(model._readout._std[held]).all() and np.isfinite(model._readout._std[~held]).all()
    np.testing.assert_array_equal(model.predict(moved, dt=dt[:10]), model.predict(X[:10], dt=dt[:10]))


def test_the_mask_comes_from_the_training_block_even_with_a_validation_split():
    X, dt, y, _ = _constant_feature_fold()
    X_val, _, y_val, _ = _constant_feature_fold(seed=32)
    X_val[:, :, 1] = np.random.default_rng(5).normal(150.0, 10.0, size=X_val[:, :, 1].shape)  # the level moves in val
    model = LMURegressor(d=8, theta=2.0, ridge="gcv")
    model.fit(X, y, dt=dt, X_val=X_val, y_val=y_val)
    assert np.isinf(model._readout._std[8:16]).all()


@pytest.mark.parametrize(
    ("model_kw", "outcome"),
    [
        ({"ridge": "gcv"}, "; held at their train mean"),
        ({}, "; NOT held: the ridge=0.0 solve does not standardise"),
        ({"readout": _PreGuardSpec()}, "; NOT held: readout _PreGuardLinearReadout takes no constant_columns"),
        ({"readout": RFFReadoutSpec(n_features_out=16)}, "; held at their train mean"),
        ({"readout": _MaskDroppingSpec()}, "; NOT shown held: readout _MaskDroppingLinearReadout took constant_columns but reports no infinite std for them"),
    ],
    ids=["gcv", "ridge-zero", "pre-guard-readout", "rff", "mask-dropping-readout"],
)
def test_the_info_line_says_whether_the_constant_columns_are_held(model_kw, outcome, caplog):
    X, dt, y, _ = _constant_feature_fold()
    with caplog.at_level("INFO", logger="juniper_recurrence_model.model"):
        LMURegressor(d=8, theta=2.0, **model_kw).fit(X, y, dt=dt)
    lines = [r.getMessage() for r in caplog.records if "memory column(s) are constant" in r.getMessage()]
    assert len(lines) == 1 and lines[0].startswith("LMU readout: 8 of 24 memory column(s)") and lines[0].endswith(outcome)


@pytest.mark.parametrize(("d", "ridge", "warns"), [(18, "gcv", True), (17, "gcv", False), (18, 0.0, False)])
def test_fit_warns_that_the_guard_can_miss_constant_columns_above_d_17(d, ridge, warns, caplog):
    X, dt, y, _ = _constant_feature_fold(n=40, n_steps=12)
    with caplog.at_level("WARNING", logger="juniper_recurrence_model.model"):
        LMURegressor(d=d, theta=2.0, ridge=ridge).fit(X, y, dt=dt)
    assert any("the constant-column guard (juniper-recurrence#245) can miss" in r.getMessage() and r.levelname == "WARNING" for r in caplog.records) is warns


class _AppendLastLMU(LMURegressor):
    """Appends each feature's last observed value: F·d + F columns, a layout the guard cannot map."""

    def _memory_block(self, X, dt, readout_mask, seq_lengths):  # noqa: N803 - the parent's own names
        X = np.asarray(X, dtype=float)
        n, n_steps, _ = X.shape
        idx = self._readout_index(n, n_steps, readout_mask, seq_lengths)
        return np.concatenate([super()._memory_block(X, dt, readout_mask, seq_lengths), X[np.arange(n), idx]], axis=1)


def test_a_block_the_guard_cannot_map_is_reported(caplog):
    X, dt, y, _ = _constant_feature_fold(n=40, n_steps=12)
    with caplog.at_level("INFO", logger="juniper_recurrence_model.model"):
        _AppendLastLMU(d=4, theta=2.0, ridge="gcv").fit(X, y, dt=dt)
    assert "the constant-column guard (juniper-recurrence#245) is off" in caplog.text


def test_fit_accepts_one_seq_length_for_every_window_as_before():
    """``_memory_block`` broadcasts a scalar ``seq_lengths``, so the guard's drive scale must too (it raised IndexError)."""
    X, dt, y, _ = _constant_feature_fold(n=40, n_steps=12)
    for ridge in (0.0, "gcv"):
        one = LMURegressor(d=4, theta=2.0, ridge=ridge)
        one.fit(X, y, dt=dt, seq_lengths=10)
        each = LMURegressor(d=4, theta=2.0, ridge=ridge)
        each.fit(X, y, dt=dt, seq_lengths=np.full(40, 10))
        np.testing.assert_array_equal(one._readout.coef, each._readout.coef)


def test_fit_warns_above_d_17_even_when_no_column_is_caught(caplog):
    """At d > 17 the guard can miss every constant column, so the WARNING cannot wait for one to be caught; RFF, which
    has no ``standardized`` attribute, standardises and is warned for too."""
    X, dt, y, _ = _constant_feature_fold(n=40, n_steps=12)
    X[:, :, 1] = np.random.default_rng(6).normal(size=X[:, :, 1].shape)  # no feature is constant
    for model in (LMURegressor(d=18, theta=2.0, ridge="gcv"), LMURegressor(d=18, theta=2.0, readout=RFFReadoutSpec(n_features_out=16))):
        caplog.clear()
        with caplog.at_level("INFO", logger="juniper_recurrence_model.model"):
            model.fit(X, y, dt=dt)
        assert not any("constant on the training fold" in r.getMessage() for r in caplog.records)
        assert any("can miss constant memory columns" in r.getMessage() and r.levelname == "WARNING" for r in caplog.records)


def test_the_ridge_zero_model_ignores_the_constant_column_guard():
    """``ridge=0.0`` stays the raw lstsq solve, byte for byte, with a train-constant feature present."""
    X, dt, y, _ = _constant_feature_fold()
    model = LMURegressor(d=8, theta=2.0)
    model.fit(X, y, dt=dt)
    block = model._memory_block(np.asarray(X, dtype=float), dt, None, None)
    expected, *_ = np.linalg.lstsq(np.concatenate([block, np.ones((X.shape[0], 1))], axis=1), y, rcond=None)
    assert np.array_equal(model._readout.coef, expected)


def test_model_ridge_zero_default_is_byte_identical_to_the_raw_lstsq_solve():
    """W5.8 (B) leaves the conformance baseline alone: ridge=0.0 never standardises."""
    X, dt, _ = _toy_3d(n=40, n_steps=6, n_features=2, seed=21)
    y = np.random.default_rng(21).normal(size=(40,))
    model = LMURegressor(d=8, theta=5.0)
    model.fit(X, y, dt=dt)
    assert model._readout.standardized is False
    block = model._memory_block(np.asarray(X, dtype=float), dt, None, None)
    design = np.concatenate([block, np.ones((40, 1))], axis=1)
    expected, *_ = np.linalg.lstsq(design, y.reshape(40, 1), rcond=None)
    assert np.array_equal(model._readout.coef, expected)


def test_model_nonzero_ridge_standardises_and_roundtrips_lossless(tmp_path):
    """A ridge > 0 fit standardises the memory block (W5.8 (B)) and its statistics ride the envelope."""
    X, dt, _ = _toy_3d(n=40, n_steps=6, n_features=2, seed=22)
    y = np.random.default_rng(22).normal(size=(40,))
    model = LMURegressor(d=8, theta=5.0, ridge=0.5)
    model.fit(X, y, dt=dt)
    assert model._readout.standardized is True
    before = model.predict(X, dt=dt)
    LMUSerializer().save(model, tmp_path / "m")
    restored = LMUSerializer().load(tmp_path / "m")
    assert restored._readout.standardized is True
    assert np.array_equal(before, restored.predict(X, dt=dt))


def test_model_gcv_fit_surfaces_the_w5_9_flags_on_the_readout():
    """The attributes juniper-recurrence's readout_diagnostics reads (W5.10 contract) are set after a GCV fit."""
    X, dt, _ = _toy_3d(n=60, n_steps=6, n_features=2, seed=23)
    y = np.random.default_rng(23).normal(size=(60,))  # noise: the flags are booleans either way
    model = LMURegressor(d=8, theta=5.0, ridge="gcv")
    model.fit(X, y, dt=dt)
    assert isinstance(model._readout.gcv_at_edge_, bool)
    assert isinstance(model._readout.null_model_, bool)
    fixed = LMURegressor(d=8, theta=5.0, ridge=0.1)
    fixed.fit(X, y, dt=dt)
    assert fixed._readout.gcv_at_edge_ is None and fixed._readout.null_model_ is None


def test_linear_readout_spec_matches_ridge_kwarg_byte_identical():
    """LMURegressor(readout=LinearReadoutSpec(ridge=r)) is byte-identical to LMURegressor(ridge=r)."""
    X, dt, rng = _toy_3d(n=80, n_steps=8, n_features=3, seed=51)
    y = rng.normal(size=(80, 1))
    via_kwarg = LMURegressor(d=10, theta=6.0, ridge=1e-2)
    via_spec = LMURegressor(d=10, theta=6.0, readout=LinearReadoutSpec(ridge=1e-2))
    via_kwarg.fit(X, y, dt=dt)
    via_spec.fit(X, y, dt=dt)
    assert np.array_equal(via_kwarg.predict(X, dt=dt), via_spec.predict(X, dt=dt))


def test_rejects_both_readout_and_ridge():
    """One source of truth: passing both a readout spec and a non-default ridge is rejected."""
    with pytest.raises(ValueError):
        LMURegressor(d=8, theta=5.0, readout=LinearReadoutSpec(ridge=0.0), ridge=0.5)


def test_coef_property_none_before_fit_and_forwards_after():
    X, dt, rng = _toy_3d(n=20, n_features=3, seed=52)
    y = rng.normal(size=(X.shape[0], 1))
    model = LMURegressor(d=8, theta=5.0)
    assert model._coef is None  # forwarding property: unfitted -> None
    model.fit(X, y, dt=dt)
    assert model._coef is not None
    assert model._coef.shape[0] == 3 * 8 + 1  # F*d + bias (no target_dt side-channel)


def test_loads_pre_dp3_format_npz():
    """A pre-DP-3 .npz (top-level 'coef', no meta['readout']) loads and predicts identically.

    A pre-DP-3 ridge fit solved on the **raw** memory block (train-fold standardisation arrived with
    0.5.0, W5.8 (B), and persists its statistics beside the coefficients), so the fixture's
    coefficients are a raw-block ridge solve and the reload must predict on the raw block.
    """
    X, dt, rng = _toy_3d(n=40, n_steps=8, n_features=3, seed=53)
    y = rng.normal(size=(40, 1))
    model = LMURegressor(d=10, theta=6.0, ridge=1e-3)
    model.fit(X, y, dt=dt)  # populates the envelope fields the old meta carried
    design = np.concatenate([model._memory_block(np.asarray(X, dtype=float), dt, None, None), np.ones((40, 1))], axis=1)
    old_coef = _ridge_solve(design, y, 1e-3)  # what a pre-DP-3 file stored
    expected = design @ old_coef
    old_meta = {  # mirrors the pre-DP-3 LMUSerializer.save payload (no "schema"/"readout" keys)
        "d": model.d,
        "theta": model.theta,
        "ridge": model.ridge,
        "time_unit": model.time_unit,
        "random_seed": model.random_seed,
        "task_type": model.task_type,
        "in_shape": list(model._in_shape),
        "out_shape": list(model._out_shape),
        "n_features": model._n_features,
        "uses_target_dt": model._uses_target_dt,
        "metrics": model._metrics,
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = str(pathlib.Path(tmp) / "old")
        np.savez(path, coef=old_coef, meta=json.dumps(old_meta))
        restored = LMUSerializer().load(path)
    assert np.array_equal(expected, restored.predict(X, dt=dt))
    assert restored.ridge == 1e-3
    assert restored._readout.standardized is False  # no statistics in the file: the raw block, as fitted


def test_topology_carries_nested_readout_descriptor():
    X, dt, rng = _toy_3d(seed=54)
    y = rng.normal(size=(X.shape[0], 1))
    model = LMURegressor(d=8, theta=5.0)
    model.fit(X, y, dt=dt)
    topology = model.describe_topology()
    assert topology["meta"]["readout"]["kind"] == "linear"
    assert topology["meta"]["d"] == 8  # the LMU envelope key stays frozen (memory order)
