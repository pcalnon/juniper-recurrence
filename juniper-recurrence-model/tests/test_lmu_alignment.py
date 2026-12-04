"""The memory's input alignment (juniper-recurrence#247, R3 of juniper-ml's LMU equities study).

Step ``k`` of the zero-order hold integrates over ``(t[k-1], t[k]]``. ``alignment="previous"`` (the default, and the
only drive before this option) holds ``u[k-1]``; ``"current"`` holds ``u[k]``, the paper's equation (4). What these
tests pin:

- ``"current"`` is, bit for bit, the default drive of the input shifted one row back -- the study harness's
  ``aligned_input`` prototype (``util/ad-hoc/2026-12-01_lmu_equities_harness.py`` in juniper-ml);
- the default is unchanged;
- which observations reach the state read out: the readout step's own row under ``"current"`` only, the first row
  under ``"previous"`` only, and at a zero gap the later row under ``"previous"``, the earlier under ``"current"``;
- the constant-column guard's drive scale (juniper-recurrence#245) follows the alignment;
- ``fit``, ``predict``, the serializer and the topology carry it, and a file written before it loads as
  ``"previous"``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from juniper_recurrence_model import LinearReadoutSpec, LMURegressor, LMUSerializer, RFFReadoutSpec, VariableStepLMUMemory
from juniper_recurrence_model.model import _constant_memory_columns, _drive_scale
from juniper_recurrence_model.units.lmu_varstep import ALIGNMENTS


def _toy(n: int = 40, n_steps: int = 9, n_features: int = 3, seed: int = 0):
    """An (n, T, F) batch with strictly-positive irregular integer gaps and a target."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_steps, n_features))
    dt = np.zeros((n, n_steps))
    dt[:, 1:] = rng.integers(1, 4, size=(n, n_steps - 1)).astype(float)
    y = rng.normal(size=(n, 1))
    return X, dt, y


def _shift_back(X: np.ndarray) -> np.ndarray:
    """The study harness's ``aligned_input(X, "current")``: row k+1 in slot k; the last slot is never read."""
    return np.concatenate([X[:, 1:, :], X[:, -1:, :]], axis=1)


def test_the_alignments_are_previous_and_current() -> None:
    assert ALIGNMENTS == ("previous", "current")
    assert LMURegressor().alignment == "previous"


def test_the_alignment_is_fixed_at_construction() -> None:
    """A value changed after ``fit`` would pair the readout with another feature map; a subclass that shifts its own
    input and assigns ``alignment`` (the juniper-ml study harness's ``ProtoLMU``) would shift it twice."""
    model = LMURegressor(alignment="current")
    with pytest.raises(AttributeError):
        model.alignment = "previous"
    assert model.alignment == "current"


def test_an_instance_pickled_before_the_alignment_reads_as_previous() -> None:
    state = dict(vars(LMURegressor(d=4, theta=3.0, alignment="current")))
    del state["_alignment"]  # what pickle restores from a release before juniper-recurrence#247
    restored = LMURegressor.__new__(LMURegressor)
    restored.__dict__.update(state)
    assert restored.alignment == "previous"


def test_current_is_the_default_drive_of_the_input_shifted_back_one_row() -> None:
    X, dt, _ = _toy(n=6, n_steps=11, n_features=4, seed=1)
    memory = VariableStepLMUMemory(d=10, theta=7.0)
    assert np.array_equal(memory.rollout_batch(X, dt, alignment="current"), memory.rollout_batch(_shift_back(X), dt))


def test_the_default_drive_is_unchanged() -> None:
    X, dt, _ = _toy(n=5, seed=2)
    memory = VariableStepLMUMemory(d=8, theta=5.0)
    default = memory.rollout_batch(X, dt)
    assert np.array_equal(default, memory.rollout_batch(X, dt, alignment="previous"))
    assert not np.array_equal(default, memory.rollout_batch(X, dt, alignment="current"))


def test_the_single_sequence_oracle_agrees_under_current() -> None:
    X, dt, _ = _toy(n=4, n_steps=10, n_features=2, seed=3)
    memory = VariableStepLMUMemory(d=12, theta=5.0)
    batch = memory.rollout_batch(X, dt, alignment="current")
    for i in range(X.shape[0]):
        for f in range(X.shape[2]):
            np.testing.assert_allclose(batch[i, :, f, :], memory.rollout(X[i, :, f], dt[i], alignment="current"), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(("alignment", "step", "enters"), [("previous", 9, False), ("current", 9, True), ("previous", 0, True), ("current", 0, False)])
def test_which_rows_reach_the_state_read_at_the_last_step(alignment: str, step: int, enters: bool) -> None:
    """An impulse at the readout step reaches the state read there only under "current"; one at the first step only
    under "previous" (the "previous" readout-step case is the LMU reevaluation's check N5, in juniper-ml)."""
    impulse = np.zeros((1, 10))
    impulse[0, step] = 1.0
    dt = np.ones((1, 10))
    dt[0, 0] = 0.0
    state = VariableStepLMUMemory(d=8, theta=6.0).rollout_batch(impulse, dt, alignment=alignment)[0, -1, 0]
    assert bool(np.any(state != 0.0)) is enters


@pytest.mark.parametrize(("alignment", "ignored_row"), [("previous", 3), ("current", 4)])
def test_at_a_zero_gap_one_of_the_two_rows_is_ignored(alignment: str, ignored_row: int) -> None:
    """Rows 3 and 4 share a time (dt[4] == 0). The step that holds a row over that zero gap ignores it: row 3 under
    "previous", row 4 under "current". Perturbing the ignored row changes nothing; perturbing the other does."""
    X, dt, _ = _toy(n=1, n_steps=8, n_features=1, seed=4)
    dt[0, 4] = 0.0
    memory = VariableStepLMUMemory(d=6, theta=5.0)
    base = memory.rollout_batch(X, dt, alignment=alignment)
    for row in (3, 4):
        moved = X.copy()
        moved[0, row, 0] += 10.0
        same = np.array_equal(memory.rollout_batch(moved, dt, alignment=alignment), base)
        assert same is (row == ignored_row), (alignment, row)


def test_padding_past_seq_lengths_never_reaches_the_state_read_out_under_current() -> None:
    X, dt, y = _toy(n=30, n_steps=10, seed=5)
    lengths = np.full(30, 7)
    dt[:, 7:] = 0.0  # the padded tail is a run of no-op steps
    model = LMURegressor(d=6, theta=5.0, ridge=1.0, alignment="current")
    model.fit(X, y, dt=dt, seq_lengths=lengths)
    moved = X.copy()
    moved[:, 7:, :] = 1e6  # a padded sentinel
    np.testing.assert_array_equal(model.predict(moved, dt=dt, seq_lengths=lengths), model.predict(X, dt=dt, seq_lengths=lengths))
    # The last valid row is read: moving it moves the predictions.
    moved = X.copy()
    moved[:, 6, :] += 1.0
    assert not np.array_equal(model.predict(moved, dt=dt, seq_lengths=lengths), model.predict(X, dt=dt, seq_lengths=lengths))


def test_one_seq_length_for_every_window_broadcasts_under_current() -> None:
    """A scalar ``seq_lengths``, which ``_memory_block`` broadcasts, reaches the guard's drive scale under ``"current"``
    too (the juniper-recurrence#245 path raised IndexError on a 0-d index before it broadcast)."""
    X, dt, y = _toy(n=40, n_steps=12, seed=11)
    one = LMURegressor(d=4, theta=2.0, ridge=1.0, alignment="current")
    one.fit(X, y, dt=dt, seq_lengths=10)
    each = LMURegressor(d=4, theta=2.0, ridge=1.0, alignment="current")
    each.fit(X, y, dt=dt, seq_lengths=np.full(40, 10))
    np.testing.assert_array_equal(one._readout.coef, each._readout.coef)


@pytest.mark.parametrize("call", ["rollout", "rollout_batch", "model", "drive_scale"])
def test_an_unknown_alignment_is_refused(call: str) -> None:
    memory = VariableStepLMUMemory(d=4, theta=3.0)
    with pytest.raises(ValueError, match="alignment must be one of"):
        if call == "rollout":
            memory.rollout(np.ones(4), np.ones(4), alignment="next")
        elif call == "rollout_batch":
            memory.rollout_batch(np.ones((1, 4)), np.ones((1, 4)), alignment="next")
        elif call == "model":
            LMURegressor(alignment="next")
        else:
            _drive_scale(np.ones((1, 4, 1)), None, np.array([3]), "next")


def test_drive_scale_follows_the_current_alignment() -> None:
    """Under "current" the state read at idx integrates u[k] over dt[k] for 1 <= k <= idx: the first row, a row whose
    own gap is zero and the rows after idx never enter, and the readout step's own row does."""
    X = np.ones((2, 5, 2))
    X[0, 0, 0] = 100.0  # the first row: never enters under "current" (it is feature 0's scale under "previous")
    X[0, 3, 1] = -50.0  # its own gap is zero (dt[0, 3] = 0): never enters
    X[1, 4, 0] = 9.0  # the readout step's own row: enters under "current" only
    X[1, 2, 1] = 7.0  # enters under both
    dt = np.ones((2, 5))
    dt[:, 0] = 0.0
    dt[0, 3] = 0.0
    np.testing.assert_array_equal(_drive_scale(X, dt, np.array([4, 4]), "current"), [9.0, 7.0])
    np.testing.assert_array_equal(_drive_scale(X, dt, np.array([4, 3]), "current"), [1.0, 7.0])  # window 1 read at step 3
    np.testing.assert_array_equal(_drive_scale(X, None, np.array([4, 4]), "current"), [9.0, 50.0])  # unit spacing: 1 <= k <= idx
    # The default is "previous": row 0 enters (over dt[1]), and so does row 3, held over dt[4] rather than its own zero gap.
    np.testing.assert_array_equal(_drive_scale(X, dt, np.array([4, 4])), [100.0, 50.0])


def test_the_fit_guard_takes_its_drive_scale_from_the_alignment() -> None:
    """``LMURegressor._constant_columns``, the mask ``fit`` passes the readout, judges each column against the drive
    scale of ``self.alignment``: under ``"current"`` the readout step's own row sets it and the first row does not.
    A column whose train std lies between the two scales' thresholds is marked under one alignment only."""
    X = np.ones((2, 5, 1))
    X[:, 0, 0] = 10.0  # the first row: the scale under "previous" only (threshold 1e-7)
    X[:, 4, 0] = 1000.0  # the readout step's own row: the scale under "current" only (threshold 1e-5)
    dt = np.ones((2, 5))
    dt[:, 0] = 0.0
    block = 5.0 + 1e-6 * np.tile([[1.0, -1.0], [-1.0, 1.0]], (4, 1))  # train std 1e-6 in both columns
    readout_index = np.array([4, 4])
    assert LMURegressor(d=2, theta=3.0, alignment="current")._constant_columns(block, X, dt, readout_index).tolist() == [True, True]
    assert LMURegressor(d=2, theta=3.0)._constant_columns(block, X, dt, readout_index).tolist() == [False, False]


@pytest.mark.parametrize("make", [lambda: {"ridge": 0.0}, lambda: {"ridge": 1.0}, lambda: {"ridge": "gcv"}, lambda: {"readout": RFFReadoutSpec(n_features_out=24, ridge=1.0)}])
def test_fit_and_predict_under_current_equal_the_shifted_input_under_previous(make) -> None:
    """The whole fit -- the memory block, the constant-column guard's scale, the readout -- agrees with the default
    model fitted on the shifted input, so the guard's mask is the one the prototype's drive implies."""
    X, dt, y = _toy(n=48, n_steps=10, seed=6)
    dt[:, -1] = 1.0  # one last gap for every window, so the last row adds the same term to every window's state
    X[:, :, 2] = 150.0  # a level that never moves ...
    X[:, 0, 2] = 900.0  # ... except in the first row, which never enters under "current" ...
    X[:, -1, 2] = 1e7  # ... and in the readout step's own row, which enters under "current" only and sets the scale
    # Feature 2's columns vary by 3e-4 to 1.3e-3 across windows (the level's transient): constant against the
    # "current" drive's scale (1e7, threshold 0.1), not against the "previous" drive's (900, threshold 9e-6). The fit
    # below holds them, as the shifted model does, only if its guard takes the alignment's own drive.
    block = LMURegressor(d=6, theta=4.0, alignment="current")._memory_block(X, dt, None, None)
    last = np.full(48, 9)
    assert _constant_memory_columns(block, _drive_scale(X, dt, last, "current"), 6).tolist() == [False] * 12 + [True] * 6, "the guard must mark feature 2's columns, or it is not under test"
    assert not _constant_memory_columns(block, _drive_scale(X, dt, last, "previous"), 6).any(), "the wrong drive's scale must mark none, or a mis-wired guard would pass"
    X_eval, dt_eval, _ = _toy(n=12, n_steps=10, seed=7)
    current = LMURegressor(d=6, theta=4.0, alignment="current", **make())
    current.fit(X, y, dt=dt)
    shifted = LMURegressor(d=6, theta=4.0, **make())
    shifted.fit(_shift_back(X), y, dt=dt)
    assert np.array_equal(current.predict(X_eval, dt=dt_eval), shifted.predict(_shift_back(X_eval), dt=dt_eval))


def test_the_alignment_round_trips_through_the_serializer(tmp_path) -> None:
    X, dt, y = _toy(seed=8)
    model = LMURegressor(d=6, theta=5.0, readout=LinearReadoutSpec(ridge=1.0), alignment="current")
    model.fit(X, y, dt=dt)
    path = tmp_path / "lmu.npz"
    LMUSerializer().save(model, path)
    loaded = LMUSerializer().load(path)
    assert loaded.alignment == "current"
    assert np.array_equal(loaded.predict(X, dt=dt), model.predict(X, dt=dt))


def test_a_file_written_before_the_alignment_loads_as_previous(tmp_path) -> None:
    X, dt, y = _toy(seed=9)
    model = LMURegressor(d=6, theta=5.0)
    model.fit(X, y, dt=dt)
    path = tmp_path / "lmu.npz"
    LMUSerializer().save(model, path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    meta = json.loads(str(arrays.pop("meta")))
    del meta["alignment"]
    old = tmp_path / "old.npz"
    np.savez(old, meta=json.dumps(meta), **arrays)
    loaded = LMUSerializer().load(old)
    assert loaded.alignment == "previous"
    assert np.array_equal(loaded.predict(X, dt=dt), model.predict(X, dt=dt))


@pytest.mark.parametrize("alignment", ALIGNMENTS)
def test_the_topology_meta_carries_the_alignment(alignment: str) -> None:
    X, dt, y = _toy(seed=10)
    model = LMURegressor(d=6, theta=5.0, alignment=alignment)
    assert model.describe_topology()["meta"]["alignment"] == alignment
    model.fit(X, y, dt=dt)
    assert model.describe_topology()["meta"]["alignment"] == alignment
