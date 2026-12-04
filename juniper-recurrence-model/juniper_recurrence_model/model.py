"""Fixed-order Δt-native LMU regressor — ``juniper-model-core`` ``TrainableModel``.

This is the WS-4 model layer: a standalone, fixed-order, irregular-Δt-native
Legendre Memory Unit **regressor** that satisfies ``juniper_model_core.TrainableModel``.
It wraps the fixed :class:`~juniper_recurrence_model.units.VariableStepLMUMemory` cell
with the only trained surface — a **readout** drawn from the DP-3 readout spectrum.

Design (ratified decisions D-WS4-1…3, plan
``notes/JUNIPER_RECURRENCE_WS4_MODEL_BUILD_PLAN_2026-06-15.md``; readout spectrum
``notes/JUNIPER_RECURRENCE_DP3_READOUT_SPECTRUM_DESIGN_2026-06-20.md``, both in juniper-ml):

* **D-WS4-1 — per-feature identity read-in.** Each of the ``F`` input features drives its
  own order-``d`` memory through the *same* fixed ``A``/``B``/θ (no trained projection); the
  per-window memory state is the concatenation ``M ∈ ℝ^{F·d}``. Only the readout is trained.
* **D-WS4-2 — ``target_dt`` as a readout feature.** When supplied, the irregular forecast
  horizon is concatenated to the readout design matrix as a **linear side-channel** — appended
  *after* any readout nonlinearity; the readout itself only ever sees the memory block ``M``.
* **D-WS4-3 — standalone.** No cascor cascade head; this regressor has its own readout.

The readout is configured by an **immutable spec** (:mod:`juniper_recurrence_model.readouts`) and
materialised into a fresh fitted instance inside :meth:`LMURegressor.fit`, so a spec shared across
cross-validation folds never leaks one fold's fitted weights into another. The default
:class:`~juniper_recurrence_model.readouts.LinearReadoutSpec` (``ridge=0.0``) is the closed-form
``lstsq`` solve over the LMU-memory feature map — numpy-only, no autodiff — the structural twin of
``juniper_model_core``'s ``ReferenceLinearModel`` with its ``_flatten(X)`` feature map replaced by a
dt-aware LMU-memory rollout. (A torch-backed nonlinear readout — the point at which torch enters —
is a deferred increment, gated behind a ``[torch]`` extra.)
"""

from __future__ import annotations

import inspect
import json
import logging
import os
from typing import Any

import numpy as np
from juniper_model_core import ModelSerializer, TaskType, Topology, TrainableModel, TrainingEvent, TrainResult

from juniper_recurrence_model.readouts import LinearReadout, LinearReadoutSpec, ReadoutSpec, RidgeParam, build_readout_from_state
from juniper_recurrence_model.units.lmu_varstep import ALIGNMENTS, VariableStepLMUMemory

__all__ = ["LMURegressor", "LMUSerializer"]

logger = logging.getLogger(__name__)

#: npz key prefix under which a readout's fitted arrays are namespaced (DP-3 serializer schema 2).
_READOUT_ARRAY_PREFIX = "readout__"

#: A memory column is constant on the training fold when its train std is at most this fraction of its FEATURE's
#: largest drive magnitude (juniper-recurrence#245; the ``const_guard`` the juniper-ml LMU equities study tested).
#: It is a robustness rule, not a rounding detector: a spread this small against the feature's scale cannot be
#: standardised safely, whether it is rounding noise or the decayed trace of a move long before the window's end.
_CONSTANT_COLUMN_RTOL = 1e-8

#: The largest memory order at which the guard's decisions match those on an exact zero-order hold on the study's
#: data to within one column (all match at d 16; one column differs at d 17). From d 18 the eigendecomposition
#: route's rounding spread reaches the threshold (juniper-recurrence#248), so constant columns escape and ``fit``
#: warns: re-derive both once #248 is fixed.
_CONSTANT_COLUMN_MAX_RELIABLE_D = 17


def _drive_scale(u: np.ndarray, dt: np.ndarray | None, readout_index: np.ndarray, alignment: str = "previous") -> np.ndarray:
    """Each feature's largest drive magnitude over the steps that reach the memory state read out, shape ``(F,)``.

    Under ``alignment="previous"`` the state read at step ``readout_index[i]`` integrates ``u[i, k]`` over the gap
    ``dt[i, k + 1]``, for ``k < readout_index[i]``; under ``"current"`` it integrates ``u[i, k]`` over ``dt[i, k]``,
    for ``1 <= k <= readout_index[i]`` (the zero-order hold of :meth:`VariableStepLMUMemory.rollout_batch`). Every
    other drive never enters the state, so it does not set the scale: under ``"previous"`` the readout step's own
    drive, under ``"current"`` the first step's, and under both every step after the readout step (padding past
    ``seq_lengths``, steps after the last ``readout_mask`` step) and a drive whose gap is zero. A padded sentinel would
    otherwise flag a moving feature's columns as constant. ``dt=None`` is the unit-spacing fallback.
    """
    if alignment not in ALIGNMENTS:
        raise ValueError(f"alignment must be one of {ALIGNMENTS}; got {alignment!r}")
    u = np.abs(np.asarray(u, dtype=float))
    n, n_steps, _ = u.shape
    enters = np.zeros((n, n_steps), dtype=bool)
    # The gap each step's drive is held over: dt[:, k + 1] under "previous", dt[:, k] under "current".
    held = True if dt is None else np.asarray(dt, dtype=float)[:, 1:] > 0.0
    last = np.reshape(readout_index, (-1, 1))  # (n,), or one index for every window (a scalar seq_lengths, which _memory_block broadcasts)
    if alignment == "current":
        enters[:, 1:] = held
        enters &= np.arange(n_steps)[None, :] <= last
    else:
        enters[:, :-1] = held
        enters &= np.arange(n_steps)[None, :] < last
    return np.max(np.where(enters[:, :, None], u, 0.0), axis=(0, 1), initial=0.0)


def _constant_memory_columns(block: np.ndarray, scale: np.ndarray, d: int) -> np.ndarray:
    """Boolean mask of the memory columns whose train spread is too small against their feature's scale to standardise.

    A feature that does not move over a training fold -- a 52-week low with no new low -- gives memory columns that
    vary only by rounding: train std 6.4e-12 to 1.2e-8 on a level of 28.69 in the study's probe. That is noise
    relative to the input, but O(1) relative to the column's own magnitude (orders 1 to 15 have std / own maximum
    1.05e-3 to 0.45), so no per-column test can see it; column ``(f, k)`` is judged against ``scale[f]``, feature
    ``f``'s largest drive magnitude (:func:`_drive_scale`), instead. ``block`` is ``(n, F·d)`` in the feature-major
    layout :meth:`LMURegressor._memory_block` builds (column ``f·d + k``), or several such banks side by side, as a
    subclass that concatenates memories at several thetas builds them. A block of any other width is a layout this
    function cannot map, so no column is marked.
    """
    width = scale.shape[0] * d
    if width == 0 or block.shape[1] % width != 0:
        return np.zeros(block.shape[1], dtype=bool)
    feature_of_column = (np.arange(block.shape[1]) % width) // d  # one or more F·d banks, feature-major within each
    return np.asarray(block.std(axis=0) <= _CONSTANT_COLUMN_RTOL * scale[feature_of_column], dtype=bool)


def _accepts_constant_columns(readout: Any) -> bool:
    """Whether ``readout.fit`` takes the ``constant_columns`` keyword.

    The shipped readouts do. A readout written against the protocol before juniper-recurrence#245 does not, and is
    fitted as before, unguarded, rather than broken by an unexpected keyword. A ``fit`` that takes ``**kwargs`` is
    assumed to accept it: a decorator that forwards ``**kwargs`` to an older ``fit`` without ``functools.wraps``
    hides that ``fit``'s signature, and the call raises ``TypeError``.
    """
    try:
        params = inspect.signature(readout.fit).parameters
    except (TypeError, ValueError):  # a builtin or C-level callable without a signature
        return False
    return "constant_columns" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Canonical regression metrics (``REGRESSION_METRIC_KEYS``); never ``accuracy`` (RK-6)."""
    err = y_pred - y_true
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean(axis=0)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"mse": mse, "rmse": mse**0.5, "mae": mae, "r2": r2, "loss": mse}


class LMURegressor(TrainableModel):
    """Fixed-order Δt-native LMU regressor (per-feature identity read-in + spectrum readout).

    Parameters
    ----------
    d:
        LMU memory order (Legendre coefficients per feature). Practical range ~4..64. Above 17 the
        constant-column guard (juniper-recurrence#245) can miss constant columns until
        juniper-recurrence#248 is fixed, and ``fit`` logs a WARNING when it applies.
    theta:
        Memory window length, in the same real-time units as ``dt`` (e.g. calendar days).
        ``None`` (default) resolves it data-drivenly at ``fit``: the median per-window total
        elapsed time ``median(sum(dt, axis=1))``, falling back to the window length ``T`` when
        ``dt`` is absent or non-positive.
    readout:
        An immutable readout **spec** (see :mod:`juniper_recurrence_model.readouts`). ``None``
        (default) builds a :class:`~juniper_recurrence_model.readouts.LinearReadoutSpec` from
        ``ridge`` — so ``LMURegressor(d, theta)`` (``ridge=0.0``) is byte-identical to the pre-DP-3
        model. Passing both a non-default ``ridge`` and a ``readout`` is rejected (one source of truth).
    ridge:
        Convenience for the default linear readout's L2 penalty (the bias column is never
        penalised). ``0.0`` (default) is the plain min-norm least-squares solve on the raw memory
        block. A positive float is the regularised normal-equation solve. ``"gcv"`` selects the
        penalty by closed-form generalised cross-validation at ``fit`` (the selected λ is written
        back to ``self.ridge``; the fitted readout's ``gcv_at_edge_`` / ``null_model_`` say whether
        the selection sits at the grid edge or abstains as the null model, whose fit is the
        intercept-only model while ``self.ridge`` keeps the best grid point). Since 0.5.0 every
        non-zero ``ridge`` standardises the memory block with the train-fold statistics before the
        solve (plan W5.8 (B)); the ``0.0`` path is untouched. Ignored when an explicit ``readout``
        spec is supplied.
    time_unit:
        Declared real-time unit of ``dt`` / ``theta`` (carried in the topology meta).
    random_seed:
        Carried for the contract and used to seed any data-independent readout randomness (e.g.
        the RFF projection). The closed-form linear fit is deterministic regardless.
    alignment:
        Which observation the memory's zero-order hold integrates over ``(t[k-1], t[k]]``
        (juniper-recurrence#247; :data:`~juniper_recurrence_model.units.lmu_varstep.ALIGNMENTS`).
        ``"previous"`` (default, and the only drive before this keyword) holds ``X[:, k-1]``, so the state read
        at a window's last step leaves out the window's last row. ``"current"`` holds ``X[:, k]``,
        the paper's equation (4): the last row is read, and the first never enters. Both ``fit`` and
        ``predict`` use it, the serializer saves it, and the constant-column guard's drive scale
        follows it. In juniper-ml's LMU equities study (``notes/JUNIPER_2026-12-01_JUNIPER-RECURRENCE_LMU-EQUITIES-SKILL-STUDY.md``,
        D and F.2; the linear readout with ``ridge="gcv"``, d 16, the data-driven theta, means over its 12
        development datasets), ``"current"`` raised cross-validated r² on the absolute next-day return by 0.010 to
        0.030 for four scale-free inputs (``ret_range``, ``absret``, ``absret_range``, ``window_z``) but took
        ``returns`` there to -181,659 and ``logrel`` to -1,002, and it took the raw level inputs to -295,856 and
        ``returns`` to -208,059 on the next-day return: judge it on held-out data, input by input.
    """

    #: An instance pickled before juniper-recurrence#247 has no ``_alignment``: it held the previous observation, as
    #: :meth:`LMUSerializer.load` assumes for a file without the key.
    _alignment: str = "previous"

    def __init__(self, d: int = 16, theta: float | None = None, *, readout: ReadoutSpec | None = None, ridge: RidgeParam = 0.0, time_unit: str = "steps", random_seed: int | None = 0, alignment: str = "previous") -> None:
        if readout is not None and ridge != 0.0:
            raise ValueError("pass either a `readout` spec or a `ridge` value, not both; `ridge` configures the default linear readout")
        if alignment not in ALIGNMENTS:
            raise ValueError(f"alignment must be one of {ALIGNMENTS}; got {alignment!r}")
        self._alignment = str(alignment)
        self.task_type: TaskType = "regression"
        self.random_seed = random_seed
        self.d = int(d)
        self.theta: float | None = None if theta is None else float(theta)
        self.ridge: RidgeParam = ridge
        self.time_unit = str(time_unit)
        # The readout is configured by an immutable spec and materialised fresh in fit().
        self._readout_spec: ReadoutSpec = readout if readout is not None else LinearReadoutSpec(ridge=ridge)
        self._readout: Any = None
        # When theta is data-driven (None) the fixed memory is built in fit(); see fit().
        self._memory = None if self.theta is None else VariableStepLMUMemory(self.d, self.theta)
        self._in_shape: tuple[int, ...] = ()
        self._out_shape: tuple[int, ...] = ()
        self._n_features: int | None = None
        self._uses_target_dt: bool = False
        self._metrics: dict[str, float] = {}

    @property
    def alignment(self) -> str:
        """The memory's input alignment (juniper-recurrence#247), fixed at construction.

        Read-only: a value changed after ``fit`` would pair the fitted readout with another feature map, and a subclass
        that shifts its own input and assigns ``alignment`` (the juniper-ml study harness's ``ProtoLMU``) would shift
        it twice.
        """
        return self._alignment

    @property
    def _coef(self) -> np.ndarray | None:
        """The linear readout's coefficients (``[M | target_dt? | 1]`` layout), or ``None``.

        Read-only forwarding property kept for backward compatibility (the serializer's
        unfitted check now consults ``readout.is_fitted``; this surfaces the coefficient vector
        that ``test_lmu_model`` and downstream callers historically read as ``model._coef``).
        ``None`` before fit and for nonlinear readouts (whose trained weights are not a single
        linear coefficient vector).
        """
        return None if self._readout is None else self._readout.coef

    # ----- feature map (shared by fit and predict) -----------------------------------
    @staticmethod
    def _readout_index(n: int, n_steps: int, readout_mask: np.ndarray | None, seq_lengths: np.ndarray | None) -> np.ndarray:
        """Per-sample index of the readout step (the last valid step, many-to-one)."""
        if seq_lengths is not None:
            return np.clip(np.asarray(seq_lengths, dtype=int) - 1, 0, n_steps - 1)
        if readout_mask is not None:
            mask = np.asarray(readout_mask, dtype=bool)
            reversed_mask = mask[:, ::-1]
            has_true = reversed_mask.any(axis=1)
            last_true = n_steps - 1 - np.argmax(reversed_mask, axis=1)
            return np.where(has_true, last_true, n_steps - 1)
        return np.full(n, n_steps - 1, dtype=int)

    def _memory_block(self, X: np.ndarray, dt: np.ndarray | None, readout_mask: np.ndarray | None, seq_lengths: np.ndarray | None) -> np.ndarray:
        """Roll the fixed LMU memory over ``X`` and gather the readout-step state ``M`` (n, F·d)."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 3:
            raise ValueError(f"X must be 3-D (n, T, F); got shape {X.shape}")
        n, n_steps, n_features = X.shape
        if self._n_features is not None and n_features != self._n_features:
            raise ValueError(f"expected F={self._n_features} features, got {n_features}")
        if dt is None:
            dt = np.zeros((n, n_steps))
            dt[:, 1:] = 1.0  # uniform unit-spacing fallback (bare predict(X) — no timing supplied)
        trajectory = self._memory.rollout_batch(X, dt, alignment=self.alignment)  # (n, T, F, d)
        idx = self._readout_index(n, n_steps, readout_mask, seq_lengths)
        return trajectory[np.arange(n), idx].reshape(n, n_features * self.d)  # (n, F*d)

    def _side_channel(self, target_dt: np.ndarray | None, n: int) -> np.ndarray:
        """The linear side-channel appended to the readout design: the ``target_dt`` column, or ``(n, 0)``."""
        if not self._uses_target_dt:
            return np.empty((n, 0))
        horizon = np.zeros(n) if target_dt is None else np.asarray(target_dt, dtype=float).reshape(n)
        return horizon[:, None]

    def _constant_columns(self, memory_block: np.ndarray, X: np.ndarray, dt: np.ndarray | None, readout_index: np.ndarray) -> np.ndarray:
        """The constant-column mask (juniper-recurrence#245) of the training ``memory_block``.

        It assumes this class's drive (``X`` itself, held under ``self.alignment`` as :func:`_drive_scale` describes)
        and layout (one or more feature-major ``F·d`` banks of order ``d``). A subclass that changes either -- a
        transformed drive, banks of other orders, appended columns -- overrides this, or its columns are judged
        against the wrong feature's scale. A block whose width is not a multiple of ``F·d`` gets no guard, and the fit
        says so.
        """
        width = X.shape[2] * self.d
        if width and memory_block.shape[1] % width:
            logger.info("LMU readout: the memory block's %d columns are not banks of F·d = %d, so the constant-column guard (juniper-recurrence#245) is off for this fit", memory_block.shape[1], width)
        return _constant_memory_columns(memory_block, _drive_scale(X, dt, readout_index, self.alignment), self.d)

    # ----- TrainableModel contract ---------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, *, X_val: np.ndarray | None = None, y_val: np.ndarray | None = None, on_event: Any = None, **kw: Any) -> TrainResult:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 3:
            raise ValueError(f"X must be 3-D (n, T, F); got shape {X.shape}")
        if y.ndim == 3:
            raise NotImplementedError("dense many-to-many readout is a deferred WS-4 increment; supply one target per window (y of shape (n,) or (n, output_dim))")
        if y.ndim == 1:
            y = y[:, None]
        n, n_steps, n_features = X.shape
        self._in_shape = (n_steps, n_features)
        self._n_features = n_features
        self._out_shape = (int(y.shape[1]),)
        self._uses_target_dt = kw.get("target_dt") is not None
        # Resolve a data-driven theta (median per-window elapsed time) when not pinned,
        # then build the fixed LMU memory. A pinned theta is used as-is.
        if self.theta is None:
            window_dt = kw.get("dt")
            theta = float(np.median(np.sum(np.asarray(window_dt, dtype=float), axis=1))) if window_dt is not None else float(n_steps)
            self.theta = theta if theta > 0 else float(n_steps)
        if self._memory is None:
            self._memory = VariableStepLMUMemory(self.d, self.theta)

        seq = 0
        if on_event is not None:
            on_event(TrainingEvent("training_start", {"n_samples": int(n)}, seq))
            seq += 1

        memory_block = self._memory_block(X, kw.get("dt"), kw.get("readout_mask"), kw.get("seq_lengths"))
        side_channel = self._side_channel(kw.get("target_dt"), n)
        self._readout = self._readout_spec.make()

        # DP-3 A2 — validation plumbing. When the caller (or the crossval / conformance harness)
        # supplies X_val/y_val, build a held-out feature block and hand it to the readout so an
        # early-stopping rung (the Rung 2b MLP) can use it; the closed-form linear/RFF rungs accept
        # and ignore it. Optional ``*_val`` timing kwargs (dt_val / target_dt_val / readout_mask_val /
        # seq_lengths_val) make the val block Δt-faithful; when they are absent (the conformance and
        # crossval convention) it falls back to the uniform-grid construction — adequate as an overfit
        # signal, since the readout uses the block only to decide when to stop.
        val_block = val_side = y_val_arr = None
        if X_val is not None and y_val is not None:
            y_val_arr = np.asarray(y_val, dtype=float)
            if y_val_arr.ndim == 1:
                y_val_arr = y_val_arr[:, None]
            n_val = np.asarray(X_val).shape[0]
            val_block = self._memory_block(np.asarray(X_val, dtype=float), kw.get("dt_val"), kw.get("readout_mask_val"), kw.get("seq_lengths_val"))
            val_side = self._side_channel(kw.get("target_dt_val"), n_val)

        # juniper-recurrence#245: memory columns whose train spread is at most 1e-8 of their feature's scale cannot be
        # standardised safely; a readout that standardises holds them at their train mean (standardised value 0).
        readout_index = self._readout_index(n, n_steps, kw.get("readout_mask"), kw.get("seq_lengths"))
        constant = self._constant_columns(memory_block, X, kw.get("dt"), readout_index)
        guard = {"constant_columns": constant} if _accepts_constant_columns(self._readout) else {}
        self._readout.fit(memory_block, side_channel, y, M_val=val_block, extra_val=val_side, y_val=y_val_arr, random_seed=self.random_seed, **guard)
        guarded = bool(guard) and getattr(self._readout, "standardized", True)  # the raw ridge=0.0 solve never standardises
        if constant.any():
            std = getattr(self._readout, "_std", None)  # a shipped standardising rung holds a marked column by giving it std=+inf
            if guarded and std is not None and np.shape(std) == constant.shape and bool(np.all(np.isinf(np.asarray(std)[constant]))):
                outcome = "held at their train mean"
            elif guarded:
                outcome = f"NOT shown held: readout {type(self._readout).__name__} took constant_columns but reports no infinite std for them"
            elif guard:
                outcome = "NOT held: the ridge=0.0 solve does not standardise"
            else:
                outcome = f"NOT held: readout {type(self._readout).__name__} takes no constant_columns"
            logger.info("LMU readout: %d of %d memory column(s) are constant on the training fold (train std <= %.0e of their feature's drive scale); %s", int(constant.sum()), constant.size, _CONSTANT_COLUMN_RTOL, outcome)
        if guarded and self.d > _CONSTANT_COLUMN_MAX_RELIABLE_D:
            logger.warning("LMU readout: at d=%d the constant-column guard (juniper-recurrence#245) can miss constant memory columns: from d %d the eigendecomposition route's rounding spread reaches its %.0e threshold (juniper-recurrence#248)", self.d, _CONSTANT_COLUMN_MAX_RELIABLE_D + 1, _CONSTANT_COLUMN_RTOL)
        if self._readout.kind == "linear":
            # Propagate a GCV-selected λ (or the fixed penalty) to the envelope so meta["ridge"]
            # records it (the lossless test can't catch its omission). After a null-model selection it is
            # the best grid point while the fit is the intercept-only model, so a refit at that fixed λ
            # does not reproduce the fit (juniper-recurrence#246; see readouts._GCVSelection).
            self.ridge = self._readout.ridge
        self._metrics = _regression_metrics(y, self._readout.predict(memory_block, side_channel))
        # Validation metrics (advisory, surfaced on the training events) plus the readout's epoch /
        # stop diagnostics. Closed-form readouts expose neither ``n_epochs_`` nor ``stopped_reason_``,
        # so they read as the canonical single-solve "1 / converged" — preserving test_crossval's
        # ``n_epochs == 1`` invariant; the Rung 2b MLP reports its true trained-epoch count and whether
        # validation early-stopping fired.
        val_metrics = None if val_block is None else _regression_metrics(y_val_arr, self._readout.predict(val_block, val_side))
        n_epochs = max(1, int(getattr(self._readout, "n_epochs_", 1)))
        stopped_reason = str(getattr(self._readout, "stopped_reason_", "converged"))

        if on_event is not None:
            epoch_payload: dict[str, Any] = {"epoch": n_epochs - 1, "metrics": dict(self._metrics)}
            end_payload: dict[str, Any] = {"metrics": dict(self._metrics)}
            if val_metrics is not None:
                epoch_payload["val_metrics"] = dict(val_metrics)
                end_payload["val_metrics"] = dict(val_metrics)
            on_event(TrainingEvent("epoch_end", epoch_payload, seq))
            seq += 1
            on_event(TrainingEvent("training_end", end_payload, seq))
        return TrainResult(final_metrics=dict(self._metrics), n_epochs=n_epochs, history=[dict(self._metrics)], stopped_reason=stopped_reason)

    def predict(self, X: np.ndarray, *, dt: np.ndarray | None = None, target_dt: np.ndarray | None = None, readout_mask: np.ndarray | None = None, seq_lengths: np.ndarray | None = None) -> np.ndarray:
        """Continuous predictions for ``X``.

        The signature widens the ``TrainableModel.predict(X)`` contract with *optional*
        sequence keywords (the ABC checks the method name, not the signature). When ``dt``
        is omitted — as the conformance kit calls it — a uniform unit grid is assumed; real
        callers pass ``dt`` (and ``target_dt`` when the model was fit with one) to engage the
        Δt path. Never returns an ``argmax`` (RK-6 — collapsing to labels is classification-only).
        """
        if self._readout is None or not self._readout.is_fitted:
            raise RuntimeError("model is not fitted")
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        memory_block = self._memory_block(X, dt, readout_mask, seq_lengths)
        side_channel = self._side_channel(target_dt, n)
        return self._readout.predict(memory_block, side_channel).reshape((n, *self._out_shape))

    def metrics(self) -> dict[str, float]:
        return dict(self._metrics)

    def describe_topology(self) -> Topology:
        readout_kind = self._readout.kind if self._readout is not None else self._readout_spec.kind
        return {
            "model_type": "lmu",
            "nodes": [
                {"id": "input", "kind": "input", "frozen": True},
                {"id": "memory", "kind": "memory", "frozen": True},
                {"id": "output", "kind": "output", "frozen": False},
            ],
            "edges": [
                {"src": "input", "dst": "memory", "recurrent": False},
                {"src": "memory", "dst": "memory", "recurrent": True},
                {"src": "memory", "dst": "output", "recurrent": False},
            ],
            "meta": {
                "n_units": 0,
                "task_type": self.task_type,
                "theta": self.theta,
                "d": self.d,
                "time_unit": self.time_unit,
                "n_features": self._n_features,
                # DP-3: nested readout descriptor (the LMU envelope keys above stay frozen — esp.
                # meta["d"] = memory order, asserted ==4 by the recurrence app's test_routes).
                "readout": {"kind": readout_kind},
                # juniper-recurrence#247: the observation the memory's hold integrates per interval.
                "alignment": self.alignment,
            },
        }

    @property
    def input_shape(self) -> tuple[int, ...]:
        return self._in_shape

    @property
    def output_shape(self) -> tuple[int, ...]:
        return self._out_shape


class LMUSerializer(ModelSerializer):
    """Lossless ``.npz`` + JSON serializer for :class:`LMURegressor`.

    Persists the LMU envelope (``d``/θ/etc.) plus the readout's own fitted state (via the
    readout's ``save_state``), namespaced under ``readout__*`` arrays with a JSON descriptor in
    ``meta["readout"]``. The fixed memory eigendecomposition is recomputed from ``d``/θ on load
    (deterministic), so a linear readout's reloaded predictions are bit-identical (the conformance
    kit's lossless-round-trip assertion).

    Backward compatibility: a pre-DP-3 file has a top-level ``coef`` array and no
    ``meta["readout"]``; :meth:`load` detects that and reconstructs a linear readout from
    ``meta["ridge"]`` + ``coef``.
    """

    def save(self, model: TrainableModel, path: str | os.PathLike[str]) -> None:
        if not isinstance(model, LMURegressor):
            raise TypeError("LMUSerializer only serializes LMURegressor")
        if model._readout is None or not model._readout.is_fitted:
            raise RuntimeError("cannot serialize an unfitted model")
        arrays, readout_descriptor = model._readout.save_state()
        meta = {
            "schema": 2,
            "d": model.d,
            "theta": model.theta,
            "ridge": model.ridge if not isinstance(model.ridge, str) else 0.0,
            "time_unit": model.time_unit,
            "random_seed": model.random_seed,
            "alignment": model.alignment,
            "task_type": model.task_type,
            "in_shape": list(model._in_shape),
            "out_shape": list(model._out_shape),
            "n_features": model._n_features,
            "uses_target_dt": model._uses_target_dt,
            "metrics": model._metrics,
            "readout": readout_descriptor,
        }
        namespaced = {f"{_READOUT_ARRAY_PREFIX}{key}": value for key, value in arrays.items()}
        np.savez(os.fspath(path), meta=json.dumps(meta), **namespaced)

    def load(self, path: str | os.PathLike[str]) -> LMURegressor:
        resolved = os.fspath(path)
        if not resolved.endswith(".npz"):
            resolved = resolved + ".npz"
        with np.load(resolved, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            readout_descriptor = meta.get("readout")
            if readout_descriptor is None:
                # Pre-DP-3 format: a top-level "coef" array, ridge in meta, implicit linear readout.
                readout = LinearReadout.from_state({"coef": data["coef"]}, {"kind": "linear", "ridge": meta.get("ridge", 0.0)})
            else:
                arrays = {key[len(_READOUT_ARRAY_PREFIX) :]: data[key] for key in data.files if key.startswith(_READOUT_ARRAY_PREFIX)}
                readout = build_readout_from_state(arrays, readout_descriptor)
        # A file written before juniper-recurrence#247 has no "alignment": its model held the previous observation.
        model = LMURegressor(d=meta["d"], theta=meta["theta"], time_unit=meta["time_unit"], random_seed=meta["random_seed"], alignment=meta.get("alignment", "previous"))
        model._readout = readout
        if isinstance(readout, LinearReadout):
            model.ridge = readout.ridge
            model._readout_spec = LinearReadoutSpec(ridge=readout.ridge)
        model._in_shape = tuple(meta["in_shape"])
        model._out_shape = tuple(meta["out_shape"])
        model._n_features = meta["n_features"]
        model._uses_target_dt = bool(meta["uses_target_dt"])
        model._metrics = {key: float(value) for key, value in meta["metrics"].items()}
        return model
