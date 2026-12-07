"""Pydantic request / response models for the juniper-recurrence API (plan §6).

Regression-generic throughout (RK-6): predictions are continuous arrays, metrics are
the regression set (``mse`` / ``rmse`` / ``mae`` / ``r2`` / ``loss``) — never an
``accuracy`` key and never an ``argmax`` collapse to class labels.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

__all__ = [
    "DatasetRef",
    "DatasetDescriptor",
    "TrainRequest",
    "TrainResponse",
    "ReadoutDiagnostics",
    "EventModel",
    "StatusResponse",
    "PredictRequest",
    "PredictResponse",
    "ModelResponse",
    "CrossValRequest",
    "CrossValFoldModel",
    "CrossValResponse",
    "CrossValStatusResponse",
    "SnapshotRequest",
    "SnapshotModel",
    "SnapshotListResponse",
    "RestoreResponse",
    "OperationFailure",
    "BusyDetail",
    "BusyResponse",
    "OperationMismatchDetail",
    "OperationConflictResponse",
    "OperationKind",
]

# W1.5 (F-S6 / F-CON1 / F-CON2 of juniper-ml
# ``notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md``): every
# request that takes the service's ``train_lock`` -- a fit (``train``) or a snapshot restore
# (``restore``) -- is an *operation* with an ``operation_id`` (uuid4 hex) minted when it takes the
# lock. Defined HERE and imported by ``juniper_recurrence.state``, never the other way round: state
# already imports this module, so a reverse import would close an import cycle.
OperationKind = Literal["train", "restore"]

# Shared wording for ``expect_operation_id`` on the two routes that act on the in-memory model.
_EXPECT_OPERATION_ID_DESCRIPTION = "Optional operation_id the caller expects produced the in-memory model (from a POST /v1/train or restore response). If it names a different operation the request is refused with 409 and a detail naming both ids, so a caller sharing the service cannot act on another caller's model. A model restored from a snapshot has its own operation id, minted at restore. Omit to skip the check."

# DP-3 (P1): ``ridge`` accepts a non-negative float, the literal ``"gcv"`` (closed-form GCV
# selection of the readout penalty, performed in the model), or ``None`` (fall back to
# ``settings.default_ridge``). The ``ge=0`` bound applies only to the float member of the union.
RidgeField = Annotated[float, Field(ge=0)] | Literal["gcv"] | None

# DP-3: the readout *spectrum* exposed as a tagged enum at the HTTP edge. ``None`` ⇒ the back-compat
# linear readout (which uses ``ridge``); ``"rff"`` selects the nonlinear random-Fourier-feature readout
# (Rung 2a, P2c), configured by ``rff_features`` / ``rff_gamma``; ``"mlp"`` selects the torch MLP readout
# (Rung 2b, P3 — needs the ``[torch]`` extra at runtime), configured by the ``mlp_*`` knobs. The Python
# model is configured by an immutable readout *spec*; this enum is its edge surface (design §6 / App. A).
ReadoutKind = Literal["linear", "rff", "mlp"]

# RFF bandwidth γ: a positive float, or the median heuristic (``"median"``); ``None`` ⇒ the model
# default ("median"). The ``gt=0`` bound applies only to the float member of the union.
GammaField = Annotated[float, Field(gt=0)] | Literal["median"] | None

# juniper-recurrence#247 (R3): which observation the LMU memory's zero-order hold integrates over each
# interval ``(t[k-1], t[k]]``. The members are the model's ``ALIGNMENTS``
# (``juniper_recurrence_model.units.lmu_varstep``, juniper-recurrence-model 0.8.0), and the default is the
# drive every release before it used, so a request that omits the field fits exactly what it did before.
AlignmentKind = Literal["previous", "current"]

_ALIGNMENT_DESCRIPTION = (
    "Which observation the LMU memory holds over each interval (t[k-1], t[k]] (juniper-recurrence#247). "
    "'previous' (the default, and the only drive before this field) holds the observation at the interval's start, "
    "so the state read at a window's last step leaves out the window's last row. 'current' holds the observation at "
    "the interval's end: the last row is read, and the first never enters. Every readout accepts both. Under the "
    "linear readout with a GCV-selected ridge (the service default), 'current' is logged as a warning: in juniper-ml's "
    "LMU equities skill study that pairing raised cross-validated r2 on the absolute next-day return by 0.010 to 0.030 "
    "for four scale-free inputs, but took raw level inputs to -295,856 and returns to -208,059 on the next-day return. "
    "Judge it on held-out data, input by input."
)


def _validate_readout_fields(
    *,
    readout: ReadoutKind | None,
    ridge: Any,
    rff_features: int | None,
    rff_gamma: Any,
    mlp_hidden: int | None,
    mlp_weight_decay: float | None,
    mlp_lr: float | None,
    mlp_max_epochs: int | None,
    mlp_patience: int | None,
) -> None:
    """Reject a rung's params when a different rung (or none) is selected — no silent no-op at the edge.

    Mirrors the guards in ``juniper_recurrence._readout.build_lmu_regressor`` so the HTTP edge rejects a
    misconfiguration with 422 up front, identically to the CLI and the shared translation point.
    """
    if readout != "rff" and (rff_features is not None or rff_gamma is not None):
        raise ValueError("rff_features / rff_gamma are only valid when readout='rff'")
    if readout != "mlp" and any(v is not None for v in (mlp_hidden, mlp_weight_decay, mlp_lr, mlp_max_epochs, mlp_patience)):
        raise ValueError("mlp_hidden / mlp_weight_decay / mlp_lr / mlp_max_epochs / mlp_patience are only valid when readout='mlp'")
    if readout == "mlp" and ridge is not None:
        raise ValueError("ridge is not applicable to readout='mlp' (the MLP regularises via weight decay; set mlp_weight_decay)")


# The four splits a dataset ref may name. ``train`` / ``val`` / ``test`` are the three partitions of
# the NPZ contract (decision 11, juniper-ml
# ``notes/JUNIPER_2026-08-29_JUNIPER-ECOSYSTEM_TRAIN-EVAL-TEST-PARTITION-DESIGN.md`` §9.5); ``full``
# is the whole dataset, served from the artifact's own ``*_full`` arrays when it has them and
# otherwise rebuilt by ``juniper_recurrence_model.data.derive_full_split``.
#
# This was a bare ``str``, so a misspelled split was accepted at the edge and only failed later, deep
# in the model loader, as a ``ValueError`` on a missing NPZ key — a 500-shaped failure for what is a
# malformed request. Naming the four here moves the rejection to the request boundary (422), which is
# also where the OpenAPI schema can advertise them.
SplitName = Literal["train", "val", "test", "full", "trainval"]


class DatasetRef(BaseModel):
    """Reference to a 3-D sequence dataset to fetch via juniper-data-client.

    Resolution precedence: ``dataset_id`` (direct) → ``name`` (latest version) →
    ``generator`` + ``params`` (create on the fly). At least one must be supplied.
    """

    dataset_id: str | None = None
    name: str | None = None
    generator: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    split: SplitName = "train"

    @model_validator(mode="after")
    def _require_one_ref(self) -> DatasetRef:
        if not (self.dataset_id or self.name or self.generator):
            raise ValueError("dataset ref requires one of: dataset_id, name, generator")
        return self


class DatasetDescriptor(BaseModel):
    """Thin descriptor of a loaded dataset split (``GET /v1/dataset``)."""

    dataset_id: str | None = None
    name: str | None = None
    split: str
    n_windows: int
    lookback: int
    n_features: int
    output_dim: int
    has_target_dt: bool
    has_seq_lengths: bool


class TrainRequest(BaseModel):
    """Body for ``POST /v1/train``: a dataset ref plus optional LMU hyperparameters.

    Unset hyperparameters fall back to the service defaults (``default_d`` /
    ``default_theta`` / ``default_ridge``). ``theta=None`` is meaningful — it asks the
    model to resolve θ data-drivenly from the per-window elapsed time. The irregular
    forecast horizon (``target_dt``) is engaged automatically when the dataset carries
    it (it is per-window data, not a hyperparameter). ``alignment`` (juniper-recurrence#247)
    selects the memory's input alignment; omitted, it is ``"previous"``, the drive of every
    earlier release.
    """

    dataset: DatasetRef
    d: int | None = Field(default=None, ge=1)
    theta: float | None = Field(default=None, gt=0)
    ridge: RidgeField = None
    readout: ReadoutKind | None = None
    rff_features: int | None = Field(default=None, ge=1)
    rff_gamma: GammaField = None
    mlp_hidden: int | None = Field(default=None, ge=1)
    mlp_weight_decay: float | None = Field(default=None, ge=0)
    mlp_lr: float | None = Field(default=None, gt=0)
    mlp_max_epochs: int | None = Field(default=None, ge=1)
    mlp_patience: int | None = Field(default=None, ge=1)
    alignment: AlignmentKind = Field(default="previous", description=_ALIGNMENT_DESCRIPTION)

    @model_validator(mode="after")
    def _check_readout(self) -> TrainRequest:
        _validate_readout_fields(
            readout=self.readout,
            ridge=self.ridge,
            rff_features=self.rff_features,
            rff_gamma=self.rff_gamma,
            mlp_hidden=self.mlp_hidden,
            mlp_weight_decay=self.mlp_weight_decay,
            mlp_lr=self.mlp_lr,
            mlp_max_epochs=self.mlp_max_epochs,
            mlp_patience=self.mlp_patience,
        )
        return self


class ReadoutDiagnostics(BaseModel):
    """The resolved readout hyperparameters of one fit (W5.10 of juniper-ml
    ``notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md``;
    the response half of F-S7).

    Every number that decided a candidate in the W5.1 cause note -- the data-driven theta each fold
    resolved, the lambda GCV selected, the RFF bandwidth -- came from an in-process read the service
    could not provide: the request carries ``theta=None`` / ``ridge="gcv"`` / ``rff_gamma="median"``
    and the response said nothing about what they became. This block says it, per fit: once per
    ``POST /v1/train`` and once per fold of ``POST /v1/crossval``. It is read off the fitted model
    after the solve and changes no number.

    The two flags are the hook for the model-side detection W5.9 adds in juniper-recurrence-model
    0.5.0: ``gcv_at_edge`` the service already derives from the selected lambda and the GCV grid;
    ``null_model`` (the GCV optimum lies beyond the grid ceiling, at lambda -> infinity, so the fit
    is the intercept-only model) needs the model's own evaluation and stays ``None`` until the
    fitted readout reports it. ``None`` on either flag means *not determined*, never *false*.
    """

    readout: ReadoutKind = Field(description="The readout rung this fit used: 'linear' (Rung 0/1), 'rff' (Rung 2a) or 'mlp' (Rung 2b).")
    theta: float = Field(gt=0, description="The LMU window length the fit used: the request's theta, or -- when theta was omitted -- the data-driven value the model resolved (the median per-window elapsed time of the data it was fitted on, so it can differ per fold).")
    ridge_mode: Literal["fixed", "gcv"] | None = Field(default=None, description="How the ridge penalty was chosen: 'fixed' (a float, explicit or the service default), 'gcv' (closed-form generalised cross-validation at fit time), or null for a rung with no ridge penalty (mlp).")
    ridge_selected: float | None = Field(default=None, description="The ridge penalty the solve used: the fixed value, or the lambda GCV selected from its grid. When null_model is true it is still the best grid point (often the grid ceiling, 1e3), while the fit is the intercept-only model (the lambda -> infinity limit), which no finite penalty reproduces. Null for a rung with no ridge penalty (mlp).")
    gamma: float | None = Field(default=None, description="The RFF bandwidth the fit used -- the request's value, or the median-heuristic value the model resolved. Null unless readout='rff'.")
    gcv_at_edge: bool | None = Field(default=None, description="Whether the GCV-selected lambda sits at either end of the GCV grid (the floor 1e-6 or the ceiling 1e3), where the true optimum may lie beyond the grid. Null when the penalty was not GCV-selected, or when it could not be determined.")
    null_model: bool | None = Field(default=None, description="Whether the intercept-only fit (the lambda -> infinity limit, beyond the grid ceiling) beats every point of the GCV grid, so the fit is that intercept-only null model: every feature weight 0, predicting the target's train mean (an abstention). Null when the penalty was not GCV-selected, or when the fitted readout does not report it (plan W5.9); null means not determined, never false.")
    alignment: AlignmentKind = Field(description="The memory's input alignment this fit used (juniper-recurrence#247), read off the fitted model: 'previous' held each interval's starting observation, so the state read at a window's last step left out the window's last row; 'current' held the interval's ending observation, so the last row was read and the first never entered.")


class TrainResponse(BaseModel):
    """``POST /v1/train`` result: the ``TrainResult`` plus the dataset descriptor.

    ``metrics_scope`` labels ``final_metrics`` (W0.7, F-S5 in juniper-ml
    ``notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md``).
    The metrics are scored on the very split the fit was trained on, so they are in-sample, and
    nothing in the response said so; the r2 that canopy and the juniper-ml suite surfaced from it
    is in-sample too (F-SCI3). A one-member ``Literal`` for now: this route reports no held-out
    metric. The label changes no number.
    """

    final_metrics: dict[str, float]
    metrics_scope: Literal["in_sample"] = Field(
        default="in_sample",
        description="Which data final_metrics were computed on. Always 'in_sample': they are scored on the split the fit was trained on (dataset.split), so they measure fit, not generalisation. This route reports no held-out metric; further scopes arrive with plan item W5.3.",
    )
    n_epochs: int
    stopped_reason: str | None = None
    dataset: DatasetDescriptor
    operation_id: str = Field(
        description="Identity of this fit (uuid4 hex), minted when the route took the service's train_lock. GET /v1/training/status reports the same id while the fit runs and after it ends; pass it as expect_operation_id to /v1/predict and POST /v1/model/snapshots to prove the in-memory model is this one (W1.5).",
    )
    diagnostics: ReadoutDiagnostics = Field(description="The resolved readout hyperparameters of this fit (W5.10): the theta it used, how its ridge penalty was chosen and what it became, the RFF bandwidth, and the GCV edge / null-model flags.")


class EventModel(BaseModel):
    """One serialised :class:`~juniper_model_core.TrainingEvent`."""

    type: str
    seq: int
    payload: dict[str, Any]


class OperationFailure(BaseModel):
    """Why the most recent operation failed: ``StatusResponse.failure`` under ``state="failed"`` (W1.5)."""

    detail: str = Field(description="The error detail the failing request returned. For an unexpected exception -- where the request itself got a bare 500 -- the exception's type and message.")
    status_code: int = Field(description="The HTTP status the failing request returned (500 for an unexpected exception).")


class StatusResponse(BaseModel):
    """``GET /v1/training/status``: synchronous, instant (no background job).

    Operation identity (W1.5; F-S6 / F-CON2 of juniper-ml
    ``notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md``): every
    request that takes the service's ``train_lock`` -- a fit, or a snapshot restore -- is an operation
    with an ``operation_id``. The status says which operation it describes, whose request it was
    (``requested_by``, from ``X-Request-ID``), and, separately, which operation produced the model
    that ``/v1/predict`` would score (``model_operation_id``). A caller whose ``POST /v1/train`` timed
    out client-side can find its fit here by its own ``X-Request-ID``: the fit is not cancelled by a
    client timeout, and keeps the lock until it ends.

    A model restored from a snapshot has its own operation id, minted at restore.
    """

    # "idle" | "training" | "restoring" | "trained" | "restored" | "failed".
    #
    # ``training`` / ``restoring``: an operation holds ``train_lock`` right now (``busy_since`` says
    # since when). Any earlier model is still loaded and predictable; ``model_operation_id`` names it.
    # ``trained`` / ``restored`` / ``failed`` are terminal: they describe the last operation to end.
    #
    # ``restored`` is a separate state, not a flavour of ``trained``: the model is present and
    # predictable, but THIS PROCESS NEVER FITTED IT, so ``final_metrics`` / ``stopped_reason`` /
    # ``events`` are absent rather than carried over or invented. ``restored_from`` names which
    # snapshot, because "loaded from disk" without an id is precise about the wrong thing.
    #
    # ``failed``: the last operation took the lock and did not complete -- the dataset fetch failed,
    # the fit raised, the snapshot would not load. ``failure`` carries why. No result or events are
    # reported, because the failed operation produced none; an earlier model, if any, is untouched.
    #
    # Deliberately a bare ``str`` rather than a ``Literal``, matching the field as it shipped --
    # widening it here would be a contract change for every consumer. Worth promoting to a
    # ``Literal`` one day; that is not decided here (design §11.3).
    state: str
    final_metrics: dict[str, float] | None = None
    stopped_reason: str | None = None
    events: list[EventModel] = Field(default_factory=list)
    restored_from: str | None = None
    operation_id: str | None = Field(
        default=None,
        description="The operation this status describes: the one holding the lock under 'training' / 'restoring', the one that produced the model under 'trained' / 'restored', the one that failed under 'failed'. Null under 'idle'.",
    )
    operation: OperationKind | None = Field(default=None, description="Which kind of operation operation_id is: 'train' or 'restore'. Null under 'idle'.")
    busy_since: str | None = Field(
        default=None,
        description="ISO-8601 UTC time at which the in-flight operation took the service's train_lock. Set only under 'training' / 'restoring'; null once the operation has ended.",
    )
    dataset_id: str | None = Field(
        default=None,
        description="Dataset of the operation: the requested dataset_id, replaced by the resolved id once a name / generator reference resolves. Null for a restore, and for a fit whose reference has not resolved yet.",
    )
    requested_by: str | None = Field(default=None, description="The X-Request-ID header the operation's request carried, verbatim; null if it sent none.")
    model_operation_id: str | None = Field(
        default=None,
        description="The operation that produced the in-memory model -- the model /v1/predict scores and POST /v1/model/snapshots saves; compare it with expect_operation_id. Differs from operation_id while another operation runs or after one fails. Null when no model is loaded.",
    )
    failure: OperationFailure | None = Field(default=None, description="Why the operation failed. Set only under 'failed'.")


class PredictRequest(BaseModel):
    """Body for ``POST /v1/predict``: inline arrays **or** a dataset ref.

    ``X`` is ``(n, T, F)``; ``dt`` ``(n, T)`` engages the Δt path; ``target_dt`` ``(n,)``
    supplies the irregular horizon; ``seq_lengths`` ``(n,)`` selects the many-to-one
    readout step. Exactly one of ``X`` / ``dataset`` is required.

    ``expect_operation_id`` (optional, W1.5) makes the request prove whose model it scores: when
    it does not name the operation that produced the in-memory model, the route answers ``409``
    instead of scoring. A model restored from a snapshot has its own operation id, minted at
    restore -- not the id of the fit that produced the snapshot.
    """

    X: list | None = None
    dt: list | None = None
    target_dt: list | None = None
    seq_lengths: list | None = None
    dataset: DatasetRef | None = None
    expect_operation_id: str | None = Field(default=None, min_length=1, description=_EXPECT_OPERATION_ID_DESCRIPTION)

    @model_validator(mode="after")
    def _require_x_or_dataset(self) -> PredictRequest:
        if self.X is None and self.dataset is None:
            raise ValueError("predict requires either 'X' or 'dataset'")
        return self


class PredictResponse(BaseModel):
    """Continuous predictions ``ŷ`` and their shape (never argmax — RK-6)."""

    predictions: list
    shape: list[int]


class ModelResponse(BaseModel):
    """``GET /v1/model``: current model topology + metrics."""

    topology: dict[str, Any]
    metrics: dict[str, float]


class CrossValRequest(BaseModel):
    """Body for ``POST /v1/crossval``: a dataset ref + walk-forward CV params + LMU hyperparameters.

    Cross-validation always derives folds from the dataset's ``full`` split (the chronologically
    ordered set), so the ``split`` field of the dataset ref is not used here. Unset hyperparameters
    fall back to the service defaults; ``theta=None`` asks each fold's model to resolve θ
    data-drivenly from that fold's elapsed time. ``alignment`` (juniper-recurrence#247) applies to
    every fold's model, as on ``POST /v1/train``.
    """

    dataset: DatasetRef
    n_folds: int = Field(ge=2)
    scheme: Literal["expanding", "rolling"] = "expanding"
    # W5.2: ``embargo`` is in windows, applied per entity, and ``None`` means one look-back -- the
    # default that keeps an eval window's history clear of every train window. ``embargo_days`` is a
    # separately named duration gap on top (needs the artifact's ``window_end_date``).
    embargo: int | None = Field(default=None, ge=0)
    embargo_days: float | None = Field(default=None, ge=0)
    min_train: int | None = Field(default=None, ge=1)
    d: int | None = Field(default=None, ge=1)
    theta: float | None = Field(default=None, gt=0)
    ridge: RidgeField = None
    readout: ReadoutKind | None = None
    rff_features: int | None = Field(default=None, ge=1)
    rff_gamma: GammaField = None
    mlp_hidden: int | None = Field(default=None, ge=1)
    mlp_weight_decay: float | None = Field(default=None, ge=0)
    mlp_lr: float | None = Field(default=None, gt=0)
    mlp_max_epochs: int | None = Field(default=None, ge=1)
    mlp_patience: int | None = Field(default=None, ge=1)
    alignment: AlignmentKind = Field(default="previous", description=_ALIGNMENT_DESCRIPTION)

    @model_validator(mode="after")
    def _check_readout(self) -> CrossValRequest:
        _validate_readout_fields(
            readout=self.readout,
            ridge=self.ridge,
            rff_features=self.rff_features,
            rff_gamma=self.rff_gamma,
            mlp_hidden=self.mlp_hidden,
            mlp_weight_decay=self.mlp_weight_decay,
            mlp_lr=self.mlp_lr,
            mlp_max_epochs=self.mlp_max_epochs,
            mlp_patience=self.mlp_patience,
        )
        return self


class CrossValFoldModel(BaseModel):
    """One fold's outcome: the model's own train-time metrics + the held-out eval metrics.

    ``diagnostics`` (W5.10) is what that fold's fresh model resolved its hyperparameters to --
    with ``theta=None`` each fold resolves its own theta from its own training slice, and with
    ``ridge="gcv"`` each fold selects its own lambda, so the per-fold values are the only record.
    """

    fold: int
    train_metrics: dict[str, float]
    eval_metrics: dict[str, float]
    n_epochs: int
    diagnostics: ReadoutDiagnostics = Field(description="The resolved readout hyperparameters of this fold's fit (W5.10): theta, ridge mode and value, RFF bandwidth, GCV edge / null-model flags.")


class CrossValFolding(BaseModel):
    """How the folds were cut (W5.2): the pool is the ``trainval`` view (``dataset.split``), and this says the rest.

    ``embargo`` is the resolved per-entity window gap (the look-back when the request omitted it);
    ``grouped`` / ``ordered`` say whether the artifact's ``ticker_code`` / ``window_end_date`` cut the
    folds (a keyless single series is row-indexed); the two ``dropped_*`` counts are the train windows
    the label-availability rule and ``embargo_days`` removed across all folds.
    """

    lookback: int
    embargo: int
    embargo_days: float | None = None
    grouped: bool
    ordered: bool
    n_entities: int | None = None
    n_folds: int
    dropped_label_availability: int
    dropped_embargo_days: int


class CrossValResponse(BaseModel):
    """``POST /v1/crossval`` result: per-fold detail + per-metric mean / std aggregates."""

    task_type: str
    n_folds: int
    folds: list[CrossValFoldModel]
    eval_aggregate: dict[str, float]
    eval_std: dict[str, float]
    dataset: DatasetDescriptor
    folding: CrossValFolding


class CrossValStatusResponse(BaseModel):
    """``GET /v1/crossval/status``: the most recent persisted CV result, or ``idle`` if none has run."""

    state: str  # "idle" | "done"
    result: CrossValResponse | None = None


class SnapshotRequest(BaseModel):
    """Body for ``POST /v1/model/snapshots``. All fields optional.

    ``expect_operation_id`` (W1.5) makes the save prove whose model it writes: when it does not
    name the operation that produced the in-memory model, the route answers ``409`` and writes
    nothing. A model restored from a snapshot has its own operation id, minted at restore -- not
    the id of the fit that produced the snapshot.
    """

    description: str = ""
    expect_operation_id: str | None = Field(default=None, min_length=1, description=_EXPECT_OPERATION_ID_DESCRIPTION)


class SnapshotModel(BaseModel):
    """One stored LMU snapshot.

    ``meta`` is the serializer's own descriptor, echoed verbatim rather than re-derived: the
    ``.npz`` is the source of truth for what was saved, and a second copy computed here would be
    free to disagree with it.
    """

    id: str
    created: str
    size_bytes: int
    description: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)


class SnapshotListResponse(BaseModel):
    """``GET /v1/model/snapshots``: every stored snapshot, newest first."""

    snapshots: list[SnapshotModel] = Field(default_factory=list)


class RestoreResponse(BaseModel):
    """``POST /v1/model/snapshots/{id}/restore``.

    ``state`` is always ``"restored"`` -- the model is present and predictable but this process
    never fitted it, so there is no result or event stream. See ``StatusResponse.state``.

    ``operation_id`` is the restore's own id, minted when it took the lock (W1.5). It is the id the
    restored model now carries, so it -- not the id of the fit that produced the snapshot -- is what
    ``expect_operation_id`` must name afterwards.
    """

    state: str
    restored_from: str
    topology: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    operation_id: str = Field(description="Identity of this restore (uuid4 hex), minted when it took the service's train_lock; the restored model's operation id from now on.")


class BusyDetail(BaseModel):
    """``detail`` of the ``409`` that ``POST /v1/train`` returns while another operation holds the service (W1.5).

    Before W1.5 this ``detail`` was the bare string now carried in ``message``, so a refused caller
    could not tell whose run it had collided with (F-CON1). The holder's fields are ``None`` only if
    the lock was taken outside the operation machinery (tests do that).
    """

    message: str = Field(description="Human-readable refusal; 'a training run is already in progress' unless the holder is a restore.")
    operation_id: str | None = Field(default=None, description="The holder's operation_id.")
    operation: OperationKind | None = Field(default=None, description="The holder's kind: 'train' or 'restore'.")
    busy_since: str | None = Field(default=None, description="ISO-8601 UTC time at which the holder took the lock.")
    requested_by: str | None = Field(default=None, description="The holder's X-Request-ID, if its request sent one.")
    dataset_id: str | None = Field(default=None, description="The holder's dataset, as far as it has resolved.")


class BusyResponse(BaseModel):
    """The ``409`` body of ``POST /v1/train`` when the service is busy."""

    detail: BusyDetail


class OperationMismatchDetail(BaseModel):
    """``detail`` of the ``409`` for an ``expect_operation_id`` that does not name the in-memory model's operation (W1.5)."""

    message: str
    expected_operation_id: str = Field(description="The expect_operation_id the request sent.")
    model_operation_id: str | None = Field(default=None, description="The operation that actually produced the in-memory model.")


class OperationConflictResponse(BaseModel):
    """The ``409`` body of ``/v1/predict`` and ``POST /v1/model/snapshots``.

    ``detail`` is the plain string ``"no trained model; call POST /v1/train first"`` when there is no
    model (unchanged), and an :class:`OperationMismatchDetail` when ``expect_operation_id`` names a
    different operation.
    """

    detail: OperationMismatchDetail | str
