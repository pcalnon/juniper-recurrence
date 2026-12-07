"""Cross-validation route: ``POST /v1/crossval`` (synchronous) + ``GET /v1/crossval/status``.

The *indirect* evaluation route (crossval-layer design §0): a dataset selection → the service
runs walk-forward folds over the ``_full`` arrays → an aggregated result. It drives
``juniper_model_core.crossval`` (model-core 0.2.0): per fold a fresh :class:`LMURegressor` is fit
on the training slice and scored held-out on the eval slice (the contract has no ``reset()`` /
``score()``, so the executor takes a model factory and scores externally), then per-fold metrics
are aggregated to mean / std.

Folds are derived from the ``_full`` split, which the WS-1 data contract emits in chronological
order — so index-order walk-forward folds are leakage-safe without a separate ordering key. Like
``/v1/train`` this runs **inline** (D-WS4b-2): folds of a closed-form ``lstsq`` solve are fast. A
non-blocking ``crossval_lock`` serialises runs (a second concurrent call gets ``409``); the most
recent result is persisted on the app state for ``GET /v1/crossval/status``.

W5.10 (F-S7's response half, juniper-ml
``notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md``):
each fold's model is kept after its fit and its resolved hyperparameters -- theta, the ridge mode
and lambda, the RFF bandwidth, the GCV edge / null-model flags -- are read into that fold's
``diagnostics`` block. The executor's ``FoldResult`` carries metrics only, and the per-fold factory
is the one seam that sees the model, so the route captures it there.

W5.2 (entity-grouped chronological CV): the pool is the ``trainval`` view (never ``test``), and
``juniper_recurrence._folds.build_folds`` cuts the folds on the global ``window_end_date`` with a
per-entity embargo that defaults to the look-back, dropping train windows whose label crosses the
cut; the ``folding`` block on the response says what was done.
"""

from __future__ import annotations

import logging
import time
from functools import partial
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from juniper_data_client import JuniperDataClientError
from juniper_model_core.crossval import CrossValResult, cross_validate
from juniper_recurrence_model import LMURegressor

from juniper_recurrence import metrics
from juniper_recurrence._folds import POOL_SPLIT, build_folds
from juniper_recurrence._readout import build_lmu_regressor, readout_diagnostics
from juniper_recurrence.data import load_sequence_data
from juniper_recurrence.routers._common import get_settings, get_state, map_data_error
from juniper_recurrence.schemas import CrossValFolding, CrossValFoldModel, CrossValRequest, CrossValResponse, CrossValStatusResponse, DatasetDescriptor, ReadoutDiagnostics
from juniper_recurrence.settings import Settings
from juniper_recurrence.state import AppState

router = APIRouter(tags=["crossval"])

logger = logging.getLogger(__name__)


def _to_response(result: CrossValResult, dataset: DatasetDescriptor, diagnostics: list[ReadoutDiagnostics], folding: CrossValFolding) -> CrossValResponse:
    """Render a :class:`~juniper_model_core.crossval.CrossValResult` as the API response model.

    ``diagnostics`` is one block per fold in ``result.folds`` order (W5.10); the two are zipped by
    position and must agree in length. ``folding`` is how the folds were cut (W5.2).
    """
    if len(diagnostics) != len(result.folds):
        raise RuntimeError(f"per-fold diagnostics ({len(diagnostics)}) do not match the folds ({len(result.folds)})")
    return CrossValResponse(
        task_type=result.task_type,
        n_folds=len(result.folds),
        folds=[CrossValFoldModel(fold=fold.fold, train_metrics=fold.train_metrics, eval_metrics=fold.eval_metrics, n_epochs=fold.n_epochs, diagnostics=diag) for fold, diag in zip(result.folds, diagnostics, strict=True)],
        eval_aggregate=result.eval_aggregate,
        eval_std=result.eval_std,
        dataset=dataset,
        folding=folding,
    )


@router.post("/v1/crossval", response_model=CrossValResponse)
def crossval(
    req: CrossValRequest,
    state: Annotated[AppState, Depends(get_state)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> CrossValResponse:
    """Synchronously cross-validate the LMU over walk-forward folds of the dataset's ``trainval`` pool (W5.2)."""
    if not state.crossval_lock.acquire(blocking=False):
        logger.warning("POST /v1/crossval rejected: a cross-validation run is already in progress")
        raise HTTPException(status.HTTP_409_CONFLICT, "a cross-validation run is already in progress")
    try:
        try:
            sequence, descriptor = load_sequence_data(
                base_url=settings.juniper_data_url,
                api_key=settings.juniper_data_api_key,
                dataset_id=req.dataset.dataset_id,
                name=req.dataset.name,
                generator=req.dataset.generator,
                params=req.dataset.params,
                split=POOL_SPLIT,  # W5.2: train | val, entity-major; ``test`` is reserved for one out-of-sample read
                timeout=settings.juniper_data_timeout_seconds,
            )
        except (JuniperDataClientError, ValueError) as exc:
            logger.warning("cross-validation aborted: dataset fetch failed (dataset=%s): %s", req.dataset.dataset_id or req.dataset.name or req.dataset.generator, exc)
            raise map_data_error(exc) from exc

        d = req.d if req.d is not None else settings.default_d
        theta = req.theta if req.theta is not None else settings.default_theta

        try:
            folds, spec = build_folds(sequence, n_folds=req.n_folds, scheme=req.scheme, embargo=req.embargo, min_train=req.min_train, embargo_days=req.embargo_days)
        except ValueError as exc:
            raise HTTPException(422, f"invalid cross-validation configuration: {exc}") from exc
        folding = CrossValFolding(**spec.__dict__)

        # The per-fold model factory, built once up front to validate the readout config (torch
        # availability for readout='mlp', knob combinations) and fail fast with a clean error rather
        # than surfacing identically on every fold. Schema validation already covers the client-side
        # knob errors (422); the case reachable here is the readout='mlp' torch-capability gap (503).
        # The up-front build also logs the current-alignment warning (#247) once for the request; the
        # per-fold builds below pass warn_alignment=False, so it is not repeated per fold.
        make_model = partial(
            build_lmu_regressor,
            d=d,
            theta=theta,
            readout=req.readout,
            ridge=req.ridge,
            rff_features=req.rff_features,
            rff_gamma=req.rff_gamma,
            mlp_hidden=req.mlp_hidden,
            mlp_weight_decay=req.mlp_weight_decay,
            mlp_lr=req.mlp_lr,
            mlp_max_epochs=req.mlp_max_epochs,
            mlp_patience=req.mlp_patience,
            default_ridge=settings.default_ridge,
            alignment=req.alignment,
        )
        try:
            make_model()
        except ValueError as exc:
            logger.warning("cross-validation unavailable: readout=%r requires the [torch] extra: %s", req.readout, exc)
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

        logger.info("cross-validation start: dataset=%s folds=%s scheme=%s d=%s theta=%s readout=%s alignment=%s", descriptor["dataset_id"], len(folds), req.scheme, d, theta, req.readout or "linear", req.alignment)
        logger.info("cross-validation folding: pool=%s lookback=%d embargo=%d embargo_days=%s grouped=%s ordered=%s n_entities=%s dropped_label_availability=%d dropped_embargo_days=%d", POOL_SPLIT, spec.lookback, spec.embargo, spec.embargo_days, spec.grouped, spec.ordered, spec.n_entities, spec.dropped_label_availability, spec.dropped_embargo_days)
        start = time.perf_counter()
        # W5.10: the executor returns metrics only and discards each fold's model, and the factory
        # is the one seam that sees it -- so keep every fold's model here, keyed by the executor's
        # fold index, and read the resolved hyperparameters off each once the run is over.
        fold_models: dict[int, LMURegressor] = {}

        def _factory(fold_index: int) -> LMURegressor:
            model = make_model(warn_alignment=False)
            fold_models[fold_index] = model
            return model

        result = cross_validate(
            _factory,
            sequence.X,
            sequence.y,
            folds,
            aux=sequence.fit_kwargs(),
        )
        diagnostics = [readout_diagnostics(fold_models[fold.fold]) for fold in result.folds]
        dataset = DatasetDescriptor(**descriptor)
        state.set_crossval(result, dataset, diagnostics, folding)
        duration = time.perf_counter() - start
        metrics.record_crossval(duration, result.eval_aggregate)
        logger.info("cross-validation complete: dataset=%s folds=%s duration=%.3fs eval_aggregate=%s", descriptor["dataset_id"], len(result.folds), duration, result.eval_aggregate)
        # The dataset is named by the line above; this one carries only model-resolved values.
        logger.info("cross-validation diagnostics: per_fold=%s", [diag.model_dump(exclude_none=True) for diag in diagnostics])
        return _to_response(result, dataset, diagnostics, folding)
    finally:
        state.crossval_lock.release()


@router.get("/v1/crossval/status", response_model=CrossValStatusResponse)
def crossval_status(state: Annotated[AppState, Depends(get_state)]) -> CrossValStatusResponse:
    """The most recent cross-validation result (persisted in-process), or ``idle`` if none has run."""
    state_name, result, dataset, diagnostics, folding = state.crossval_status()
    return CrossValStatusResponse(
        state=state_name,
        result=_to_response(result, dataset, diagnostics, folding) if result is not None and dataset is not None and folding is not None else None,
    )
