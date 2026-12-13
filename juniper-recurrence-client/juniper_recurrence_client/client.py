"""REST API client for the juniper-recurrence service.

A lean ``requests``-based client wrapping the juniper-recurrence FastAPI app's REST surface
(train / predict / cross-validate / inspect / health), for consumers such as juniper-canopy's
recurrence backend adapter. Mirrors juniper-data-client's transport machinery: an idempotent-only
retry policy, ``X-API-Key`` auth with ``_FILE`` Docker-secret indirection, typed exceptions, the
optional ``on_request`` instrumentation hook, and best-effort ``X-Request-ID`` propagation.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Union
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from juniper_recurrence_client.constants import (
    API_KEY_ENV_VAR,
    API_KEY_FILE_ENV_VAR,
    API_KEY_HEADER_NAME,
    API_VERSION_PATH_SUFFIX,
    DEFAULT_BACKOFF_FACTOR,
    DEFAULT_BACKOFF_JITTER,
    DEFAULT_BASE_URL,
    DEFAULT_READY_POLL_INTERVAL,
    DEFAULT_READY_TIMEOUT,
    DEFAULT_RETRIES,
    DEFAULT_TIMEOUT,
    DEFAULT_URL_SCHEME_PREFIX,
    ENDPOINT_CROSSVAL,
    ENDPOINT_CROSSVAL_STATUS,
    ENDPOINT_DATASET,
    ENDPOINT_HEALTH,
    ENDPOINT_HEALTH_READY,
    ENDPOINT_MODEL,
    ENDPOINT_PREDICT,
    ENDPOINT_TRAIN,
    ENDPOINT_TRAINING_STATUS,
    HEALTH_READY_STATUS,
    HTTP_400_BAD_REQUEST,
    HTTP_404_NOT_FOUND,
    HTTP_409_CONFLICT,
    HTTP_422_UNPROCESSABLE_ENTITY,
    HTTP_POOL_CONNECTIONS,
    HTTP_POOL_MAXSIZE,
    RETRY_ALLOWED_METHODS,
    RETRYABLE_STATUS_CODES,
    URL_SCHEME_PREFIXES,
)
from juniper_recurrence_client.exceptions import (
    JuniperRecurrenceClientError,
    JuniperRecurrenceConfigurationError,
    JuniperRecurrenceConflictError,
    JuniperRecurrenceConnectionError,
    JuniperRecurrenceNotFoundError,
    JuniperRecurrenceTimeoutError,
    JuniperRecurrenceValidationError,
)

logger = logging.getLogger("juniper_recurrence_client.client")


def _resolve_api_key_from_env() -> Optional[str]:
    """Resolve the juniper-recurrence API key from the environment.

    Honors the Docker-secret ``JUNIPER_RECURRENCE_API_KEY_FILE`` indirection (a file whose
    stripped contents are the key) before the plain ``JUNIPER_RECURRENCE_API_KEY`` env var, so a
    consumer that mounts the key as a file and leaves ``api_key`` unset still authenticates.
    """
    file_path = os.environ.get(API_KEY_FILE_ENV_VAR)
    if file_path:
        try:
            content = Path(file_path).read_text(encoding="utf-8").strip()
        except OSError:
            content = ""
        if content:
            return content
    return os.environ.get(API_KEY_ENV_VAR)


#: Optional instrumentation hook, invoked once per HTTP call with
#: ``(method, url, status, duration_ms, error)``. ``error is None`` is the canonical success
#: signal (``status`` may be set even on the typed-error paths). Mirrors juniper-data-client so
#: canopy/cascor can pass the same Prometheus/structured-log closure they already use.
RequestHook = Callable[[str, str, Optional[int], float, Optional[BaseException]], None]


def _noop_request_hook(
    method: str,
    url: str,
    status: Optional[int],
    duration_ms: float,
    error: Optional[BaseException],
) -> None:
    """Default :data:`RequestHook` — does nothing (named so the default is a real callable)."""


def _render_error_detail(detail: Any) -> str:
    """Render a server ``detail`` payload as readable text for an error message.

    FastAPI answers a validation failure with a *list* of error objects, e.g.::

        [{"type": "missing", "loc": ["body", "seed"], "msg": "Field required"}]

    Interpolating that list into an f-string produced a Python repr -- valid
    text, but nothing a caller could parse and nothing a human could read at a
    glance. This renders the same content as ``body.seed: Field required``,
    while the untouched structure stays available on ``exc.detail``.

    Anything that is not a list of mappings is returned via ``str`` unchanged,
    so plain-string details and unexpected shapes both survive intact.

    Ported from ``juniper-data-client`` (juniper-data-client#158); see the note
    in :mod:`juniper_recurrence_client.exceptions` on why three separately
    released clients keep this aligned by convention rather than by tooling.
    """
    if not isinstance(detail, list):
        return str(detail)

    rendered: list[str] = []
    for item in detail:
        if not isinstance(item, dict):
            rendered.append(str(item))
            continue
        msg = item.get("msg", "")
        loc = item.get("loc")
        if isinstance(loc, (list, tuple)) and loc:
            location = ".".join(str(part) for part in loc)
            rendered.append(f"{location}: {msg}" if msg else location)
        else:
            rendered.append(str(msg) if msg else str(item))
    # An empty list is a degenerate but legal payload; ``str`` keeps it visible
    # rather than collapsing it to an empty message.
    return "; ".join(rendered) if rendered else str(detail)


def _dataset_ref(
    *,
    dataset_id: Optional[str],
    name: Optional[str],
    generator: Optional[str],
    params: Optional[dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    """Build the app's ``DatasetRef`` body from selection kwargs.

    Exactly one of ``dataset_id`` / ``name`` / ``generator`` is expected; the server validates
    that invariant and returns 422 otherwise.
    """
    ref: dict[str, Any] = {"split": split}
    if dataset_id is not None:
        ref["dataset_id"] = dataset_id
    if name is not None:
        ref["name"] = name
    if generator is not None:
        ref["generator"] = generator
    if params is not None:
        ref["params"] = params
    return ref


class JuniperRecurrenceClient:
    """Client for the juniper-recurrence REST API (train / predict / cross-validate / inspect).

    Automatic retry (idempotent methods only), connection pooling, and ``X-API-Key`` auth.

    Example:
        >>> client = JuniperRecurrenceClient("http://localhost:8211")
        >>> client.train(name="equities", d=16)
        >>> preds = client.predict(dataset_id="ds-1")
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: int = DEFAULT_TIMEOUT,
        retries: int = DEFAULT_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        api_key: Optional[str] = None,
        on_request: Optional[RequestHook] = None,
    ) -> None:
        """Initialize the client.

        Args:
            base_url: Base URL of the juniper-recurrence app (default ``http://localhost:8211``).
            timeout: Per-request timeout in seconds.
            retries: Retry attempts for transient failures on idempotent methods.
            backoff_factor: Exponential backoff factor for retries.
            api_key: API key for ``X-API-Key`` auth. If unset, resolved from
                ``JUNIPER_RECURRENCE_API_KEY`` (and its ``_FILE`` form).
            on_request: Optional instrumentation hook (see :data:`RequestHook`); defaults to a
                no-op. Hook exceptions are caught and logged so instrumentation never crashes a
                request path.
        """
        self.base_url = self._normalize_url(base_url)
        self.timeout = timeout
        self.retries = retries
        self.backoff_factor = backoff_factor
        self.session = self._create_session()
        self._on_request: RequestHook = on_request or _noop_request_hook

        resolved_api_key = api_key or _resolve_api_key_from_env()
        if resolved_api_key:
            self.session.headers[API_KEY_HEADER_NAME] = resolved_api_key

    def _normalize_url(self, url: str) -> str:
        """Normalize the base URL: ensure a scheme, drop a trailing slash and any ``/v1`` suffix.

        Raises :class:`JuniperRecurrenceConfigurationError` when ``base_url`` carries no host
        (an empty string, a bare scheme, or a userinfo-only authority like
        ``http://user:secret@``) — a misconfiguration that would otherwise normalize to
        a broken, hostless URL and fail opaquely on the first request.
        """
        url = url.strip()
        # Scheme matching is case-insensitive (RFC 3986 §3.1): a case-sensitive
        # startswith would re-prefix "HTTPS://host" into "http://HTTPS://host",
        # silently downgrading TLS and sending the API key to hostname "https".
        if not url.lower().startswith(URL_SCHEME_PREFIXES):
            url = f"{DEFAULT_URL_SCHEME_PREFIX}{url}"
        parsed = urlparse(url)
        # hostname, not netloc: netloc accepts a userinfo-only authority
        # ("user:secret@") as truthy while hostname is None for it.
        if not parsed.hostname:
            raise JuniperRecurrenceConfigurationError(f"base_url must include a host; got {url!r}")
        normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
        if normalized.endswith(API_VERSION_PATH_SUFFIX):
            normalized = normalized[: -len(API_VERSION_PATH_SUFFIX)]
        return normalized

    def _create_session(self) -> requests.Session:
        """Create a ``requests.Session`` with the idempotent-only retry policy + pooling."""
        session = requests.Session()
        retry_strategy = Retry(
            total=self.retries,
            backoff_factor=self.backoff_factor,
            # APD-ECO-002: decorrelate retry schedules across client instances.
            backoff_jitter=DEFAULT_BACKOFF_JITTER,
            status_forcelist=RETRYABLE_STATUS_CODES,
            allowed_methods=RETRY_ALLOWED_METHODS,
        )
        adapter = HTTPAdapter(
            max_retries=retry_strategy,
            pool_connections=HTTP_POOL_CONNECTIONS,
            pool_maxsize=HTTP_POOL_MAXSIZE,
        )
        for scheme in URL_SCHEME_PREFIXES:
            session.mount(scheme, adapter)
        return session

    def _request(self, method: str, endpoint: str, **kwargs: Any) -> requests.Response:  # noqa: C901
        """Make an HTTP request, mapping transport/HTTP errors to typed exceptions.

        Raises:
            JuniperRecurrenceConnectionError / JuniperRecurrenceTimeoutError: transport failures.
            JuniperRecurrenceNotFoundError (404), JuniperRecurrenceConflictError (409),
            JuniperRecurrenceValidationError (400/422), or JuniperRecurrenceClientError (other).
        """
        url = f"{self.base_url}{endpoint}"
        kwargs.setdefault("timeout", self.timeout)
        # The effective value, not ``self.timeout``: with a per-call override
        # (APD-RCLIENT-002) the two differ, and the timeout error must report
        # the number that actually governed the request.
        effective_timeout = kwargs["timeout"]

        # Best-effort X-Request-ID propagation via juniper-observability (no-op if absent or
        # unset); a caller-supplied X-Request-ID always wins.
        headers = dict(kwargs.get("headers") or {})
        if "X-Request-ID" not in headers:
            try:
                from juniper_observability import request_id_var  # noqa: PLC0415

                rid = request_id_var.get()
                if rid:
                    headers["X-Request-ID"] = rid
                    kwargs["headers"] = headers
            except (ImportError, LookupError):
                pass

        start = time.monotonic()
        response: Optional[requests.Response] = None
        outgoing_error: Optional[BaseException] = None
        try:
            try:
                response = self.session.request(method, url, **kwargs)
            except requests.exceptions.ConnectionError as e:
                outgoing_error = JuniperRecurrenceConnectionError(f"Failed to connect to juniper-recurrence at {self.base_url}: {e}")
                raise outgoing_error from e
            except requests.exceptions.Timeout as e:
                outgoing_error = JuniperRecurrenceTimeoutError(f"Request to {url} timed out after {effective_timeout}s: {e}")
                raise outgoing_error from e
            except requests.exceptions.RequestException as e:
                outgoing_error = JuniperRecurrenceClientError(f"Request failed: {e}")
                raise outgoing_error from e

            if response.ok:
                return response

            error_detail = response.text
            try:
                error_json = response.json()
                if "detail" in error_json:
                    error_detail = error_json["detail"]
            except (ValueError, KeyError):
                error_detail = response.text

            # APD-RCLIENT-001: ``error_detail`` is whatever the server sent -- a
            # str for most handlers, but a list[dict] for FastAPI's 422. It is
            # attached to the exception UNMODIFIED and rendered separately for
            # the human-readable message; interpolating the list directly
            # produced a Python repr no caller could parse, and which lost
            # nothing only because there was nowhere else for the structure to
            # go. Now there is: ``exc.detail``.
            rendered_detail = _render_error_detail(error_detail)

            # The context is passed explicitly at each site rather than unpacked
            # from a shared ``**kwargs`` dict: mypy infers such a dict as
            # ``dict[str, object]`` and cannot match it against the typed
            # keyword-only parameters, so the dict form silently gives up the
            # type checking on exactly the arguments being added here.
            if response.status_code == HTTP_404_NOT_FOUND:
                outgoing_error = JuniperRecurrenceNotFoundError(
                    f"Resource not found: {rendered_detail}",
                    status_code=response.status_code,
                    detail=error_detail,
                    response=response,
                )
                raise outgoing_error
            elif response.status_code == HTTP_409_CONFLICT:
                outgoing_error = JuniperRecurrenceConflictError(
                    f"Conflict: {rendered_detail}",
                    status_code=response.status_code,
                    detail=error_detail,
                    response=response,
                )
                raise outgoing_error
            elif response.status_code in (HTTP_400_BAD_REQUEST, HTTP_422_UNPROCESSABLE_ENTITY):
                # The status code is what separates these two; it rides on the
                # exception now, so a caller no longer has to substring-match.
                outgoing_error = JuniperRecurrenceValidationError(
                    f"Validation error ({response.status_code}): {rendered_detail}",
                    status_code=response.status_code,
                    detail=error_detail,
                    response=response,
                )
                raise outgoing_error
            else:
                outgoing_error = JuniperRecurrenceClientError(
                    f"Request failed ({response.status_code}): {rendered_detail}",
                    status_code=response.status_code,
                    detail=error_detail,
                    response=response,
                )
                raise outgoing_error
        finally:
            duration_ms = (time.monotonic() - start) * 1000.0
            status = response.status_code if response is not None else None
            try:
                self._on_request(method, url, status, duration_ms, outgoing_error)
            except Exception:  # noqa: BLE001 — instrumentation must not crash production paths
                logger.warning("on_request hook raised; suppressed to keep request path resilient", exc_info=True)

    @staticmethod
    def _parse_json(response: requests.Response) -> dict[str, Any]:
        """Parse a response body as a JSON object, surfacing a typed error on a malformed or non-object body.

        The declared ``dict[str, Any]`` is what makes the public methods' return
        annotations real rather than laundered ``Any`` (defect-register
        ``APD-RCLIENT-003``): every endpoint this client calls answers a JSON
        object, so a syntactically valid non-object body is a broken response and
        raises the typed error here instead of surfacing as a downstream
        ``AttributeError`` in the caller.
        """
        try:
            payload = response.json()
        except ValueError as e:
            preview = (response.text or "")[:200]
            raise JuniperRecurrenceClientError(f"Malformed JSON response from {response.url}: {e}: {preview!r}") from e
        if not isinstance(payload, dict):
            raise JuniperRecurrenceClientError(f"Expected a JSON object from {response.url}, got {type(payload).__name__}")
        return payload

    # ─── Training ─────────────────────────────────────────────────────────────

    def train(
        self,
        *,
        dataset_id: Optional[str] = None,
        name: Optional[str] = None,
        generator: Optional[str] = None,
        params: Optional[dict[str, Any]] = None,
        split: str = "train",
        d: Optional[int] = None,
        theta: Optional[float] = None,
        ridge: Optional[Union[float, Literal["gcv"]]] = None,
        readout: Optional[Literal["linear", "rff", "mlp"]] = None,
        rff_features: Optional[int] = None,
        rff_gamma: Optional[Union[float, Literal["median"]]] = None,
        mlp_hidden: Optional[int] = None,
        mlp_weight_decay: Optional[float] = None,
        mlp_lr: Optional[float] = None,
        mlp_max_epochs: Optional[int] = None,
        mlp_patience: Optional[int] = None,
        alignment: Optional[Literal["previous", "current"]] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """``POST /v1/train`` — synchronously fit the LMU regressor on a dataset split.

        Supply exactly one of ``dataset_id`` / ``name`` / ``generator``. Returns the
        ``TrainResponse``: ``final_metrics`` (scored on the training split itself, which
        ``metrics_scope: "in_sample"`` labels), ``n_epochs``, ``stopped_reason``, ``dataset``,
        the fit's ``operation_id``, and ``diagnostics`` -- what the readout resolved its
        hyperparameters to: the ``theta`` it used (the data-driven value when ``theta`` was
        omitted), ``ridge_mode`` / ``ridge_selected`` (the lambda chosen under ``ridge="gcv"``),
        the RFF ``gamma``, and the ``gcv_at_edge`` / ``null_model`` flags, where ``None`` means
        not determined, never false. ``metrics_scope`` and ``operation_id`` arrive with
        juniper-recurrence 0.6.0 and ``diagnostics`` with 0.7.0; the body is returned as served,
        so an older service simply omits them.
        Raises :class:`JuniperRecurrenceConflictError` (409) if a run is already in progress.

        ``alignment`` is the memory's input alignment (juniper-recurrence#247): ``"previous"`` holds
        each interval's starting observation, the drive of every release before 0.9.0, and
        ``"current"`` its ending observation. Omitted (the default), the key is not sent and the
        service's default, ``"previous"``, applies. juniper-recurrence 0.9.0 is the first service
        that reads it, and reports the alignment the fit used as ``diagnostics["alignment"]``. An
        older service drops a key its request model does not define, so the fit silently stays
        ``"previous"``: compare ``diagnostics["alignment"]`` (absent before 0.9.0) with what you asked for.

        ``timeout`` overrides the client-wide request timeout for this call alone —
        the fit runs inside the request, so a larger dataset legitimately needs more
        than the 30 s default (defect-register ``APD-RCLIENT-002``). ``None`` (the
        default) means the client-wide value, never "no timeout".
        """
        body: dict[str, Any] = {"dataset": _dataset_ref(dataset_id=dataset_id, name=name, generator=generator, params=params, split=split)}
        if d is not None:
            body["d"] = d
        if theta is not None:
            body["theta"] = theta
        if ridge is not None:
            body["ridge"] = ridge
        if readout is not None:
            body["readout"] = readout
        if rff_features is not None:
            body["rff_features"] = rff_features
        if rff_gamma is not None:
            body["rff_gamma"] = rff_gamma
        if mlp_hidden is not None:
            body["mlp_hidden"] = mlp_hidden
        if mlp_weight_decay is not None:
            body["mlp_weight_decay"] = mlp_weight_decay
        if mlp_lr is not None:
            body["mlp_lr"] = mlp_lr
        if mlp_max_epochs is not None:
            body["mlp_max_epochs"] = mlp_max_epochs
        if mlp_patience is not None:
            body["mlp_patience"] = mlp_patience
        if alignment is not None:
            body["alignment"] = alignment
        request_kwargs: dict[str, Any] = {"json": body}
        if timeout is not None:
            request_kwargs["timeout"] = timeout
        return self._parse_json(self._request("POST", ENDPOINT_TRAIN, **request_kwargs))

    def training_status(self) -> dict[str, Any]:
        """``GET /v1/training/status`` — current training state, metrics, and emitted events."""
        return self._parse_json(self._request("GET", ENDPOINT_TRAINING_STATUS))

    # ─── Prediction ───────────────────────────────────────────────────────────

    def predict(
        self,
        *,
        X: Optional[Any] = None,
        dt: Optional[Any] = None,
        target_dt: Optional[Any] = None,
        seq_lengths: Optional[Any] = None,
        dataset_id: Optional[str] = None,
        name: Optional[str] = None,
        generator: Optional[str] = None,
        params: Optional[dict[str, Any]] = None,
        split: str = "train",
    ) -> dict[str, Any]:
        """``POST /v1/predict`` — predictions from the trained model.

        Supply exactly one of inline ``X`` (optionally with ``dt`` / ``target_dt`` /
        ``seq_lengths``) or a dataset reference. Returns ``{"predictions": ..., "shape": ...}``.
        """
        body: dict[str, Any] = {}
        if X is not None:
            body["X"] = X
            if dt is not None:
                body["dt"] = dt
            if target_dt is not None:
                body["target_dt"] = target_dt
            if seq_lengths is not None:
                body["seq_lengths"] = seq_lengths
        if dataset_id is not None or name is not None or generator is not None:
            body["dataset"] = _dataset_ref(dataset_id=dataset_id, name=name, generator=generator, params=params, split=split)
        return self._parse_json(self._request("POST", ENDPOINT_PREDICT, json=body))

    # ─── Cross-validation ──────────────────────────────────────────────────────

    def crossval(
        self,
        *,
        n_folds: int,
        dataset_id: Optional[str] = None,
        name: Optional[str] = None,
        generator: Optional[str] = None,
        params: Optional[dict[str, Any]] = None,
        split: str = "train",
        scheme: str = "expanding",
        embargo: Optional[int] = None,
        min_train: Optional[int] = None,
        d: Optional[int] = None,
        theta: Optional[float] = None,
        ridge: Optional[Union[float, Literal["gcv"]]] = None,
        readout: Optional[Literal["linear", "rff", "mlp"]] = None,
        rff_features: Optional[int] = None,
        rff_gamma: Optional[Union[float, Literal["median"]]] = None,
        mlp_hidden: Optional[int] = None,
        mlp_weight_decay: Optional[float] = None,
        mlp_lr: Optional[float] = None,
        mlp_max_epochs: Optional[int] = None,
        mlp_patience: Optional[int] = None,
        alignment: Optional[Literal["previous", "current"]] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """``POST /v1/crossval`` — synchronous walk-forward cross-validation over the dataset.

        From juniper-recurrence 0.8.0 the folds are cut from the ``trainval`` pool (train | val, so
        the final ``test`` partition is never in a fold), and when the artifact carries
        ``ticker_code`` / ``window_end_date`` a panel's folds are cut on the global date per entity.
        An older service cut them from the ``full`` view: the artifact's own ``*_full`` arrays, or
        one rebuilt server-side from ``train | val | test``. Either way the ``split`` argument below
        is not used by this endpoint.

        ``embargo`` is the gap, in windows per entity, between a fold's train and eval windows.
        Omitted (the default), the service picks it: one look-back from 0.8.0, which keeps every
        eval window's history clear of every train window, and 0 before. An explicit value is
        honoured even below the look-back (0.8.0 logs a WARNING), so pass ``embargo=0`` only to
        reproduce an unembargoed run.

        Returns the ``CrossValResponse``: per-fold ``folds`` (each fold's ``train_metrics``,
        ``eval_metrics``, ``n_epochs`` and, from 0.7.0, its ``diagnostics`` -- that fold's resolved
        readout hyperparameters, as on :meth:`train`), ``eval_aggregate`` / ``eval_std``,
        ``dataset``, and from 0.8.0 ``folding`` -- how the folds were cut: ``lookback``, the
        resolved ``embargo``, ``embargo_days``, ``grouped`` / ``ordered``, ``n_entities``,
        ``n_folds`` and the train windows dropped by the label-availability rule and by
        ``embargo_days`` (``dropped_label_availability`` / ``dropped_embargo_days``).
        ``scheme`` is ``"expanding"`` or ``"rolling"``. Raises 409 if a CV run is already running.

        ``alignment`` is the memory's input alignment for every fold's model, as on :meth:`train`:
        omitted, it is not sent and the service's default, ``"previous"``, applies. From
        juniper-recurrence 0.9.0 each fold's ``diagnostics["alignment"]`` reports the one it used; an
        older service drops the key and fits ``"previous"``.

        ``timeout`` overrides the client-wide request timeout for this call alone —
        ``n_folds`` sequential fits run inside the request, multiplying the single-fit
        cost (defect-register ``APD-RCLIENT-002``). ``None`` (the default) means the
        client-wide value, never "no timeout".
        """
        body: dict[str, Any] = {
            "dataset": _dataset_ref(dataset_id=dataset_id, name=name, generator=generator, params=params, split=split),
            "n_folds": n_folds,
            "scheme": scheme,
        }
        if embargo is not None:
            body["embargo"] = embargo
        if min_train is not None:
            body["min_train"] = min_train
        if d is not None:
            body["d"] = d
        if theta is not None:
            body["theta"] = theta
        if ridge is not None:
            body["ridge"] = ridge
        if readout is not None:
            body["readout"] = readout
        if rff_features is not None:
            body["rff_features"] = rff_features
        if rff_gamma is not None:
            body["rff_gamma"] = rff_gamma
        if mlp_hidden is not None:
            body["mlp_hidden"] = mlp_hidden
        if mlp_weight_decay is not None:
            body["mlp_weight_decay"] = mlp_weight_decay
        if mlp_lr is not None:
            body["mlp_lr"] = mlp_lr
        if mlp_max_epochs is not None:
            body["mlp_max_epochs"] = mlp_max_epochs
        if mlp_patience is not None:
            body["mlp_patience"] = mlp_patience
        if alignment is not None:
            body["alignment"] = alignment
        request_kwargs: dict[str, Any] = {"json": body}
        if timeout is not None:
            request_kwargs["timeout"] = timeout
        return self._parse_json(self._request("POST", ENDPOINT_CROSSVAL, **request_kwargs))

    def crossval_status(self) -> dict[str, Any]:
        """``GET /v1/crossval/status`` — the most recent cross-validation result, if any."""
        return self._parse_json(self._request("GET", ENDPOINT_CROSSVAL_STATUS))

    # ─── Inspection ────────────────────────────────────────────────────────────

    def get_model(self) -> dict[str, Any]:
        """``GET /v1/model`` — the trained model's topology + metrics (409 if none trained)."""
        return self._parse_json(self._request("GET", ENDPOINT_MODEL))

    def get_dataset(self) -> dict[str, Any]:
        """``GET /v1/dataset`` — descriptor of the split the model was trained on (409 if none)."""
        return self._parse_json(self._request("GET", ENDPOINT_DATASET))

    # ─── Health / Readiness ────────────────────────────────────────────────────

    def health_check(self) -> dict[str, Any]:
        """``GET /v1/health`` — liveness."""
        return self._parse_json(self._request("GET", ENDPOINT_HEALTH))

    def is_ready(self) -> bool:
        """``GET /v1/health/ready`` — ``True`` iff the service reports ready."""
        try:
            payload = self._parse_json(self._request("GET", ENDPOINT_HEALTH_READY))
        except JuniperRecurrenceClientError:
            return False
        return payload.get("status") == HEALTH_READY_STATUS

    def wait_for_ready(self, timeout: float = DEFAULT_READY_TIMEOUT, poll_interval: float = DEFAULT_READY_POLL_INTERVAL) -> bool:
        """Poll ``/v1/health/ready`` until ready or ``timeout`` seconds elapse."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.is_ready():
                return True
            time.sleep(poll_interval)
        return self.is_ready()

    # ─── Lifecycle ─────────────────────────────────────────────────────────────

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self.session.close()

    def __enter__(self) -> "JuniperRecurrenceClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
