"""Settings for the juniper-recurrence service.

Subclasses :class:`juniper_service_core.SettingsBase` (which supplies
``service_name`` / ``host`` / ``port`` / ``log_level``) and reads the
``JUNIPER_RECURRENCE_`` environment namespace.

Four hardening choices, each a recorded ecosystem incident (plan §7 / §15, and
W1.14 of juniper-ml
``notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md``):

* **No ``env_file=``** — setting it is the pydantic-settings ``.env``-leak class
  (cascor #309 / canopy #325 / data #153). Isolation relies on ``env_prefix`` +
  ``extra="ignore"`` only.
* **Docker ``_FILE`` secret indirection** — ``api_keys`` and the outbound
  ``juniper_data_api_key`` resolve through :func:`juniper_service_core.get_secret`,
  which prefers ``<VAR>_FILE`` (a mounted path) over ``<VAR>`` (worker-secret
  incident precedent).
* **``api_keys`` accepts CSV or JSON-array** — :data:`NoDecode` keeps
  pydantic-settings from JSON-decoding the env value, so a plain secret-file
  payload (``"k1,k2"``) never raises the JSON-list ``ValidationError`` (cascor
  ``_parse_api_keys`` precedent / secrets.example incident).
* **A padded outbound key is refused, and no error echoes a value** — requests
  refuses a header value with leading whitespace or a CR / LF and quotes the value,
  so a padded ``JUNIPER_DATA_API_KEY`` reached every 502 body (F-S10).
  ``hide_input_in_errors`` keeps pydantic from appending ``input_value=…`` (a
  secret, for two of these fields) to any ``ValidationError``.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from juniper_service_core import SettingsBase, get_secret
from pydantic import AliasChoices, Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import NoDecode, PydanticBaseSettingsSource, SettingsConfigDict

__all__ = ["Settings"]


# ---------------------------------------------------------------------------------------------------
# Experiment YAML config layer (Wave 3.3 -- CLI experimentation plan SS5.1/SS5.2/SS5.6, juniper-ml
# notes/JUNIPER_2026-07-29_JUNIPER-ECOSYSTEM_CASCOR-RECURRENCE-CLI-TEST-VALIDATION-EXPERIMENTATION-PLAN.md)
# ---------------------------------------------------------------------------------------------------

_EXPERIMENT_CONFIG_ENV_VAR: str = "JUNIPER_RECURRENCE_CONFIG_FILE"
_EXPERIMENT_SCHEMA_VERSION_MAX: int = 1
# The SS5.4/SS5.5 top-level surface. Only ``service:`` is projected into Settings; the
# other blocks belong to the driver / launcher layers (plan SS6) and are ignored here.
_EXPERIMENT_TOP_LEVEL_BLOCKS: frozenset = frozenset({"schema_version", "experiment", "service", "dataset", "training", "train", "crossval", "predict", "runtime", "outputs"})
# SS5.6 rule 6 (SS5.5 comment): infrastructure is launcher-owned (CLI flags / process env)
# and rejected outright in experiment YAML.
_EXPERIMENT_SERVICE_FORBIDDEN_KEYS: frozenset = frozenset({"host", "port", "juniper_data_url"})
# The secret fields and the variable each resolves through ``get_secret`` (``<VAR>_FILE``, then
# ``<VAR>``). ``Settings._load_secrets_from_files`` fills a field from these only when no source
# set it, so the YAML source drops a secret key the operator set this way: otherwise a YAML value
# would shadow a mounted secret even though env outranks the YAML.
_SECRET_ENV_VARS: dict[str, str] = {"api_keys": "JUNIPER_RECURRENCE_API_KEYS", "juniper_data_api_key": "JUNIPER_DATA_API_KEY"}

_experiment_config_logger = logging.getLogger("juniper_recurrence.settings")

# The logging fields and the project-wide variable each also reads (LR-31's project environment layer).
_PROJECT_LOGGING_ENV_VARS: dict[str, str] = {"log_level": "JUNIPER_LOG_LEVEL", "log_format": "JUNIPER_LOG_FORMAT"}


def _project_logging_env() -> dict[str, str]:
    """A settings source: ``JUNIPER_LOG_LEVEL`` / ``JUNIPER_LOG_FORMAT``, for the fields that have a non-empty one."""
    return {field: value for field, name in _PROJECT_LOGGING_ENV_VARS.items() if (value := os.environ.get(name, "").strip())}


class ExperimentConfigError(ValueError):
    """Invalid experiment YAML for the ``service:`` projection -- fail loud BEFORE boot (SS5.6)."""


class ExperimentYamlSettingsSource(PydanticBaseSettingsSource):
    """Project ONLY the experiment YAML's ``service:`` block into Settings values (SS5.2).

    The stock ``YamlConfigSettingsSource`` reads the file's TOP-LEVEL mapping as field
    values, and an experiment YAML's top level is ``schema_version`` / ``experiment`` /
    ``service`` / ``dataset`` / ``train`` / ... -- none of which is a Settings field.
    With this model's ``extra="ignore"`` every key would be dropped silently: the stock
    source would no-op the whole layer. This source parses the file once, validates
    fail-loud (unknown top-level blocks, ``schema_version``, unknown or launcher-owned
    ``service:`` keys -- SS5.6 rules 1/2/6), and yields the ``service:`` keys. It sits BELOW
    env and the ``_FILE`` secrets and above the field defaults (the Overtoad's ruling of
    2026-12-26, juniper-ml logging requirements ruling C1 / LR-31; it reversed SS5.1's
    YAML-over-env order), so an exported ``JUNIPER_RECURRENCE_*`` variable wins over the
    same key here.
    """

    def __init__(self, settings_cls: type, yaml_file: str) -> None:
        super().__init__(settings_cls)
        self._yaml_file = yaml_file
        self._service_block = self._load_and_validate()

    def _load_and_validate(self) -> dict[str, Any]:
        try:
            raw = Path(self._yaml_file).read_text(encoding="utf-8")
        except OSError as exc:
            raise ExperimentConfigError(f"{_EXPERIMENT_CONFIG_ENV_VAR}={self._yaml_file!r} is unreadable: {exc}") from exc
        try:
            data = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise ExperimentConfigError(f"experiment config {self._yaml_file!r} is not valid YAML: {exc}") from exc
        if not isinstance(data, dict):
            raise ExperimentConfigError(f"experiment config {self._yaml_file!r} must be a YAML mapping, got {type(data).__name__}")

        unknown_blocks = sorted(set(data) - _EXPERIMENT_TOP_LEVEL_BLOCKS)
        if unknown_blocks:
            raise ExperimentConfigError(f"experiment config {self._yaml_file!r}: unknown top-level block(s) {', '.join(unknown_blocks)} (allowed: {', '.join(sorted(_EXPERIMENT_TOP_LEVEL_BLOCKS))})")

        version = data.get("schema_version")
        if not isinstance(version, int) or isinstance(version, bool) or not 1 <= version <= _EXPERIMENT_SCHEMA_VERSION_MAX:
            raise ExperimentConfigError(f"experiment config {self._yaml_file!r}: schema_version must be an integer in 1..{_EXPERIMENT_SCHEMA_VERSION_MAX}, got {version!r}")

        service = data.get("service") or {}
        if not isinstance(service, dict):
            raise ExperimentConfigError(f"experiment config {self._yaml_file!r}: service must be a mapping, got {type(service).__name__}")

        forbidden = sorted(set(service) & _EXPERIMENT_SERVICE_FORBIDDEN_KEYS)
        if forbidden:
            raise ExperimentConfigError(f"experiment config {self._yaml_file!r}: service key(s) {', '.join(forbidden)} rejected (SS5.6 rule 6) -- host/port/juniper_data_url are launcher-owned (CLI flags / process env), never experiment YAML")

        known_fields = set(self.settings_cls.model_fields)
        unknown = sorted(key for key in service if key not in known_fields)
        if unknown:
            raise ExperimentConfigError(f"experiment config {self._yaml_file!r}: unknown service key(s) {', '.join(unknown)} -- Settings is extra='ignore', so an unvalidated key would be dropped silently; fix the YAML (fields include e.g. log_level, log_format, metrics_enabled, rate_limit_enabled, default_d, default_theta, default_ridge)")

        # The log names neither the field nor its variable: both name a secret, and the
        # clear-text-logging scan treats a secret's name as the secret.
        shadowed = [field for field, var in _SECRET_ENV_VARS.items() if field in service and get_secret(var)]
        service = {key: value for key, value in service.items() if key not in shadowed}
        if shadowed:
            _experiment_config_logger.info("experiment config %s: %d secret service key(s) ignored -- the environment sets them, and a secret the operator set outranks the YAML", self._yaml_file, len(shadowed))
        if service:
            _experiment_config_logger.info("experiment config %s: projecting service keys %s (env > YAML > defaults)", self._yaml_file, sorted(service))
        return service

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        if field_name in self._service_block:
            return self._service_block[field_name], field_name, False
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._service_block)


class Settings(SettingsBase):
    """Runtime configuration for the juniper-recurrence app (env prefix ``JUNIPER_RECURRENCE_``)."""

    # hide_input_in_errors: a ValidationError's text would otherwise end with the offending
    # value -- the key itself, for ``api_keys`` / ``juniper_data_api_key`` -- and boot prints it.
    model_config = SettingsConfigDict(env_prefix="JUNIPER_RECURRENCE_", extra="ignore", hide_input_in_errors=True)

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings):
        """CLI/init > env (and ``_FILE`` secrets) > ``JUNIPER_LOG_*`` > YAML ``service:`` block > defaults.

        The Overtoad's ruling of 2026-12-26 (juniper-ml logging requirements ruling C1 /
        LR-31: environment variables outrank configuration files) reversed the Wave 3.3
        order, which put the YAML above env (CLI experimentation plan SS5.1, now amended).
        The YAML source is inserted only when ``JUNIPER_RECURRENCE_CONFIG_FILE`` is set,
        so the layer is inert for every existing env/compose deployment (plan risk R-4).
        (No ``.env`` tier here by design -- see the module docstring's env-file-leak note.)

        ``JUNIPER_LOG_LEVEL`` and ``JUNIPER_LOG_FORMAT``, the project-wide logging variables,
        sit where LR-31 puts them: below this service's own variables and above the YAML.
        """
        sources: list[Any] = [init_settings, env_settings, dotenv_settings, file_secret_settings, _project_logging_env]
        yaml_path = os.environ.get(_EXPERIMENT_CONFIG_ENV_VAR)
        if yaml_path:
            sources.append(ExperimentYamlSettingsSource(settings_cls, yaml_file=yaml_path))
        return tuple(sources)

    # --- service identity / bind (override SettingsBase defaults) ---------------------
    service_name: str = "juniper-recurrence"
    # Loopback by default, as juniper-cascor, juniper-canopy and juniper-data are. The
    # container image binds all interfaces because its Dockerfile sets
    # ``JUNIPER_RECURRENCE_HOST=0.0.0.0`` (design §6.8), and the deploy compose file sets
    # the same variable. Through 0.10.0 the bind-all was this default, so a ``serve`` on a
    # host listened on every interface, with authentication off unless
    # ``JUNIPER_RECURRENCE_REQUIRE_AUTH`` was set (audit finding SEC-F28).
    host: str = "127.0.0.1"
    port: int = 8210  # container port; deploy maps host 8211 -> ctr 8210 (design §6.8)

    # --- logging ----------------------------------------------------------------------
    # Both are unset by default, and ``logging_config.init_logging`` hands juniper-logging what
    # this object resolved: an init argument, ``JUNIPER_RECURRENCE_LOG_LEVEL`` / ``_LOG_FORMAT``,
    # ``JUNIPER_LOG_LEVEL`` / ``_LOG_FORMAT``, then the YAML ``service:`` block. Unset, juniper-logging's
    # defaults apply (INFO and text). ``SettingsBase``'s "INFO" default is overridden because a
    # default named here would be an explicit setting to juniper-logging.
    # ``log_level`` is any name in juniper-logging's table, in any case; ``log_format`` is "json"
    # (one object per record, for log shippers) or "text".
    log_level: str | None = None
    log_format: str | None = None

    # --- API-key auth + rate limiting -------------------------------------------------
    api_keys: Annotated[list[str] | None, NoDecode] = Field(default=None)
    # SEC-F01: the INTENDED auth posture, fed to enforce_auth_posture at boot.
    # False (default) = an unset/blank JUNIPER_RECURRENCE_API_KEYS only WARNs
    # (service runs open — bare/dev profile); True = boot REFUSES (CRITICAL +
    # AuthPostureError) when no real key is configured. Set
    # JUNIPER_RECURRENCE_REQUIRE_AUTH=true wherever secrets are provisioned
    # (the composed juniper-deploy stack).
    require_auth: bool = False
    rate_limit_enabled: bool = True
    rate_limit_requests_per_minute: int = 60

    # --- upstream juniper-data (outbound, consumed by the PR-2 data path) -------------
    juniper_data_url: str = Field(
        default="http://localhost:8100",
        validation_alias=AliasChoices("juniper_data_url", "JUNIPER_DATA_URL", "JUNIPER_RECURRENCE_JUNIPER_DATA_URL"),
    )
    juniper_data_api_key: str | None = Field(default=None)
    # F-S9 (juniper-ml notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md):
    # the data client was built with no timeout, so its 30 s default governed dataset creation --
    # the call that runs a cold equities_seq fetch -- and nothing could raise it, while the callers'
    # own budgets (canopy 300 s, the juniper-ml driver's) sat untouched. Env:
    # JUNIPER_RECURRENCE_JUNIPER_DATA_TIMEOUT_SECONDS (the env_prefix; deliberately no unprefixed
    # alias, so another service's timeout cannot leak in). The default is
    # juniper_recurrence.data.DEFAULT_JUNIPER_DATA_TIMEOUT_SECONDS, repeated as a literal because
    # data.py imports no settings; tests/test_data_timeout.py pins the two together.
    juniper_data_timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        description="Per-request timeout (seconds) the service's juniper-data client uses -- dataset creation (where a cold equities fetch happens), latest-version lookup and artifact download. Keep it below the callers' own timeouts so a slow fetch fails here, visibly, rather than after the caller has given up.",
    )

    # --- LMU hyperparameter defaults (consumed by the PR-2 training path) -------------
    default_d: int = 16
    default_theta: float | None = None
    # ``"gcv"`` since 0.7.0 (W5.8 (B) of the juniper-ml recurrence x equities plan; Overtoad ruling
    # 2026-10-18). A linear-readout request that omits ``ridge`` -- a bare ``/v1/train`` or
    # ``/v1/crossval``, canopy's registry seed, the ``train`` CLI without ``--ridge`` -- used to get
    # ``0.0``, the raw min-norm solve, which extrapolates on a drifting input: -2.1e4 aggregate r2 on
    # the W5.1 equities artifact. GCV on the train-fold-standardized block (juniper-recurrence-model
    # standardizes it for any non-zero ridge) abstains instead whenever the intercept-only fit beats
    # every grid point: the fit is that intercept-only model, which predicts the train mean, and the
    # response's ``diagnostics`` block says so (``null_model: true``, W5.10). An explicit ``ridge`` in
    # the request still wins; ``LMURegressor``'s own constructor default stays ``0.0``.
    default_ridge: float | Literal["gcv"] = "gcv"

    # --- model snapshots (design §4/§11.1) --------------------------------------------
    #
    # The service's FIRST persisted artifact -- until this, it wrote nothing to disk.
    #
    # In the container this path is a BIND MOUNT of the host's snapshot store, not a named
    # volume. juniper-deploy tried a named volume for cascor and RETIRED it: it mounted where
    # cascor never wrote, so it held nothing while real snapshots died with the container. The
    # bind mount has three properties a named volume does not -- it survives
    # ``docker compose down -v`` (a routine dev reflex), it is the same directory the host's
    # direct-CLI and systemd tiers use so a container-saved model restores from a host run, and
    # it sits inside the Juniper tree so the offline backup captures it.
    #
    # Retention is the ecosystem's, INHERITED not invented: §6.4 of
    # JUNIPER_2026-08-16_JUNIPER-ECOSYSTEM_SNAPSHOT-LIFECYCLE-MANAGEMENT-DESIGN.md was ratified
    # no-deletion (juniper-ml#1296), which also says do not build deletion tooling. Nothing here
    # prunes, ages out, or caps.
    snapshots_dir: Path = Field(
        default=Path("recurrence-snapshots"),
        description="Directory for LMU model snapshots (.npz). Relative paths resolve against the process CWD; the container binds the host's snapshot store here.",
    )

    # --- observability: Prometheus /metrics (IP-allowlist gated) ----------------------
    metrics_enabled: bool = True
    # Loopback-only by default (mirrors juniper-data); Docker / Compose deployments
    # extend this with the compose-network CIDR via JUNIPER_RECURRENCE_METRICS_TRUSTED_IPS,
    # e.g. '["127.0.0.1","::1","172.18.0.0/16"]'. MetricsAuthMiddleware does the gating.
    metrics_trusted_ips: list[str] = Field(default_factory=lambda: ["127.0.0.1", "::1"])

    # --- secret resolution (honor Docker ``_FILE`` indirection) -----------------------
    @model_validator(mode="before")
    @classmethod
    def _load_secrets_from_files(cls, data: Any) -> Any:
        """Populate ``api_keys`` / ``juniper_data_api_key`` from ``*_FILE`` secrets.

        ``get_secret`` checks ``<VAR>_FILE`` (a mounted path) before ``<VAR>`` so
        Docker / Compose secrets resolve without code change. The outbound
        juniper-data key reads the shared, unprefixed ``JUNIPER_DATA_API_KEY``
        (and ``JUNIPER_DATA_API_KEY_FILE``) — the cross-service convention used by
        cascor / canopy — falling back to the ``JUNIPER_RECURRENCE_``-prefixed form
        via the field's own env binding when set.
        """
        if isinstance(data, dict):
            for field, var in _SECRET_ENV_VARS.items():
                if not data.get(field):
                    secret = get_secret(var)
                    if secret:
                        data[field] = secret
        return data

    @field_validator("api_keys", mode="before")
    @classmethod
    def _parse_api_keys(cls, value: Any) -> list[str] | None:
        """Normalise ``api_keys`` to ``list[str] | None`` from CSV, JSON-array, or list.

        Accepts a plain secret-file string (``"k1,k2"`` or ``'["k1","k2"]'``) without
        the pydantic-settings JSON-list ``ValidationError``. Empty / whitespace-only
        input collapses to ``None`` (auth disabled / open access).
        """
        if value is None:
            return None
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if text.startswith("[") and text.endswith("]"):
                try:
                    parsed = json.loads(text)
                except (json.JSONDecodeError, ValueError):
                    parsed = None
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in text.split(",") if item.strip()]
        if isinstance(value, (list, tuple)):
            cleaned = [str(item).strip() for item in value if str(item).strip()]
            return cleaned or None
        return value

    @field_validator("log_level", "log_format")
    @classmethod
    def _validate_logging_setting(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Refuse a level or format juniper-logging does not know, at construction; an empty value is unset.

        An empty ``JUNIPER_RECURRENCE_LOG_LEVEL`` (a compose file passing ``${UNSET_VAR}``)
        therefore falls through to ``JUNIPER_LOG_LEVEL`` and then the default. It does not fall
        through to the YAML: pydantic has already let the empty variable outrank it.
        """
        if value is None or not value.strip():
            return None
        if info.field_name == "log_level":
            from juniper_logging import level_number

            level_number(value)
        elif value.strip().lower() not in ("text", "json"):
            raise ValueError(f"{value!r} is not one of text, json")
        return value

    @field_validator("juniper_data_api_key")
    @classmethod
    def _refuse_padded_data_api_key(cls, value: str | None) -> str | None:
        """Refuse an outbound juniper-data key with surrounding whitespace or a control character (W1.14 / F-S10).

        ``get_secret`` strips a ``JUNIPER_DATA_API_KEY_FILE`` secret, but the plain variable
        (or the prefixed ``JUNIPER_RECURRENCE_JUNIPER_DATA_API_KEY``) arrives as written. Sent
        as a header, a padded key is refused by requests, whose error quotes the value; the
        service relayed that text into its 502 body until W1.14. Refused here, at boot, instead
        of on every fetch. The message names the variables, never the value -- the inbound
        ``api_keys`` are stripped instead, because there a padded entry merely fails to match.
        """
        if value is None:
            return None
        if value != value.strip() or not value.isprintable():
            raise ValueError("the juniper-data API key (JUNIPER_DATA_API_KEY / JUNIPER_RECURRENCE_JUNIPER_DATA_API_KEY) has leading or trailing whitespace or a control character; correct the variable or its secret file (the value is not shown)")
        return value

    @field_validator("metrics_trusted_ips")
    @classmethod
    def _validate_metrics_trusted_ips(cls, value: list[str]) -> list[str]:
        """Reject unparseable IP / CIDR allowlist entries at construction.

        Mirrors juniper-data: a typo like ``172.18.0.0/164`` fails loudly here rather
        than silently never-matching at request time. ``MetricsAuthMiddleware`` applies
        the same parsing, so this is an early, friendlier echo of that check.
        """
        for entry in value:
            try:
                ipaddress.ip_network(entry, strict=False)
            except ValueError as exc:
                raise ValueError(f"invalid metrics_trusted_ips entry {entry!r}: {exc}") from exc
        return value

    def resolve_api_keys(self) -> list[str]:
        """The configured API keys as a plain list (empty ⇒ auth disabled / open access)."""
        return list(self.api_keys or [])
