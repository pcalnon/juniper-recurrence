"""Settings tests for the juniper-recurrence app (WS-4b PR-1, plan §7 / §12).

Asserts the env-prefix binding, the Docker ``_FILE`` secret indirection, the
``api_keys`` CSV / JSON / list normalisation (including the ``NoDecode`` env path),
the shared ``JUNIPER_DATA_URL`` alias, and — the recorded incident — that no local
``.env`` leaks into the settings (no ``env_file=`` is configured).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from juniper_recurrence.settings import Settings

# Ambient ``JUNIPER_*`` env vars are cleared by the autouse fixture in conftest.py,
# so every test below sees the documented defaults.


def test_defaults():
    settings = Settings()
    assert settings.service_name == "juniper-recurrence"
    assert settings.host == "127.0.0.1"
    assert settings.port == 8210
    assert settings.api_keys is None
    assert settings.resolve_api_keys() == []
    assert settings.rate_limit_enabled is True
    assert settings.rate_limit_requests_per_minute == 60
    assert settings.juniper_data_url == "http://localhost:8100"
    assert settings.juniper_data_api_key is None
    assert settings.default_d == 16
    assert settings.default_theta is None
    assert settings.default_ridge == "gcv"  # W5.8 (B), 0.7.0: a bare linear request gets GCV, which abstains (the intercept-only fit) when that fit beats every grid point
    assert settings.log_level is None  # unset: juniper-logging's default, INFO, applies
    assert settings.log_format is None  # unset: juniper-logging's default, text, applies


def test_default_ridge_accepts_gcv_and_a_float():
    """default_ridge is float | Literal['gcv'] (DP-3 P1); 'gcv' is the default since 0.7.0 (W5.8 (B)) and 0.0 opts back out."""
    assert Settings().default_ridge == "gcv"
    assert Settings(default_ridge=0.0).default_ridge == 0.0
    assert Settings(default_ridge=0.5).default_ridge == 0.5


def test_env_prefix_honored(monkeypatch):
    monkeypatch.setenv("JUNIPER_RECURRENCE_PORT", "8888")
    monkeypatch.setenv("JUNIPER_RECURRENCE_HOST", "192.0.2.10")
    monkeypatch.setenv("JUNIPER_RECURRENCE_RATE_LIMIT_REQUESTS_PER_MINUTE", "5")
    settings = Settings()
    assert settings.port == 8888
    assert settings.host == "192.0.2.10"
    assert settings.rate_limit_requests_per_minute == 5


def test_api_keys_programmatic_forms():
    assert Settings(api_keys="k1,k2").resolve_api_keys() == ["k1", "k2"]
    assert Settings(api_keys=" a , b ,c ").resolve_api_keys() == ["a", "b", "c"]
    assert Settings(api_keys='["x","y"]').resolve_api_keys() == ["x", "y"]
    assert Settings(api_keys=["p", "q"]).resolve_api_keys() == ["p", "q"]
    assert Settings(api_keys=None).resolve_api_keys() == []
    assert Settings(api_keys="   ").resolve_api_keys() == []
    assert Settings(api_keys=[]).resolve_api_keys() == []


def test_api_keys_bracketed_but_invalid_json_falls_back_to_csv():
    # A '[...]'-wrapped but non-JSON api_keys value degrades to a CSV split instead of raising
    # (settings.py:122-123): json.loads fails -> parsed=None -> the raw text is CSV-split. This is
    # the secret-file hardening (a malformed JSON-looking payload never raises a ValidationError).
    assert Settings(api_keys="[k1, k2]").resolve_api_keys() == ["[k1", "k2]"]


def test_api_keys_non_str_non_list_passthrough_rejected():
    # A non-str / non-list api_keys value passes through the field validator unchanged
    # (settings.py:130) and is then rejected by the field's list[str] | None type check.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(api_keys=123)


def test_api_keys_csv_env_var(monkeypatch):
    # NoDecode keeps pydantic-settings from JSON-decoding the env value, so a plain
    # CSV payload reaches the field validator instead of raising ValidationError.
    monkeypatch.setenv("JUNIPER_RECURRENCE_API_KEYS", "e1, e2 ,e3")
    assert Settings().resolve_api_keys() == ["e1", "e2", "e3"]


def test_api_keys_json_env_var(monkeypatch):
    monkeypatch.setenv("JUNIPER_RECURRENCE_API_KEYS", '["j1","j2"]')
    assert Settings().resolve_api_keys() == ["j1", "j2"]


def test_api_keys_file_indirection(tmp_path, monkeypatch):
    secret = tmp_path / "api_keys.txt"
    secret.write_text("file-key-1,file-key-2\n")
    monkeypatch.setenv("JUNIPER_RECURRENCE_API_KEYS_FILE", str(secret))
    settings = Settings()
    assert settings.resolve_api_keys() == ["file-key-1", "file-key-2"]


def test_juniper_data_api_key_file_indirection(tmp_path, monkeypatch):
    secret = tmp_path / "data_key.txt"
    secret.write_text("  outbound-key  \n")  # get_secret strips surrounding whitespace
    monkeypatch.setenv("JUNIPER_DATA_API_KEY_FILE", str(secret))
    settings = Settings()
    assert settings.juniper_data_api_key == "outbound-key"


def test_juniper_data_api_key_shared_env_var(monkeypatch):
    monkeypatch.setenv("JUNIPER_DATA_API_KEY", "shared-outbound")
    assert Settings().juniper_data_api_key == "shared-outbound"


# W1.14 / F-S10: requests refuses a padded key as a header and quotes it, and the service relayed
# that text in its 502 body. A padded key is refused at load instead -- and the refusal, like any
# ValidationError here, must not print the value (hide_input_in_errors).
_PADDED_DATA_KEYS = [" LEAKME-key", "LEAKME-key ", "LEAKME-key\n", "\tLEAKME-key", "LEAKME\r\nkey", "LEAKME\tkey"]


@pytest.mark.parametrize("variable", ["JUNIPER_DATA_API_KEY", "JUNIPER_RECURRENCE_JUNIPER_DATA_API_KEY"])
@pytest.mark.parametrize("padded", _PADDED_DATA_KEYS)
def test_padded_juniper_data_api_key_refused_at_load_without_echoing_it(monkeypatch, variable, padded):
    from pydantic import ValidationError

    monkeypatch.setenv(variable, padded)
    with pytest.raises(ValidationError) as excinfo:
        Settings()
    message = str(excinfo.value)
    assert "juniper_data_api_key" in message
    assert "JUNIPER_DATA_API_KEY" in message  # the remedy names the variable ...
    assert "LEAKME" not in message  # ... and never the value, not even as pydantic's input_value


@pytest.mark.parametrize("padded", ["   ", "\n", "LEAKME\x00key", "LEAKME\x1bkey"])
def test_whitespace_only_or_control_character_data_api_key_refused(padded):
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as excinfo:
        Settings(juniper_data_api_key=padded)
    assert "LEAKME" not in str(excinfo.value)


def test_validation_errors_never_echo_the_input():
    # hide_input_in_errors covers every field, so a mistyped secret-bearing value is never printed at boot.
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as excinfo:
        Settings(port="LEAKME-not-a-port")
    assert "port" in str(excinfo.value)
    assert "LEAKME" not in str(excinfo.value)


def test_juniper_data_url_shared_alias(monkeypatch):
    monkeypatch.setenv("JUNIPER_DATA_URL", "http://shared:8100")
    assert Settings().juniper_data_url == "http://shared:8100"


def test_juniper_data_url_prefixed_alias(monkeypatch):
    monkeypatch.setenv("JUNIPER_RECURRENCE_JUNIPER_DATA_URL", "http://prefixed:8100")
    assert Settings().juniper_data_url == "http://prefixed:8100"


def test_no_dotenv_leak(tmp_path, monkeypatch):
    # The recorded incident: a local .env must NOT leak into settings. We set no
    # env_file=, so a .env in the CWD is ignored and the default port stands.
    (tmp_path / ".env").write_text("JUNIPER_RECURRENCE_PORT=9999\n")
    monkeypatch.chdir(tmp_path)
    assert Settings().port == 8210


@pytest.mark.parametrize(("field", "value"), [("log_level", "WARN"), ("log_level", "LOUD"), ("log_format", "yaml")])
def test_unknown_log_level_or_format_is_refused_at_construction(field, value):
    """A name juniper-logging does not know stops startup; it is never read as INFO or text."""
    with pytest.raises(ValidationError) as raised:
        Settings(**{field: value})
    assert field in str(raised.value)


def test_log_level_and_format_take_any_case_from_the_environment(monkeypatch):
    monkeypatch.setenv("JUNIPER_RECURRENCE_LOG_LEVEL", "status")
    monkeypatch.setenv("JUNIPER_RECURRENCE_LOG_FORMAT", "JSON")
    settings = Settings()
    assert (settings.log_level, settings.log_format) == ("status", "JSON")


def test_project_logging_variables_rank_below_the_service_variables(monkeypatch):
    """JUNIPER_LOG_LEVEL / _LOG_FORMAT fill a field its own variable leaves unset, and lose to that variable."""
    monkeypatch.setenv("JUNIPER_LOG_LEVEL", "ERROR")
    monkeypatch.setenv("JUNIPER_LOG_FORMAT", "json")
    assert (Settings().log_level, Settings().log_format) == ("ERROR", "json")
    monkeypatch.setenv("JUNIPER_RECURRENCE_LOG_LEVEL", "DEBUG")
    assert (Settings().log_level, Settings().log_format) == ("DEBUG", "json")
    assert Settings(log_level="TRACE").log_level == "TRACE"


def test_an_empty_log_variable_is_unset(monkeypatch):
    """An empty variable (a compose file passing an unset host variable) is not an unknown level: the field is unset."""
    monkeypatch.setenv("JUNIPER_RECURRENCE_LOG_LEVEL", "")
    monkeypatch.setenv("JUNIPER_LOG_FORMAT", " ")
    settings = Settings()
    assert (settings.log_level, settings.log_format) == (None, None)
