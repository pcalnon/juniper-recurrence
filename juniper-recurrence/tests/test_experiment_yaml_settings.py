"""Tests for the experiment YAML config layer (Wave 3.3 -- CLI experimentation plan SS5.1/SS5.2/SS5.6).

``ExperimentYamlSettingsSource`` projects ONLY the experiment YAML's ``service:`` block
into ``Settings`` below env (init > env and ``_FILE`` secrets > YAML > defaults: the Overtoad's
2026-12-26 ruling, which reversed SS5.1's YAML-over-env order), validating fail-loud: unknown
top-level blocks, ``schema_version``, unknown ``service:`` keys (the model is
``extra="ignore"``, so silent dropping must be impossible), and the launcher-owned
infra keys ``host``/``port``/``juniper_data_url`` (SS5.6 rule 6). The layer is inert
when ``JUNIPER_RECURRENCE_CONFIG_FILE`` is unset, init-kwargs still beat the YAML, and
the ``--config`` CLI flag threads the env var before settings load.
"""

from __future__ import annotations

import pytest

from juniper_recurrence.settings import ExperimentConfigError, Settings

_BASE_YAML = """
schema_version: 1
experiment:
  name: layer-test
  seed: 1
service:
  log_level: DEBUG
  log_format: json
  rate_limit_enabled: false
  default_d: 32
dataset:
  generator: irregular_sine
  split: train
  params:
    seed: 1
train:
  d: 8
  readout: linear
crossval:
  enabled: false
predict:
  enabled: false
outputs:
  plots: []
"""


def _write_yaml(tmp_path, body):
    path = tmp_path / "experiment.yaml"
    path.write_text(body, encoding="utf-8")
    return path


class TestExperimentYamlLayer:
    """Precedence (init > env > YAML > defaults) + inertness."""

    def test_inert_without_env_var(self, monkeypatch):
        monkeypatch.delenv("JUNIPER_RECURRENCE_CONFIG_FILE", raising=False)
        monkeypatch.setenv("JUNIPER_RECURRENCE_LOG_LEVEL", "WARNING")
        assert Settings().log_level == "WARNING"

    # Each field takes a different value from each layer (default, YAML, env, init), so every
    # adjacent pair is told apart: init over env, env over YAML, YAML over the default.
    _LAYERS = {
        # field: (default, YAML value, env value as written, env value parsed, init value)
        "log_level": ("INFO", "DEBUG", "ERROR", "ERROR", "WARNING"),
        "rate_limit_enabled": (True, False, "true", True, False),
        "default_d": (16, 32, "48", 48, 64),
    }

    @pytest.mark.parametrize("field", sorted(_LAYERS))
    @pytest.mark.parametrize("winner", ["init over env", "env over yaml", "yaml over default"])
    def test_precedence_init_env_yaml_default(self, tmp_path, monkeypatch, field, winner):
        default, yaml_value, env_raw, env_value, init_value = self._LAYERS[field]
        path = _write_yaml(tmp_path, f"schema_version: 1\nservice:\n  {field}: {str(yaml_value).lower() if isinstance(yaml_value, bool) else yaml_value}\n")
        monkeypatch.setenv("JUNIPER_RECURRENCE_CONFIG_FILE", str(path))
        assert Settings.model_fields[field].default == default
        if winner == "yaml over default":
            assert getattr(Settings(), field) == yaml_value
            return
        monkeypatch.setenv(f"JUNIPER_RECURRENCE_{field.upper()}", env_raw)
        if winner == "env over yaml":
            assert getattr(Settings(), field) == env_value
        else:
            assert getattr(Settings(**{field: init_value}), field) == init_value

    def test_env_still_wins_for_unprojected_fields(self, tmp_path, monkeypatch):
        path = _write_yaml(tmp_path, _BASE_YAML)
        monkeypatch.setenv("JUNIPER_RECURRENCE_CONFIG_FILE", str(path))
        monkeypatch.setenv("JUNIPER_RECURRENCE_METRICS_ENABLED", "false")
        settings = Settings()
        assert settings.metrics_enabled is False
        assert settings.log_level == "DEBUG"

    def test_non_service_blocks_are_ignored_by_settings(self, tmp_path, monkeypatch):
        path = _write_yaml(tmp_path, _BASE_YAML)
        monkeypatch.setenv("JUNIPER_RECURRENCE_CONFIG_FILE", str(path))
        settings = Settings()
        assert settings.port == 8210
        assert settings.default_theta is None


class TestExperimentYamlSecrets:
    """A secret the environment sets outranks the YAML, in its ``_FILE`` form too."""

    _YAML = "schema_version: 1\nservice:\n  api_keys: yaml-key\n  juniper_data_api_key: yaml-data-key\n"

    def test_yaml_secrets_apply_when_the_environment_sets_none(self, tmp_path, monkeypatch):
        monkeypatch.setenv("JUNIPER_RECURRENCE_CONFIG_FILE", str(_write_yaml(tmp_path, self._YAML)))
        settings = Settings()
        assert settings.api_keys == ["yaml-key"]
        assert settings.juniper_data_api_key == "yaml-data-key"

    def test_file_secrets_beat_the_yaml(self, tmp_path, monkeypatch):
        monkeypatch.setenv("JUNIPER_RECURRENCE_CONFIG_FILE", str(_write_yaml(tmp_path, self._YAML)))
        (tmp_path / "keys").write_text("file-key\n", encoding="utf-8")
        (tmp_path / "data-key").write_text("file-data-key\n", encoding="utf-8")
        monkeypatch.setenv("JUNIPER_RECURRENCE_API_KEYS_FILE", str(tmp_path / "keys"))
        monkeypatch.setenv("JUNIPER_DATA_API_KEY_FILE", str(tmp_path / "data-key"))
        settings = Settings()
        assert settings.api_keys == ["file-key"]
        assert settings.juniper_data_api_key == "file-data-key"

    def test_plain_secret_variables_beat_the_yaml(self, tmp_path, monkeypatch):
        monkeypatch.setenv("JUNIPER_RECURRENCE_CONFIG_FILE", str(_write_yaml(tmp_path, self._YAML)))
        monkeypatch.setenv("JUNIPER_RECURRENCE_API_KEYS", "env-key")
        monkeypatch.setenv("JUNIPER_DATA_API_KEY", "env-data-key")
        settings = Settings()
        assert settings.api_keys == ["env-key"]
        assert settings.juniper_data_api_key == "env-data-key"


class TestExperimentYamlValidation:
    """SS5.6 rules 1/2/6 -- fail loud before boot."""

    def _expect_error(self, tmp_path, monkeypatch, body, match):
        path = _write_yaml(tmp_path, body)
        monkeypatch.setenv("JUNIPER_RECURRENCE_CONFIG_FILE", str(path))
        with pytest.raises(ExperimentConfigError, match=match):
            Settings()

    @pytest.mark.parametrize("key", ["host", "port", "juniper_data_url"])
    def test_launcher_owned_service_keys_rejected(self, tmp_path, monkeypatch, key):
        body = f"schema_version: 1\nservice:\n  {key}: anything\n"
        self._expect_error(tmp_path, monkeypatch, body, match="rule 6")

    def test_unknown_service_key_rejected(self, tmp_path, monkeypatch):
        body = "schema_version: 1\nservice:\n  default_dd: 8\n"
        self._expect_error(tmp_path, monkeypatch, body, match="default_dd")

    def test_unknown_top_level_block_rejected(self, tmp_path, monkeypatch):
        body = "schema_version: 1\nsurprise: {}\nservice:\n  log_level: DEBUG\n"
        self._expect_error(tmp_path, monkeypatch, body, match="surprise")

    def test_schema_version_required(self, tmp_path, monkeypatch):
        self._expect_error(tmp_path, monkeypatch, "service:\n  log_level: DEBUG\n", match="schema_version")

    def test_future_schema_version_rejected(self, tmp_path, monkeypatch):
        self._expect_error(tmp_path, monkeypatch, "schema_version: 99\nservice: {}\n", match="schema_version")

    def test_missing_file_fails_loud(self, tmp_path, monkeypatch):
        monkeypatch.setenv("JUNIPER_RECURRENCE_CONFIG_FILE", str(tmp_path / "nope.yaml"))
        with pytest.raises(ExperimentConfigError, match="unreadable"):
            Settings()

    def test_non_mapping_yaml_rejected(self, tmp_path, monkeypatch):
        self._expect_error(tmp_path, monkeypatch, "- a\n- list\n", match="mapping")


class TestConfigCliFlag:
    """The ``--config`` flag threads the env var before either handler builds Settings()."""

    def test_serve_config_flag_sets_env_var(self, tmp_path, monkeypatch):
        from unittest import mock

        from juniper_recurrence import main as main_mod

        path = _write_yaml(tmp_path, _BASE_YAML)
        monkeypatch.delenv("JUNIPER_RECURRENCE_CONFIG_FILE", raising=False)
        captured = {}

        def fake_serve(args):
            import os

            captured["env"] = os.environ.get("JUNIPER_RECURRENCE_CONFIG_FILE")
            return 0

        with mock.patch.object(main_mod, "_serve", side_effect=fake_serve):
            rc = main_mod.main(["serve", "--config", str(path)])
        assert rc == 0
        assert captured["env"] == str(path)

    def test_train_config_flag_sets_env_var(self, tmp_path, monkeypatch):
        from unittest import mock

        from juniper_recurrence import main as main_mod

        path = _write_yaml(tmp_path, _BASE_YAML)
        monkeypatch.delenv("JUNIPER_RECURRENCE_CONFIG_FILE", raising=False)
        captured = {}

        def fake_train(args):
            import os

            captured["env"] = os.environ.get("JUNIPER_RECURRENCE_CONFIG_FILE")
            return 0

        with mock.patch.object(main_mod, "_train", side_effect=fake_train):
            rc = main_mod.main(["train", "--generator", "irregular_sine", "--config", str(path)])
        assert rc == 0
        assert captured["env"] == str(path)
