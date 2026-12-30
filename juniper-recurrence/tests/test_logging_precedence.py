"""LR-33: the layers that reach juniper-recurrence's logging decide its level in LR-31's order, in the source tree and the built wheel.

PR 3.3 of juniper-ml's logging plan (``notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md``).
The app's lifespan calls ``logging_config.init_logging``, which runs on juniper-logging. Five of LR-31's eight layers
have a route into it:

- object: ``Settings(log_level=...)``;
- application environment: ``JUNIPER_RECURRENCE_LOG_LEVEL``;
- project environment: ``JUNIPER_LOG_LEVEL``;
- application config: ``service.log_level`` in the experiment YAML that ``JUNIPER_RECURRENCE_CONFIG_FILE`` names;
- project constant: juniper-logging's own default, which ``juniper_logging.configure`` holds as a literal, so the
  child replaces the value it hands its resolver.

juniper-recurrence has no logger class, no project-wide config file and no level constant of its own, so those three
layers have no route and are not applied.

The cases are ``juniper_logging.testing.precedence_cases`` cut down to the five layers, plus both orders of the two
pairs that become adjacent once the others are gone. Each case sets its layers, runs the app's real lifespan in
12-factor mode, emits one INFO record from a ``juniper_recurrence`` logger through the installed handlers, and checks
that it reaches stdout exactly when the deciding layer's value is INFO.

One child process runs every case, importing ``juniper_recurrence`` afresh for each. By default the child imports this
source tree. With ``JUNIPER_RECURRENCE_TEST_WHEEL=1`` it imports whatever is installed, and the test requires that to
be site-packages: CI's build job runs this file that way against the wheel it built (LR-73).
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 - runs this interpreter on a fixed script
import sys
import sysconfig
from pathlib import Path

import pytest
from juniper_logging import LAYERS, LEVELS
from juniper_logging.testing import PrecedenceCase, precedence_cases

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_WHEEL = os.environ.get("JUNIPER_RECURRENCE_TEST_WHEEL") == "1"
ROUTED = ("object", "app_env", "project_env", "app_config", "project_constant")


def _cases() -> list[PrecedenceCase]:
    cases = [case for case in precedence_cases() if any(layer in ROUTED for layer in case.settings)]
    listed = {frozenset(layer for layer in case.settings if layer in ROUTED) for case in cases}
    for upper, lower in zip(ROUTED, ROUTED[1:], strict=False):
        if frozenset({upper, lower}) not in listed:
            for winner, loser in (("INFO", "ERROR"), ("ERROR", "INFO")):
                cases.append(PrecedenceCase(f"recurrence-{upper}-over-{lower}-{winner}", {upper: winner, lower: loser}, upper, winner))
    return cases


def _deciding_value(case: PrecedenceCase) -> str:
    """The value of the highest layer the case sets among those with a route into juniper-recurrence."""
    return next(case.settings[layer] for layer in LAYERS if layer in ROUTED and layer in case.settings)


CASES = _cases()

# Shared by both children. The log directory is under the test's tmp_path, which a CI runner puts under the system
# temp directory, and juniper-logging refuses a directory there. Lift that one refusal, as its own tests do; the
# interpreter's prefix stays refused.
_PRELUDE = r"""
import asyncio, contextlib, importlib, io, json, logging, os, sys
from pathlib import Path
import juniper_logging

importlib.import_module("juniper_logging.sinks")._forbidden_roots = lambda: [Path(sys.prefix).resolve()]


def fresh_app(**settings):
    for name in [m for m in sys.modules if m == "juniper_recurrence" or m.startswith("juniper_recurrence.")]:
        del sys.modules[name]
    app_module = importlib.import_module("juniper_recurrence.app")
    Settings = importlib.import_module("juniper_recurrence.settings").Settings
    return app_module, app_module.build_app(Settings(api_keys=None, metrics_enabled=False, **settings))


def run_lifespan(app, inside):
    async def run():
        async with app.router.lifespan_context(app):
            inside()

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        asyncio.run(run())
    return buf.getvalue()
"""

_TABLE_CHILD = (
    _PRELUDE
    + r"""
jl_configure = importlib.import_module("juniper_logging.configure")
real_resolve = jl_configure.resolve
ENV = {"app_env": "JUNIPER_RECURRENCE_LOG_LEVEL", "project_env": "JUNIPER_LOG_LEVEL"}
yaml_file = Path(os.environ["LR33_WORK"]) / "experiment.yaml"
results, origin = {}, None
for case in json.loads(sys.argv[1]):
    settings = case["settings"]
    for name in (*ENV.values(), "JUNIPER_RECURRENCE_CONFIG_FILE"):
        os.environ.pop(name, None)
    for layer, name in ENV.items():
        if layer in settings:
            os.environ[name] = settings[layer]
    if "app_config" in settings:
        yaml_file.write_text("schema_version: 1\nservice:\n  log_level: " + settings["app_config"] + "\n", encoding="utf-8")
        os.environ["JUNIPER_RECURRENCE_CONFIG_FILE"] = str(yaml_file)

    def resolve(param, _settings=settings, **kwargs):
        if param == "level":
            kwargs["project_constant"] = _settings.get("project_constant")
        return real_resolve(param, **kwargs)

    jl_configure.resolve = resolve
    app_module, app = fresh_app(**({"log_level": settings["object"]} if "object" in settings else {}))
    origin = app_module.__file__
    out = run_lifespan(app, lambda: logging.getLogger("juniper_recurrence.routers.training").info("lr33-marker"))
    results[case["id"]] = "lr33-marker" in out
print("RESULT " + json.dumps({"juniper_recurrence": origin, "juniper_logging": juniper_logging.__file__, "results": results}))
"""
)

_PROBE_CHILD = (
    _PRELUDE
    + r"""
probe = json.loads(sys.argv[1])
if probe["without_observability"]:
    sys.modules["juniper_observability"] = None
levels = {}
for name in probe["levels"]:
    os.environ["JUNIPER_RECURRENCE_LOG_LEVEL"] = name
    _, app = fresh_app()
    run_lifespan(app, lambda: levels.__setitem__(name, logging.getLogger().level))
os.environ.pop("JUNIPER_RECURRENCE_LOG_LEVEL", None)
app_module, app = fresh_app()
out = run_lifespan(app, lambda: logging.getLogger("juniper_recurrence.routers.training").info("probe-marker first line\nsecond line"))
log_dir = Path(os.environ["JUNIPER_RECURRENCE_LOG_DIR"])
files = {path.name: path.read_text(encoding="utf-8") for path in sorted(log_dir.glob("*"))} if log_dir.is_dir() else {}
print("RESULT " + json.dumps({"juniper_recurrence": app_module.__file__, "pid": os.getpid(), "levels": levels, "stdout": out, "files": files}))
"""
)


def _run_child(script: str, payload: object, tmp_path: Path, **variables: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("JUNIPER_") and k != "PYTHONPATH"}
    env.update({"JUNIPER_RECURRENCE_LOG_MODE": "12factor", "JUNIPER_RECURRENCE_LOG_DIR": str(tmp_path / "logs"), "LR33_WORK": str(tmp_path)})
    env.update(variables)
    if not _WHEEL:
        env["PYTHONPATH"] = str(_PACKAGE_ROOT)
    proc = subprocess.run([sys.executable, "-c", script, json.dumps(payload)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600, check=False)  # nosec B603 - fixed argv, this interpreter
    assert proc.returncode == 0, proc.stderr[-3000:]
    result = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith("RESULT "))[len("RESULT ") :])
    expected_root = Path(sysconfig.get_paths()["purelib"]).resolve() if _WHEEL else _PACKAGE_ROOT
    assert Path(result["juniper_recurrence"]).resolve().is_relative_to(expected_root), f"juniper_recurrence imported from {result['juniper_recurrence']}, expected under {expected_root}"
    return result


def _run_cases(tmp_path: Path) -> dict[str, bool]:
    payload = [{"id": case.id, "settings": {layer: value for layer, value in case.settings.items() if layer in ROUTED}} for case in CASES]
    result = _run_child(_TABLE_CHILD, payload, tmp_path)
    sys.stdout.write(f"imported: {result['juniper_recurrence']} with {result['juniper_logging']}\n")
    return result["results"]


@pytest.fixture(scope="module")
def emitted(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bool]:
    return _run_cases(tmp_path_factory.mktemp("lr33"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_the_higher_layer_decides(emitted: dict[str, bool], case: PrecedenceCase) -> None:
    assert emitted[case.id] is (_deciding_value(case) == "INFO"), f"{case.id}: {dict(case.settings)}; of the routed layers {ROUTED}, the highest one set should decide"


def test_the_table_sets_each_adjacent_routed_pair_both_ways() -> None:
    for upper, lower in zip(ROUTED, ROUTED[1:], strict=False):
        orders = {(case.settings[upper], case.settings[lower]) for case in CASES if {layer for layer in case.settings if layer in ROUTED} == {upper, lower}}
        assert orders == {("INFO", "ERROR"), ("ERROR", "INFO")}, f"{upper} over {lower}: {orders}"
    assert {layer for case in precedence_cases() for layer in case.settings} == set(LAYERS)


@pytest.mark.parametrize("without_observability", [False, True], ids=["observability", "no-observability"])
def test_every_table_level_is_accepted(tmp_path: Path, without_observability: bool) -> None:
    """LR-10: each name in juniper-logging's table, given as JUNIPER_RECURRENCE_LOG_LEVEL, becomes the root logger's level."""
    result = _run_child(_PROBE_CHILD, {"levels": [name.lower() for name in LEVELS], "without_observability": without_observability}, tmp_path)
    assert result["levels"] == {name.lower(): number for name, number in LEVELS.items()}


@pytest.mark.parametrize("without_observability", [False, True], ids=["observability", "no-observability"])
def test_12factor_mode_writes_one_line_per_record_to_stdout_and_no_file(tmp_path: Path, without_observability: bool) -> None:
    """LR-02: every record is one stdout line, and no log file is opened."""
    result = _run_child(_PROBE_CHILD, {"levels": [], "without_observability": without_observability}, tmp_path, JUNIPER_RECURRENCE_LOG_MODE="12factor")
    lines = [line for line in result["stdout"].splitlines() if "probe-marker" in line]
    assert len(lines) == 1 and "second line" in lines[0], result["stdout"]
    assert "logging: mode=12factor" in result["stdout"]
    assert result["files"] == {}


@pytest.mark.parametrize("without_observability", [False, True], ids=["observability", "no-observability"])
def test_custom_mode_writes_the_process_file_and_the_console(tmp_path: Path, without_observability: bool) -> None:
    """LR-01: JUNIPER_RECURRENCE_LOG_MODE=custom, with no code change, writes this process's own file in the directory given."""
    result = _run_child(_PROBE_CHILD, {"levels": [], "without_observability": without_observability}, tmp_path, JUNIPER_RECURRENCE_LOG_MODE="custom")
    name = f"recurrence.{result['pid']}.log"
    assert name in result["files"], sorted(result["files"])
    assert "probe-marker first line" in result["files"][name]
    assert "probe-marker first line" in result["stdout"]


@pytest.mark.parametrize(("without_observability", "has_request_id"), [(False, True), (True, False)], ids=["observability", "no-observability"])
def test_json_format_names_the_service(tmp_path: Path, without_observability: bool, has_request_id: bool) -> None:
    """JUNIPER_RECURRENCE_LOG_FORMAT=json writes one object per record; request_id comes with the [observability] extra."""
    result = _run_child(_PROBE_CHILD, {"levels": [], "without_observability": without_observability}, tmp_path, JUNIPER_RECURRENCE_LOG_FORMAT="json")
    record = next(json.loads(line) for line in result["stdout"].splitlines() if "probe-marker" in line)
    assert (record["level"], record["logger"]) == ("INFO", "juniper_recurrence.routers.training")
    assert record["service"] == ("juniper-recurrence" if has_request_id else "recurrence")
    assert ("request_id" in record) is has_request_id


if __name__ == "__main__":
    # CI's build job runs this file as a script against the wheel it built, with JUNIPER_RECURRENCE_TEST_WHEEL=1.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        results = _run_cases(Path(tmp))
    test_the_table_sets_each_adjacent_routed_pair_both_ways()
    failures = [case.id for case in CASES if results[case.id] is not (_deciding_value(case) == "INFO")]
    if failures:
        raise SystemExit(f"FAIL: {failures}")
    sys.stdout.write(f"PASS {len(CASES)} precedence cases\n")
