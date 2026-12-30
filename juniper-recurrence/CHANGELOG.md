# Changelog

All notable changes to `juniper-recurrence` (the application package) are documented
here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The model package (`juniper-recurrence-model`) maintains its own changelog under
`juniper-recurrence-model/CHANGELOG.md`.

## [Unreleased]

## [0.11.0] - 2026-12-30

### Changed

- **Logging runs on juniper-logging** (PR 3.3 of juniper-ml's logging plan,
  `notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md`; LR-01, LR-02, LR-10).
  - **Two modes**, chosen by `JUNIPER_RECURRENCE_LOG_MODE` or `JUNIPER_LOG_MODE`. `12factor` writes every record as
    one line to **stdout** and opens no file. `custom` writes the process's own file, `recurrence.<pid>.log`, under
    `JUNIPER_RECURRENCE_LOG_DIR` (default `$XDG_STATE_HOME/juniper/recurrence/logs`), and the console. Unset, the mode
    is `12factor` in a container, under Kubernetes or under systemd, and `custom` elsewhere.
  - **BREAKING for a log reader**: records went to stderr in the line `<asctime> [<LEVEL>] <logger>: <message>`. They
    now go to stdout (and, in custom mode, a file) in juniper-logging's line, with an ISO 8601 UTC timestamp in
    milliseconds. A `serve` outside a container now also writes a log file.
  - **The whole level table**: TRACE, VERBOSE, DEBUG, INFO, STATUS, AUDIT, WARNING, ERROR, CRITICAL and FATAL, in any
    case. **An unknown level or format stops startup** (`Settings` refuses it); it was read as INFO or text.
  - **`JUNIPER_LOG_LEVEL` and `JUNIPER_LOG_FORMAT` now reach the service**, below `JUNIPER_RECURRENCE_LOG_LEVEL` /
    `_LOG_FORMAT` and above the YAML's `service:` block. `Settings.log_level` and `log_format` default to `None`
    (were `"INFO"` and `"text"`); unset, juniper-logging's defaults apply, which are INFO and text.
  - **Without the `[observability]` extra** logging is the same, on juniper-logging directly; only `request_id` is
    missing from a JSON record. It was a bare `logging.basicConfig`.
  - `logging_config.init_logging` returns juniper-logging's `LoggingSetup` (it returned `None`).
  - Requirements: `juniper-logging>=0.1.1,<0.3.0` (new, direct), and the `[observability]` extra is
    `juniper-observability[prometheus]>=0.5.0,<0.6.0` (was `>=0.4.2,<0.5.0`).
  - **The image's lock**: `juniper-observability` 0.4.2 -> 0.5.0, and two new pins, `juniper-logging` 0.1.2 and
    `juniper-config-tools` 0.1.2 (33 pins, was 31). Nothing else moves.
  - `tests/test_logging_precedence.py` runs juniper-logging's precedence table through the app's real lifespan for
    the five layers that have a route into this service, and CI's build job runs it against the built wheel
    (LR-33, LR-73).
- **BREAKING: `juniper-recurrence serve` binds `127.0.0.1` by default** (was `0.0.0.0`). Outside a container the
  service listened on every interface, with authentication off unless `JUNIPER_RECURRENCE_REQUIRE_AUTH` was set.
  The default now matches juniper-cascor, juniper-canopy and juniper-data. **The container image is unchanged**: its
  Dockerfile sets `JUNIPER_RECURRENCE_HOST=0.0.0.0`, and juniper-deploy's compose file sets the same variable. To
  listen on every interface from a host install, set `JUNIPER_RECURRENCE_HOST=0.0.0.0` or pass `--host 0.0.0.0`.

### Security

- **The image lock pins `certifi` 2026.11.20 and `urllib3` 2.8.1** (were 2026.7.22 and 2.7.0). The old pins carried
  GHSA-6q48-6c7w-9gw2 (certifi: root CAs whose intermediate CA keys were compromised) and three urllib3 advisories
  fixed in 2.8.0 (GHSA-8988-9cw3-xx77, GHSA-vxq7-64xx-v4gw, GHSA-gh4c-6fx4-qh6g). No other pin moves. The next image
  carries the fix; an environment installed from PyPI resolves its own versions and is not affected by this lock.
- The weekly security scan now audits `requirements.lock` as pinned (`pip-audit (image lock)`), so a vulnerable pin
  is reported even when a fresh resolution of the same dependencies is clean.

## [0.10.0] - 2026-12-26

### Changed

- **BREAKING: environment variables now outrank the experiment YAML's `service:` block.** A launch that sets
  both a `JUNIPER_RECURRENCE_*` variable and the same key in the YAML named by `--config` (or
  `JUNIPER_RECURRENCE_CONFIG_FILE`) now gets the environment's value; 0.4.0 through 0.9.2 gave it the YAML's. The
  order is constructor arguments, then environment variables and `_FILE` secrets, then the YAML, then the defaults.
  The Overtoad ruled it on 2026-12-26 (juniper-ml logging requirements ruling C1 / LR-31), reversing the order §5.1
  of juniper-ml's CLI experimentation plan ratified for Wave 3.3.
  - A secret the operator sets (`JUNIPER_RECURRENCE_API_KEYS`, `JUNIPER_DATA_API_KEY`, or either one's `_FILE`
    form) also outranks an `api_keys` or `juniper_data_api_key` key in the YAML, which is ignored with an INFO log.
  - The YAML's validation is unchanged: unknown blocks or keys, a bad `schema_version`, and the launcher-owned
    `host`, `port` and `juniper_data_url` still fail before boot. The `train:` block's seeding of `train`'s flags
    is unchanged: no `train:` key has an environment variable.
  - Who is affected: no tracked experiment config or recorded launch in the Juniper repositories. juniper-ml's
    launcher exports `METRICS_ENABLED=true` and `RATE_LIMIT_ENABLED=false` beside every YAML, and every YAML that
    sets those keys sets the same values (census:
    juniper-ml `notes/JUNIPER_2026-12-26_JUNIPER-RECURRENCE_ENV-OVER-YAML-PRECEDENCE-CENSUS.md`). A shell that
    exports, say, `JUNIPER_RECURRENCE_LOG_LEVEL` now changes a YAML-configured run, where it was ignored.

## [0.9.2] - 2026-12-24

### Changed

- **The app installs beside juniper-cascor 0.15.0: the `juniper-service-core` range is `>=0.7.2,<0.9.0`** (was
  `>=0.7.2,<0.8.0`; juniper-recurrence#279). juniper-cascor 0.15.0 requires `juniper-service-core>=0.8.0,<0.9.0`, so
  pip refused this app's 0.9.1 and cascor 0.15.0 in one environment. No application code changed.
  - **What 0.8 changes here.** Its `create_app`, which builds this app, passes `telemetry=` with every one of FastAPI's
    native OpenTelemetry switches off. The app uses no OpenTelemetry. On FastAPI 0.142 or later, a deployment that
    had FastAPI instrument the app, through a registered OpenTelemetry provider or its auto-configuration, loses that
    with service-core 0.8. Below 0.142 nothing changes.
  - The app's suite passes with service-core 0.8.0 and FastAPI 0.168.4 installed (606 passed, Python 3.13).
  - The floor and the image lock stay at 0.7.2, so the image does not change service-core. A plain
    `pip install -U juniper-recurrence` leaves an installed 0.7.2 in place, which the range still admits.

## [0.9.1] - 2026-12-20

### Changed

- **The README, which is this package's PyPI description, no longer carries a `**Version**` line**
  (pcalnon/juniper-ml#2944). Nothing moved the line when a release was cut, so PyPI showed `**Version**: 0.2.0` on
  every release page from 0.3.0 to 0.8.1; the 0.9.0 cut set it by hand. PyPI shows the version beside the
  description, so the line is dropped rather than kept in step (the Overtoad's ruling of 2026-12-12).

## [0.9.0] - 2026-12-08

### Added

- **An opt-in input `alignment` on `POST /v1/train`, `POST /v1/crossval` and the `train` CLI, reported in every
  `diagnostics` block** (#247, R3b; the app half of R3, whose model half is juniper-recurrence-model 0.8.0's #261).
  Which observation the LMU memory holds over each interval `(t[k-1], t[k]]`: `"previous"` (the default, and the
  only drive before this field) holds the interval's starting observation, so the state read at a window's last
  step leaves out the window's last row; `"current"` holds its ending observation, so the last row is read and the
  first never enters. A request that omits the field keeps the drive every earlier release used; against 0.8.1 its
  fit can still differ through the model floor (#246 and #245, under `### Fixed`).
  - `TrainRequest.alignment` and `CrossValRequest.alignment`: `Literal["previous", "current"]`, default
    `"previous"`; any other value is a 422. On `/v1/crossval` every fold's model gets it.
  - `build_lmu_regressor` (`_readout.py`), the one translation point for both routes and the CLI, passes it to the
    model on every rung. **No rung refuses `"current"`** (the Overtoad's ruling of 2026-12-04). The linear readout
    with a GCV-selected ridge, explicit or the service's `default_ridge`, logs `CURRENT_ALIGNMENT_GCV_WARNING` at
    WARNING, once per request (the crossval route's per-fold builds pass `warn_alignment=False`): in juniper-ml's
    LMU equities skill study that pairing raised cross-validated r2 on the absolute next-day return by 0.010 to
    0.030 for four scale-free inputs, but took raw level inputs to -295,856 and returns to -208,059 on the next-day
    return.
  - `ReadoutDiagnostics.alignment` (required): the alignment the fit used, read off the fitted model, on the
    `/v1/train` response, on each fold of `/v1/crossval` and in the CLI's `Readout:` print. The routes'
    `training diagnostics` and `cross-validation diagnostics` log lines carry it with the rest of the block. Being
    required, it makes this release's response models (`juniper_recurrence.schemas`) refuse a `diagnostics` body from
    an older service; `juniper-recurrence-client` returns those bodies as served and reads none of their fields, so
    it is unaffected.
  - The CLI's `train --alignment {previous,current}`, and an `alignment` key in the experiment YAML's `train:` block
    (W-11: an explicit flag wins). A YAML value skips argparse's choices; the model refuses a bad one, and the CLI
    exits 2.
  - juniper-ml's experiment runner (`util/experiments/run_experiment.py`) adds `alignment` to its `train:` allowlist
    (juniper-ml#2917, merged 2026-12-07), forwards it to both routes, and stops a run whose service ignored it (an
    app older than this field answers 200 without applying it: pydantic drops a key the request model does not
    define).
  - The HTTP client cannot send the field yet: `juniper-recurrence-client` 0.3.1's `train()` and `crossval()` take a
    fixed set of keyword arguments, and `alignment` is not among them (juniper-recurrence#267, open). A request sent
    without the client can carry it.
  - Also new, through the model floor and with no app code: juniper-recurrence-model 0.8.0's topology meta and
    snapshot meta carry `alignment`, so from this release `GET /v1/model` (`topology.meta.alignment`) and the snapshot
    routes report it, and a snapshot restores with the alignment it was saved with; one saved by an earlier release
    has none and restores as `"previous"`.
  - **Do not restore a snapshot saved with `"current"` into an older service.** 0.8.1 and earlier run
    juniper-recurrence-model 0.6.0 or older, whose loader ignores the key, so such a snapshot loads there without an
    error, as a `"previous"` model whose predictions differ (juniper-recurrence-model 0.8.0's notes say the same).
- **CI runs the app, model, client and bench lanes' tests on Python 3.15 as well, as an informational leg that
  blocks nothing** (repo-wide, recorded here as the bench is). Phase 1 of the ecosystem's Python 3.15 migration (the
  Overtoad's request of 2026-11-14): 3.15 results are reported, and no merge, commit or deployment waits on them.
  - The `test` jobs of `ci-recurrence-app.yml`, `ci-recurrence-model.yml` and `ci-recurrence-client.yml` gain
    `Test (Python 3.15)`, and `ci-recurrence-bench.yml`'s gains `Bench smoke (Python 3.15)`: an `include` entry
    with `experimental: true`, plus a job-level `continue-on-error: ${{ matrix.experimental == true }}` that is
    true on that leg alone. A red 3.15 leg leaves `needs.test.result` unchanged, so `App`, `Model`, `Client` and
    `Bench required checks`, and the `build` / `docker` jobs that need `test`, are unaffected. No 3.15 context is
    in ruleset `20634527`.
  - The pattern was measured on juniper-data#538 (run 43655144734), with its 3.15 leg failed on purpose: the leg's
    check read `failure`, that repo's gate read the job's result as `success`, and every job that needed it ran.
  - The bench's 3.15 leg also runs on a `juniper-data-published` dispatch. The expression does not depend on the
    event, so a red 3.15 leg leaves that run's conclusion unchanged too.
  - `requires-python`, the classifiers, the ruff and mypy targets, the single-version `Pre-commit (all-files)` and
    `test-torch` jobs, and the image's `python:3.13-slim` base are unchanged.
  - The repository's `AGENTS.md` § Testing and its root `README.md` § Development describe the leg.

### Changed

- **`juniper-recurrence-model` is floored at 0.8.0, and the image lock moves to it** (#247, R3b). The three model
  ranges (`dependencies`, `[torch]`, `[bench-torch]`) are `>=0.8.0,<0.9.0`, where 0.8.1 shipped `>=0.6.0,<0.7.0`:
  the `alignment` keyword and read-only property the new field uses first ship in 0.8.0 (#261, on PyPI since
  2026-12-07), and on 0.7.0 every fit would raise `TypeError`. The image lock pins `juniper-recurrence-model` 0.8.0,
  where 0.8.1's pinned 0.6.0.
  - The ranges reached `>=0.8.0,<0.9.0` in four steps on `main`, none of them released on its own: the ceiling went
    to `<0.8.0` (#259) and then to `<0.9.0` (#263), each before that model release was cut; #252 floored them at
    0.7.0 (under `### Fixed`); and R3b floored them at 0.8.0.
  - R3b's lock move was 0.7.0 -> 0.8.0 alone (TARGETED; 31 pins, unchanged count), with a dated header paragraph;
    0.8.0's PyPI `requires_dist` equals 0.7.0's, so no other pin can move. Against 0.8.1's image this release moves
    three pins: the model, and the two under `### Security`.
  - **juniper-ml does not admit this release yet.** Its newest release, 0.11.5, caps the `[recurrence]` extra, and
    so `[all]`, at `juniper-recurrence<0.9.0` and `juniper-recurrence-model<0.7.0`. So `pip install "juniper-ml[all]"`
    installs 0.8.1, asking for `juniper-ml[all]` and `juniper-recurrence==0.9.0` together fails to resolve, and
    `pip install -U "juniper-ml[all]"` over an environment holding 0.9.0 moves the app back to 0.8.1 and the model to
    0.6.0 (see the snapshot warning under `### Added`). `pip install -U juniper-recurrence` in an environment built
    through juniper-ml installs 0.9.0 past those caps with no warning, and `pip check` stays clean: pip does not
    record which extras were installed, so it does not check a requirement that sits under one.
- **The `[bench]` and `[bench-equities]` extras admit `juniper-data` 0.18.0** (ceiling `<0.18.0` -> `<0.19.0`; floor
  unchanged at `>=0.9.0`). juniper-data 0.18.0 is on PyPI since 2026-12-07, cut under the Overtoad's rulings of
  2026-12-04 and 2026-12-05. juniper-ml's `notes/JUNIPER_2026-10-04_JUNIPER-ECOSYSTEM_CONSOLIDATED-DEVELOPMENT-PLAN.md`
  (§5, R-DATA-2) has these caps widened before juniper-data's Release, which #265 did on 2026-12-05, so a fresh
  `.[bench,bench-equities]` install resolves it.
  - **What in 0.18.0 reaches the bench.** No synthetic generator changed after 0.17.1 (`_sequence.py` gained one
    docstring sentence). The `equities_seq` rows call `EquitiesSeqGenerator.generate()` with the default feature set,
    whose output juniper-data#564's opt-in `feature_set` leaves byte-identical. juniper-data#486 (W5.7) refuses a
    request that loses one of its named symbols (`IncompleteDataError`, the service's 422) where 0.17.1 returned the
    others, so an `equities_seq_panel` run whose download loses AAPL or MSFT now fails instead of benchmarking one
    ticker.
  - **Tested.** CI's bench lane, `python -m pytest bench/ -ra -p no:dash -p no:playwright` over
    `./juniper-recurrence[test,bench,bench-plots]`, on `main` at `d9f1005f` (the code this release ships) resolved
    juniper-data 0.18.0 and juniper-recurrence-model 0.8.0 from PyPI: 40 passed, 1 skipped (torch absent) on
    Python 3.12, 3.13, 3.14 and 3.15 (run 47885053246, 2026-12-07).

### Fixed

- **Each PyPI publish sends TestPyPI and PyPI the same files, and checks them by sha256** (repo-wide:
  `publish-recurrence-app.yml`, `publish-recurrence-client.yml` and `publish-recurrence-model.yml`; recorded here, as
  repo-wide CI changes are). The port of juniper-cascor#763 and juniper-cascor#767, after the Overtoad's directive
  of 2026-11-15:
  "deploy to pypi should send the same artifact that was already sent to testpypi. an identical hash check, of the
  artifacts after testpypi deploy and prior to pypi deploy, might also be helpful here to prevent this from slipping
  through the cracks again." These publishers already built once and gave both publish jobs one artifact, and every
  release before this change was byte-identical on the two indexes (26 versions compared on 2026-11-15), but nothing
  checked it:
  both uploads set `skip-existing`, which silently keeps an earlier file under the same name; the artifact expired
  after 7 days while the `pypi` gate may wait 30; and "Re-run all jobs" re-ran the build, whose artifact every later
  download takes. juniper-ml's run 38045867684 published a second build of juniper-ci-tools 0.9.1 to PyPI that way.
  - The build job records `SHA256SUMS` and uploads it with the dist as one artifact, kept 90 days. A re-run attempt
    finds that artifact and builds nothing.
  - Each publish job checks the downloaded files against `SHA256SUMS` before it uploads. TestPyPI's JSON must list
    exactly those files and sha256 after the TestPyPI upload, before the install check (whose sparse checkout now
    follows it), and again before the PyPI upload; PyPI's JSON must do the same after the PyPI upload. Neither
    upload sets `skip-existing`.
  - Only the three uploading jobs hold `id-token: write`; it was workflow-level, so the build, which runs the package's
    build backend, could mint an OIDC token. The workflow level is `contents: read`.
  - A dispatch from a release tag with `-f republish_from_testpypi=true` runs a new job alone, `Republish the tested
    files (dispatch only)`: behind the `pypi` gate, it copies TestPyPI's files for that version to PyPI, each checked
    by sha256, and builds nothing. It is the first rung of the Overtoad's recovery ladder (the README's Publishing
    section). A dispatch without the input still re-fires the whole publish.
  - The template steps and the republish job are verbatim copies of juniper-cascor's, applied by juniper-ml's
    `util/ad-hoc/2026-11-15_juniper-recurrence_one_artifact_publish_port.py`. `tests/test_publish_one_artifact.py`
    pins the wiring and what each workflow kept, and runs each template step's own Python against a stand-in index
    and GitHub API on 127.0.0.1. `ci-recurrence-app.yml`'s change filter now names the three publish workflows, so it
    runs on a pull request that edits only one of them.

- **A failing informational Python 3.15 leg concludes green and reports its failures as warnings** (repo-wide,
  recorded here as the bench is; a follow-up to the leg under `### Added`, made before any release carried that
  leg; the Overtoad's report of 2026-11-15: the 3.15 checks "are supposed to produce an informational message
  without affecting the ability of code to commit, push, PR, or merge"). juniper-recurrence#234's job-level
  `continue-on-error` keeps each lane's `required checks` aggregate green, but a 3.15 leg that failed would still
  conclude `failure` on its own check: a red X and "Some checks were not successful" on the pull request, a merge
  state of `UNSTABLE`, and a failing `gh pr checks`. All four 3.15 legs passed on `main` when this landed on
  2026-11-15, so it came before the first red one.
  - Every step of the `test` jobs of `ci-recurrence-app.yml`, `ci-recurrence-model.yml`, `ci-recurrence-client.yml`
    and `ci-recurrence-bench.yml` now carries `id:` and `continue-on-error: ${{ matrix.experimental == true }}`, so
    on the 3.15 leg a failing step neither stops the job nor turns its check red, and the steps after it still run.
    A last step, `Report the informational Python 3.15 result`, names the failed steps in one `::warning`
    annotation, writes every step's outcome to a table in the job summary, and emits a `::notice` when every step
    passed. The blocking legs are unchanged: the expression is false on them.
  - Measured first on juniper-ml#2578 (head `91591864`): its `Regression Tests (Python 3.15)` check concluded
    `success` while two of its steps failed, and carried the warning annotation.
  - Applied by juniper-ml's `util/ad-hoc/2026-11-15_py315_informational_green_legs.py`, a textual edit checked by
    re-parsing each workflow (same steps in the same order, plus the report step; no other job changed).

- **The install check runs in a job that cannot mint a credential, and the republish job copies nothing its release run
  did not pass** (repo-wide: `publish-recurrence-app.yml`, `publish-recurrence-client.yml` and
  `publish-recurrence-model.yml`; rulings 1 and 2 of 2026-11-16, on the one-artifact publish above). This ports
  juniper-cascor's sweep of the template (juniper-cascor#777) to the three publishers, template verbatim, applied by
  juniper-ml's `util/ad-hoc/2026-11-26_juniper-recurrence_one_artifact_sweep_port.py`.
  - **The install check has a job of its own** (ruling 2). `Verify the TestPyPI install` needs `Publish to TestPyPI`,
    and `Publish to PyPI` needs both. It holds `contents: read` alone: no environment and no `id-token`. Until now the
    check ran in the TestPyPI job, so the package it imported ran beside that job's OIDC token-request variables. Its
    steps moved with it: the sparse checkout of the package's `_version.py`, which now keeps no credential
    (`persist-credentials: false`), and the same `--no-deps` install from TestPyPI alone and the same import, now run
    from `$RUNNER_TEMP`, with the version read by its path under `$GITHUB_WORKSPACE`. The TestPyPI job holds
    `id-token: write` alone and ends at its JSON check, and the PyPI job holds `id-token: write` alone too. The new
    job's name holds "TestPyPI", so juniper-ml's release-train ceremony reads its failure as `HALT_TESTPYPI`.
  - **After its fifth failed install, the check names the lag.** It fell through to the rest of the check, whose import
    then failed as if the package were broken; now it fails with "… is not installable from TestPyPI after 5 tries
    (index lag?): Re-run failed jobs; a real failure repeats".
  - **The republish job refuses unless the tag's release run passed its TestPyPI jobs** (ruling 1).
    `Find the release run's artifact` takes the tag's newest release run, whether or not its artifact has expired, and
    refuses unless each of its jobs whose name holds "TestPyPI" concluded success in its latest attempt
    (`GET actions/runs/{id}/jobs?filter=all`, each job's record with the highest attempt). It refuses as well when the
    tag has no release run. Rung 1 of the recovery ladder could otherwise copy files whose install check had failed, or
    never ran.
  - **`PUBLISH_TAG_PREFIX`**, the template's third parameter: `juniper-recurrence-v`, `juniper-recurrence-client-v`
    and `juniper-recurrence-model-v`. The republish job takes the version from the tag only after it, so it refuses
    another package's tag before any request. A plain dispatch now builds only from the workflow's own package's tag:
    from another package's it would publish this package's files under that tag's run.
  - **Comments**: the template's (the republish job's no longer says the ceremony never reads a dispatch run, since
    juniper-ml#2592's monitor reads them; the PyPI job's says TestPyPI's record witnesses the files the run built, whose
    wheel the install check installed) and the workflow-level `permissions` comment (a job's own block replaces it,
    rather than adding to it). The trusted-publisher registration header's `owner` field, which a rename on `main`
    changed after 0.8.1, reads `pcalnon` again, as 0.8.1 shipped it.
  - **Docs**: the README's Publishing section describes each workflow's five jobs, and when rung 1 refuses: a TestPyPI
    job that failed on index lag is re-run ("Re-run failed jobs" uploads the same bytes, which the index accepts), a
    failed install check needs a new patch version, a re-cut Release leaves the tag with no run rung 1 accepts, a failed
    `Verify PyPI serves exactly these files` comes after the upload (a mismatch needs a new patch version; a check that
    gave up waiting is index lag, which "Re-run failed jobs" repeats on the run whose check gave up), and each rung acts
    on the workflow file as of the tag. `juniper-recurrence-client/AGENTS.md` follows it.
  - **Pins**, in `tests/test_publish_one_artifact.py`: the new job's name, `needs`, permissions, steps and lack of an
    environment; the PyPI job needing both TestPyPI jobs; each job's keys, runner and exact steps; no
    `continue-on-error` and no `if:` beyond the listed ones; no `PIP_*` variable in any `env`; each build step's
    command; each install step's exact commands, run from `$RUNNER_TEMP`; no `skip_existing` and no
    `attestations: false`; retention of exactly 90 days; each workflow's name ending in "to PyPI", which juniper-ml's
    monitor requires; each tag prefix with its guard; and each action pinned to one ref. The rehearsals run the new
    find step against the stand-in GitHub API (no release run, a failed upload, a failed or unfinished install check, a
    failed build, a job a re-run carried over, a failure a re-run repaired, a "Re-run all jobs" whose second attempt
    failed, each listing order, a listing over two pages, an older run that passed behind a newer one that failed, and
    each publisher's tag prefix against the others' tags), the fetch step against a release run and a TestPyPI that name
    different files, and each install step's own shell against stand-in `pip`, `python` and `sleep`.

- **`juniper-recurrence-model` is floored past 0.6.0, so the GCV default's abstention holds for every new fit** (#252).
  juniper-recurrence-model 0.7.0 (on PyPI since 2026-12-04) carries #246: when GCV finds that the
  intercept-only fit beats every point of its grid (`null_model: true`), the readout returns that intercept-only fit,
  every feature weight 0 and the bias the train mean. Through 0.6.0 it returned the fit at the best grid point, which
  abstains only while the features stay bounded: one fold of juniper-ml's
  `notes/JUNIPER_2026-12-01_JUNIPER-RECURRENCE_LMU-EQUITIES-SKILL-STUDY.md` scored r² −3.9e13 at λ = 1,000 against
  −0.00017 for the intercept-only fit. 0.8.1's range, `>=0.6.0,<0.7.0`, admits no release with #246, while its
  README said the fit abstains.
  - #252 floored the three model ranges (`dependencies`, `[torch]` and `[bench-torch]`) at 0.7.0 and moved
    `requirements.lock` 0.6.0 -> 0.7.0 and nothing else; R3b then floored and locked 0.8.0 (`### Changed`), which
    carries #246 as well. `tests/test_pyproject_floors.py` passes unchanged at both steps: the three ranges and the
    image lock agree.
  - 0.7.0's PyPI `requires_dist` equals 0.6.0's, as 0.8.0's equals 0.7.0's, so neither move could shift another pin.
    For the shipped lock (model 0.8.0), pip's resolver, run for Python 3.13 with every other pin as a constraint,
    resolved exactly its 31 pins on x86_64 and on aarch64 (its header records the run); the new pin is a
    pure-Python wheel, and the arm64 pre-flight passes for all 31 pins.
  - 0.7.0 also carries #245: on every rung that standardizes the memory block, the default `"gcv"` linear fit
    included, a memory column that is constant on the training fold (a train spread of at most 1e-8 of its feature's
    scale) is held at its train mean instead of being standardized by that spread.
  - Both apply to a new fit. A snapshot saved by 0.8.1 or earlier restores its saved coefficients and train
    statistics, so a null-model fit saved then still predicts with the best grid point's fit until it is refit.

- **The GCV default's abstention is stated as the behavior, with no model version attached** (#252; findings R2R-4 and
  R2R-5 of #251's independent review). The README, `juniper_recurrence/schemas.py` and the `default_ridge` comment
  described the abstention #246 delivers, which 0.6.0 did not; with the floor at 0.8.0 (#252 set 0.7.0), every new
  fit has it.
  - `juniper_recurrence/settings.py`'s comment on `default_ridge` drops −0.195, the W5.1 artifact's aggregate r²
    measured before #246 on the grid ceiling's fit, and says when the fit abstains: when the intercept-only fit beats
    every grid point. `README.md` says the same, and that `ridge_selected` then still names the best grid point, so a
    refit at that fixed penalty gives the grid point's fit, not the abstention. The comment in `tests/test_settings.py`
    follows.
  - `ReadoutDiagnostics` (`juniper_recurrence/schemas.py`): `ridge_selected`'s description says that when
    `null_model` is true it is still the best grid point, often but not always the grid ceiling 1e3, while the fit is
    the intercept-only model, which no finite penalty reproduces. `null_model`'s says what that model predicts (the
    target's train mean) and when the flag is null, and no longer names a model release. #252 changes no field, type
    or value (R3b's new `alignment` field is under `### Added`).

- **The test suite collects again under opentelemetry-api 1.46.0** (#260; test configuration only, the package is
  unchanged). opentelemetry-api 1.46.0 (PyPI 2026-12-04) warns at import of its private `opentelemetry._logs`
  module, which fastapi 0.165.1 imports during `import fastapi`, so under the suite's `filterwarnings = ["error"]`
  every test module that imports fastapi failed at collection: 13 errors on Python 3.12, 3.13 and 3.14.
  `pyproject.toml`'s pytest configuration ignores that one message as a `DeprecationWarning`; every other warning
  still fails the suite.

### Security

- **The image picks up R-OBS-SC-2's two patches; the package floors service-core at 0.7.2, and
  observability at 0.4.2 under its optional `[observability]` extra.** `requirements.lock` moves
  `juniper-observability` 0.4.1 -> 0.4.2 and `juniper-service-core` 0.7.1 -> 0.7.2
  (juniper-recurrence#233 moved those two pins and nothing else; 31 pins; its header records the
  regeneration). Against 0.8.1's lock the model pin moves too (`### Changed`). The image installs
  that lock (`Dockerfile:36`), and 0.9.0's image is the first published with either patch.
  - **service-core 0.7.2** is the one that changes this service. `app.py` adds service-core's
    `SecurityMiddleware` without a `failed_auth_throttle`, so the middleware builds the default
    `FailedAuthThrottle`. Under 0.7.1 its `Retry-After` was truncated: with 9.4 s of the window
    left it said 9, and a client that obeyed it woke while the window was still closed and was
    rejected again. 0.7.2 rounds the wait up, with the same floor of 1. The throttle counts only
    401s, so it acts only where API keys are configured (`JUNIPER_RECURRENCE_API_KEYS` or
    `JUNIPER_RECURRENCE_API_KEYS_FILE`), after 10 failed attempts from one address within 60 s
    (service-core's defaults); without keys nothing changes.
  - **observability 0.4.2**'s fixes are all in its Sentry module (`configure_sentry` and the hook it
    installs). This service calls neither, however it is installed, and the image has no `sentry-sdk`,
    so that pin is consistency with the sibling services.
  - Regenerated with `--upgrade-package` for the two packages only, compiled onto a copy of the
    lock so every other pin is held (juniper-ml `util/ad-hoc/2026-10-10_targeted_lock_refresh.py`).
    Both new pins are pure-Python wheels, and the arm64 pre-flight passes for all 31 pins.
  - **The floors move in this release** (ruling 1 of 2026-11-09; R19 of juniper-ml's
    `notes/JUNIPER_2026-11-23_JUNIPER-ECOSYSTEM_R-OBS-SC-2-FOLLOW-UPS-REMAINING-TASKS.md`):
    `juniper-service-core>=0.7.2,<0.8.0` in `dependencies` and
    `juniper-observability[prometheus]>=0.4.2,<0.5.0` in `[observability]`, where 0.8.1 floored 0.7.1
    and 0.4.1. So `pip install -U juniper-recurrence` moves an environment off service-core 0.7.1.
    It leaves observability alone, since pip does not remember an extra installed earlier: only
    `pip install -U "juniper-recurrence[observability]"` moves an environment off 0.4.1. The lock
    already pins both, so it does not move.

## [0.8.1] - 2026-11-04

### Changed

- **Temporary files go in the repo's gitignored `tmp/`, never `/tmp` (Overtoad directive, 2026-10-26), and the Overtoad's
  rulings on it are applied** (repo-wide, recorded here as the bench is). `/tmp/` is ignored, and `AGENTS.md` §
  Temporary files carries the rule and the rulings, retention included. `juniper-check-doc-links` passes
  `--exclude tmp` in `ci-docs.yml`, and the app image's build context (`juniper-recurrence/.dockerignore`) lists
  `tmp/`; nothing keeps pytest out of it, and counting scripts are to choose their scope as to `tmp/` deliberately
  (the Overtoad's revised ruling).
- **The bench's equities rows pool `trainval` and cut a panel's folds on the global date per entity; a multi-ticker row `equities_seq_panel` joins the single-ticker one** (W5.2 of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`, the owed
  bench half; `bench/` is not part of the published distribution). `bench/run_benchmark.py` cut row-index folds
  (`walk_forward_folds(n, embargo=2)`) over the composed `full` view, so on a multi-ticker request -- an
  entity-major pool -- ticker A's 2021 landed in train beside ticker B's 2015 in eval, and the last fold
  evaluated the `test` partition the plan reserves (F-P7 / W5.3). `bench/datasets.py`'s `Dataset` now carries
  `order` (`window_end_date`), `groups` (`ticker_code`) and the row's own `embargo`; `equities_seq` loads the
  composed `trainval` view (juniper-recurrence-model 0.6.0's `derive_composed_split`; `_full` is its `"full"`
  case) with those keys and `embargo = lookback`; `run_dataset` passes `order` / `groups` / the row's embargo
  to model-core -- the seam `POST /v1/crossval` uses -- and records a `folding` block (`embargo`, `ordered`,
  `grouped`, `n_entities`, `n_folds`) that the report's per-dataset header prints. The synthetic rows are
  unchanged (row-index folds, embargo 2). The new informational row `equities_seq_panel` (`AAPL` + `MSFT`)
  sits beside `equities_seq`; Band 2b covers both. Four bench tests pin the pool, the keys, the per-entity
  embargo on the date-cut folds, the `run_dataset` seam and the registry (the generator is stubbed; no
  network). Needs juniper-recurrence-model >= 0.6.0, the app's own floor since 0.8.0. `_full`'s derivation
  moved into `_composed`, leaving an 8-line shim; the symbol-loss screen's `WEAKENED` finding on it is the
  intended shape, waived with an enumerated `Allow-Symbol-Loss: func:_full` trailer in the PR range.

### Fixed

- **`juniper-model-core` floor raised to `>=0.3.0`: with model-core 0.2.0 installed, every `POST /v1/crossval`
  answered 500.** `_folds.build_folds` (new in 0.8.0) passes `groups=` to model-core's `walk_forward_folds` on
  every request -- `groups=None` for a keyless single series -- and that keyword-only parameter first shipped in
  juniper-model-core 0.3.0 (2026-06-18). 0.2.0's signature has neither `groups` nor `**kwargs`, so the call raises
  `TypeError: walk_forward_folds() got an unexpected keyword argument 'groups'`, single-series requests included.
  0.8.0 declared `juniper-model-core[crossval]>=0.2.0,<0.4.0`, so pip resolved `juniper-recurrence==0.8.0` with
  model-core 0.2.0 and `pip check` stayed clean. Measured 2026-11-04 on `main` (`e9d0026e`) with 0.2.0 forced: the
  bench lost 4 of 41 (`bench/run_benchmark.py:70` and `bench/test_bench_smoke.py:268` / `:295` raised that
  `TypeError`, and `bench/test_app_e2e.py::test_app_e2e_trains_and_predicts_on_irregular_dt` got
  `POST /v1/crossval -> 500`), and the app suite failed 22 of 362, every one a crossval test. With 0.3.0 or 0.3.2
  swapped in, all of them pass. Now the resolver refuses 0.8.1 with model-core 0.2.0 (`ResolutionImpossible`),
  `pip check` names an existing 0.2.0 install, and `pip install -U juniper-recurrence` moves it to 0.3.x. The bench
  installs through this pin, so it is covered too; the image lock already pins 0.3.1 and does not move.
  `juniper-recurrence-model` keeps `>=0.2.0`: it never passes `groups=`, and its own suite passes on model-core
  0.2.0. `tests/test_pyproject_floors.py` now fails if the floor admits 0.1.0 or 0.2.0 again, or if the image
  lock's model-core pin leaves the range.

## [0.8.0] - 2026-10-20

### Changed

- **`POST /v1/crossval` selects over the `trainval` pool and cuts a panel's folds on the global
  date, per entity** (W5.2 of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`;
  findings F-P7 / F-SCI2). The pool is juniper-recurrence-model 0.6.0's composed `trainval` view
  (train | val, entity-major), so the final `test` partition is never in a fold -- on the W5.1
  equities row the old `full`-view fold 4 evaluated the entire `test` partition, and the row's CV
  population becomes 1,522 windows. When the artifact carries `ticker_code` and `window_end_date`,
  model-core's `walk_forward_folds` is called with `groups` / `order`: every ticker's windows before
  the cut are train and after it eval, and the embargo purge is applied per entity. **`embargo`
  (windows) now defaults to the look-back** rather than 0 -- the gap that keeps an eval window's
  history clear of every train window; an explicit smaller value is honoured (the E-G suite sweeps
  it) and logged at WARNING. Two date-based rules follow: a train window whose
  `window_end_date + target_dt` reaches the cut is dropped (its label is not known at the cut), and
  the new optional **`embargo_days`** drops train windows ending within that many days of the cut
  (422 on an artifact without dates). `window_end_date` is a `YYYYMMDD` integer and is converted to
  day ordinals for the arithmetic. A keyless single series keeps its row-index folds. The response
  and `GET /v1/crossval/status` carry a **`folding`** block (`lookback`, the resolved `embargo`,
  `embargo_days`, `grouped`, `ordered`, `n_entities`, `n_folds`, `dropped_label_availability`,
  `dropped_embargo_days`); `dataset.split` reads `trainval`. `SplitName` admits `trainval` on the
  train route too. The floor is `juniper-recurrence-model>=0.6.0,<0.7.0` (also `[torch]`,
  `[bench-torch]` and the image lock), where the view and the keys live.

### Fixed

- **The `[torch]` extra resolves again.** 0.7.0 raised the base floor to `juniper-recurrence-model>=0.5.0,<0.6.0`
  but left the `[torch]` extra at `juniper-recurrence-model[torch]>=0.4.0,<0.5.0` (its entry below says
  otherwise), so the two ranges were disjoint and `pip install "juniper-recurrence[torch]==0.7.0"` cannot
  resolve; 0.6.1 and earlier were consistent, and the base install and the image (which ships no torch)
  are unaffected. The extra now follows the base floor (`>=0.6.0,<0.7.0`), and the new
  `tests/test_pyproject_floors.py` pins `dependencies`, `[torch]`, `[bench-torch]` and the image lock to
  one `juniper-recurrence-model` range. Found 2026-10-19 in the index's `requires_dist`.
- The WARNING for an explicit crossval `embargo` below the look-back no longer interpolates the request's
  value (CodeQL `py/log-injection`); the response's `folding.embargo` carries it.

## [0.7.0] - 2026-10-19

### Added

- **`POST /v1/train` and every fold of `POST /v1/crossval` report the hyperparameters the fit
  resolved** (W5.10 of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`;
  the response half of F-S7; accepted by the Overtoad 2026-10-18). A new `diagnostics` block
  (`ReadoutDiagnostics`) on `TrainResponse` and on each `CrossValFoldModel` carries `readout`,
  `theta` (the data-driven median per-window elapsed time a `theta=None` request became -- per
  fold, since each fold resolves its own), `ridge_mode` (`fixed` / `gcv` / null for mlp),
  `ridge_selected` (the lambda GCV chose, or the fixed value), `gamma` (the median-heuristic RFF
  bandwidth), and two flags: `gcv_at_edge` (the selected lambda sits at the grid floor `1e-6` or
  ceiling `1e3`; null unless GCV-selected) and `null_model` (the GCV optimum lies beyond the
  ceiling, so the fit is the intercept-only model). `null_model` is read from the fitted readout's
  `null_model_` attribute and stays null until juniper-recurrence-model reports it (plan W5.9,
  model 0.5.0): on both flags null means *not determined*, never *false*. `GET /v1/crossval/status`
  re-serves the per-fold blocks with the persisted result, and the `train` CLI prints them under
  `Readout:`. The block is read off the fitted model after the solve and changes no number. Until
  now every one of these values -- the numbers that decided each candidate in the W5.1 cause note --
  was an in-process read the service could not provide; the R5 acceptance band (W5.4) cannot be
  made null-model-aware without it, and the W5.8 (B) default (`default_ridge: "gcv"`), which
  abstains silently, is gated on the response announcing the lambda it chose.

### Changed

- **The service's `default_ridge` is `"gcv"`; the floor is `juniper-recurrence-model>=0.5.0`**
  (W5.8 (B) of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`;
  accepted by the Overtoad 2026-10-18, gated on W5.10 above). A linear-readout request that omits
  `ridge` -- a bare `POST /v1/train` or `POST /v1/crossval`, canopy's registry seed (no `readout`,
  no `ridge`), the `train` CLI without `--ridge` -- used to get `0.0`, the raw min-norm solve, which
  extrapolates on a non-stationary input (the W5.1 cause of record). It now gets closed-form GCV on
  the memory block that juniper-recurrence-model 0.5.0 standardises with the train-fold statistics
  for any non-zero ridge, and the response's `diagnostics` block reports the lambda it chose and
  whether the fit abstained (`gcv_at_edge` / `null_model`, both booleans now that the model sets
  them). Measured on the W5.1 equities artifact, five expanding folds
  (`util/ad-hoc/2026-10-19_w5_8b_eh_acceptance.py` in juniper-ml, mirroring the route's per-fold
  fit): the old default aggregates **−2.1e4** eval r² (embargo 2; −2.3e4 with the route's default
  embargo 0), the new default **−0.195** (−0.190), with lambda = 1000 at the grid ceiling and
  `null_model: true` in every fold -- the abstention the consensus re-derivation measured
  (`reports/2026-10-05_recurrence-equities-cv-consensus/reconciler-rederive.json`: GCV alone on the
  raw block −247, standardisation alone with `ridge=1.0` −192, both together −0.195). The
  alternative that retains a fit, a default *readout* change, was declined (W5.11). An explicit
  `ridge: 0.0` in the request, or `JUNIPER_RECURRENCE_DEFAULT_RIDGE=0.0` on the deployment, restores
  the old behaviour; `LMURegressor`'s own constructor default is unchanged. The floor moves to
  `juniper-recurrence-model>=0.5.0,<0.6.0` (also the `[torch]` / `[bench-torch]` extras and the
  image lock) because GCV without the standardisation scores −247: the default is safe only on the
  standardising model. `conf/experiments/irregular-sine-rff.yaml` sets `service.default_ridge: gcv`
  in the same change (its `train:` block pins the RFF readout at `ridge: 1.0` and is unaffected).

## [0.6.1] - 2026-10-18

### Fixed

- **The floors now require `juniper-recurrence-model>=0.4.0` and `juniper-data-client>=0.6.0`**
  (W1.13 of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`;
  the Overtoad ruled this on 2026-10-10, and 0.6.0 shipped without it). 0.6.0 moved its image lock to
  those two releases, but its ranges still admitted model `>=0.3.0` and data-client `>=0.4.2`.
  - A fresh `pip install` resolves the new pair.
  - `pip install -U juniper-recurrence` over a 0.5.0 environment does not. pip's default
    `only-if-needed` strategy keeps any installed release the range admits, so the upgrade moves
    juniper-recurrence alone.
  - 0.6.0 imports cleanly against the older pair. It calls `sequence_data_from_arrays(arrays, split)`
    without `target=`, and data-client 0.4.2 already exports `validate_npz_contract`. Such a
    service therefore starts and serves **without** the refusals the `[0.6.0]` Changed entry lists:
    no W1.4 rules (`float32`, finite `dt`, `target_dt`, `seq_lengths`) and no model 0.4.0 target
    checks.

  The floors move in `dependencies`, `[torch]` and `[bench-torch]`. `requirements.lock` already
  pins model 0.4.0 and data-client 0.6.0, so the image does not change.

## [0.6.0] - 2026-10-17

### Added

- **`juniper-recurrence train` gains `--params <json>` / `--params-file <path>`** (mutually
  exclusive). This is W0.6 of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`,
  and it closes F-S1. `train --generator` had no way to pass generator params: the CLI called
  `load_sequence_data` without `params`, so `create_dataset` always received `{}` and an
  `equities_seq` dataset was built from the generator's bare defaults, which are not trainable
  (F-P1). The only CLI route to a trainable equities fit was `--dataset <id>` of an artifact minted
  elsewhere. The parsed JSON object is now threaded into `load_sequence_data(params=…)`, the channel
  `POST /v1/train` already uses for `dataset.params`. Either flag without `--generator`, malformed
  JSON, JSON that is not an object, or an unreadable file exits 2 with a message on stderr, before
  any dataset is requested. Both flags together is an argparse usage error (exit 2). `train --help`
  shows an `equities_seq` example. `tests/test_cli_train.py` gains 18 tests, among them the plan's
  bounded offline E2E: the explicit params reach `create_dataset`, the real `validate_npz_contract`
  checks a three-partition artifact, and the fit prints its metrics.
- **`POST /v1/train` labels its metrics: `TrainResponse.metrics_scope` is `"in_sample"`** (W0.7,
  service half; the label half of F-S5 / F-SCI3 in the same plan). `final_metrics` are scored on the
  split the fit was trained on (`dataset.split`), so they are in-sample, and the response did not say
  so; the r2 that canopy and the juniper-ml suite surfaced from it is in-sample too. The field is a
  one-value constant for now because this route reports no held-out metric; plan item W5.3 adds
  further scopes. No number changes. The field is additive, and `juniper-recurrence-client` returns
  the response object as-is, so it needs no change. `tests/test_routes.py` gains 3 tests.
- **The image's publish path asserts that it serves, and that it is the version it is tagged**
  (`util/check_image_serves.py` at the repo root, new; `.github/workflows/publish-image.yml`). The
  existing checks cover what the image contains and that `juniper_recurrence` imports. Neither can
  see a stale version: the worker's 0.5.0 and 0.6.0 images imported fine while their package
  reported `0.4.0`. The script starts the image as deployed (`juniper-recurrence serve`). It requires
  liveness on :8210, plus one version across the installed metadata and
  `juniper_recurrence.__version__`. On a release, that version is the one in the **tag**, and the
  step strips `juniper-recurrence-v` from it. This service's `/v1/health` body is
  `{"status": "ok"}`, with no version field, so the check runs with `--health-version optional`. An
  absent field passes, and a present one that disagrees fails. The check runs on the PR arm against
  the image just built, and on the publish path against each pushed digest before the digest is
  exported. It passes the published `juniper-recurrence:0.5.0`. The script is the same one the four
  other image repos carry. `juniper-recurrence/tests/test_check_image_serves.py` (new, 20 tests)
  needs no Docker. This is item 5 of the juniper-ml container-registry rollout handoff.
- **Model snapshots: `POST`/`GET /v1/model/snapshots`, `GET`/`POST /v1/model/snapshots/{id}[/restore]`.**
  The service's **first persisted artifact** — until now it wrote nothing to disk.

  This closes **Y2** of the canopy selection-reachability arc, where canopy's snapshot workflow
  reported success at **both ends** while never touching model state: its h5py fallback wrote
  timestamps and cascor-shaped `nn_*`/`cn_*` params, `stat()`ed the file and returned a real byte
  size; restore read it back, rewound canopy's *display* counters, and reported
  *"Restored from snapshot X"*. The trained LMU was never written and never read.

  **No serialisation was written here.** `LMUSerializer` already round-trips an `LMURegressor`
  losslessly (versioned `schema: 2`, `allow_pickle=False`, memory eigendecomposition recomputed
  from `d`/θ on load). These routes are HTTP surface over it.

  Design of record: `JUNIPER_2026-09-16_JUNIPER-RECURRENCE_MODEL-PERSISTENCE-DESIGN.md` (juniper-ml).

- **`JUNIPER_RECURRENCE_SNAPSHOTS_DIR`** (`Settings.snapshots_dir`, default `recurrence-snapshots`).
  In the container this is a **bind mount** of the host's snapshot store, not a named volume —
  juniper-deploy tried a named volume for cascor and retired it: it mounted where cascor never
  wrote, so it held nothing while real snapshots died with the container. The bind mount survives
  `docker compose down -v`, is the same directory the host CLI and systemd tiers use, and sits
  inside the Juniper tree so the offline backup captures it.

  **Retention is inherited, not invented**: §6.4 of the ecosystem snapshot-lifecycle design was
  ratified no-deletion (juniper-ml#1296), which also says do not build deletion tooling. Nothing
  here prunes, ages out or caps, and a test pins that absence.
- **Operation identity: every fit and restore is an operation with an `operation_id`** (W1.5,
  service half, of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`;
  F-S6, F-CON1, F-CON2). The id is a uuid4 hex minted when the request takes `train_lock`.
  `POST /v1/train` and `POST /v1/model/snapshots/{id}/restore` return it. A restored model carries
  the restore's own id, not the id of the fit that produced the snapshot. `GET /v1/training/status`
  gains `operation_id`, `operation` (`train` / `restore`), `busy_since` (ISO-8601 UTC, set only while
  the operation holds the lock), `dataset_id`, `requested_by` (the request's `X-Request-ID`, verbatim,
  or null), `model_operation_id` (the operation that produced the model `/v1/predict` would score)
  and `failure` (`{detail, status_code}`, set only under `failed`). Before this, a caller that hit a
  busy service could not tell whose run it was, and a caller could not prove that a prediction or a
  snapshot came from the model it trained. `tests/test_operation_identity.py` (new, 30 tests) holds a
  real fit under the lock, with a data client or a fit that blocks on a `threading.Event`, while a
  second request arrives on another thread.
- **`expect_operation_id` on `POST /v1/predict` and `POST /v1/model/snapshots`** (W1.5). It is
  optional. When present and different from the operation that produced the in-memory model, the
  route answers `409` and the detail names both ids. The save then writes nothing. The model and its
  id are read together, so a fit publishing in between cannot pair one with the other. When it is
  omitted the routes behave as before. The no-model `409` keeps its string detail.
- **`JUNIPER_RECURRENCE_JUNIPER_DATA_TIMEOUT_SECONDS`** (`Settings.juniper_data_timeout_seconds`,
  default `120`, must be `> 0`; W1.5, F-S9, the service half of F-D5). `load_sequence_data` built
  `JuniperDataClient(base_url=…, api_key=…)` with no `timeout`, so the client's 30 s default governed
  dataset creation, which is where a cold `equities_seq` fetch happens. No setting could raise it,
  and canopy's and the driver's own budgets stayed green while the fit failed inside. The train,
  predict and cross-validation routes and the CLI `train` now pass the setting as
  `JuniperDataClient(timeout=…)`. A direct caller of `load_sequence_data` that names no timeout gets
  `data.DEFAULT_JUNIPER_DATA_TIMEOUT_SECONDS` (`120.0`), not 30 s. There is deliberately no
  unprefixed alias. `tests/test_data_timeout.py` (new, 12 tests) asserts the keyword that reaches the
  client constructor on each of those paths.
- **README: "One caller per service".** A recurrence service is exclusively owned by one caller at a
  time: one `train_lock`, one in-memory model, one snapshot directory. The operation id is how a
  caller proves whose model it is scoring, and a fit is not cancellable. The juniper-ml launcher's
  per-run ports (8260-8289) are what keep a CLI suite and canopy apart, and canopy's service URL is
  not in that range (F-CON3). The root README points to the section.

### Changed

- **The image runs juniper-data-client 0.6.0 and juniper-recurrence-model 0.4.0** (W1.13 of
  juniper-ml `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`).
  `requirements.lock`, which the image installs, moves those two pins (0.5.0 -> 0.6.0, 0.3.0 -> 0.4.0)
  and nothing else; the count stays 31. Neither release changed its own requirements. The
  `pyproject.toml` ranges already admitted both, so a `pip install` resolves them without this
  change. What the service now refuses:
  - **data-client 0.6.0's `validate_npz_contract` (W1.4)** answers `422 invalid dataset: …` for an
    artifact with a non-finite `dt_*`, a mis-shaped, non-finite or negative `target_dt_*`, a
    `seq_lengths_*` that is not an integer or lies outside `[1, L]`, or an `X_*` / `y_*` / `y_reg_*`
    that is not `float32`. The dtype rule is the breaking one: a `float64` artifact used to load.
    juniper-data's sequence windowing casts `X` / `y` / `y_reg` / `dt` / `target_dt` to `float32`
    (`juniper_data/generators/_sequence.py`), and `equities_seq` goes through it, so a juniper-data
    artifact is unaffected.
  - **model 0.4.0 (W1.3)** logs a WARNING when a split falls back to a one-hot `y_*` because it has
    no `y_reg_*`. It also refuses a `(W, 1)` `target_dt` and a float or bool `seq_lengths`, which
    mirrors the W1.4 rules.
- **`GET /v1/training/status` gains a third `state`: `restored`, plus a `restored_from` field.**
  A model loaded from a snapshot is present and predictable, but **this process never fitted it** —
  so `final_metrics`, `stopped_reason` and `events` are absent rather than carried over or
  synthesised. Inventing a `TrainResult` to keep the status shape uniform would report a run that
  never happened, which is the defect class Y2 is about. `restored_from` names *which* snapshot,
  because "loaded from disk" without an id is precise about the wrong thing.

  A fit **supersedes** a restore: `set_trained` clears the marker, so a freshly-fitted model never
  keeps reporting itself as loaded from disk.

  `state` remains a bare `str` rather than a `Literal`, matching the field as it shipped — widening
  it would be a contract change for every consumer.

- **The `[bench]` and `[bench-equities]` extras admit `juniper-data` 0.15.0** (ceiling `<0.15.0` →
  `<0.16.0`; floor unchanged at `>=0.9.0`). juniper-data 0.15.0 (PyPI, 2026-09-22) is the first
  release to publish `equities` / `equities_seq` at `generator_version` **5.0.0** — the Overtoad-ruled
  causal share history and 15-column feature set (juniper-data#395) plus the fix for #395's
  scale-typo regression (juniper-data#404). The old ceiling excluded exactly that release, so a
  fresh `.[bench,bench-equities]` install resolved 0.14.0 and its **3.0.0** equities generator,
  never the corrected one — and the bench's `equities_seq` row is the in-process consumer of it.
  The synthetic generators the offline bench runs are all still at 3.0.0 in 0.15.0; nothing in
  its changelog touches them. **The bench lane does not check a change like this on its own**:
  its `test` job runs only when `bench/` or its workflow changes (#178), so a ceiling move
  reaches it through `workflow_dispatch` on the branch, or not at all.
- **The `[bench]` and `[bench-equities]` extras admit `juniper-data` 0.17.0** (ceiling `<0.17.0` →
  `<0.18.0`; floor unchanged at `>=0.9.0`). This is a W1.13 prerequisite in juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`.
  - **Why.** juniper-data 0.17.0 (PyPI, 2026-10-10) is the first release to serve `equities_seq` at
    `generator_version` **6.0.0** with `task_type: regression` (Overtoad ruling X8, juniper-data#437).
    Under the old ceiling, a fresh `.[bench,bench-equities]` install resolved 0.16.0, with its
    5.0.0 / `classification` label.
  - **No bench number moves.** The bench's `equities_seq` row calls `EquitiesSeqGenerator.generate()`
    in-process and reads `y_reg_*`. X8 changed the registry's label and the version constant, not
    the arrays.
  - **Nothing else in 0.17.0 reaches the bench.** No synthetic generator changed between 0.16.0 and
    0.17.0. The only other generator change is juniper-data#451's 400 for a late `purchase_date`
    under `fundamentals_fill="drop"`, which the bench never requests.
  - **Tested.** The `juniper-data-published` dispatch for 0.17.0 ran the bench smoke against it past
    the old ceiling, and it is green on Python 3.12, 3.13 and 3.14 (`36 passed, 1 skipped` on 3.12).
    The 3.12 job's first attempt failed only because PyPI had not propagated the upload within the
    job's 10-minute wait; its re-run passed.
  - The intermediate move `<0.16.0` → `<0.17.0`, which admitted 0.16.0 (#188, Dependabot), carried no
    entry here.
- **`GET /v1/training/status` gains `training`, `restoring` and a terminal `failed` state** (W1.5).
  Every existing field and state is kept. A fit that raised used to leave no record: the route's
  `finally` released the lock and the status went on describing an earlier run, or `idle`. It now
  reads `failed` with the operation's id and `failure`, and any earlier model stays loaded and
  predictable (`model_operation_id` names it). The route still re-raises or maps every error exactly
  as before; only the record is new. A run in flight reads `training`, with `busy_since`. `restored_from`
  is still non-null only under `restored`. `AppState.status()` keeps its 3-tuple, now derived from
  the new `AppState.status_snapshot()`.
- **The busy `409` of `POST /v1/train` carries an object `detail`** (W1.5): `{message, operation_id,
  operation, busy_since, requested_by, dataset_id}`, where `message` is the old string. It was the
  bare string `"a training run is already in progress"`. The type change was checked against the
  in-ecosystem consumers. canopy's adapter keeps the raw body text, `juniper-recurrence-client`
  attaches `detail` as decoded to `JuniperRecurrenceConflictError.detail`, and the juniper-ml driver
  `str()`s it. The restore route's `409` keeps its string detail.
- **A fit publishes its model last** (W1.5). `set_trained` now runs after the metrics are recorded
  and the response is built, so the status reads `trained` only for a run whose caller is about to
  receive its result.

### Security

- **The service picks up the two shared security patches**: `juniper-service-core>=0.7.1,<0.8.0`
  and `juniper-observability[prometheus]>=0.4.1,<0.5.0`, and the image lock moves those two pins
  (0.7.0 -> 0.7.1, 0.4.0 -> 0.4.1) and nothing else. service-core 0.7.1 answers a non-ASCII
  `X-API-Key` with a 401 instead of a 500 whose Sentry event could carry the real configured key,
  and `FailedAuthThrottle.check()` no longer adds a table entry for every unseen client address.
  observability 0.4.1's `configure_sentry` no longer sends frame-local variables, which could hold
  the key. Until now the lock pinned 0.7.0 and 0.4.0, so an image built from `main` carried neither
  fix. The lock was regenerated with `--upgrade-package` for the two packages only; the pin count
  stays 31 and the arm64 wheel pre-flight passes.
- **A 5xx from the data path no longer relays the data client's text, so a padded juniper-data
  key can no longer reach callers** (W1.14, which closes F-S10, in juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`;
  CWE-209, CWE-532). `map_data_error` answered every juniper-data client failure with the
  client's own text, e.g. `502 "data fetch failed: {exc}"`. requests refuses a header value with
  leading whitespace and quotes it, and juniper-data-client words that as
  `Request failed: … in header value: ' <key>'`. A padded `JUNIPER_DATA_API_KEY` therefore reached
  the 502 body of every `/v1/train`, `/v1/predict` and `/v1/crossval` caller, and the operation
  record that `GET /v1/training/status` serves to any caller. The juniper-ml experiment driver
  writes that detail into each run's manifest (`phases.<phase>.error`). Two changes:
  - **Every 5xx detail is now a fixed phrase**, with juniper-data's status when it answered one:
    `juniper-data unreachable: the connection failed` or `…: the request timed out`,
    `data-client misconfigured`, `data fetch failed: juniper-data answered <status>` and
    `data fetch failed: the request to juniper-data did not complete`, each followed by
    `(details in the service log)`. The full text stays in the WARNING that each route already
    logs before it maps the error. The 404 and 422 details still carry the text: they describe
    this request, and they are what canopy shows (W0.5).
  - **A padded key is refused at settings load.** `juniper_data_api_key` with leading or trailing
    whitespace, or a control character, fails `Settings()` with a message that names
    `JUNIPER_DATA_API_KEY` / `JUNIPER_RECURRENCE_JUNIPER_DATA_API_KEY` and not the value. A
    `JUNIPER_DATA_API_KEY_FILE` secret is still stripped first, so a file's trailing newline still
    works. `Settings` now sets `hide_input_in_errors`, so no `ValidationError` prints the value it
    refused; before, a refused key would have been echoed as pydantic's `input_value`.

  The 502 wording changed, so a caller that matched the old `…: {exc}` text no longer finds the
  upstream text in it. Canopy's adapter appends no 5xx detail (W0.5), so canopy is unaffected. The
  juniper-ml driver records whatever detail it is given, so it now records the fixed phrase.
  Tests: `tests/test_routes.py` gains 2, including F-S10 reproduced through the real data client
  with no network, and `tests/test_settings.py` gains 17.

## [0.5.0] - 2026-09-10

### Added

- **`requirements.lock` -- the container image's dependencies are pinned.** The `Dockerfile` ran a
  bare `pip install ".[observability]"`, so the image's contents were whatever PyPI served at build
  time: two builds of the same commit could ship different dependency versions, and a bad upstream
  release reached the image with nothing pinned to stop it. The builder now installs
  `-r requirements.lock` (31 pins), then the app itself with `--no-deps` followed by `pip check`, so
  a dependency added to `pyproject.toml` but never re-locked fails at **build** time rather than at
  import on a Raspberry Pi. The lock is copied and installed before the app source so a source-only
  change reuses the layer. Its header carries the regeneration recipe (`uv pip compile pyproject.toml
  --extra observability --python-version 3.13`, run inside `juniper-recurrence/`) and the arm64
  pre-flight note. `publish-image.yml`'s `paths:` filter now covers the lock, and nine new tests in
  `tests/test_dockerfile_image_lock.py` pin the contract -- including that a bare extras install
  cannot come back. Every pin was verified to have an installable `cp313`/`abi3` manylinux **aarch64**
  wheel or be pure Python (juniper-ml `util/ad-hoc/2026-09-08_lock_wheel_availability.py`, 31/31 OK);
  the image has no gcc and no Rust, so a pin without one is a hard arm64 build failure. Follow-up 6e
  of juniper-ml
  `prompts/thread-handoff_automated-prompts/HANDOFF_2026-09-08_container-registry-rollout-wave-2-opened-and-the-cuda-class-in-three-shapes.md`.
  The lock as first written pinned `juniper-recurrence-model` **0.2.0**, because the 0.3.0 Release cut
  2026-09-09 07:22 UTC was still parked on the `pypi` environment approval gate (publish run
  34323535743) and 0.3.0 could not be resolved. **That is closed, and 0.5.0 ships the resolved lock**:
  the Overtoad approved the gate, and the re-lock landed in this same release, moving
  `juniper-recurrence-model` 0.2.0 -> **0.3.0** and `juniper-data-client` 0.4.2 -> **0.5.0** with the
  pin count unchanged at 31. Both arches built green on that change.
- **`publish-image.yml` -- the application container image is published to GHCR on every
  `juniper-recurrence-v*` release** as a multi-arch manifest (`linux/amd64` + `linux/arm64`, native
  runners, no QEMU), tagged `X.Y.Z` / `X.Y` / `latest`, pushed by digest with tags written exactly
  once by the merge job. Wave 2 of the container-registry rollout (juniper-ml
  `notes/JUNIPER_2026-09-05_JUNIPER-ECOSYSTEM_CONTAINER-REGISTRY-PUBLISHING-PLAN.md`); template
  `juniper-cascor-worker/.github/workflows/publish-image.yml`. Both jobs are guarded to the
  `juniper-recurrence-v` tag family (the discriminator `publish-recurrence-app.yml` uses), because
  the model and client releases fire the same event and would otherwise republish
  `juniper-recurrence:latest`; the semver tag rules carry `match=juniper-recurrence-v(.*)` to strip
  the prefix, and the merge job fails a release that produced no `X.Y.Z` tag (metadata-action only
  warns on a tag it cannot parse). Build context is `juniper-recurrence/`; the version is read from
  `juniper_recurrence/_version.py`. The image ships no torch, and `util/check_image_cpu_only.py`
  asserts exactly that on the PR arm and on the publish path. Not a required status check.

### Changed

- **`juniper-recurrence-model` floor raised to `>=0.3.0` — `derive_full_split` is what keeps
  `POST /v1/crossval` alive on post-decision-11 artifacts.** juniper-data#369 stopped emitting the
  `*_full` family (decision 11, §9.5 of juniper-ml
  `notes/JUNIPER_2026-08-29_JUNIPER-ECOSYSTEM_TRAIN-EVAL-TEST-PARTITION-DESIGN.md`), so the whole
  dataset view a walk-forward fold slices by row index now has to be *rebuilt* rather than read.
  `juniper_recurrence_model.data.derive_full_split` is that reconstruction, and
  `sequence_data_from_arrays` calls it (`data.py:143`) on the path this app already uses
  (`juniper_recurrence/data.py:78`). It ships in juniper-recurrence-model 0.3.0. The ceiling was
  already `<0.4.0` (#159); this raises the floor off `0.1.5` in `dependencies`, `[torch]` and
  `[bench-torch]`, so the resolver can no longer pick a model that would 500 on `full`.

  **The row order is the load-bearing part, not the concatenation.** juniper-data's `equities` /
  `equities_seq` wrote `*_full` entity-major while their partitions are split-major, so a naive
  `concat(train, val, test)` holds the same rows in a different permutation — and cross-validation
  slices by row index, which would silently redistribute windows across folds. 0.3.0 stable-sorts on
  `ticker_code` to restore the producer's order.

- **`requirements.lock` regenerated** — `juniper-recurrence-model` 0.2.0 → **0.3.0** and
  `juniper-data-client` 0.4.2 → **0.5.0**. The lock's own header recorded this as KNOWN STALENESS at
  creation ("Regenerate this lock once it publishes"); both are now on PyPI, so that note is closed.
  Those two pins are the only changes and the count is unchanged at 31; the mandated arm64
  pre-flight (`util/ad-hoc/2026-09-08_lock_wheel_availability.py --python 3.13 --arch aarch64`)
  re-run clean, both new pins being pure-Python wheels. Without this the image build would fail
  `pip check`, since the lock pinned a version the bumped floor forbids.

- **`juniper-service-core` ceiling raised to `<0.8.0`** so 0.7.0 can be adopted. 0.7.0 introduces
  `WorkerCoordinator.release_worker_tasks`, which reclaims a worker's in-flight tasks on a clean
  `/ws/workers` disconnect or a mid-result abort rather than waiting out
  `task_reassignment_timeout`. This app imports only `SettingsBase` / `get_secret`
  (`juniper_recurrence/settings.py:32`), `TrainingLifecycle`
  (`routers/training.py:21`) and the app-factory surface (`app.py:26`); a grep for
  `juniper_service_core.workers` / `.websocket` returns zero hits, so this is a ceiling raise for
  adoptability, not a behaviour change here.

- **A request naming a split outside `train` / `val` / `test` / `full` is now a 422 at the request
  boundary**, instead of a `ValueError` raised much later and much deeper, inside the model loader,
  as a missing-NPZ-key error. `DatasetRef.split` was a bare `str`, so the HTTP edge accepted any
  string and the failure surfaced far from its cause — a 500-shaped outcome for what is simply a
  malformed request. It is now `Literal["train", "val", "test", "full"]`, which also lets the
  published OpenAPI schema advertise the four names rather than an open `string`. The default is
  unchanged (`train`), and a survey of the app, its tests and the client found **no** call site
  passing any other value, so nothing that worked before stops working.

- **`val` is now documented on `--split` and `DatasetRef.split`.** The three-way partition
  (`train` / `val` / `test`) has been the NPZ contract since juniper-data added `X_val`, but the
  CLI help advertised only `train/test/full` and the schema documented nothing at all — so the
  in-loop split was reachable but undiscoverable.

- **`full` remains valid, and is now described accurately.** It is served from the artifact's own
  `*_full` arrays when it has them, and otherwise rebuilt by
  `juniper_recurrence_model.data.derive_full_split` — which requires a `juniper-recurrence-model`
  carrying juniper-recurrence#150. Decision 11 (§9.5 of juniper-ml
  `notes/JUNIPER_2026-08-29_JUNIPER-ECOSYSTEM_TRAIN-EVAL-TEST-PARTITION-DESIGN.md`, implemented
  producer-side by juniper-data#369) retired the `*_full` family, so the rebuilt case is now the
  ordinary one; `POST /v1/crossval` depends on it (decision D-CV-4). The README's `/v1/crossval` row
  said "over the dataset's `_full` split", naming a key the producer no longer emits.

### Fixed

- **`util/check_image_cpu_only.py` let the `cuda-*` family through, and the merge job's
  digest-identity step accepted any number of linux images per pushed digest.** The 2026-09-07 CUDA
  worker image carried `cuda-toolkit`, `cuda-bindings` and `cuda-pathfinder` next to the `nvidia-*`
  wheels and `triton`; the census forbade only the latter two families, so an image carrying those
  three would have read `cuda_stack=0` (this image runs the census with `EXPECT_TORCH=absent`; the
  rule matters equally there). It now forbids `nvidia-*`, `cuda-*` and `triton`. `publish-image.yml`'s
  merge job also asserts that each pushed per-arch digest resolves to exactly **one** linux image
  whose architecture is the digest file's name, so a multi-platform index could never count an image
  the census did not run on as verified. Follow-up 6a of juniper-ml
  `prompts/thread-handoff_automated-prompts/HANDOFF_2026-09-08_container-registry-rollout-wave-2-opened-and-the-cuda-class-in-three-shapes.md`.

## [0.4.0] - 2026-08-08

### Added

- **W-11: `train` seeds its argparse defaults from the experiment YAML's `train:` block** (CLI experimentation plan §11 / Wave 3.6). An explicitly-passed CLI flag wins; an unset flag falls back to the YAML value; absent both,
  the existing settings/builder defaults apply (§5.1 precedence). Unknown `train:` keys are warned about on stderr, never applied silently. `--config`/`JUNIPER_RECURRENCE_CONFIG_FILE` threading is the Wave-3.3 mechanism;
  the Settings source fail-loud-validates the file first. Tests: `tests/test_w11_train_yaml_seeding.py`.

- **Wave 3.4: reference experiment YAMLs** under `conf/experiments/` (CLI experimentation plan §5.3/§14; the repo's
  first `conf/` directory): `irregular-sine-rff.yaml` (the §5.5 reference — RFF readout, 5-fold walk-forward CV,
  `save_model`, Grafana bridge), `irregular-sine-smoke.yaml` (the P1.3 smoke, live-proven 2026-08-07: exit 0 in 4.8 s,
  train r² 0.991 / 2-fold CV 0.987), and `delay-product-rff.yaml` (the DP-3 capacity-separation case — E-E).
  Each file validates against BOTH consumers: the app-side `ExperimentYamlSettingsSource` (`service:` projection,
  Wave 3.3) and the juniper-ml driver's `load_config` (§5.6).

- **Wave 3.3: experiment YAML config layer** (CLI experimentation plan §5.1/§5.2/§5.6, juniper-ml
  `notes/JUNIPER_2026-07-29_JUNIPER-ECOSYSTEM_CASCOR-RECURRENCE-CLI-TEST-VALIDATION-EXPERIMENTATION-PLAN.md`).
  New `ExperimentYamlSettingsSource` projects ONLY the experiment YAML's `service:` block into `Settings` with the
  ratified precedence `CLI/init > YAML > env > defaults` — the stock `YamlConfigSettingsSource` would silently no-op
  under this model's `extra="ignore"` with the experiment YAML's nested top level. Fail-loud validation before boot:
  unknown top-level blocks, `schema_version` (1..1), unknown `service:` keys, and the launcher-owned infra keys
  `host`/`port`/`juniper_data_url` are rejected (§5.6 rules 1/2/6). Activated only by the new
  `JUNIPER_RECURRENCE_CONFIG_FILE` env var — inert for every existing env/compose deployment (risk R-4) — with a new
  `--config PATH` flag on **both** the `serve` and `train` subcommands that sets the env var before either handler
  constructs `Settings()`. Adds the `PyYAML>=6.0` dependency (the app previously had no YAML reader).
  Tests: `tests/test_experiment_yaml_settings.py`.

## [0.3.0] - 2026-07-28

### Added

- **Application logging is now configured at startup** (audit H1). The app's FastAPI **lifespan**
  (via `juniper-service-core` 0.3.0's `create_app(lifespan=)`) calls
  `juniper_recurrence.logging_config.init_logging`, which configures the root logger from
  `settings.log_level` / the new `settings.log_format` — preferring the shared
  `juniper_observability.configure_logging` (structured-JSON with `request_id` correlation) when the
  `[observability]` extra is installed, and falling back to stdlib `logging` when it is not. Running in
  the lifespan covers both `juniper-recurrence serve` and a direct `uvicorn juniper_recurrence.app:app`.
  The train / predict / crossval routers now emit operational log lines (run start/complete with
  dataset, duration, and metrics; upstream-data failures; `409` lock contention; `503` torch-readout gaps).
- **`log_format` setting** (`JUNIPER_RECURRENCE_LOG_FORMAT`, default `"text"`; `"json"` for structured
  logs) selecting the logging output style.
- **Build-info provenance** (audit OBS-03). New `juniper_recurrence.provenance` module reads the
  `JUNIPER_RECURRENCE_GIT_SHA` / `JUNIPER_RECURRENCE_BUILD_DATE` environment variables (stamped into the
  image by the Dockerfile from the existing `GIT_SHA` / `BUILD_DATE` build-args) and threads them into
  `set_build_info(...)`, so the Prometheus `juniper_recurrence_build_info` Info metric now surfaces the
  deployed source revision — the foundation for ecosystem stale-image-drift detection (juniper-ml
  `notes/BUILD_PROVENANCE_DESIGN_2026-06-14.md`). Both are `None`/absent outside a provenance-stamped
  image (local dev / a bare `docker build`), matching the data / cascor / canopy siblings.
- **Domain Prometheus metrics** (audit OBS-04). New `juniper_recurrence.metrics` module registers
  train / predict / cross-validation counters (`juniper_recurrence_train_runs_total`,
  `juniper_recurrence_predict_requests_total`, `juniper_recurrence_crossval_runs_total`) plus
  last-value gauges (per-run duration and the final / eval-aggregate metrics such as `r2` / `mse`,
  keyed by a `metric` label) through `juniper_observability.register_or_reuse`. The training /
  predict / crossval routers record on each completed run and the collectors surface through the
  existing `/metrics` endpoint. Gated behind the optional `[observability]` extra exactly like
  `/metrics` itself: the `record_*` helpers are no-ops when the extra is absent, so an
  observability-less deployment is unaffected.
- **Blocking per-file coverage gate in CI** (per-file coverage rollout C-5; juniper-ml
  `notes/JUNIPER_ECOSYSTEM_PER_FILE_COVERAGE_ROLLOUT_SCOPING_2026-06-30.md`). `ci-recurrence-app.yml`
  now runs `juniper-coverage-gap-map --enforce`, failing the build if any source file drops below 90%
  statement coverage or any packaged sub-module below 95% pooled (statement-weighted) coverage. Added
  tests for the `POST /v1/predict` inline-`seq_lengths` and dataset-fetch-failure paths and the
  `api_keys` malformed-JSON / non-list validator branches to clear the bars — the predict router and
  settings module reach 100% statement coverage, with no source changes.

### Changed

- **`juniper-service-core` pin → `>=0.3.0,<0.4.0`** (was `>=0.1.0,<0.2.0`) to adopt the
  `create_app(lifespan=)` hook (service-core 0.3.0), used to run logging configuration in the app's
  FastAPI lifespan.
- **The `[test]` extra now self-references `[observability]`** so a bare `pip install -e ".[test]"`
  runs — rather than skips — the Prometheus-metrics and structured-JSON-logging tests
  (`test_metrics.py` / `test_obs04_metrics.py` / `test_logging.py`); the observability pin stays
  single-sourced in `[observability]`. Pre-gate fix for the per-file coverage rollout (C-5): the
  metrics / logging modules were under-measured when the optional extra was absent.

### Fixed

- **Pytest collection no longer depends on a starlette class existing** (DISC-1). The TST-5
  warnings-as-errors gate ignored starlette's httpx→httpx2 TestClient transition warning by class
  path (`ignore::starlette.exceptions.StarletteDeprecationWarning`); pytest imports that class at
  config parse, so any starlette release without it (as resolved on 2026-06-30) aborted collection
  before a single test ran. The ignore now matches the warning **message** against the builtin
  `Warning` category, which survives the class appearing, vanishing, or being re-parented across
  starlette releases; a reworded message degrades to a loud test failure instead of a collection
  death. Unblocks coverage measurement for the per-file-coverage rollout (juniper-ml scoping doc
  `JUNIPER_ECOSYSTEM_PER_FILE_COVERAGE_ROLLOUT_SCOPING_2026-06-30.md` §4).

## [0.2.0] - 2026-06-24

### Fixed

- **CLI `--rff-features` / `--rff-gamma` are now rejected without `--readout rff`** (P2c follow-up).
  The rule was enforced at the HTTP edge (422) but the `train` CLI silently dropped the RFF-only knobs
  on the linear readout. The check now lives in the shared `build_lmu_regressor`, so the CLI and HTTP
  behave identically (the CLI exits 2 with an error message).

### Added

- **HTTP readout enum — select the DP-3 readout over `/v1/train` and `/v1/crossval` (P2c).** The
  train + crossval request bodies (and the `train` CLI) accept `readout: "linear" | "rff"` plus the
  RFF params `rff_features` / `rff_gamma`; the service constructs the matching immutable readout spec
  (`LinearReadoutSpec` / `RFFReadoutSpec`) and passes it to `LMURegressor`. `readout` defaults to the
  back-compat linear readout (which uses `ridge`); `"rff"` selects the numpy nonlinear
  random-Fourier-feature readout (Rung 2a). `rff_features` / `rff_gamma` are rejected unless
  `readout="rff"`. Floor-bumps the model pin to `juniper-recurrence-model>=0.1.4` (the release that
  ships `RFFReadoutSpec`). See the DP-3 design §6 / §8a.

- **HTTP readout enum — `readout="mlp"`, the torch MLP readout (DP-3 P3).** Extends the `readout`
  enum on `POST /v1/train`, `POST /v1/crossval`, and the `train` CLI with `"mlp"` (Rung 2b), plus the
  optional MLP hyperparameters `mlp_hidden` / `mlp_weight_decay` / `mlp_lr` / `mlp_max_epochs` /
  `mlp_patience` (each defaults to the `MLPReadoutSpec` value; rejected unless `readout="mlp"`, and
  `ridge` is rejected with `"mlp"` since the MLP regularises via weight decay). Floor-bumps the model
  pin to `juniper-recurrence-model>=0.1.5` (the release that ships `MLPReadoutSpec`). The MLP needs
  torch **at runtime**, kept optional via a new **`[torch]` extra**
  (`pip install 'juniper-recurrence[torch]'`); a deployment without it still starts and rejects
  `readout="mlp"` with a clear **503** (the spec import itself is torch-free). See the DP-3 design §6
  and the evaluation findings §3.4.

- **Container image — `Dockerfile` + `.dockerignore` (OUT-4 / WS-7).** A multi-stage,
  slim (~77 MB) image. The LMU stack is numpy-only (no torch), so the build installs the
  app + the `[observability]` extra from PyPI with no CPU-torch lock dance. Runs as a
  non-root `juniper` user; `ENTRYPOINT ["juniper-recurrence"]` / `CMD ["serve"]` launches
  uvicorn on container port 8210 (the deploy compose maps host 8211 → container 8210). An
  HTTP `HEALTHCHECK` probes `/v1/health` with a 40s `start-period` (the pure-Python stack
  imports for ~10-15s before uvicorn binds). A new `Docker Build & Smoke Test` CI job in
  `ci-recurrence-app.yml` builds the image and asserts `/v1/health` → 200. This makes the
  published app deployable (the WS-7 compose integration — host 8211 — follows next).
- **`ridge="gcv"` at the API + CLI edge (DP-3 P1).** `POST /v1/train` / `POST /v1/crossval`
  (and `juniper-recurrence train --ridge gcv`) now accept `ridge="gcv"` in addition to a
  non-negative float — requesting the model's closed-form generalised-cross-validation selection
  of the readout L2 penalty. `default_ridge` widens to `float | Literal["gcv"]` (default `0.0`,
  unchanged); floats still validate `>= 0`.

### Changed

- **`juniper-recurrence-model` pin floor → `>=0.1.5`** (was `>=0.1.2`; ceiling unchanged at
  `<0.2.0`). 0.1.5 ships the full DP-3 readout spectrum — `ridge="gcv"`, the numpy RFF readout, and
  the torch MLP readout (the `[torch]` extra) — which the widened API selects at runtime.
  Publish-first: 0.1.5 must reach PyPI before this app change installs.

- **`[bench]` extra now pins `juniper-data>=0.9.0`** (was `>=0.6.0`). juniper-data 0.7.0
  publishes the synthetic Δt generators (#187/#188) + scaling-meta channel (#189), 0.8.0 adds the
  equities `regression_target` option (#195), and 0.9.0 ships the `delay_product` capacity
  generator (#203) the DP-3 nonlinear-readout benchmark requires — so the benchmark harness installs
  cleanly from PyPI (the editable-sibling / cross-repo-clone workaround is no longer needed).
  `>=0.9.0` is required (not just `>=0.7.0`): `EquitiesParams` ignores unknown kwargs (pydantic
  `extra='ignore'`), so an older pin would silently drop the new target and re-measure the raw
  non-stationary close.
- **Benchmark `equities_seq` re-bench — stationary target + regularized-readout LMU.** The
  real-data row now uses a stationary next-day **log-return** target and adds
  `lmu_var/fixed_d16_ridge1.0` rows for a fair comparison (the ratified ridge=0 synthetic primary
  bands are unchanged). Finding: the published r²≈−50 equities failure was dominantly an
  unregularized-readout artifact (ridge=0 — a model-core conformance default), not target
  non-stationarity; with a regularized readout on the stationary target the Δt-LMU reaches the
  efficient-market predictability ceiling (r²≈0) and beats linear ridge. See
  juniper-recurrence#28 and the juniper-ml findings doc §3.2.

## [0.1.1] - 2026-06-17

### Added

- **Cross-validation endpoint (`POST /v1/crossval` + `GET /v1/crossval/status`).** The indirect
  evaluation route: a dataset selection → synchronous walk-forward cross-validation over the
  `_full` split via `juniper_model_core.crossval.cross_validate` (a fresh `LMURegressor` per fold,
  held-out scoring, per-metric mean/std aggregate) → an aggregated result. Accepts
  `n_folds` / `scheme` (`expanding`|`rolling`) / `embargo` / `min_train` plus the LMU
  hyperparameters; the most recent result is persisted in-process and returned by
  `GET /v1/crossval/status`. Regression-generic (RK-6 — no `accuracy`, no `argmax`).
- **Prometheus `/metrics` endpoint (IP-allowlist gated).** When `metrics_enabled` is set, mounts a
  Prometheus exposition endpoint at `/metrics` via `juniper-observability` (the `[observability]`
  extra): `PrometheusMiddleware` records HTTP-request + build-info metrics, and `MetricsAuthMiddleware`
  IP-gates the path against `metrics_trusted_ips`. `/metrics` is exempt from the API-key
  `SecurityMiddleware` (service-core `EXEMPT_PATHS`, SEC-16) and IP-gated instead. Guarded — the app
  still runs (with a warning) when `juniper-observability` is absent.

### Changed

- **Δt contract validation is now mandatory.** Bumped the `juniper-data-client` pin to `>=0.4.2,<0.5.0` (the release that publishes `validate_npz_contract`) and removed the optional-import guard in `juniper_recurrence/data.py`: the full NPZ contract gate now always runs on a downloaded artifact, instead of silently falling back to model-side shape checks when the installed client lacked the validator. Closes roadmap I1 / D-2.
- **Adopt the juniper-model-core 0.2.0 cross-validation layer.** Bumped `juniper-model-core` to `[crossval]>=0.2.0,<0.3.0` (the app now imports `juniper_model_core.crossval` at runtime) and `juniper-recurrence-model` to `>=0.1.2,<0.2.0` (the crossval-capable model release that admits model-core 0.2.0).

## [0.1.0] - 2026-06-17

- **App skeleton (WS-4b PR-1).** New `juniper-recurrence` application distribution:
  the import package `juniper_recurrence/` with `Settings` (env prefix
  `JUNIPER_RECURRENCE_`, port 8210, Docker `_FILE` secret indirection, no
  `env_file=`), the `build_app()` factory wiring `juniper-service-core`'s
  `create_app` plus the canonical `RequestBodyLimit` → `SecurityHeaders` →
  `Security` middleware stack, the module-level `app` for uvicorn, and the
  `juniper-recurrence serve` CLI subcommand.
- CI workflow `ci-recurrence-app.yml` (lint + test matrix 3.12/3.13/3.14 + build).
- **Routes + data path + training (WS-4b PR-2).** The REST surface over the LMU:
  `POST /v1/train` (synchronous — `TrainingLifecycle(LMURegressor(...)).run(...)` inline,
  returns the `TrainResult`), `GET /v1/training/status`, `POST /v1/predict` (inline
  arrays or a dataset ref; continuous `ŷ`), `GET /v1/model` (topology + metrics), and
  `GET /v1/dataset` (descriptor). Backed by `state.py` (in-process model/result/event
  holder behind a lock), `events.py` (ring-buffer event sink), `data.py` (juniper-data-client
  → 3-D NPZ → model kwargs), and `schemas.py`. Adds the headless `juniper-recurrence train`
  CLI subcommand. All routes are regression-generic (RK-6: no `argmax`, no `accuracy`).
- **Publish workflow + docs (WS-4b PR-3).** `publish-recurrence-app.yml` publishes the
  app to PyPI on a `juniper-recurrence-v*` tag — TestPyPI first (hardened `--no-deps`,
  no-fallback install verification), then PyPI, via OIDC trusted publishing. README
  documents the full endpoint surface, the headless `train` CLI, and the publish flow.

### Notes

- The app pins published-PyPI upstreams directly (`juniper-service-core`,
  `juniper-model-core`, `juniper-recurrence-model`, `juniper-data-client`); no
  editable-sibling installs are required.
- The published `juniper-data-client 0.4.1` does not yet export `validate_npz_contract`
  (added upstream after 0.4.1); `data.py` guards the import and falls back to the model's
  `sequence_data_from_arrays` contract checks until the validator publishes.
- A `juniper-recurrence` entry in the `juniper-ml [servers]` extra follows in WS-7,
  after the app is on PyPI.
