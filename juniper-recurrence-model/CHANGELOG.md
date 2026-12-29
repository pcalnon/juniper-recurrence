# Changelog

All notable changes to the `juniper-recurrence-model` package are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
with [PEP 440](https://peps.python.org/pep-0440/) pre-release identifiers.

## [Unreleased]

### Changed

- **Importing `juniper_recurrence_model` adds a `NullHandler` to its top-level logger** (LR-85 of juniper-ml's
  `notes/JUNIPER_2026-12-24_JUNIPER-ECOSYSTEM_LOGGING-REQUIREMENTS.md`; PR 3.5 of
  `notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md`). The package still configures no
  other handler, level or file.
  - **A host that configures no logging no longer gets this package's WARNING and ERROR records on stderr.**
    Until now they reached it through `logging`'s last-resort handler. A host that configures logging, with
    `logging.basicConfig()` or its own handlers, gets every record as before.
  - `tests/test_logging_null_handler.py` imports the package in a fresh interpreter and asserts the one
    `NullHandler`, an unconfigured root logger, and no handler, level or `propagate = False` on any module logger.

## [0.8.1] - 2026-12-20

### Fixed

- **A 1-D `y` on the `ridge="gcv"` path is fitted as one target, as the fixed-`ridge` solves fit it**
  (juniper-recurrence#253, item 3). `LinearReadout(ridge="gcv")` and `RFFReadout(ridge="gcv")` now fit a 1-D `y` as
  the column `y[:, None]`, return a 1-D coefficient, `(p + 1,)`, and predict `(n,)`. On a null-model selection and on
  a grid-point one, the result is the 2-D fit's column, bit for bit. Before:
  - From 0.7.0 (#251), a null-model selection raised `IndexError: invalid index to scalar variable.`
  - Since `ridge="gcv"` arrived in 0.1.3, a grid-point selection broadcast the projections against the per-component
    shrinkage. The RSS summed over every pair of components, so the selected λ was not the column's: 0.00039 against
    0.0065 for the linear readout on the new tests' signal fixture, and 6.8e-05 against 0.019 for the RFF readout.
    The coefficient came back `(p + 1, rank)` and the predictions `(n, rank)`.
  - `LMURegressor` always passes a 2-D `y`, so a model, and the service, never reached this path.
  - The other two items of #253, the persisted selection mode and the joint multi-output null decision, are
    unchanged.

## [0.8.0] - 2026-12-05

### Added

- **`alignment`, an opt-in input alignment for the memory** (juniper-recurrence#247; R3 of juniper-ml's
  `notes/JUNIPER_2026-12-01_JUNIPER-RECURRENCE_LMU-EQUITIES-SKILL-STUDY.md`). A keyword of `LMURegressor`,
  `VariableStepLMUMemory.rollout` and `VariableStepLMUMemory.rollout_batch`, with the two values in
  `units.lmu_varstep.ALIGNMENTS`. `"previous"`, the default, holds `X[:, k-1]` over `(t[k-1], t[k]]`, as every
  release before this did, so the state read at a window's last step leaves out the window's last row. `"current"`
  holds `X[:, k]`, the paper's equation (4): the last row is read, and the first never enters.
  - `fit` and `predict` both use it. `LMUSerializer` saves it, and a file without it loads as `"previous"`. A release
    before this one reads a file saved with `"current"` as `"previous"`, without a warning, and predicts differently.
    `describe_topology()` reports it in `meta["alignment"]`.
  - **A file saved with `alignment="current"` loads without error under 0.7.0 and earlier**, whose loader ignores
    the key, as a `"previous"` model whose predictions differ. Do not restore such a snapshot into an older service.
  - The constant-column guard's drive scale (`_drive_scale`, juniper-recurrence#245) follows it.
  - Under `"current"` the model equals the study harness's prototype (`aligned_input`): bit for bit in the memory,
    and on all 24 of the study's g04 tasks under `"current"` (`linear` + `ridge="gcv"`, raw and `returns` inputs,
    the prototype's constant-column guard and null-model abstention) in every fold's r².
  - A new public keyword makes the next release a MINOR one.
  - `LMURegressor.alignment` is read-only after construction. A subclass that shifts its own input and sets
    `alignment` itself, as juniper-ml's study harness `ProtoLMU` does, would otherwise be shifted twice; it must pass
    `alignment=` to `LMURegressor.__init__` and stop shifting.

## [0.7.0] - 2026-12-04

### Added

- **`constant_columns`, an optional keyword of the public readouts' `fit`** (`LinearReadout` and `RFFReadout`, and
  `MLPReadout` with the `[torch]` extra; juniper-recurrence#245). It is a boolean mask with one entry per column of
  `M`, marking memory columns constant on the training fold, and the shipped readouts refuse any other value with
  `ValueError`. A rung that standardizes `M` holds a marked column at its train mean; the raw `ridge=0.0` solve
  ignores it. `LMURegressor.fit` computes the mask (the overridable `LMURegressor._constant_columns`) and passes it
  only to a `fit` that accepts it. The `Readout` protocol's `fit` signature is unchanged, so a readout written
  before this still conforms. A new public keyword makes the next release a MINOR one (see the Fixed entry below
  for the change it carries).

### Fixed

- **When GCV selects the null model, the readout now returns the intercept-only fit** (juniper-recurrence#246; R2
  of juniper-ml's `notes/JUNIPER_2026-12-01_JUNIPER-RECURRENCE_LMU-EQUITIES-SKILL-STUDY.md`). `_gcv_select` reported
  `null_model: true` when the intercept-only fit beat every grid point, yet still returned the fit at the best grid
  point, which "abstains" only while the features stay bounded. On the study's equities data one fold scored r²
  −3.9e13 at λ = 1,000 against −0.00017 for the intercept-only fit.
  - The returned coefficients are now every feature weight 0 and the bias at the train mean. This covers the
    `ridge="gcv"` linear and RFF readouts, which both select through `_gcv_select`. `ridge` still names the best grid
    point, and `null_model_` / `gcv_at_edge_` are unchanged.
  - A model saved after a null-model fit therefore persists that grid point. Loading it and refitting at the
    persisted `ridge` gives the grid point's fit, not the abstention; refit with `ridge="gcv"` to reproduce it. The
    saved model itself keeps abstaining, because its coefficients are persisted.
  - The decision is joint over the output columns, as the selection always was: with a multi-column target every
    column abstains together, a well-fitted one included.
  - Measured on the study's 12 development datasets, through the service path with this change: every fold r² of
    all 240 linear / `gcv` tasks (the d and theta axes) is bit-identical to the study's `null_abstain` prototype.
    Mean cv_r2 moves from −6.5e11 to −0.346 at theta 21, from −434 to −3.48 at d 3 and from −348 to −1.71 at d 6.
  - Two tests fitted the RFF readout to a pure-noise target and checked that different seeds give different
    predictions. Both seeds now abstain to the same mean. `test_rff_deterministic_from_seed` now uses a target with
    signal, and `test_rff_readout_differs_across_seeds` uses a fixed `ridge=1.0`.

- **A memory column whose train spread is tiny against its feature's scale is held at its train mean, instead of
  standardized by that spread** (juniper-recurrence#245; R1 of juniper-ml's
  `notes/JUNIPER_2026-12-01_JUNIPER-RECURRENCE_LMU-EQUITIES-SKILL-STUDY.md`). `_standardize_fit` replaced a train
  std only when it was exactly 0. A feature that did not move over a training fold (a 52-week low with no new low)
  gave memory columns whose train std was rounding noise: 6.4e-12 to 1.2e-8 on a level of 28.69 in the study's
  probe (2.2e-13 to 4.2e-10 of the input's scale). An evaluation row where the feature moved then landed 4e9 to
  2e10 sigma out of support, and the `ridge: gcv` readout scored fold r² of −2.0e13 to −3.9e13.
  - `LMURegressor.fit` marks a memory column constant when its train std is at most 1e-8 of its feature's drive
    scale. That scale is the largest magnitude of the feature's drive over the steps that reach the memory state
    read out: `u[k]` before the readout step and not followed by a zero gap. The readout step's own value, padding
    past `seq_lengths` and steps after the last `readout_mask` step never reach that state, so they do not set the
    scale.
  - `fit` passes the mask to the readout, which gives a marked column an infinite std. Its standardized value is
    then exactly 0 at fit and at predict, whatever the feature does later. The infinite std is persisted, so any
    version from 0.5.0 loading the saved model predicts the same.
  - The threshold is a robustness rule, not a rounding detector. A spread this small against its feature's scale
    cannot be standardized safely, whether it is rounding noise or the decayed trace of a move long before the
    window's end. At d 16 and theta 21 on the study's megacap5 pool (2017-2024, look-back 64), the guard holds 4
    `week52_low` columns whose spread an exact zero-order hold reproduces (to within 0.5%, up to 9.5e-9 of scale),
    beside 70 `cost_basis` columns whose spread is mostly rounding (10 to 268 times the exact hold's). Holding all 74
    moves that dataset's cv_r2 from −1.778 to −1.788; no fold shows skill either way.
  - Every rung that standardizes is covered: linear with a non-zero `ridge` (`"gcv"` included), RFF and MLP.
    `ridge=0.0`, the raw conformance baseline, is unchanged and still exposed: a train-constant feature that moves in
    evaluation can still move its predictions by orders of magnitude. `fit` logs the count at INFO and says whether
    the columns were held.
  - A readout whose `fit` takes no `constant_columns` keyword (written against the protocol before this change) is
    fitted as before, unguarded. The `Readout` protocol's `fit` signature is unchanged, so such a readout still
    conforms. The shipped readouts refuse a `constant_columns` that is not a boolean mask with one entry per column of
    `M`, raising `ValueError`.
  - A subclass whose memory block is several F·d banks side by side, as the study harness's `theta_multipliers`
    builds it, is guarded bank by bank. A block of any other width is not guarded, and `fit` logs that the guard is
    off. A subclass with another drive or column layout overrides `LMURegressor._constant_columns`.
  - The threshold is the study's tested 1e-8. On the study's 12 development datasets, over every crossval fold's
    training rows and theta 5, 10, 21 and the data-driven value, its decisions on the model's memory match those on an
    exact zero-order hold at d 16, and all but one at d 17 (theta 21). At d 18, 22 constant columns escape (20 at
    theta 5, 2 at theta 21); at d 19 and 20, 322 to 736 escape at theta 5, 10 and 21. The eigendecomposition route's
    own error passes 1e-8 of a feature's scale at d 17 (3.1e-8 to 3.6e-8; juniper-recurrence#248), and its spread
    across windows passes it at d 18 (1.75e-8 to 1.95e-8). At d 24 and d 32 that rounding puts a constant feature's
    columns at up to 1.7e-5 and 8.6e-3 of scale, more than the smallest spread of a moving feature's columns on the
    same memory (3.0e-7 and 8.2e-6), so no threshold separates them. So from d 18 `fit` logs a WARNING whenever the
    guard applies. Fix #248 first, then re-derive the threshold from what rounding remains.
  - Measured through the service path, with this change and #246's: all 324 of the study's guard tasks (linear `gcv`
    on the d and theta axes, linear at five fixed ridges, RFF at ridge 1 and `gcv`) ran and equal its `const_guard`
    prototype. 310 are bit-identical on every fold r², and the other 14 are within 4.5e-13 relative. Every task's
    fold r² is also bit-identical to this change's first version, whose scale counted every step.
    - At d 16, mean cv_r2 over the 12 datasets goes from −3.3e11 with #246 alone to −0.426 at theta 5, and from
      −4.2e11 to −18.0 at theta 10.
    - Theta 21 is −0.528, against −0.346 with #246 alone. In AAPL 2017-2024 at look-back 64, fold 2, removing the
      constant columns ends GCV's null-model selection, and the λ = 1,000 fit then scores −10.79 against the
      abstention's −0.0057. That −10.79 is the study's C.3 mechanism 3: a `total_shares` column far out of support in
      evaluation (|z| 823), which no 1e-8 guard sees.
    - Theta 42 stays at −1.04e5 with or without the guard. The columns that blow up there are not constant at 1e-8
      of scale, yet land far out of support in evaluation.
    - No row shows skill.

- **The TestPyPI import smoke installs the package's own runtime ranges.** `publish-recurrence-model.yml`
  installed `juniper-model-core>=0.1.0,<0.2.0` for the smoke while `dependencies` requires `>=0.2.0,<0.4.0`, so
  every publish since the floor rose to 0.2.0 smoked the wheel against a model-core its own metadata excludes.
  0.6.0's publish (run 39197693617) installed `juniper-model-core-0.1.0`, printed pip's "juniper-recurrence-model
  0.6.0 requires juniper-model-core<0.4.0,>=0.2.0, but you have juniper-model-core 0.1.0 which is incompatible",
  and passed: pip reports that conflict without failing. The smoke now installs `>=0.2.0,<0.4.0`, and
  `tests/test_publish_smoke_pins.py` fails when the smoke's by-name pins and `dependencies` disagree in name,
  range, extras or marker. `ci-recurrence-model.yml`'s change filter and `on.push` paths now name the publish
  workflow, so a PR that edits only the smoke line runs the test. Item 3 of juniper-ml's
  `prompts/thread-handoff_automated-prompts/HANDOFF_2026-11-06_recurrence-equities-0-8-1-published-owner-rulings-recorded-ml-floor-next.md`;
  the Overtoad approved the fix on 2026-11-06.

## [0.6.0] - 2026-10-19

### Added

- **`SequenceData` carries `ticker_code` and `window_end_date`, and the reader serves a composed
  `trainval` view** (W5.2 of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`,
  the model half). `sequence_data_from_arrays` / `load_sequence_npz` read `ticker_code_{split}`
  (the entity id) and `window_end_date_{split}` (the window's last day, a `YYYYMMDD` integer) when
  the artifact has them -- `(W,)`, integer dtype, else refused -- into two new optional fields;
  they are not fit kwargs but the `groups` / `order` keys for
  `juniper_model_core.crossval.walk_forward_folds`, so a panel's folds can be cut on the global
  date with every ticker's earlier windows in train. `split="trainval"` composes train | val the
  way `full` composes train | val | test (`derive_composed_split`, of which `derive_full_split` is
  now the `"full"` case): the cross-validation pool that leaves the final `test` partition for a
  single out-of-sample read. `full` is unchanged, row for row.

## [0.5.0] - 2026-10-19

### Changed

- **The linear readout standardises the memory block on the train fold whenever `ridge != 0.0`**
  (W5.8 (B) of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`;
  accepted by the Overtoad 2026-10-18). `LinearReadout` now applies the per-column train-fold mean / std
  (`_standardize_fit`, the statistics the RFF rung already used) to `M` before a `ridge > 0.0` or
  `ridge="gcv"` solve, and again at `predict`; the `extra` side-channel and the bias column are
  never standardised. The statistics ride `save_state` (`mean` / `std` arrays, a `standardized`
  descriptor flag), so a reload is bit-exact, and a pre-0.5.0 state without them predicts on the raw
  block as before. The `ridge == 0.0` min-norm path -- the bench's ratified conformance baseline and
  `LMURegressor`'s default -- is byte-identical to 0.4.0. Measured on the W5.1 equities artifact
  (five expanding folds, `reports/2026-10-05_recurrence-equities-cv-consensus/reconciler-rederive.json`
  in juniper-ml): GCV on the raw block aggregates **−247**, a fixed `ridge=1.0` on the standardised
  block **−192**, GCV on the standardised block **−0.195** (λ at the grid ceiling in every fold, the
  null-model abstention below) and **−8.8e12** for a standardised min-norm solve -- which is why the
  `0.0` path is left alone. A fixed non-zero `ridge` therefore fits a different, scale-invariant
  solution from 0.4.0's; `ridge="gcv"` still writes the selected λ back and persists it.

### Added

- **GCV reports an at-edge or null-model selection instead of moving the grid** (plan W5.9; the
  contract `juniper-recurrence` 0.6.x's `readout_diagnostics` already reads, juniper-recurrence#208).
  `_gcv_select` now also evaluates the λ → ∞ limit -- the intercept-only fit's GCV
  `n·‖yc‖² / (n − 1)²`, the one off-grid point that costs nothing -- and returns a `_GCVSelection`
  (`coef`, `ridge`, `gcv_best`, `gcv_null`, `at_edge`, `null_model`). A fitted `LinearReadout` /
  `RFFReadout` exposes **`gcv_at_edge_`** (the selected λ is the grid floor `1e-6` or ceiling `1e3`)
  and **`null_model_`** (the intercept-only fit beats every grid point, so the optimum lies beyond
  the ceiling and the returned fit, at the ceiling, abstains). Both are `None` -- *not determined*,
  never *false* -- after a fixed-`ridge` fit and on a readout rebuilt by `from_state`; neither is
  persisted. Either condition logs a WARNING from `juniper_recurrence_model.readouts`. `_GCV_GRID`
  is unchanged at `logspace(-6, 3, 60)`: on the equities artifact the optimum beyond the ceiling is
  the null model in every raw linear fold and three of five RFF folds, so "re-run off the ceiling"
  is unsatisfiable and a wider grid would only move the edge.

## [0.4.0] - 2026-10-10

### Changed

- **`auto` warns on a one-hot fallback; the `reg` default is deferred to ruling R8, because every
  juniper-data synthetic sequence generator emits its regression target as `y_*` (measured
  2026-10-05)** (plan W1.3; findings F-S2 / F-S8 of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`).
  `sequence_data_from_arrays` and `load_sequence_npz` take a keyword-only `target`. `"reg"`
  requires `y_reg_{split}` and otherwise raises
  `ValueError("regression target 'y_reg_{split}' missing")`; `"class"` requires `y_{split}`; and
  `"auto"`, the default, keeps the pre-W1.3 order — `y_reg_{split}`, else `y_{split}`. That
  fallback now logs a WARNING naming the split and both keys when `y_{split}` looks one-hot (2-D,
  at least two columns, every value 0 or 1): on a classification artifact it turns a regression
  run into a fit of the direction label, which used to happen silently. A continuous `y_{split}`
  is logged at DEBUG as the regression target. By default every artifact the old reader loaded
  resolves to the same target array as before.

  The plan recommends `"reg"` as the default (ruling R8). But all five juniper-data synthetic
  sequence generators (`irregular_sine`, `multi_sine`, `mackey_glass`, `ar_p`, `delay_product`)
  emit their regression target under `y_*` only (`juniper_data/generators/_sequence.py`,
  `window_regular_series` / `window_timed_series`); only `equities` / `equities_seq` add
  `y_reg_*`. The juniper-recurrence app passes no `target`, so under `"reg"` it refused all five —
  `POST /v1/train` → 422 `invalid dataset: regression target 'y_reg_train' missing`, reproduced
  through `bench/app_e2e.py`. The default is therefore R8's alternative, `"auto"`, pending the
  Overtoad's re-ruling. It lives in one constant, `juniper_recurrence_model.data.DEFAULT_TARGET`;
  moving to `"reg"` is that line plus the pin test `test_the_default_is_auto_pending_ruling_r8`,
  once the app passes `target` or the producer emits `y_reg_*`. The bench pins `"auto"` either way.

- **An unknown `split` is refused up front.** `sequence_data_from_arrays` (and so
  `load_sequence_npz`) accepts exactly `"train"` / `"val"` / `"test"` / `"full"` — the four the
  app's request schema admits (`SplitName`) — and raises
  `ValueError("split must be one of 'train' / 'val' / 'test' / 'full'; got ...")` for anything
  else, where a typo used to surface as `NPZ artifact is missing required key 'X_<typo>'`. Any
  other name used to load if the artifact carried matching keys; no caller in this repo or in
  juniper-ml passes one. The value now reaches the fallback log lines, and CodeQL's
  `py/log-injection` treats a comparison against a literal as the validation that makes that safe.

- **A `(W, 1)` `target_dt` and a float or bool `seq_lengths` are now refused** — the W1.4 mirror
  under Fixed below. The first was reshaped into place; the model truncated the second (a float)
  or read it as 0 / 1 (a bool). juniper-data emits neither: `target_dt` is `(W,)` `float32`, and
  `seq_lengths` is not emitted at all.

### Added

- **`DEFAULT_TARGET`, `TARGET_MODES` and the `TargetMode` alias** in `juniper_recurrence_model.data`
  (exported in its `__all__`), so a caller can name the modes and the default rather than repeat
  the strings.

### Fixed

- **`target_dt_{split}` and `seq_lengths_{split}` are validated, mirroring juniper-data-client's
  `validate_npz_contract`** (plan W1.4, finding F-S3). `target_dt` must be `(W,)`, finite and
  `>= 0`; `seq_lengths` must be `(W,)`, of an integer dtype, with every value in `[1, L]`. Both
  were read through a bare `.reshape(W)`. A NaN horizon reached the readout's design matrix and
  surfaced as an opaque `LinAlgError` ("SVD did not converge"); a `(W, 1)` array was reshaped into
  place without a word; and `LMURegressor` clips each `seq_lengths - 1` readout index into
  `[0, L - 1]`, so an out-of-range or float length read the wrong step instead of failing. The
  mirror's third rule, finite `dt`, was already enforced (0.2.0, audit MODEL-01). No `float32`
  check is added here — the reader consumes what the validator admitted.

## [0.3.0] - 2026-09-09

### Added

- **`derive_full_split` — public (exported in `__all__`), rebuilds the whole-dataset view that
  decision 11 retired** (juniper-recurrence#150; decision 11 is §9.5 of juniper-ml
  `notes/JUNIPER_2026-08-29_JUNIPER-ECOSYSTEM_TRAIN-EVAL-TEST-PARTITION-DESIGN.md`, implemented
  producer-side by juniper-data#369). It synthesizes the `*_full` family from whichever of
  `train` / `val` / `test` the artifact actually carries, composing only those base keys present in
  **every** present partition — a key missing from any one of them is skipped rather than
  half-built.

  **Row order is the whole difficulty, and it is not a concatenation.** juniper-data's `equities` /
  `equities_seq` generators wrote `*_full` **entity-major** (each ticker's train, then its val, then
  its test, ticker after ticker) while the partitions themselves are **split-major** (every ticker's
  train, then every ticker's val, …). A plain `concat(train, val, test)` therefore holds the same
  rows in a *different* order for any multi-ticker artifact, and cross-validation slices by **row
  index** — so the naive version would silently redistribute windows across folds, changing what the
  science measures rather than merely refactoring. So: concatenate, then **stable**-sort by
  `ticker_code`, which restores exactly the entity-major order the producer wrote. The sort is
  applied only when the artifact carries `ticker_code_<split>` for *every* present partition; the
  stability is load-bearing (numpy's default quicksort would permute equal keys arbitrarily).

  Where no `ticker_code` is present the plain concatenation is used — exact for any single-entity
  artifact, and the best available reconstruction otherwise. A producer-supplied `*_full` is
  **never overwritten**, so a legacy artifact keeps its own arrays byte for byte.

### Fixed

- **The regression target is now checked for finiteness, as `X` and `dt` already were.**
  `sequence_data_from_arrays` rejected non-finite features and non-finite `dt`, but read the target
  and passed it through unchecked. That asymmetry is the defect: a guard written to stop non-finite
  values reaching the model left the **target** open, and a NaN there produces a NaN loss on the
  first backward pass — the exact failure the `X` check prevents, arriving through the one door left
  unguarded.

  Worth closing rather than merely tidy because of the producer side: juniper-data#378 defaults
  `equities` to `fundamentals_fill="nan"`, and `y_reg` is derived from a price column, so a target
  built over a pre-filing span is NaN **by construction** rather than by accident.

  Pinned across **both** target keys — the loader prefers `y_reg_{split}` and falls back to
  `y_{split}`, and guarding only the preferred key would leave the fallback path unchecked. The
  fallback arm removes `y_reg_train` so it genuinely reaches that branch rather than skipping.
  Verified non-vacuous: neutering the check turns all four arms red.

- **`sequence_data_from_arrays(split="full")` / `load_sequence_npz(…, "full")` now derive the
  `*_full` family when the artifact does not carry it** (juniper-recurrence#150), instead of raising
  `NPZ artifact is missing required key 'X_full'`. juniper-data#369 stopped emitting that family, so
  without the fallback **every** artifact minted after it would fail this read — which is precisely
  how `POST /v1/crossval` (walk-forward folds over the `full` split, decision D-CV-4) would have
  died on every request. An artifact that still ships `*_full` takes the path it always took.

## [0.2.0] - 2026-07-28

### Changed

- **Blocking per-file coverage gate wired into both CI lanes** (per-file coverage rollout C-5;
  juniper-ml `notes/JUNIPER_ECOSYSTEM_PER_FILE_COVERAGE_ROLLOUT_SCOPING_2026-06-30.md`).
  `ci-recurrence-model.yml` now runs `juniper-coverage-gap-map --enforce`
  (`juniper-ci-tools>=0.6.0,<0.7.0`) in **both** the base `test` lane and the `test-torch` lane,
  failing the build if any source file drops below 90% statement coverage or any packaged
  sub-module below 95% pooled (statement-weighted) coverage. The two lanes gate the **union** of
  source files through their existing complementary coverage configs: the base lane's
  `[tool.coverage.run].omit` drops `_readout_mlp.py`, while `.coveragerc.torch`'s `[report] include`
  scopes the torch lane to exactly that module — so every packaged file is gated in exactly one
  lane, with none falling through the crack between lanes. No coverage lift was required — measured
  statement coverage is already 95.90–100% per file (base sub-module `juniper_recurrence_model`
  pooled 97.68%, `units` pooled 98.85%; `_readout_mlp.py` 97.42%; union `juniper_recurrence_model`
  pooled 97.61%). CI / packaging only — no runtime change, no version bump.

### Fixed

- **Input validation hardening (audit MODEL-01 / MODEL-04).** Non-finite (`NaN`/`Inf`) values in
  the `dt` timing channel — and in the feature drive — are now rejected with a clear `ValueError`
  in `VariableStepLMUMemory.rollout` / `rollout_batch` and in `sequence_data_from_arrays`
  (previously a `NaN` gap slipped past the bare `dt < 0` guard and silently produced `NaN`
  predictions / an opaque LAPACK error). `RFFReadout` now rejects `n_features_out < 1` instead of
  failing with a later `ZeroDivisionError`.

## [0.1.5] - 2026-06-23

DP-3 readout-spectrum, **phase P3** — the optional **torch MLP readout (Rung 2b)** plus the
`LMURegressor` validation plumbing that feeds it. Additive + backward compatible (the default readout
and the closed-form rungs are unchanged), hence a patch release. Ratified GO 2026-06-23
(`notes/JUNIPER_DECISIONS_RATIFIED_2026-06-23.md` D5, in juniper-ml) as capability insurance for future
complex / hybrid datasets — the current dataset catalog does not itself require it.

### Added

- **`MLPReadout` / `MLPReadoutSpec` (Rung 2b)** — an optional torch MLP readout behind a new `[torch]`
  extra (`torch>=2.10.0`, the ecosystem CVE-2025-3001 security floor; ships cp314 wheels). Architecture:
  `standardize(M) → GELU trunk (h→h) → linear head over [trunk | extra]`, with internal target
  standardization. Training is **CPU-only, single-threaded, float32, `use_deterministic_algorithms(True)`**,
  so an in-process save→load→predict round-trip is bit-exact within a machine (no cross-machine claim).
  State persists as **named numpy arrays** (never `torch.save`; the serializer loads with
  `allow_pickle=False`). `torch` is imported **lazily**, so the base package stays numpy-only and
  torch-free — the module is exercised by a separate optional `test-torch` CI job and omitted from the
  base coverage gate. New public exports: `MLPReadout`, `MLPReadoutSpec`. Use via
  `LMURegressor(readout=MLPReadoutSpec(…))`.
- **`Readout.fit` validation arguments** — the `Readout` protocol's `fit` gained optional
  `M_val` / `extra_val` / `y_val` keywords. The closed-form linear and RFF rungs accept and ignore them;
  the MLP rung uses them for **validation-driven early stopping** (relative `min_delta`, `patience`),
  keeping the best-validation weights.

### Changed

- **`LMURegressor.fit` plumbs `X_val` / `y_val` through to the readout.** When validation data is supplied
  (directly, or by the crossval / conformance harness), `fit` builds a held-out feature block and passes
  it to `readout.fit`. Optional `*_val` timing kwargs (`dt_val`, `target_dt_val`, `readout_mask_val`,
  `seq_lengths_val`) make the val block Δt-faithful; absent (the conformance / crossval convention) it
  falls back to the uniform-grid construction — adequate as an early-stop signal.
- **`TrainResult` reports the readout's true training diagnostics.** `n_epochs` reflects the readout's
  trained-epoch count (`getattr(readout, "n_epochs_", 1)`) and `stopped_reason` reflects how it stopped
  (`"early_stopping"` / `"max_epochs"` for the MLP). Closed-form readouts expose neither, so they read as
  the canonical single-solve `1` / `"converged"` — preserving the crossval `n_epochs == 1` invariant.
  When validation data is present, the `epoch_end` / `training_end` events carry a `val_metrics` payload.
- **Serializer registry now includes `"mlp"`** (lazily registered, so the base import never pulls in
  torch). The MLP persists its layer weights/biases + standardization stats as float32 `readout__*`
  arrays + a `meta["readout"]` descriptor; bit-exact lossless serialization is gated by an `MLPReadout`
  conformance subclass. `model._coef` is `None` for the (nonlinear) MLP readout, as for any nonlinear rung.

## [0.1.4] - 2026-06-21

DP-3 readout-spectrum, **phase P2a** — the numpy **nonlinear** readout (Rung 2a). Additive +
backward-compatible (the default readout is unchanged), hence a patch release.

### Added

- **`RFFReadout` / `RFFReadoutSpec` (Rung 2a)** — a numpy nonlinear readout:
  `standardize(M) → random Fourier features → ridge`. `φ(M) = √(2/D)·cos(standardize(M)·W + b)`
  with `W ~ 𝒩(0, γ²I)`, `b ~ U[0, 2π)` sampled once at `fit` from the model's `random_seed`
  (data-independent, fixed across folds — cross-fold safe via the immutable spec). The design matrix
  is `[ φ(standardize(M)) | target_dt | 1 ]`: the RFF map applies to the memory block only;
  `target_dt` and the bias stay linear (D-WS4-2). Use via `LMURegressor(readout=RFFReadoutSpec(…))`.
  New public exports: `RFFReadout`, `RFFReadoutSpec`.
- **Bandwidth selection** — `γ` via the median heuristic on standardized `M` (`gamma="median"`,
  default; ridge/GCV cannot select `γ`), or a fixed float. The readout penalty is **GCV-selected by
  default** (`ridge="gcv"`); ridge is mandatory for this rung (`γ`/`D` are high-variance).
- **Mandatory per-column standardization of `M`** (train-fold-only; zero-variance columns guarded to
  std=1 so predictions stay finite) — keeps the isotropic `W` from being dominated by the
  high-energy low-order Legendre columns (≈25× RMS spread).

### Changed

- **Serializer registry now includes `"rff"`.** `RFFReadout` persists `W`, `b`, the standardization
  stats, and the solved coefficients as float64 `readout__*` arrays + a `meta["readout"]` descriptor
  (`kind`, `gamma`, `ridge`, `n_features_out`). Bit-exact lossless serialization for the
  `cos`-of-matmul path is **gated by an RFF conformance subclass** (in-process; no cross-machine
  claim). `D` is capped to the fold size (`p/n` guard; ridge handles the remainder). `model._coef` is
  `None` for the (nonlinear) RFF readout, as for any non-linear rung.

## [0.1.3] - 2026-06-20

DP-3 readout-spectrum, **phase P1** (design-of-record
`notes/JUNIPER_RECURRENCE_DP3_READOUT_SPECTRUM_DESIGN_2026-06-20.md` in juniper-ml). Makes the LMU
regressor's only trained surface — its *readout* — a configurable spectrum, and ships the cheap
data-ranked lever (a GCV-selected regularised linear readout). **Fully backward compatible**: an
additive, optional API — hence a patch release (stays inside every existing `<0.2.0` consumer pin).

### Added

- **Readout-spec API** (`juniper_recurrence_model.readouts`): the `Readout` / `ReadoutSpec`
  protocols, `LinearReadout`, and the immutable `LinearReadoutSpec(ridge=…)`. `LMURegressor` now
  accepts an explicit `readout=<spec>` (a *spec*, not a live object — so a spec shared across
  cross-validation folds can never leak one fold's fitted weights into another). New public exports:
  `Readout`, `ReadoutSpec`, `LinearReadout`, `LinearReadoutSpec`, `RidgeParam`.
- **GCV ridge selection** (`ridge="gcv"`): closed-form generalised-cross-validation choice of the
  readout L2 penalty at `fit` — one SVD of the (centred) design matrix + a 1-D log-grid search, no
  held-out split and no inner-CV refit. The selected λ is written back to `model.ridge` and persisted
  in the serialized metadata (retraining fidelity). Resolves juniper-recurrence#28.

### Changed

- **`LMURegressor` delegates its readout** to the spec (the fixed Δt LMU memory rollout is unchanged).
  `LMURegressor(d, theta, ridge=…)` remains **byte-identical** to the pre-DP-3 model (the default
  `LinearReadoutSpec(ridge=0.0)`); `ridge` widened to `float | Literal["gcv"]`. The readout receives
  the memory block `M` only; `LMURegressor` keeps owning `target_dt` (a linear side-channel appended
  after any nonlinearity) and the bias column (preserves D-WS4-2). `model._coef` is now a read-only
  forwarding property to the linear readout's coefficients (`None` before fit / for nonlinear readouts).
- **Serializer schema 2.** `LMUSerializer` now persists the readout's own state as namespaced
  `readout__*` arrays + a nested `meta["readout"]` descriptor (with a `kind` tag), reconstructed via a
  readout registry on load. **Pre-DP-3 `.npz` files still load** (a top-level `coef` + no
  `meta["readout"]` falls back to a linear readout from `meta["ridge"]`). Topology gains a nested
  `meta["readout"]={"kind": …}`; the LMU envelope keys (esp. `meta["d"]` = memory order) stay frozen.

## [0.1.2] - 2026-06-17

### Changed

- **Adopt the `juniper-model-core` 0.2.0 cross-validation layer.** Widened the `juniper-model-core`
  dependency ceiling to `<0.3.0` (admits 0.2.0) and added `juniper-model-core[crossval]>=0.2.0` to
  the `[test]` extra. The model's runtime surface is unchanged.

### Added

- **Cross-validation second-implementer proof** (`tests/test_crossval.py`). Drives `LMURegressor`
  through `juniper_model_core.crossval.cross_validate` over a 3-D Δt fixture with
  `aux={dt, target_dt, seq_lengths}`, confirming the generic fold executor slices the auxiliary
  arrays per fold and engages the Δt path on a real model (with a shuffled-`dt` guardrail and a
  determinism check).

## [0.1.1] - 2026-06-17

### Fixed

- **README API drift** — the quick-start referenced `FixedOrderLMURegressor`, `LMURegressorSerializer`,
  and `tests/test_lmu_conformance.py`, none of which exist; the public API is `LMURegressor` /
  `LMUSerializer` (`tests/test_conformance.py`). The documented import and both runnable examples now
  execute against the real 0.1.0 surface.

## [0.1.0] - 2026-06-15

### Added

- **Initial package scaffold** for the juniper-recurrence model-specific core, homed as a
  same-named subdirectory of the `juniper-recurrence` repo (mirroring the `juniper-cascor-protocol`
  precedent).
- **`juniper_recurrence_model.units.VariableStepLMUMemory`** + **`lmu_matrices`** — the Δt-native
  Legendre Memory Unit (Approach-C): the fixed closed-form LegT state matrices and their exact
  variable-step zero-order-hold discretisation via a one-time eigendecomposition. C1-clean
  (no ODE solver, no autodiff-through-solver; `A`/`B` never trained). numpy-only.
- **`VariableStepLMUMemory.rollout_batch`** — batched, multi-channel eigenbasis ZOH rollout
  reused by the regressor; per-(sample, feature) parity-tested against `rollout`.
- **`juniper_recurrence_model.LMURegressor`** — the fixed-order Δt-native LMU **regressor**
  implementing `juniper-model-core`'s `TrainableModel` (WS-4). Per-feature identity read-in
  (each feature drives its own order-`d` memory through the shared fixed `A`/`B`/θ), a fixed
  LMU-memory rollout, and a **closed-form least-squares readout** (the only trained surface),
  with `target_dt` as an optional readout feature (D-WS4-2). `theta` is **data-driven by default**
  (the median per-window elapsed time) or may be pinned. `predict(X, *, dt=…)` widens the contract
  with optional sequence keywords (`dt`/`target_dt`/`readout_mask`/`seq_lengths`; uniform-`dt`
  fallback when omitted). Regression-only metrics (`mse`/`rmse`/`mae`/`r2`/`loss`); never
  `accuracy` (RK-6). numpy-only (closed-form, no torch).
- **`juniper_recurrence_model.LMUSerializer`** — lossless `.npz` + JSON serializer (readout
  coefficients + hyperparameters; the fixed memory is recomputed from `d`/θ on load).
- **`juniper-model-core>=0.1.0,<0.2.0`** runtime dependency (the shared `TrainableModel` /
  `ModelSerializer` contract + the conformance kit; on PyPI). Still autodiff-free.
- **`juniper_recurrence_model.load_sequence_npz`** + **`SequenceData`** — a lean, numpy-only loader
  for the WS-1 3-D sequence NPZ contract (per-split `X` / `y_reg` / `dt`-or-`t` / `target_dt` /
  `seq_lengths`) that feeds `LMURegressor` via `SequenceData.fit_kwargs()`. **No juniper-data-client
  dependency**; data-client's `validate_npz_contract` stays the app's authoritative fetch-path
  validator. This is the §9.1c consumer wiring — *juniper-recurrence* ingests the irregular-Δt 3-D
  contract (cascor stays 2-D and untouched).
- **End-to-end test** (`tests/test_sequence_data.py`): synthesises an `equities_seq`-shaped 3-D NPZ,
  loads it, and trains/predicts `LMURegressor` end-to-end (plus loader round-trip, `t`→`dt`
  derivation, `y_reg`/`y` fallback, and contract-violation rejections).
- **Model tests** (`tests/test_lmu_model.py`): batched-rollout parity, linear-over-memory
  recovery, determinism, overfit-tiny, bare-`predict(X)`, ridge path, `seq_lengths`/`readout_mask`
  selection, regression-only metrics, topology validity, serializer round-trip, input validation,
  and the **R-Δt-3 shuffle-`dt`** guardrail (predictions degrade when the gaps are reordered —
  proof the model uses timing).
- **Conformance tests** (`tests/test_conformance.py`): subclasses model-core's
  `TrainableModelConformance` against `LMURegressor` over `tiny_regression_3d`, running every
  contract check (isinstance, task_type, fit→`TrainResult`, fit/predict/metrics round-trip,
  predict output shape, metric keys, the RK-6 no-classification-assumptions guard, renderable
  topology, legal event ordering, lossless serialization round-trip).
- **Conformance tests** (`tests/test_lmu_grid_invariance.py`): matrix stability, delayed-sinusoid
  reconstruction (`e_reg < 0.05`), grid-invariance (`e_irr < 3·e_reg + 0.02`), and the **§9.1a
  fixed-Δt negative control** — a `FixedStepLMUMemory` foil (baked at the mean gap) that degrades
  ~2-4× on the irregular grid, proving the per-step Δt adaptation does real work. Numerics match
  the verified reference `util/ad-hoc/verify_delta_t_reference_code.py` in juniper-ml.

### Notes

- **WS-0 ratified 2026-06-14.** The WS-4 model layer is the fixed-order LMU regressor
  (`LMURegressor`). A concurrent-session duplicate (`FixedOrderLMURegressor` / `models/`) was
  **consolidated away** in favour of `LMURegressor` — it carries the ratified D-WS4-2 `target_dt`
  readout feature plus `seq_lengths`/`ridge`/batched rollout; the duplicate's data-driven-`theta`
  default was grafted across. Deferred to later WS-4 increments / workstreams: dense
  many-to-many readout, a trained projection read-in / nonlinear readout (the point at which torch
  enters) and the `juniper-service-core`-backed service/app layer. See the WS-4 build plan `notes/JUNIPER_RECURRENCE_WS4_MODEL_BUILD_PLAN_2026-06-15.md`
  (juniper-ml).
- **§9.1a fixed-Δt negative control: DONE** — ported from the juniper-ml POC into
  `tests/test_lmu_grid_invariance.py` (the degradation *ratio*, not the lenient gate, is the signal).
- **§9.1c reframed + addressed here.** The 3-D/Δt consumer is *juniper-recurrence* (the
  `load_sequence_npz` path), **not cascor** — cascor stays the stateless 2-D feed-forward model.
  The earlier "cascor 3-D ingestion gate" analysis (juniper-ml notes) proved cascor cannot cheaply
  ingest 3-D, which is exactly the justification for a *separate* recurrence model; grafting
  recurrence onto cascor (the deferred §4.2 grown-cascade research) is the only thing that would
  touch cascor, and it is explicitly out of scope here.

[Unreleased]: https://github.com/pcalnon/juniper-recurrence/compare/juniper-recurrence-model-v0.1.0...main
[0.1.0]: https://github.com/pcalnon/juniper-recurrence/releases/tag/juniper-recurrence-model-v0.1.0
