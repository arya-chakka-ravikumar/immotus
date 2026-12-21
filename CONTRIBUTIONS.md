# Contributions and AI disclosure

This file marks who wrote every file and function in this package, for the
ISEF Form 2A, the Regeneron STS AI disclosure and any later publication.

- **AI-written** = written by Claude (Anthropic) in claude.ai at Arya's request. The
  package refactor and all code marked New were written by Claude Opus 5.5. Every source file also starts with a one-line AI-written header.
- **Arya** = written by Arya.
- **Origin** says whether the code was moved from the Awake but Still research
  code (itself AI-written, 2026-12-15 to 2026-12-20) or is new in the package.

All analysis choices (bin size, drift filter, lags, region thresholds, QC rules,
which sessions are exploration vs confirmation) are Arya's; the code implements them.
The README and docs/ are headings only; their text is Arya's to write.

Arya: if you change any file or function, edit its row (Author: Arya, or
AI-written, edited by Arya) and add the date. Keep your prompt log up to date.

## Files and functions

### `src/immotus/__init__.py`
- Author: AI-written
- Origin: New (2026-12-21)

### `src/immotus/io/__init__.py`
- Author: AI-written
- Origin: New (2026-12-21)

### `src/immotus/session.py`
- Author: AI-written
- Origin: Moved from code/awake/preprocess.py and code/awake/layer1.py, unchanged; `save_binned` factored out of preprocess(); `from_arrays` new
- Functions and classes (all AI-written):
  - `_bin_mean`
  - `_fill`
  - `save_binned` (new 2026-12-21)
  - `load_binned`
  - `from_arrays` (new 2026-12-21)
  - `rebin`
  - `epoch_mask`
  - `still_mask`

### `src/immotus/ridge.py`
- Author: AI-written
- Origin: Moved from code/awake/ridge.py, unchanged
- Functions and classes (all AI-written):
  - `_zte`
  - `block_folds`
  - `_svd_fit`
  - `_coefs`
  - `_inner_sse`
  - `_predict`
  - `_predict_all_alphas`
  - `decode_block_cv`
  - `shift_matrix`

### `src/immotus/baseline.py`
- Author: AI-written
- Origin: Moved from code/awake/layer1.py, unchanged (3 helpers moved to session.py); `BaselineConfig` alias new
- Functions and classes (all AI-written):
  - `class L1Config`
  - `L1Config.tag`
  - `_hp`
  - `prepare`
  - `_score`
  - `groups`
  - `run_session`
  - `lag_scan`
  - `BaselineConfig (alias)` (new 2026-12-21)

### `src/immotus/movement.py`
- Author: AI-written
- Origin: Moved from code/awake/layer2.py, unchanged; `MovementConfig` alias new
- Functions and classes (all AI-written):
  - `class L2Config`
  - `L2Config.tag`
  - `movement_matrix`
  - `residualize`
  - `run_session`
  - `MovementConfig (alias)` (new 2026-12-21)

### `src/immotus/stats.py`
- Author: AI-written
- Origin: Moved from code/awake/stats.py, unchanged
- Functions and classes (all AI-written):
  - `bh_fdr`
  - `boot_ci`
  - `mouse_level`

### `src/immotus/reference.py`
- Author: AI-written
- Origin: Moved from code/awake/decode.py + code/awake/session.py (the pilot versions), unchanged
- Functions and classes (all AI-written):
  - `block_folds`
  - `lagged`
  - `_z`
  - `decode_cv`
  - `shift_null`
  - `probes`
  - `_interp`
  - `load_session`
  - `smooth`
  - `highpass`

### `src/immotus/io/ibl.py`
- Author: AI-written
- Origin: Moved from code/awake/data.py + code/awake/preprocess.py, unchanged except the save step calls session.save_binned
- Functions and classes (all AI-written):
  - `_download`
  - `class BWMIndex`
  - `BWMIndex.__init__`
  - `BWMIndex.clusters`
  - `BWMIndex.session_path`
  - `BWMIndex.find`
  - `BWMIndex.fetch`
  - `pupil_qc`
  - `probes`
  - `_speed`
  - `preprocess`

### `src/immotus/io/allen_vbn.py`
- Author: AI-written
- Origin: Moved from code/awake/vbn.py, unchanged except the save step calls session.save_binned
- Functions and classes (all AI-written):
  - `good_units`
  - `preprocess_vbn`

### `src/immotus/io/nwb.py`
- Author: AI-written
- Origin: New (2026-12-21)
- Functions and classes (all AI-written):
  - `_get`
  - `_series`
  - `_event_times`
  - `_open`
  - `_unit_regions`
  - `load_nwb`

### `src/immotus/estimators.py`
- Author: AI-written
- Origin: New (2026-12-21)
- Functions and classes (all AI-written):
  - `_choose_alpha`
  - `class _RidgeMap`
  - `_RidgeMap.__init__`
  - `_RidgeMap.predict`
  - `class BlockRidgeDecoder`
  - `BlockRidgeDecoder.__init__`
  - `BlockRidgeDecoder.fit`
  - `BlockRidgeDecoder.predict`
  - `class MovementIndependentDecoder`
  - `MovementIndependentDecoder.__init__`
  - `MovementIndependentDecoder._resid`
  - `MovementIndependentDecoder.fit`
  - `MovementIndependentDecoder.predict`
  - `MovementIndependentDecoder.residual_target`
  - `MovementIndependentDecoder.score`
  - `cross_validated_scores`

### `src/immotus/benchmark.py`
- Author: AI-written
- Origin: New (2026-12-21)
- Functions and classes (all AI-written):
  - `run_sessions`
  - `region_table`
  - `_slow`
  - `synthetic_sessions`

### `benchmarks/run_benchmark.py`
- Author: AI-written
- Origin: New (2026-12-21)
- Functions and classes (all AI-written):
  - `locked_config`
  - `plot_regions`
  - `compare`
  - `exploration`
  - `synthetic`

### `tests/conftest.py`
- Author: AI-written
- Origin: New (2026-12-21)
- Functions and classes (all AI-written):
  - `data_dir`

### `tests/test_core.py`
- Author: AI-written
- Origin: Moved from code/tests/test_core.py (decoding, movement, stats tests), unchanged
- Functions and classes (all AI-written):
  - `slow`
  - `test_ridge_matches_sklearn`
  - `test_block_folds_gap_and_cover`
  - `test_signal_is_found`
  - `test_null_is_calibrated_on_unrelated_slow_signals`
  - `test_movement_removal_kills_movement_only_signal`
  - `test_movement_removal_keeps_independent_arousal`
  - `test_bh_fdr`
  - `test_unit_silent_in_training_does_not_explode`

### `tests/test_pilot.py`
- Author: AI-written
- Origin: New (2026-12-21)
- Functions and classes (all AI-written):
  - `pilot`
  - `test_inputs_match_pilot_shape`
  - `test_movement_to_pupil`
  - `test_layer1_and_layer2_per_group`
  - `test_layer2_shift_null`

### `tests/test_reproduce_project.py`
- Author: AI-written
- Origin: New (2026-12-21)
- Functions and classes (all AI-written):
  - `locked`
  - `compare`
  - `session_and_rows`
  - `test_layer2_matches_research_pipeline`
  - `test_array_interface_matches_session_interface`
  - `test_research_pipeline_sessions`

### `tests/test_session_io.py`
- Author: AI-written
- Origin: New (2026-12-21)
- Functions and classes (all AI-written):
  - `toy`
  - `test_from_arrays_fields`
  - `test_from_arrays_checks_lengths`
  - `test_save_load_roundtrip`
  - `test_rebin_sums_counts_and_averages_behaviour`
  - `test_nwb_loader`

### `tests/test_benchmark_estimators.py`
- Author: AI-written
- Origin: New (2026-12-21)
- Functions and classes (all AI-written):
  - `test_region_table_arithmetic`
  - `synthetic_rows`
  - `test_synthetic_movement_only_region_disappears`
  - `test_synthetic_ordering`
  - `_data`
  - `test_block_ridge_matches_one_fold_of_decode_block_cv`
  - `test_movement_independent_decoder_matches_residualize`

## Other files

| File | Author | Notes |
|---|---|---|
| `pyproject.toml`, `.gitignore` | AI-written | packaging metadata |
| `LICENSE` | Standard BSD-3-Clause text | license chosen by Arya; copyright Arya Chakka Ravikumar |
| `README.md`, `docs/*.md` | Headings AI-written; text: Arya | headings only so far |
| `tests/data/pilot_inputs.npz` | Generated by AI-written code | pilot session c23b4118 model inputs, rebuilt with `reference.load_session` from the IBL index downloaded 2026-12-15 |
| `tests/data/pilot_summary.json` | Output of the AI-written pilot script | copied unchanged from results/pilot |
| `benchmarks/results/synthetic/*` | Generated by AI-written code | numbers and figures only, no interpretation |

## Log

| Date | What | Who |
|---|---|---|
| 2026-12-22 | Exploration-set results and the exploration test session removed before going public (history rewritten so they are in no commit) | AI-written (Claude), at Arya's request |
| 2026-12-21 | Package created from the research code; NWB loader, estimators, benchmark and tests added | AI-written (Claude), decisions by Arya |
