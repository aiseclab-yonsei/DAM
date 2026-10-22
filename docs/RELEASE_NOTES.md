# Public code preparation

Prepared from `DAM_artifact_submission_no_checkpoints` on 2026-10-20.

## Changes from the submission

- Promoted `src`, `scripts`, `configs`, `tests`, dependency files, and license notices to repository-level locations.
- Replaced submission-facing instructions with public installation and workflow documentation in English.
- Renamed paper-table profiles to descriptive evaluation/ablation profiles; removed a duplicate LLaVA training configuration and submission-only claim wrappers.
- Excluded benchmark CSVs, retaining reference hashes and adding a validated import/check script.
- Added a benign one-input base-model example, ignore rules, environment-variable template, citation metadata, and CPU-only CI.
- Updated obsolete stage descriptions and a misleading reference-model comment without changing model-stage calculations.

## Validation performed

- 20 unit tests passed with Python 3.11.14.
- 25 configurations and 50 stage plans resolved without launching workers.
- All three reference benchmark files passed import/check verification in a temporary directory; no benchmark CSV was added to this release.
- `uv lock --check --offline` passed with the preserved dependency files.
- Bundled asset hashes, Python compilation, shell syntax, and relative documentation links passed.
- Stage AST comparison, ignoring module descriptions and print messages, matched the source implementation.

No full GPU training, model evaluation, or paid API run was executed during packaging. CI configuration was added but has not yet run on GitHub. The implementation scope and numerical conventions are described in [IMPLEMENTATION.md](IMPLEMENTATION.md).
