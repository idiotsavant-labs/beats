# Contributing to BEATS

Thank you for helping grow **BEATS** (*Behavioral & Epistemic Analysis Test Suite*)!

## Guiding Principles

1. **Zero Heavy Dependencies**: Core `beats/` must rely strictly on the Python standard library + `numpy`. Never add `torch`, `scipy`, `scikit-learn`, `matplotlib`, or `codi_runtime` as required dependencies.
2. **Engine-Agnostic Core**: Keep `beats/calibration.py`, `beats/grader.py`, `beats/state.py`, `beats/charts.py`, and `beats/compare.py` 100% engine- and domain-agnostic. Optional runtime adapters belong in `beats/backends.py`.
3. **Git-Friendly Disk Corpora**: Store all diagnostic suites as formatted JSON files under `corpora/` with 2-space indentation and trailing newlines.
4. **Zero-GPU Unit Tests**: Every test in `tests/` must pass cleanly with `CUDA_VISIBLE_DEVICES=""`.

## Adding a New Model Corpus

1. Copy `corpora/models/_template/` to `corpora/models/<model-slug>/`.
2. Edit `manifest.json` (`id`, `name`, `model_target`, `extends`).
3. Add model-specific probes in `model_cases.json` and parameter/budget tweaks in `overrides.json`.
4. Validate and test:
   ```bash
   make validate-corpora
   make test
   ```
5. Optionally include a sanitized `reference_baseline.json` (ensure no local filesystem paths like `/home/...` appear in the file).

## Pull Request Checklist

- [ ] `make validate-corpora` passes with 0 errors.
- [ ] `make test` passes with `CUDA_VISIBLE_DEVICES=""`.
- [ ] `make demo` generates all 5 SVGs, `beats_dashboard.html`, and passes CI gates.
- [ ] No private local paths or large binary artifacts (`.npz`, model weights) committed.
