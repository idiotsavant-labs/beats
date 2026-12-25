# Adding a New Model Corpus

Copy this `_template/` folder to `corpora/models/<model-slug>/` (for example `corpora/models/qwen3.5-0.8b/` or `corpora/models/llama-3.2-3b/`).

1. Update `manifest.json`:
   - Set `"id": "model:<model-slug>"` and `"model_target"`.
   - Choose `"extends"`:
     - `["default"]` for pure prose / reasoning / OOD / adversarial testing (22 universal cases, zero tools needed).
     - `["default", "domain:ops_20tools_es"]` if the model supports the 20-tool Spanish ops schema.
2. Add optional `model_cases.json` (`{"cases": [...]}`) for probes targeting quirks specific to that architecture or quantization.
3. Add optional `overrides.json` (`{"overrides": {"case_id": {"max_tokens": 192}}}`) to tune budgets or unconstrained probes without duplicating base cases.
4. Validate your corpus:
   ```bash
   beats corpora validate
   beats corpora show model:<model-slug>
   ```
