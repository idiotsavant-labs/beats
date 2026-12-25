# BEATS Layered Disk Corpora (`corpora/`)

BEATS stores all diagnostic suites as **plain, Git-versioned JSON files on disk** — no external database, no binary lock-in, and clean PR diffs when adding new models or domains.

## 3-Layer Inheritance Architecture

```text
corpora/
├── default/                       # Layer 1: Universal model- & domain-agnostic probes
│   ├── manifest.json              #   (22 cases: prose, OOD fabrications, loops, overthink, adversarial)
│   └── universal_core.json
├── domains/                       # Layer 2: Reusable tool-calling / domain packs
│   └── ops_20tools_es/            #   (34 cases: audio, calendar, devops, Estado: grounding, ambiguity)
│       ├── manifest.json
│       ├── tools_schema.json
│       └── cases.json
└── models/                        # Layer 3: Model-specific compositions, probes & overrides
    ├── qwen3.5-4b/                #   (extends default + domain:ops_20tools_es + 4 model cases = 60 cases)
    │   ├── manifest.json
    │   ├── model_cases.json
    │   ├── overrides.json
    │   └── reference_baseline.json
    └── _template/                 #   Copy-paste starter for new models (0.8B, 9B, 27B, Llama, Gemma...)
```

### How Resolution Works

When you run:

```bash
beats run --corpus model:qwen3.5-4b --profile full --http-url http://127.0.0.1:8000
```

BEATS resolves the stack in order:
1. **Inherited layers (`extends`)** are loaded depth-first (`default` → `domain:ops_20tools_es`).
2. **Layer-local cases (`cases_file`)** are merged by `id` (adding model-specific knowledge/quirk probes).
3. **Overrides (`overrides_file`)** shallow-patch existing case fields by `id` (e.g. increasing `max_tokens` for a specific model or enabling `test_unconstrained_loop` probes).
4. **Profile filtering (`--profile quick | full | stress | all`)** selects the desired diagnostic slice.

### Adding a New Model Corpus

1. Copy `corpora/models/_template/` to `corpora/models/<your-model-id>/`.
2. Edit `manifest.json` (`id`, `name`, `model_target`, `extends`).
3. Add model-specific failure probes in `model_cases.json` and token budget / probe overrides in `overrides.json`.
4. Validate with:
   ```bash
   beats corpora validate
   beats corpora show model:<your-model-id>
   ```
5. Optionally save a verified `reference_baseline.json` so CI can compare future quantizations or fine-tunes via `--compare`.
