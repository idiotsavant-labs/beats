# BEATS Layered Disk Corpora (`corpora/`)

BEATS stores all diagnostic suites as **plain, Git-versioned JSON files on disk** — no external database, no binary lock-in, and clean PR diffs when adding new models or domains.

## 3-Layer Inheritance Architecture (11 Bundled Corpora in v1.1)

```text
corpora/
├── default/                       # Layer 1: Universal model- & domain-agnostic probes
│   ├── manifest.json              #   (22 cases: prose, OOD fabrications, loops, overthink, adversarial)
│   └── universal_core.json
├── domains/                       # Layer 2: Reusable tool-calling / domain packs (3 domains)
│   ├── ops_20tools_es/            #   34 Spanish ops cases (audio, calendar, devops, Estado: grounding)
│   ├── ops_20tools_en/            #   34 English ops cases (audio, calendar, devops, State: grounding)
│   └── code_agent_en/             #   28 English coding-agent cases (7 tools: file/search/patch/tests/git)
└── models/                        # Layer 3: Model-specific compositions, probes & overrides (7 models)
    ├── qwen3.5-0.8b/              #   extends default + ops_20tools_es + 4 edge probes
    ├── qwen3.5-4b/                #   extends default + ops_20tools_es + 4 probes + 66-run reference_baseline.json
    ├── qwen3.5-9b/                #   extends default + ops_20tools_en + code_agent_en + 4 probes
    ├── qwen3.8-27b/               #   extends default + code_agent_en + ops_20tools_en + 6 IdiotSavant probes
    ├── qwen4-35b-a3b/             #   extends default + code_agent_en + ops_20tools_en + 6 MoE probes
    ├── llama-3.2-3b/              #   extends default + ops_20tools_en + 4 probes
    ├── gemma-3-4b/                #   extends default + ops_20tools_en + 4 probes
    └── _template/                 #   Copy-paste starter for new models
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
