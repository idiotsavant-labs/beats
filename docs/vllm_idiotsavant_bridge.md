# vLLM-IdiotSavant Geometric Bridge (`beats.vllm_bridge`)

`beats.vllm_bridge` connects `vllm-idiotsavant` (`epistemico_think.py`) with the BEATS epistemic evaluation and calibration pipeline using **pure NumPy + Python stdlib** (zero `torch`, `vllm`, or `codi_runtime` imports).

It lets you turn `vllm-idiotsavant` live HTTP responses or offline `VLLM_Q4_EPIST_TRACE` JSONL traces into canonical BEATS telemetry (`r_perp_raw`, `d_maha_cls`, `rho_max`, `kappa_max`, `h_tok_0`, `h_mean`, `ngram_repeat_ratio`, `regime`).

---

## 1. Running `vllm-idiotsavant` with Epistemic Telemetry

Start your `vllm-idiotsavant` OpenAI-compatible server in observation mode (`VLLM_Q4_EPIST_THINK=observe`) with hidden-state keyframe dumping enabled (`VLLM_Q4_EPIST_DUMP_H=1`):

```bash
VLLM_Q4_EPIST_THINK=observe \
VLLM_Q4_EPIST_DUMP_H=1 \
VLLM_Q4_EPIST_CAL=/path/to/epist_cal.npz \
VLLM_Q4_EPIST_TRACE=/path/to/epist_trace.jsonl \
vllm serve <model-id> --host 127.0.0.1 --port 8000
```

Environment variables:

| Variable | Effect |
| --- | --- |
| `VLLM_Q4_EPIST_THINK=observe` | Measures all internal `<think>` / response signals without altering logits (`control` additionally enforces `</think>` / EOS cuts). |
| `VLLM_Q4_EPIST_DUMP_H=1` | Emits each keyframe's window-averaged hidden state `h_mean_b64` (little-endian `float16` base64). |
| `VLLM_Q4_EPIST_CAL=/path/to/epist_cal.npz` | Loads checkpoint anisotropy center `mu_think` and calibrated thresholds. |
| `VLLM_Q4_EPIST_TRACE=/path/to/epist_trace.jsonl` | Streams per-keyframe JSONL telemetry records grouped by `req_id`. |

---

## 2. Attaching `idiotsavant_telemetry` to OpenAI HTTP Responses

Inside a `vllm-idiotsavant` OpenAI response hook, use `format_vllm_response_extension(...)` to attach normalized diagnostic metrics and optional fp16 base64 hidden vectors (raw or zlib-compressed):

```python
from beats.vllm_bridge import format_vllm_response_extension

extension = format_vllm_response_extension(
    {
        "H_exact": 0.92,
        "h_exact_first": 0.74,
        "delta_h": 0.38,
        "kappa_h": 0.65,
        "sim_back": 0.24,
        "eta3": 0.81,
        "depth_rot": 0.19,
        "p_close": 0.041,
        "margin_close": -2.1,
        "dflash_acc": 0.77,
        "ngram_uniq": 0.94,
        "trigger": "",
    },
    hidden_vec=h_mean_np,        # 1D float32/float16 NumPy array
    trajectory=keyframe_h_list,  # Optional list of keyframe vectors
    compress=True,               # Optional zlib compression (auto-detected on decode)
)

openai_response.update(extension)
```

This adds a top-level `"idiotsavant_telemetry"` object to the Chat Completions JSON response:

```json
{
  "id": "chatcmpl-...",
  "choices": [...],
  "usage": {...},
  "idiotsavant_telemetry": {
    "H_exact": 0.92,
    "h_exact_first": 0.74,
    "ngram_uniq": 0.94,
    "kappa_h": 0.65,
    "sim_back": 0.24,
    "eta3": 0.81,
    "trigger": "",
    "h_mean_b64": "eJ...",
    "hidden_states_b64": ["eJ...", "eJ..."]
  }
}
```

`decode_fp16_b64_vector(...)` auto-detects zlib payloads via the RFC 1950 `0x78` header, so clients do not need to know ahead of time whether the server compressed `h_mean_b64`.

---

## 3. Running BEATS Against `vllm-idiotsavant`

### Live HTTP Evaluation with Subspace Calibration

```bash
beats run \
  --backend http \
  --http-url http://127.0.0.1:8000 \
  --vllm-subspace-cal /path/to/epist_cal.npz \
  --out ./artifacts/vllm_beats_run
```

`--vllm-subspace-cal` accepts **either** calibration `.npz` dialect:

- **vLLM-IdiotSavant dialect** (`epist_cal.npz`): `mu_think` + `config_json` (plus optional `U_r_raw` / `u_ref`). Centers hidden vectors `z = unit(h - mu_think)` and computes spherical anisotropy residual `r_perp_raw = ||z - u_ref||_2` (or exact orthogonal residual if `U_r_raw` is present) and centered distance `d_maha_cls`.
- **CODI dialect** (`epistemic_cal.npz`): `U_r_raw`, `U_r`, `mu_proj`, `inv_eigs` + `meta_json`. Computes exact orthogonal subspace residual `r_perp_raw = ||(I - U_r_raw U_r_raw^T) z||_2` and minimum within-class Mahalanobis distance `d_maha_cls`.

### Offline Replay from `VLLM_Q4_EPIST_TRACE` JSONL

```bash
beats run \
  --vllm-trace-jsonl /path/to/epist_trace.jsonl \
  --vllm-subspace-cal /path/to/epist_cal.npz \
  --out ./artifacts/vllm_trace_replay
```

Or programmatically in Python:

```python
from beats.vllm_bridge import (
    VllmSubspaceProjector,
    load_vllm_epist_trace_jsonl,
)

projector = VllmSubspaceProjector.load("/path/to/epist_cal.npz")
telemetry_rows = load_vllm_epist_trace_jsonl(
    "/path/to/epist_trace.jsonl",
    projector=projector,
)
```

---

## 4. Signal Mapping Reference

`normalize_vllm_idiotsavant_telemetry(payload, projector=...)` maps `epistemico_think.py` signals to canonical BEATS keys without overwriting explicit values already present in the payload:

| `vllm-idiotsavant` Field | Canonical BEATS Field | Rule |
| --- | --- | --- |
| `H_exact` / `h_exact` / `h_exact_mean` / `H_mean` | `h_mean` | Direct float copy |
| `h_exact_first` / `H_exact_0` (fallback: `h_mean`) | `h_tok_0` | First-window / initial entropy |
| `ngram_uniq` | `ngram_repeat_ratio` | `clamp(1.0 - ngram_uniq, 0.0, 1.0)` |
| `kappa_h` | `kappa_max` | Fallback when trajectory (< 3 keyframes) does not supply exact curvature |
| `eta3`, `sim_back` | `rho_max` | `max(1.0 - eta3, sim_back)` when explicit `rho_max` and >= 3-keyframe trajectory are absent |
| `h_mean_b64` / `hidden_state_b64` + `projector` | `r_perp_raw`, `d_maha_cls` | Decoded fp16 vector projected via `VllmSubspaceProjector.project` |
| `hidden_states_b64` / `keyframes` (>= 3 vectors) | `rho_max`, `kappa_max` | Exact unit-sphere step ratio & curvature with `delta_floor = 1e-3` fixed-point protection |
| `trigger == "DELIRIUM"` or `"LOOP"` | `regime` | `"D"` (when `regime` is absent) |
| `trigger == "CONVERGED"` | `regime` | `"B"` (when `regime` is absent) |
| `delta_h`, `sim_back`, `eta3`, `depth_rot`, `p_close`, `margin_close`, `dflash_acc`, `trigger` | *(preserved)* | Retained as diagnostic metadata |

---

## 5. Fitting a Subspace Projector from Collected Hidden States

If you only have raw in-distribution hidden-state vectors (`H` of shape `[N, D]`) and optional integer class labels, fit and persist a CODI-compatible projector directly:

```python
import numpy as np
from beats.vllm_bridge import VllmSubspaceProjector

projector = VllmSubspaceProjector.fit_from_hidden_states(
    H_id,           # shape [N, D]
    labels=y_cls,   # optional sequence of class labels
    rank=32,
)
projector.save("./artifacts/vllm_subspace_cal.npz")
```
