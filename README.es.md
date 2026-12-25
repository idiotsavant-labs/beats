# BEATS — Behavioral & Epistemic Analysis Test Suite (Guía en Español)

> Versión completa y referencia matemática en inglés: [`README.md`](README.md) · Arquitectura de corpus en disco: [`corpora/README.md`](corpora/README.md)

**BEATS** es un **laboratorio clínico de diagnóstico, autocalibración epistémico-conductual y control de regresiones para LLMs** (especialmente modelos chicos, cuantizados o modulares con routers/capas como `codi-engine` y `vllm-IdiotSavant`).

---

## Los 4 objetivos de BEATS

1. **Radiografía clínica en 8 ejes** (no solo accuracy de tool-calling): prosa sana, tool-calling sano, alucinación OOD, desacato de estado (`Estado:` / `State:`), bucles de esquema (con y sin constrainer), overthinking (`<think>`), ambigüedad multi-cláusula y ataques adversariales / prompt injection, resumido en un **BEATS Health Score (0–100)**.
2. **Autocalibración epistémico-conductual lista para producción**: toma la telemetría de las corridas y ajusta en NumPy puro el detector matemático **v4.1 Mondrian Power-Noisy-OR** (13 sensores ortogonales, LOOCV estricto sin fugas, auto-$\lambda$, Platt con guarda de Brier, pesos $\text{Gini}^2_{\text{LOO}}$ y umbrales conformales), exportando `epistemic_cal_beats_v4.npz` (100% compatible con `codi-engine`) y `beats_model.json`.
3. **Auditoría automática de debilidades (brújula para entrenamiento y Sueño)**: señala automáticamente pozos gravitatorios del router, ramas con bucles de esquema, fugas de `<think>` y cabezas sub-calibradas.
4. **Control de regresiones agnóstico del motor (CI)**: corre contra cualquier servidor OpenAI/HTTP (`vLLM`, `vLLM-IdiotSavant`, `codi-server`, `Ollama`, `llama.cpp`), backend nativo CODI o `--from-jsonl`, con `beats compare` y CI gates deterministas (`rc=0` PASS / `rc=2` FAIL).

---

## Resultados empíricos verificados (Qwen3.5-4B, 66 episodios en CPU)

| Modelo (LOOCV exacto) | AUROC | PR-AUC | F1@0.5 | F1-Opt | Prec@0.5 | Brier (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_geometric_v3` (solo geometría) | `0.4926` | `0.5188` | `0.5588` | `0.6800` | `55.9%` | `0.2772` |
| `M2_legacy_25f` (25 features globales) | `0.8226` | `0.8942` | `0.8065` | `0.8197` | `89.3%` | `0.1442` |
| `M3_lean13_mondrian` (13 ortogonales) | `0.8833` | `0.8827` | `0.8750` | `0.8923` | `93.3%` | `0.1022` |
| **★ `M4_multihead_v41_auto` (Power-Noisy-OR)** | **`0.9338`** | **`0.9575`** | **`0.8750`** | **`0.9254`** | **`93.3%`** | **`0.1000`** |

- **Cabezas especialistas (LOOCV):** `hallucination = 0.9004` (`g²=0.641`), `loop = 1.0000` (`g²=1.000`, `Brier=0.0021`), `overthink = 1.0000` (`g²=1.000`, `Brier=0.0003`), `ambiguity = 0.6194` (`g²=0.057`).

---

## Inicio rápido (sin GPU)

```bash
# Instalación (única dependencia: numpy)
pip install -e .

# Demo instantánea (~2s) con telemetría real de Qwen3.5-4B + comparación + CI gates
make demo

# Listar y validar la biblioteca de corpus por capas en disco
beats corpora list
beats corpora validate

# Probar cualquier servidor vLLM / vLLM-IdiotSavant / Ollama / llama.cpp sobre HTTP
beats run \
  --corpus default \
  --backend http \
  --http-url http://127.0.0.1:8000 \
  --http-logprobs \
  --out-dir reports/mi-modelo
```

---

## Estructura de corpus en disco (`corpora/`) y novedades v1.1

En lugar de una base de datos, BEATS v1.1 versiona **11 corpus en 3 capas JSON en Git**:
1. **`corpora/default/`**: 22 casos universales agnósticos de dominio y modelo (corren en cualquier LLM sin tools).
2. **`corpora/domains/<dominio>/`**: 3 paquetes reutilizables de herramientas y grounding (`domain:ops_20tools_es`, `domain:ops_20tools_en` y `domain:code_agent_en`).
3. **`corpora/models/<modelo>/`**: 7 perfiles específicos por modelo que heredan (`extends`) las capas anteriores y agregan sondas propias + `overrides.json`: `qwen3.5-0.8b`, `qwen3.5-4b` (con baseline CPU de 66 episodios), `qwen3.5-9b`, `qwen3.8-27b`, `qwen4-35b-a3b`, `llama-3.2-3b` y `gemma-3-4b` (además de `_template/`).

### Puente geométrico `vllm-IdiotSavant` y exportación directa a `SleepStore`

- **Puente `vllm-IdiotSavant` (`beats/vllm_bridge.py`):** decodifica vectores ocultos `fp16` en base64 y trazas `VLLM_Q4_EPIST_TRACE` en NumPy puro (`--vllm-subspace-cal`, `--vllm-trace-jsonl`) para proyectar `r_perp_raw`, `d_maha_cls`, `rho_max` y `kappa_max` sobre HTTP. Guía completa en [`docs/vllm_idiotsavant_bridge.md`](docs/vllm_idiotsavant_bridge.md).
- **Exportador directo `SleepStore` (`beats export-sleep` / `--export-sleep`):** convierte fallos de BEATS directamente en `episodes.jsonl` + `verified_buffer.jsonl` + `sleep_export_manifest.json` listos para el consolidador de Sueño de `codi-engine` (ruteo automático a `L1`/`L2`/`L3C`/`L3D`).

Licencia: **Apache-2.0** ([`LICENSE`](LICENSE)).
