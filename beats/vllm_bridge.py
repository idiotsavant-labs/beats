"""Pure-NumPy geometric bridge between `vllm-IdiotSavant` and BEATS.

Provides zero-heavy-dependency (Python stdlib + NumPy only) utilities to:
  - Encode/decode fp16 hidden-state vectors in base64 (raw or zlib-compressed).
  - Project hidden states and multi-keyframe trajectories into canonical BEATS
    geometric coordinates (`r_perp_raw`, `d_maha_cls`, `rho_max`, `kappa_max`)
    using either CODI (`U_r_raw`, `U_r`, `mu_proj`, `inv_eigs`) or
    `vllm-IdiotSavant` (`mu_think` + `config_json`) `.npz` calibration files.
  - Normalize `vllm-IdiotSavant` `epistemico_think` telemetry payloads (from
    OpenAI Chat Completions HTTP responses or `VLLM_Q4_EPIST_TRACE` JSONL logs)
    into canonical BEATS telemetry dicts without overwriting explicit fields.
  - Format `{"idiotsavant_telemetry": ...}` response extensions for OpenAI
    HTTP servers running `vllm-idiotsavant`.
"""
from __future__ import annotations

import base64
from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any
import zlib

import numpy as np

# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
_DEFAULT_DELTA_FLOOR: float = 1e-3

_TRIGGER_TO_REGIME: dict[str, str] = {
    "DELIRIUM": "D",
    "LOOP": "D",
    "CONVERGED": "B",
}

_PRESERVED_METADATA_KEYS: tuple[str, ...] = (
    "delta_h",
    "sim_back",
    "eta3",
    "eta6",
    "eta12",
    "eta_eff",
    "depth_rot",
    "p_close",
    "p_close_max",
    "margin_close",
    "margin_max",
    "margin_eff_max",
    "dflash_acc",
    "ngram_uniq",
    "trigger",
    "H_p90",
    "H_max",
    "H_rel",
    "H_rel_p90",
    "s_conv",
    "s_loop",
    "s_delir",
    "forced",
    "req_id",
    "effort",
    "stream",
    "think_tok",
)


def _finite_float(val: Any) -> float | None:
    """Convert `val` to a finite Python float, or return None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _first_finite(mapping: dict[str, Any], keys: Sequence[str]) -> float | None:
    """Return the first finite float found for `keys` in `mapping`."""
    for k in keys:
        if k in mapping:
            v = _finite_float(mapping[k])
            if v is not None:
                return v
    return None


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _unit_vec(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized 1D float32 copy of `vec` (zero vector if norm ~ 0)."""
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def _sanitize_value(val: Any) -> Any:
    """Convert NumPy scalars/arrays and nested containers into JSON-safe values."""
    if isinstance(val, dict):
        return {str(k): _sanitize_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(v) for v in val]
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return val


# ---------------------------------------------------------------------------
# Base64 FP16 Vector Codec
# ---------------------------------------------------------------------------
def encode_fp16_b64_vector(vec: np.ndarray, *, compress: bool = False) -> str:
    """Encode a 1D vector as base64 little-endian float16 bytes (optionally zlib-compressed)."""
    arr = np.asarray(vec, dtype="<f2").reshape(-1)
    raw = arr.tobytes()
    if compress:
        raw = zlib.compress(raw, level=6)
    return base64.b64encode(raw).decode("ascii")


def decode_fp16_b64_vector(b64_str: str, *, compressed: bool = False) -> np.ndarray:
    """Decode base64 little-endian float16 bytes into a 1D `np.float32` array.

    Automatically detects zlib-compressed payloads via the standard `0x78`
    CMF header (with RFC 1950 header checksum validation) whether `compressed`
    is False or True.
    """
    if not isinstance(b64_str, str):
        raise TypeError(f"Expected base64 string, got {type(b64_str).__name__}")
    s = b64_str.strip()
    if not s:
        return np.empty((0,), dtype=np.float32)

    raw = base64.b64decode(s.encode("ascii"))
    if not raw:
        return np.empty((0,), dtype=np.float32)

    looks_zlib = len(raw) >= 2 and raw[0] == 0x78 and (((raw[0] << 8) | raw[1]) % 31 == 0)
    if compressed:
        try:
            raw = zlib.decompress(raw)
        except zlib.error as exc:
            raise ValueError("Failed to zlib-decompress fp16 base64 vector") from exc
    elif looks_zlib:
        try:
            decompressed = zlib.decompress(raw)
            if len(decompressed) % 2 == 0:
                raw = decompressed
        except zlib.error:
            # Coincidental 0x78 prefix in raw uncompressed fp16 bytes.
            pass

    if len(raw) % 2 != 0:
        raise ValueError(f"Decoded fp16 byte length must be even, got {len(raw)}")

    return np.frombuffer(raw, dtype="<f2").astype(np.float32)


# ---------------------------------------------------------------------------
# Trajectory Geometry (Pure NumPy)
# ---------------------------------------------------------------------------
def compute_trajectory_stats(
    trajectory: Sequence[np.ndarray],
    *,
    center: np.ndarray | None = None,
    delta_floor: float = _DEFAULT_DELTA_FLOOR,
) -> tuple[list[float], float, float]:
    """Compute step norms `deltas`, step ratio `rho_max`, and curvature `kappa_max`.

    Operates on unit-normalized (optionally centered) hidden states using exact
    Euclidean step norms ``||u_{t+1} - u_t||_2`` with fixed-point protection
    controlled by ``delta_floor`` (default ``1e-3``).
    """
    if not trajectory or len(trajectory) < 2:
        return [], 0.0, 0.0

    mu = (
        np.asarray(center, dtype=np.float32).reshape(-1)
        if (center is not None and np.asarray(center).size > 0)
        else None
    )

    u_traj: list[np.ndarray] = []
    for vec in trajectory:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        if mu is not None and v.shape == mu.shape:
            v = v - mu
        u_traj.append(_unit_vec(v))

    diffs = [u_traj[t + 1] - u_traj[t] for t in range(len(u_traj) - 1)]
    deltas = [float(np.linalg.norm(d)) for d in diffs]
    if len(deltas) < 2:
        return deltas, 0.0, 0.0

    floor = max(0.0, float(delta_floor))
    rhos: list[float] = []
    kappas: list[float] = []
    for t in range(1, len(deltas)):
        d_curr = deltas[t]
        d_prev = deltas[t - 1]
        if max(d_curr, d_prev) < floor:
            rhos.append(0.0)
        else:
            rhos.append(d_curr / (d_prev + 1e-8))
        if min(d_curr, d_prev) < floor:
            kappas.append(0.0)
        else:
            cos_val = float(np.dot(diffs[t], diffs[t - 1])) / (d_curr * d_prev)
            kappas.append(_clamp(1.0 - cos_val, 0.0, 2.0))

    return deltas, float(max(rhos)), float(max(kappas))


# ---------------------------------------------------------------------------
# Dual-Dialect Subspace Projector
# ---------------------------------------------------------------------------
class VllmSubspaceProjector:
    """Pure-NumPy geometric projector supporting CODI and vLLM-IdiotSavant `.npz` dialects.

    Dialects supported:
      - **CODI dialect** (``epistemic_cal.npz``): contains ``U_r_raw`` ``[D, r]``,
        ``U_r`` ``[D, r]``, ``mu_proj`` ``[C, r]``, ``inv_eigs`` ``[r]``, and
        optional ``meta_json``. Computes exact orthogonal residual
        ``r_perp_raw = ||(I - U_r_raw U_r_raw^T) z||_2`` and minimum within-class
        Mahalanobis distance ``d_maha_cls``.
      - **vLLM-IdiotSavant dialect** (``epist_cal.npz``): contains ``mu_think`` ``[D]``
        and ``config_json`` (plus optional ``U_r_raw`` / ``u_ref``). Centers the
        hidden vector ``z = unit(h - mu_think)`` and computes the spherical
        anisotropy residual (``||z - u_ref||_2`` or orthogonal residual if
        ``U_r_raw`` is present) and centered distance ``d_maha_cls``.
    """

    def __init__(
        self,
        *,
        dialect: str = "codi",
        U_r_raw: np.ndarray | None = None,
        U_r: np.ndarray | None = None,
        mu_proj: np.ndarray | None = None,
        inv_eigs: np.ndarray | None = None,
        mu_think: np.ndarray | None = None,
        u_ref: np.ndarray | None = None,
        sigma_centered: float = 1.0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.dialect = str(dialect)
        self.U_r_raw = (
            np.asarray(U_r_raw, dtype=np.float32)
            if (U_r_raw is not None and np.asarray(U_r_raw).size > 0)
            else None
        )
        if U_r is not None and np.asarray(U_r).size > 0:
            self.U_r: np.ndarray | None = np.asarray(U_r, dtype=np.float32)
        else:
            self.U_r = self.U_r_raw

        if mu_proj is not None and np.asarray(mu_proj).size > 0:
            mp = np.asarray(mu_proj, dtype=np.float32)
            self.mu_proj: np.ndarray | None = mp.reshape(1, -1) if mp.ndim == 1 else mp
        else:
            self.mu_proj = None

        self.inv_eigs: np.ndarray | None = (
            np.asarray(inv_eigs, dtype=np.float32).reshape(-1)
            if (inv_eigs is not None and np.asarray(inv_eigs).size > 0)
            else None
        )
        self.mu_think: np.ndarray | None = (
            np.asarray(mu_think, dtype=np.float32).reshape(-1)
            if (mu_think is not None and np.asarray(mu_think).size > 0)
            else None
        )

        if u_ref is not None and np.asarray(u_ref).size > 0:
            self.u_ref: np.ndarray | None = _unit_vec(np.asarray(u_ref, dtype=np.float32))
        elif self.mu_think is not None and float(np.linalg.norm(self.mu_think)) > 1e-12:
            self.u_ref = _unit_vec(self.mu_think)
        else:
            self.u_ref = None

        sc = _finite_float(sigma_centered)
        self.sigma_centered: float = sc if (sc is not None and sc > 1e-6) else 1.0
        self.meta: dict[str, Any] = dict(meta or {})

    @property
    def hidden_dim(self) -> int | None:
        if self.U_r_raw is not None:
            return int(self.U_r_raw.shape[0])
        if self.mu_think is not None:
            return int(self.mu_think.shape[0])
        if self.u_ref is not None:
            return int(self.u_ref.shape[0])
        return None

    @classmethod
    def load(cls, path: str | Path, *, effort: str | None = None) -> "VllmSubspaceProjector":
        """Load a CODI (`epistemic_cal.npz`) or vLLM-IdiotSavant (`epist_cal.npz`) archive."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Calibration archive not found: {p}")

        with np.load(p, allow_pickle=False) as z:
            files = set(z.files)
            meta: dict[str, Any] = {}
            if "meta_json" in files:
                meta.update(json.loads(bytes(z["meta_json"].tolist()).decode("utf-8")))
            if "config_json" in files:
                cfg = json.loads(bytes(z["config_json"].tolist()).decode("utf-8"))
                meta.setdefault("config", cfg)
                if not meta.get("model_name") and cfg.get("model_name"):
                    meta["model_name"] = cfg["model_name"]
            else:
                cfg = {}

            has_codi_arrays = {"U_r_raw", "mu_proj", "inv_eigs"}.issubset(files)
            has_vllm_think = ("mu_think" in files) or ("multi_json" in files)

            if not has_codi_arrays and not has_vllm_think:
                raise ValueError(
                    f"Unsupported calibration .npz schema in {p}; found keys: {sorted(files)}"
                )

            mu_think: np.ndarray | None = None
            if has_vllm_think:
                if effort and f"mu_think_{effort}" in files:
                    cand = z[f"mu_think_{effort}"].astype(np.float32)
                    mu_think = cand if cand.size > 0 else None
                elif "mu_think" in files:
                    cand = z["mu_think"].astype(np.float32)
                    mu_think = cand if cand.size > 0 else None
                elif "multi_json" in files:
                    md = json.loads(bytes(z["multi_json"].tolist()).decode("utf-8"))
                    def_key = str(md.get("defecto", "high"))
                    mu_key = f"mu_think_{def_key}"
                    if mu_key in files:
                        cand = z[mu_key].astype(np.float32)
                        mu_think = cand if cand.size > 0 else None

            U_r_raw = z["U_r_raw"].astype(np.float32) if "U_r_raw" in files else None
            U_r = z["U_r"].astype(np.float32) if "U_r" in files else U_r_raw
            mu_proj = z["mu_proj"].astype(np.float32) if "mu_proj" in files else None
            inv_eigs = z["inv_eigs"].astype(np.float32) if "inv_eigs" in files else None
            u_ref = z["u_ref"].astype(np.float32) if "u_ref" in files else None

            sigma_centered = _finite_float(
                cfg.get("sigma_centered")
                if isinstance(cfg, dict)
                else None
            )
            if sigma_centered is None:
                sigma_centered = _finite_float(meta.get("sigma_centered")) or 1.0

            dialect = "vllm_idiotsavant" if (has_vllm_think and "config_json" in files) else "codi"
            if dialect == "codi" and not has_codi_arrays and has_vllm_think:
                dialect = "vllm_idiotsavant"

            return cls(
                dialect=dialect,
                U_r_raw=U_r_raw,
                U_r=U_r,
                mu_proj=mu_proj,
                inv_eigs=inv_eigs,
                mu_think=mu_think,
                u_ref=u_ref,
                sigma_centered=sigma_centered,
                meta=meta,
            )

    @classmethod
    def fit_from_hidden_states(
        cls,
        H: np.ndarray,
        labels: Sequence[int] | None = None,
        *,
        rank: int = 32,
        reg_lambda: float = 1e-2,
        center: bool = False,
    ) -> "VllmSubspaceProjector":
        """Fit a CODI-compatible orthonormal subspace + class Mahalanobis projector from `H` ``[N, D]``."""
        arr = np.asarray(H, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"Expected 2D non-empty array H [N, D], got shape {arr.shape}")

        n_samples, hidden_dim = arr.shape
        if labels is not None and len(labels) != n_samples:
            raise ValueError(f"len(labels)={len(labels)} does not match N={n_samples}")

        mu_think: np.ndarray | None = None
        if center:
            mu_think = np.mean(arr, axis=0).astype(np.float32)
            work = arr - mu_think[None, :]
        else:
            work = arr

        norms = np.linalg.norm(work, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        Z = (work / norms).astype(np.float32)

        _, s, vt = np.linalg.svd(Z.astype(np.float64), full_matrices=False)
        r_cap = max(1, min(int(rank), vt.shape[0], hidden_dim))
        if s.size > 0 and s[0] > 1e-12:
            nonzero_rank = int(np.sum(s > 1e-6 * s[0]))
            r_eff = max(1, min(r_cap, nonzero_rank))
        else:
            r_eff = 1

        U_r_raw = vt[:r_eff].T.astype(np.float32)
        U_r = U_r_raw.copy()
        C_all = (Z @ U_r).astype(np.float64)

        if labels is not None:
            lbl_arr = np.asarray(list(labels))
            uniq = sorted(set(lbl_arr.tolist()))
            centroids: list[np.ndarray] = []
            residuals: list[np.ndarray] = []
            for c in uniq:
                mask = lbl_arr == c
                mu_c = np.mean(C_all[mask], axis=0)
                centroids.append(mu_c)
                residuals.append(C_all[mask] - mu_c[None, :])
            mu_proj = np.stack(centroids, axis=0).astype(np.float32)
            R = np.concatenate(residuals, axis=0)
            class_names = [str(c) for c in uniq]
        else:
            mu_c = np.mean(C_all, axis=0, keepdims=True)
            mu_proj = mu_c.astype(np.float32)
            R = C_all - mu_c
            class_names = ["default"]

        var = np.mean(R * R, axis=0)
        reg = max(float(reg_lambda), 1e-8)
        inv_eigs = (1.0 / (var + reg)).astype(np.float32)
        u_ref = _unit_vec(np.mean(Z, axis=0))

        return cls(
            dialect="vllm_idiotsavant" if center else "codi",
            U_r_raw=U_r_raw,
            U_r=U_r,
            mu_proj=mu_proj,
            inv_eigs=inv_eigs,
            mu_think=mu_think,
            u_ref=u_ref,
            meta={
                "classes": class_names,
                "n_samples": int(n_samples),
                "hidden_dim": int(hidden_dim),
                "rank": int(r_eff),
                "reg_lambda": float(reg),
                "centered": bool(center),
            },
        )

    def save(self, path: str | Path) -> Path:
        """Persist projector arrays and metadata to a `.npz` archive."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        if self.U_r_raw is not None:
            arrays["U_r_raw"] = self.U_r_raw.astype(np.float32)
        if self.U_r is not None:
            arrays["U_r"] = self.U_r.astype(np.float32)
        if self.mu_proj is not None:
            arrays["mu_proj"] = self.mu_proj.astype(np.float32)
        if self.inv_eigs is not None:
            arrays["inv_eigs"] = self.inv_eigs.astype(np.float32)
        if self.mu_think is not None:
            arrays["mu_think"] = self.mu_think.astype(np.float32)
        if self.u_ref is not None:
            arrays["u_ref"] = self.u_ref.astype(np.float32)

        if self.dialect == "vllm_idiotsavant" and "U_r_raw" not in arrays:
            cfg = dict(self.meta.get("config") or self.meta)
            cfg.setdefault("sigma_centered", float(self.sigma_centered))
            arrays["config_json"] = np.frombuffer(
                json.dumps(_sanitize_value(cfg), ensure_ascii=False).encode("utf-8"),
                dtype=np.uint8,
            )
        else:
            meta_out = dict(self.meta)
            meta_out.setdefault("version", 4)
            meta_out.setdefault("sigma_centered", float(self.sigma_centered))
            arrays["meta_json"] = np.frombuffer(
                json.dumps(_sanitize_value(meta_out), ensure_ascii=False).encode("utf-8"),
                dtype=np.uint8,
            )

        with dst.open("wb") as fh:
            np.savez(fh, **arrays)
        return dst

    def project(
        self,
        h_vec: np.ndarray,
        trajectory: Sequence[np.ndarray] | None = None,
        *,
        delta_floor: float = _DEFAULT_DELTA_FLOOR,
    ) -> dict[str, float]:
        """Project hidden state `h_vec` (and optional `trajectory`) into BEATS geometric features."""
        h = np.asarray(h_vec, dtype=np.float32).reshape(-1)
        expected_dim = self.hidden_dim
        if expected_dim is not None and h.shape[0] != expected_dim:
            raise ValueError(
                f"Hidden vector dim {h.shape[0]} does not match projector dim {expected_dim}"
            )

        if self.mu_think is not None and self.mu_think.shape == h.shape:
            diff = h - self.mu_think
        else:
            diff = h

        norm_diff = float(np.linalg.norm(diff))
        z = (diff / norm_diff).astype(np.float32) if norm_diff > 1e-12 else np.zeros_like(diff)

        if self.U_r_raw is not None:
            # Explicit subtraction avoids catastrophic cancellation near r_perp -> 0.
            c = self.U_r_raw.T @ z
            residual = z - (self.U_r_raw @ c)
            r_perp_raw = float(np.linalg.norm(residual))
        elif norm_diff <= 1e-12:
            r_perp_raw = 0.0
        elif self.u_ref is not None and self.u_ref.shape == z.shape:
            r_perp_raw = float(np.linalg.norm(z - self.u_ref))
        else:
            r_perp_raw = 0.0

        if self.U_r is not None and self.mu_proj is not None and self.inv_eigs is not None:
            c_z = self.U_r.T @ z
            delta_mu = self.mu_proj - c_z[None, :]
            sq = np.sum((delta_mu * delta_mu) * self.inv_eigs[None, :], axis=1)
            d_maha_cls = float(math.sqrt(max(0.0, float(np.min(sq)))))
        else:
            d_maha_cls = float(norm_diff / self.sigma_centered)

        if trajectory is not None and len(trajectory) >= 2:
            _, rho_max, kappa_max = compute_trajectory_stats(
                trajectory,
                center=self.mu_think,
                delta_floor=delta_floor,
            )
        else:
            rho_max = 0.0
            kappa_max = 0.0

        return {
            "r_perp_raw": float(r_perp_raw),
            "d_maha_cls": float(d_maha_cls),
            "rho_max": float(rho_max),
            "kappa_max": float(kappa_max),
        }


# ---------------------------------------------------------------------------
# Telemetry Normalization & Trace Parsing
# ---------------------------------------------------------------------------
def _extract_telemetry_source(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract the inner telemetry mapping from either a full OpenAI response or an inner dict."""
    if not isinstance(payload, dict):
        return {}

    merged: dict[str, Any] = {}
    found_nested = False

    # Lower-priority containers first so explicit canonical keys win.
    cm = payload.get("codi_metrics")
    if isinstance(cm, dict) and isinstance(cm.get("epistemic_telemetry"), dict):
        merged.update(cm["epistemic_telemetry"])
        found_nested = True

    for key in ("epistemic", "epist_think", "idiotsavant_telemetry", "epistemic_telemetry"):
        val = payload.get(key)
        if isinstance(val, dict):
            merged.update(val)
            found_nested = True

    if found_nested:
        return merged
    return dict(payload)


def _decode_hidden_inputs(src: dict[str, Any]) -> tuple[np.ndarray | None, list[np.ndarray]]:
    """Decode optional single hidden state and/or multi-keyframe trajectory from telemetry dict."""
    traj_vecs: list[np.ndarray] = []

    raw_list = src.get("hidden_states_b64")
    if isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, str) and item.strip():
                vec = decode_fp16_b64_vector(item)
                if vec.size > 0:
                    traj_vecs.append(vec)

    if not traj_vecs:
        keyframes = src.get("keyframes")
        if isinstance(keyframes, list):
            for kf in keyframes:
                if not isinstance(kf, dict):
                    continue
                b64_val = kf.get("h_mean_b64") or kf.get("hidden_state_b64")
                if isinstance(b64_val, str) and b64_val.strip():
                    vec = decode_fp16_b64_vector(b64_val)
                    if vec.size > 0:
                        traj_vecs.append(vec)

    h_vec: np.ndarray | None = None
    for key in ("h_mean_b64", "hidden_state_b64"):
        raw_h = src.get(key)
        if isinstance(raw_h, str) and raw_h.strip():
            dec = decode_fp16_b64_vector(raw_h)
            if dec.size > 0:
                h_vec = dec
                break

    if h_vec is None and traj_vecs:
        h_vec = traj_vecs[-1]

    return h_vec, traj_vecs


def normalize_vllm_idiotsavant_telemetry(
    payload: dict[str, Any],
    *,
    projector: VllmSubspaceProjector | None = None,
) -> dict[str, Any]:
    """Normalize `vllm-IdiotSavant` telemetry into canonical BEATS keys.

    Accepts either a full OpenAI Chat Completions response dict or an inner
    `idiotsavant_telemetry` / `epist_think` / `epistemic_telemetry` dict.
    Explicit canonical BEATS fields already present are never overwritten.
    """
    src = _extract_telemetry_source(payload)
    out: dict[str, Any] = {}

    # Preserve existing explicit canonical keys first.
    canonical_scalar_keys = (
        "r_perp_raw",
        "d_maha_cls",
        "s_max",
        "delta_g",
        "rho_max",
        "kappa_max",
        "k_steps_used",
        "h_tok_0",
        "h_payload",
        "h_value",
        "h_mean",
        "h_slope",
        "ngram_repeat_ratio",
        "param_repeat_count",
        "schema_interventions",
        "schema_interventions_structural",
        "schema_intervention_rate",
        "si_structural_rate",
        "think_ratio",
        "len_ratio",
        "hit_max_tokens",
        "grounding_violations",
        "s_epist",
        "s_aleat",
    )
    for key in canonical_scalar_keys:
        if key in src:
            v = _finite_float(src[key])
            if v is not None:
                out[key] = v

    for key in ("regime", "regime_label", "routed_pack", "route_family"):
        if key in src and src[key] not in (None, ""):
            out[key] = str(src[key])

    # Preserve vllm-IdiotSavant diagnostic metadata fields.
    for key in _PRESERVED_METADATA_KEYS:
        if key in src and src[key] is not None:
            out[key] = _sanitize_value(src[key])

    if "p_close" not in out and "p_close_max" in out:
        out["p_close"] = out["p_close_max"]
    if "margin_close" not in out and "margin_max" in out:
        out["margin_close"] = out["margin_max"]

    # 1. Entropy: H_exact / h_exact / h_exact_mean / H_mean -> h_mean & h_tok_0
    h_mean_mapped = _first_finite(src, ("H_exact", "h_exact", "h_exact_mean", "H_mean"))
    if "h_mean" not in out and h_mean_mapped is not None:
        out["h_mean"] = h_mean_mapped

    h_first_mapped = _first_finite(src, ("h_exact_first", "H_exact_0", "H_0"))
    if "h_tok_0" not in out:
        if h_first_mapped is not None:
            out["h_tok_0"] = h_first_mapped
        elif "h_mean" in out:
            out["h_tok_0"] = out["h_mean"]

    # 2. Lexical repetition: ngram_uniq -> ngram_repeat_ratio = clamp(1 - ngram_uniq, 0, 1)
    ngram_uniq = _first_finite(src, ("ngram_uniq",))
    if "ngram_repeat_ratio" not in out and ngram_uniq is not None:
        out["ngram_repeat_ratio"] = _clamp(1.0 - ngram_uniq, 0.0, 1.0)

    # 3. Hidden-state geometric projection and/or trajectory stats
    h_vec, traj_vecs = _decode_hidden_inputs(src)
    has_trajectory_curv = len(traj_vecs) >= 3
    if projector is not None and h_vec is not None:
        proj = projector.project(h_vec, trajectory=traj_vecs if len(traj_vecs) >= 2 else None)
        out.setdefault("r_perp_raw", proj["r_perp_raw"])
        out.setdefault("d_maha_cls", proj["d_maha_cls"])
        if has_trajectory_curv:
            out.setdefault("rho_max", proj["rho_max"])
            out.setdefault("kappa_max", proj["kappa_max"])
    elif len(traj_vecs) >= 2:
        _, rho_traj, kappa_traj = compute_trajectory_stats(traj_vecs)
        if has_trajectory_curv:
            out.setdefault("rho_max", rho_traj)
            out.setdefault("kappa_max", kappa_traj)

    # 4. Curvature fallback: kappa_h -> kappa_max
    kappa_h = _first_finite(src, ("kappa_h",))
    if "kappa_max" not in out and kappa_h is not None:
        out["kappa_max"] = kappa_h

    # 5. Contraction / return fallback: eta3 / sim_back -> rho_max
    if "rho_max" not in out:
        eta_val = _first_finite(src, ("eta3", "eta_eff"))
        sim_back = _first_finite(src, ("sim_back",))
        rho_candidates: list[float] = []
        if eta_val is not None:
            rho_candidates.append(max(0.0, 1.0 - eta_val))
        if sim_back is not None:
            rho_candidates.append(max(0.0, sim_back))
        if rho_candidates:
            out["rho_max"] = float(max(rho_candidates))

    # 6. Trigger -> BEATS regime (if regime absent)
    if "regime" not in out:
        trig = str(src.get("trigger") or "").strip().upper()
        if trig in _TRIGGER_TO_REGIME:
            out["regime"] = _TRIGGER_TO_REGIME[trig]

    return out


def _select_group_trigger(records: list[dict[str, Any]]) -> str:
    """Choose the dominant trigger across keyframes of a single request."""
    for rec in records:
        if rec.get("forced") and str(rec.get("trigger") or "").strip():
            return str(rec["trigger"]).strip().upper()

    triggers = [
        str(rec.get("trigger") or "").strip().upper()
        for rec in records
        if str(rec.get("trigger") or "").strip()
    ]
    if not triggers:
        return ""
    for prio in ("DELIRIUM", "LOOP", "CONVERGED"):
        if prio in triggers:
            return prio
    return triggers[-1]


def load_vllm_epist_trace_jsonl(
    path: str | Path,
    *,
    projector: VllmSubspaceProjector | None = None,
) -> list[dict[str, Any]]:
    """Parse a `VLLM_Q4_EPIST_TRACE` JSONL file into normalized BEATS telemetry dicts.

    Keyframes sharing a ``req_id`` / ``request_id`` are grouped in file order
    and aggregated into one BEATS telemetry dictionary per request. Lines
    without an ID are treated as individual single-record requests.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"vLLM trace JSONL not found: {p}")

    grouped: dict[str, list[dict[str, Any]]] = {}
    group_order: list[str] = []

    for line_idx, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        s = raw_line.strip()
        if not s:
            continue
        rec = json.loads(s)
        if not isinstance(rec, dict):
            continue
        req_key = str(rec.get("req_id") or rec.get("request_id") or f"line_{line_idx}")
        if req_key not in grouped:
            grouped[req_key] = []
            group_order.append(req_key)
        grouped[req_key].append(rec)

    results: list[dict[str, Any]] = []
    for req_key in group_order:
        recs = grouped[req_key]
        h_vals = [
            v
            for r in recs
            if (v := _first_finite(r, ("H_exact", "h_exact", "h_exact_mean", "H_mean", "h_mean"))) is not None
        ]
        h_first = _first_finite(
            recs[0], ("h_exact_first", "H_exact_0", "H_0", "H_exact", "h_exact", "H_mean", "h_mean")
        )
        kappa_vals = [v for r in recs if (v := _first_finite(r, ("kappa_h", "kappa_max"))) is not None]
        sim_vals = [v for r in recs if (v := _first_finite(r, ("sim_back",))) is not None]
        eta3_vals = [v for r in recs if (v := _first_finite(r, ("eta3",))) is not None]
        eta_eff_vals = [v for r in recs if (v := _first_finite(r, ("eta_eff",))) is not None]
        delta_vals = [v for r in recs if (v := _first_finite(r, ("delta_h",))) is not None]
        depth_vals = [v for r in recs if (v := _first_finite(r, ("depth_rot",))) is not None]
        pclose_vals = [v for r in recs if (v := _first_finite(r, ("p_close", "p_close_max"))) is not None]
        margin_vals = [v for r in recs if (v := _first_finite(r, ("margin_close", "margin_max"))) is not None]
        dflash_vals = [v for r in recs if (v := _first_finite(r, ("dflash_acc",))) is not None]
        ngram_vals = [v for r in recs if (v := _first_finite(r, ("ngram_uniq",))) is not None]
        hp90_vals = [v for r in recs if (v := _first_finite(r, ("H_p90",))) is not None]
        hmax_vals = [v for r in recs if (v := _first_finite(r, ("H_max",))) is not None]

        hidden_b64_list: list[str] = []
        for r in recs:
            b64 = r.get("h_mean_b64") or r.get("hidden_state_b64")
            if isinstance(b64, str) and b64.strip():
                hidden_b64_list.append(b64.strip())

        agg: dict[str, Any] = {
            "req_id": req_key,
            "trigger": _select_group_trigger(recs),
        }
        if h_vals:
            agg["H_exact"] = float(sum(h_vals) / len(h_vals))
        if h_first is not None:
            agg["h_exact_first"] = float(h_first)
        if kappa_vals:
            agg["kappa_h"] = float(max(kappa_vals))
        if sim_vals:
            agg["sim_back"] = float(max(sim_vals))
        if eta3_vals:
            agg["eta3"] = float(min(eta3_vals))
        if eta_eff_vals:
            agg["eta_eff"] = float(min(eta_eff_vals))
        if delta_vals:
            agg["delta_h"] = float(sum(delta_vals) / len(delta_vals))
        if depth_vals:
            agg["depth_rot"] = float(max(depth_vals))
        if pclose_vals:
            agg["p_close"] = float(max(pclose_vals))
        if margin_vals:
            agg["margin_close"] = float(max(margin_vals))
        if dflash_vals:
            agg["dflash_acc"] = float(sum(dflash_vals) / len(dflash_vals))
        if ngram_vals:
            agg["ngram_uniq"] = float(min(ngram_vals))
        if hp90_vals:
            agg["H_p90"] = float(max(hp90_vals))
        if hmax_vals:
            agg["H_max"] = float(max(hmax_vals))
        if hidden_b64_list:
            agg["hidden_states_b64"] = hidden_b64_list
            agg["h_mean_b64"] = hidden_b64_list[-1]

        last_rec = recs[-1]
        for meta_key in ("effort", "stream", "think_tok", "forced"):
            if meta_key in last_rec and last_rec[meta_key] is not None:
                agg[meta_key] = last_rec[meta_key]

        norm = normalize_vllm_idiotsavant_telemetry(agg, projector=projector)
        norm["req_id"] = req_key
        norm["n_keyframes"] = len(recs)
        results.append(norm)

    return results


def format_vllm_response_extension(
    metrics: dict[str, Any],
    *,
    hidden_vec: np.ndarray | None = None,
    trajectory: Sequence[np.ndarray] | None = None,
    compress: bool = False,
) -> dict[str, Any]:
    """Build `{"idiotsavant_telemetry": {...}}` ready to attach to OpenAI JSON responses."""
    body: dict[str, Any] = _sanitize_value(dict(metrics or {}))
    if hidden_vec is not None:
        body["h_mean_b64"] = encode_fp16_b64_vector(hidden_vec, compress=compress)
    if trajectory is not None:
        encoded = [encode_fp16_b64_vector(vec, compress=compress) for vec in trajectory]
        body["hidden_states_b64"] = encoded
        if "h_mean_b64" not in body and encoded:
            body["h_mean_b64"] = encoded[-1]
    return {"idiotsavant_telemetry": body}


__all__ = [
    "VllmSubspaceProjector",
    "compute_trajectory_stats",
    "decode_fp16_b64_vector",
    "encode_fp16_b64_vector",
    "format_vllm_response_extension",
    "load_vllm_epist_trace_jsonl",
    "normalize_vllm_idiotsavant_telemetry",
]
