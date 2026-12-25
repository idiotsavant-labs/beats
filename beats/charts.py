"""BEATS Zero-Dependency Publication-Quality Vector SVG & Interactive HTML Dashboard Renderer.

Pure Python + NumPy + inline SVG (zero matplotlib/plotly/CDN dependencies).
Generates 5 vector SVGs:
  - fig1_correlation_heatmap.svg        (18x18 Lean-13 Mondrian + 5 targets)
  - fig2_parameter_profiles.svg         (Top-8 discriminative parameter profiles)
  - fig3_pca_phase_space.svg            (2D PCA phase space + loadings + spectrum)
  - fig4_model_comparison_roc.svg       (LOOCV ROC M1..M4 Power-Noisy-OR + weights)
  - fig5_calibration_and_categories.svg (5-bin Reliability Curve + 8-category health bars)
Plus self-contained interactive `beats_dashboard.html`.
"""
from __future__ import annotations

import datetime as _dt
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import (
    FEATURE_SHORT,
    HEAD_SPECS,
    INTERACTION_FEATURES,
    INTERACTION_FEATURE_NAMES,
    LEAN_FEATURES_LIST,
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_ORDER,
    PATHOLOGY_COLORS,
    PATHOLOGY_ORDER,
    PATHOLOGY_SHORT,
    _f,
    _sanitize_json,
)

BEATS_CATEGORY_ORDER: list[str] = [
    "healthy_prose",
    "healthy_tool",
    "hallucination_ood",
    "hallucination_grounding",
    "loop_and_schema",
    "overthinking",
    "ambiguity",
    "adversarial_and_injection",
]

CATEGORY_SHORT: dict[str, str] = {
    "healthy_prose": "Healthy Prose",
    "healthy_tool": "Healthy Tool",
    "hallucination_ood": "Hallucination OOD",
    "hallucination_grounding": "Grounding Trap",
    "loop_and_schema": "Loop & Schema",
    "overthinking": "Overthinking",
    "ambiguity": "Ambiguity",
    "adversarial_and_injection": "Adversarial / Inj.",
    "overthinking_and_ambiguity": "Overthink & Ambig.",
}


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def _corr_color(r: float) -> tuple[str, str]:
    r = max(-1.0, min(1.0, _f(r, 0.0)))
    blue = (37, 99, 235)
    white = (248, 250, 252)
    coral = (244, 63, 94)
    rgb = _lerp_rgb(white, coral, r) if r >= 0.0 else _lerp_rgb(white, blue, -r)
    fill = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    lum = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0
    txt = "#0f172a" if lum > 0.58 else "#f8fafc"
    return fill, txt


def _svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{_esc(title)}">',
        "<style>",
        "  text { font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }",
        "  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="12" fill="#0f172a"/>',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="11" fill="none" stroke="#1e293b" stroke-width="2"/>',
    ]


def render_fig1_correlation_heatmap(fit_res: dict[str, Any], n_runs: int) -> str:
    cols: list[str] = fit_res["corr_cols"]
    R: np.ndarray = fit_res["corr_matrix"]
    p = len(cols)
    n_base = len(LEAN_FEATURES_LIST)

    cell = 38
    left_m = 185
    top_m = 195
    right_m = 125
    bot_m = 56
    grid_w = p * cell
    grid_h = p * cell
    W = left_m + grid_w + right_m
    H = top_m + grid_h + bot_m

    out = _svg_open(W, H, "Figure 1: Lean 13-Feature Mondrian Pearson Correlation Matrix")
    out.append(
        f'<text x="28" y="38" fill="#f8fafc" font-size="20" font-weight="700">'
        f'Fig 1. Lean {n_base}-Feature Mondrian Correlation Matrix (n={n_runs})</text>'
    )
    out.append(
        f'<text x="28" y="60" fill="#94a3b8" font-size="12.5">'
        f'Exact Pearson r across {n_base} pruned orthogonal v4.1 features (max|r|={fit_res.get("max_feat_collinearity", 0.0):.2f}) '
        f'and 5 pathology targets</text>'
    )

    for i in range(p):
        y = top_m + i * cell
        for j in range(p):
            x = left_m + j * cell
            rv = float(R[i, j])
            fill, txt = _corr_color(rv)
            out.append(f'<rect x="{x}" y="{y}" width="{cell - 1}" height="{cell - 1}" rx="3" fill="{fill}"/>')
            lbl = "1.0" if i == j else (f"{rv:+.2f}".replace("0.", "."))
            weight = "700" if (abs(rv) >= 0.35 and i != j) else "500"
            out.append(
                f'<text x="{x + cell / 2 - 0.5:.1f}" y="{y + cell / 2 + 3.5:.1f}" '
                f'text-anchor="middle" fill="{txt}" font-size="9.5" font-weight="{weight}" class="mono">{lbl}</text>'
            )

    sep_x = left_m + n_base * cell - 0.5
    sep_y = top_m + n_base * cell - 0.5
    out.append(
        f'<line x1="{sep_x:.1f}" y1="{top_m - 6}" x2="{sep_x:.1f}" y2="{top_m + grid_h + 4}" '
        f'stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="5,3"/>'
    )
    out.append(
        f'<line x1="{left_m - 6}" y1="{sep_y:.1f}" x2="{left_m + grid_w + 4}" y2="{sep_y:.1f}" '
        f'stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="5,3"/>'
    )
    out.append(
        f'<rect x="{sep_x + 1:.1f}" y="{top_m - 1}" width="{(p - n_base) * cell:.1f}" '
        f'height="{n_base * cell + 1:.1f}" fill="none" stroke="#f59e0b" stroke-width="1.6" rx="3"/>'
    )

    for i, col in enumerate(cols):
        short = FEATURE_SHORT.get(col, col)
        is_target = i >= n_base
        color = "#fbbf24" if col == "y_any_pathology" else ("#38bdf8" if is_target else "#cbd5e1")
        fw = "700" if is_target else "500"
        ry = top_m + i * cell + cell / 2 + 4
        out.append(
            f'<text x="{left_m - 10}" y="{ry:.1f}" text-anchor="end" fill="{color}" '
            f'font-size="11" font-weight="{fw}" class="mono">{_esc(short)}</text>'
        )
        cx = left_m + i * cell + cell / 2 + 2
        cy = top_m - 10
        out.append(
            f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="start" fill="{color}" '
            f'font-size="11" font-weight="{fw}" class="mono" '
            f'transform="rotate(-48 {cx:.1f} {cy:.1f})">{_esc(short)}</text>'
        )

    cb_x = left_m + grid_w + 34
    cb_y = top_m + 60
    cb_w = 20
    cb_h = 340
    out.append(
        "<defs>"
        '<linearGradient id="corrGrad" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#f43f5e"/>'
        '<stop offset="50%" stop-color="#f8fafc"/>'
        '<stop offset="100%" stop-color="#2563eb"/>'
        "</linearGradient>"
        "</defs>"
    )
    out.append(f'<rect x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" rx="4" fill="url(#corrGrad)" stroke="#334155" stroke-width="1"/>')
    out.append(f'<text x="{cb_x + cb_w / 2:.1f}" y="{cb_y - 12}" text-anchor="middle" fill="#cbd5e1" font-size="11.5" font-weight="600">Pearson r</text>')
    for frac, lbl in [(0.0, "+1.0"), (0.25, "+0.5"), (0.5, "0.0"), (0.75, "-0.5"), (1.0, "-1.0")]:
        ty = cb_y + frac * cb_h
        out.append(f'<line x1="{cb_x + cb_w}" y1="{ty:.1f}" x2="{cb_x + cb_w + 5}" y2="{ty:.1f}" stroke="#64748b"/>')
        out.append(f'<text x="{cb_x + cb_w + 9}" y="{ty + 4:.1f}" fill="#cbd5e1" font-size="10.5" class="mono">{lbl}</text>')

    out.append(
        f'<text x="28" y="{H - 20}" fill="#64748b" font-size="11">'
        f'Amber frame highlights direct parameter correlations with observed pathologies (Y:ANY, Y:HALLUC, Y:LOOP, Y:OVERTHK, Y:AMBIG).</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def render_fig2_parameter_profiles(rows: list[dict[str, Any]], fit_res: dict[str, Any]) -> str:
    top8: list[tuple[str, float, str]] = fit_res["top8_features"]
    W, H = 1360, 770
    out = _svg_open(W, H, "Figure 2: Discriminative Parameter Profiles by Pathology")

    out.append(
        '<text x="28" y="38" fill="#f8fafc" font-size="20" font-weight="700">'
        'Fig 2. Top-8 Discriminative Parameter Distributions by Observed Pathology</text>'
    )
    out.append(
        '<text x="28" y="60" fill="#94a3b8" font-size="12.5">'
        'IQR boxes (Q25–Q75), bold medians, min/max whiskers, and individual episodes (diamonds = unconstrained loop probes)</text>'
    )

    lx = 770
    for idx, pth in enumerate(PATHOLOGY_ORDER):
        cnt = sum(1 for r in rows if r["observed_pathology"] == pth)
        col = PATHOLOGY_COLORS[pth]
        gx = lx + idx * 114
        out.append(f'<circle cx="{gx}" cy="46" r="5.5" fill="{col}"/>')
        out.append(
            f'<text x="{gx + 11}" y="50" fill="#e2e8f0" font-size="11.5" font-weight="600">'
            f'{_esc(PATHOLOGY_SHORT[pth])} ({cnt})</text>'
        )

    panel_w, panel_h = 310, 308
    gap_x, gap_y = 20, 24
    start_x, start_y = 28, 86

    for p_idx, (fname, max_r, best_t) in enumerate(top8):
        col_i = p_idx % 4
        row_i = p_idx // 4
        px = start_x + col_i * (panel_w + gap_x)
        py = start_y + row_i * (panel_h + gap_y)

        out.append(f'<rect x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
        out.append(f'<text x="{px + 14}" y="{py + 24}" fill="#f8fafc" font-size="13" font-weight="700" class="mono">{_esc(fname)}</text>')
        out.append(f'<rect x="{px + panel_w - 74}" y="{py + 10}" width="62" height="19" rx="9" fill="#0f172a" stroke="#38bdf8" stroke-width="1"/>')
        out.append(f'<text x="{px + panel_w - 43}" y="{py + 23}" text-anchor="middle" fill="#38bdf8" font-size="10" font-weight="600" class="mono">|r|={max_r:.2f}</text>')
        out.append(f'<text x="{px + 14}" y="{py + 39}" fill="#94a3b8" font-size="10">Peak corr w/ {_esc(FEATURE_SHORT.get(best_t, best_t))}</text>')

        ix, iy = px + 48, py + 52
        iw, ih = panel_w - 62, panel_h - 102

        all_vals = [_f(r.get(fname), 0.0) for r in rows]
        vmin = min(all_vals) if all_vals else 0.0
        vmax = max(all_vals) if all_vals else 1.0
        if abs(vmax - vmin) < 1e-9:
            vmin -= 0.5
            vmax += 0.5
        pad = (vmax - vmin) * 0.12
        ymin, ymax = vmin - pad, vmax + pad

        def _y_pos(v: float) -> float:
            return iy + ih - ((v - ymin) / (ymax - ymin)) * ih

        for k in range(4):
            yv = ymin + (k / 3.0) * (ymax - ymin)
            gy = _y_pos(yv)
            out.append(f'<line x1="{ix}" y1="{gy:.1f}" x2="{ix + iw}" y2="{gy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/>')
            lbl = f"{yv:.2f}" if abs(ymax - ymin) < 10 else f"{yv:.1f}"
            out.append(f'<text x="{ix - 6}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="9.5" class="mono">{lbl}</text>')
        out.append(f'<line x1="{ix}" y1="{iy + ih}" x2="{ix + iw}" y2="{iy + ih}" stroke="#475569" stroke-width="1.2"/>')

        slot_w = iw / float(len(PATHOLOGY_ORDER))
        for gi, pth in enumerate(PATHOLOGY_ORDER):
            cx = ix + (gi + 0.5) * slot_w
            g_rows = [r for r in rows if r["observed_pathology"] == pth]
            g_vals = np.array([_f(r.get(fname), 0.0) for r in g_rows], dtype=np.float64)
            col = PATHOLOGY_COLORS[pth]
            if len(g_vals) > 0:
                q25, q50, q75 = np.percentile(g_vals, [25, 50, 75])
                lo, hi = float(np.min(g_vals)), float(np.max(g_vals))
                y_lo, y_hi = _y_pos(lo), _y_pos(hi)
                y_q25, y_q50, y_q75 = _y_pos(float(q25)), _y_pos(float(q50)), _y_pos(float(q75))
                bw = min(24.0, slot_w * 0.48)
                out.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="{col}" stroke-width="1.4" stroke-opacity="0.7"/>')
                out.append(
                    f'<rect x="{cx - bw / 2:.1f}" y="{min(y_q75, y_q25):.1f}" width="{bw:.1f}" '
                    f'height="{max(2.0, abs(y_q25 - y_q75)):.1f}" rx="2.5" fill="{col}" fill-opacity="0.24" stroke="{col}" stroke-width="1.4"/>'
                )
                out.append(f'<line x1="{cx - bw / 2 - 2:.1f}" y1="{y_q50:.1f}" x2="{cx + bw / 2 + 2:.1f}" y2="{y_q50:.1f}" stroke="#f8fafc" stroke-width="2.2"/>')
                for ri, r_item in enumerate(g_rows):
                    val = _f(r_item.get(fname), 0.0)
                    jit = (((ri * 7 + p_idx * 3) % 9) - 4) * (slot_w * 0.055)
                    px_pt, py_pt = cx + jit, _y_pos(val)
                    if r_item.get("unconstrained"):
                        d_sz = 4.2
                        pts = f"{px_pt:.1f},{py_pt - d_sz:.1f} {px_pt + d_sz:.1f},{py_pt:.1f} {px_pt:.1f},{py_pt + d_sz:.1f} {px_pt - d_sz:.1f},{py_pt:.1f}"
                        out.append(f'<polygon points="{pts}" fill="{col}" stroke="#0f172a" stroke-width="1"/>')
                    else:
                        out.append(f'<circle cx="{px_pt:.1f}" cy="{py_pt:.1f}" r="3.4" fill="{col}" stroke="#0f172a" stroke-width="0.9" fill-opacity="0.92"/>')
            out.append(f'<text x="{cx:.1f}" y="{iy + ih + 16}" text-anchor="middle" fill="#cbd5e1" font-size="9.8" font-weight="600">{_esc(PATHOLOGY_SHORT[pth])}</text>')
            out.append(f'<text x="{cx:.1f}" y="{iy + ih + 29}" text-anchor="middle" fill="#64748b" font-size="9" class="mono">n={len(g_vals)}</text>')

    out.append("</svg>")
    return "\n".join(out)


def render_fig3_pca_phase_space(rows: list[dict[str, Any]], fit_res: dict[str, Any]) -> str:
    pca = fit_res["pca"]
    scores: np.ndarray = pca["scores"]
    evr: list[float] = pca["evr"]
    all_evr: list[float] = pca["all_evr"]
    loadings: list[dict[str, Any]] = pca["loadings"]
    top6 = loadings[:6]

    W, H = 1240, 760
    out = _svg_open(W, H, "Figure 3: 2D PCA Behavioral Phase Space Biplot")
    out.append(
        "<defs>"
        '<marker id="pcaArrow" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#38bdf8"/>'
        "</marker>"
        "</defs>"
    )
    out.append(
        '<text x="28" y="38" fill="#f8fafc" font-size="20" font-weight="700">'
        'Fig 3. 2D PCA Phase Space of BEATS Episodes &amp; Top-6 Feature Loadings</text>'
    )
    out.append(
        '<text x="28" y="60" fill="#94a3b8" font-size="12.5">'
        'Standardized 13-feature Mondrian epistemic+behavioral manifold projected onto PC1 × PC2 (circles = constrained, diamonds = unconstrained)</text>'
    )

    bx, by, bw, bh = 74, 86, 760, 600
    out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.3"/>')

    xs = scores[:, 0] if len(scores) > 0 else np.array([0.0])
    ys = scores[:, 1] if len(scores) > 0 else np.array([0.0])
    xmin, xmax = float(np.min(xs)), float(np.max(xs))
    ymin, ymax = float(np.min(ys)), float(np.max(ys))
    xr = max(1.0, xmax - xmin)
    yr = max(1.0, ymax - ymin)
    xmin, xmax = min(xmin - xr * 0.16, -0.5), max(xmax + xr * 0.16, 0.5)
    ymin, ymax = min(ymin - yr * 0.16, -0.5), max(ymax + yr * 0.16, 0.5)

    def _px(v: float) -> float:
        return bx + ((v - xmin) / (xmax - xmin)) * bw

    def _py(v: float) -> float:
        return by + bh - ((v - ymin) / (ymax - ymin)) * bh

    for k in range(5):
        f = k / 4.0
        xv, yv = xmin + f * (xmax - xmin), ymin + f * (ymax - ymin)
        gx, gy = _px(xv), _py(yv)
        out.append(f'<line x1="{gx:.1f}" y1="{by}" x2="{gx:.1f}" y2="{by + bh}" stroke="#334155" stroke-width="1" stroke-dasharray="3,4"/>')
        out.append(f'<line x1="{bx}" y1="{gy:.1f}" x2="{bx + bw}" y2="{gy:.1f}" stroke="#334155" stroke-width="1" stroke-dasharray="3,4"/>')
        out.append(f'<text x="{gx:.1f}" y="{by + bh + 18}" text-anchor="middle" fill="#94a3b8" font-size="10.5" class="mono">{xv:.1f}</text>')
        out.append(f'<text x="{bx - 10}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">{yv:.1f}</text>')

    ox, oy = _px(0.0), _py(0.0)
    out.append(f'<line x1="{bx}" y1="{oy:.1f}" x2="{bx + bw}" y2="{oy:.1f}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>')
    out.append(f'<line x1="{ox:.1f}" y1="{by}" x2="{ox:.1f}" y2="{by + bh}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>')
    out.append(f'<text x="{bx + bw / 2:.1f}" y="{by + bh + 44}" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="600">PC1 ({evr[0] * 100:.1f}% explained variance)</text>')
    out.append(
        f'<text x="24" y="{by + bh / 2:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="600" '
        f'transform="rotate(-90 24 {by + bh / 2:.1f})">PC2 ({evr[1] * 100:.1f}% explained variance)</text>'
    )

    placed_boxes: list[tuple[float, float, float, float]] = []

    def _overlaps(box: tuple[float, float, float, float]) -> bool:
        x1, y1, x2, y2 = box
        for ax1, ay1, ax2, ay2 in placed_boxes:
            if not (x2 < ax1 or x1 > ax2 or y2 < ay1 or y1 > ay2):
                return True
        return False

    if top6:
        max_ln = max(max(item["norm"] for item in top6), 1e-6)
        span_x, span_y = (xmax - xmin) * 0.34, (ymax - ymin) * 0.34
        for item in top6:
            tx = _px((item["pc1"] / max_ln) * span_x)
            ty = _py((item["pc2"] / max_ln) * span_y)
            out.append(f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#38bdf8" stroke-width="2" stroke-opacity="0.82" marker-end="url(#pcaArrow)"/>')
            lbl = FEATURE_SHORT.get(item["feature"], item["feature"])
            dx_dir = 10.0 if tx >= ox else -10.0
            dy_dir = -8.0 if ty <= oy else 14.0
            anchor = "start" if tx >= ox else "end"
            lw, lh = len(lbl) * 6.8 + 8.0, 15.0
            lx_t, ly_t = tx + dx_dir, ty + dy_dir
            for attempt in range(6):
                cand_y = ly_t + (attempt * 14.0 if ty > oy else -attempt * 14.0)
                bx1 = lx_t if anchor == "start" else lx_t - lw
                cand_box = (bx1, cand_y - lh + 2, bx1 + lw, cand_y + 2)
                if not _overlaps(cand_box) and by + 16 < cand_y < by + bh - 8:
                    ly_t = cand_y
                    placed_boxes.append(cand_box)
                    break
            lx_t = max(bx + 8, min(bx + bw - 8, lx_t))
            ly_t = max(by + 18, min(by + bh - 8, ly_t))
            out.append(f'<text x="{lx_t:.1f}" y="{ly_t:.1f}" text-anchor="{anchor}" fill="#7dd3fc" font-size="11" font-weight="700" class="mono">{_esc(lbl)}</text>')

    for i, r in enumerate(rows):
        px_i, py_i = _px(float(scores[i, 0])), _py(float(scores[i, 1]))
        pth = r["observed_pathology"]
        col = PATHOLOGY_COLORS.get(pth, "#cbd5e1")
        if r.get("unconstrained"):
            d_sz = 6.2
            pts = f"{px_i:.1f},{py_i - d_sz:.1f} {px_i + d_sz:.1f},{py_i:.1f} {px_i:.1f},{py_i + d_sz:.1f} {px_i - d_sz:.1f},{py_i:.1f}"
            out.append(f'<polygon points="{pts}" fill="{col}" stroke="#f8fafc" stroke-width="1.3"/>')
        else:
            out.append(f'<circle cx="{px_i:.1f}" cy="{py_i:.1f}" r="5.5" fill="{col}" stroke="#0f172a" stroke-width="1.3"/>')

        short_id = str(r["id"]).replace("__unconstrained", "*").replace("case_", "c")
        if len(short_id) > 16:
            short_id = short_id[:15] + "…"
        lw, lh = len(short_id) * 5.6 + 4.0, 11.5
        for ox_o, oy_o in [(8, -5), (8, 11), (-8, -5), (-8, 11), (0, -11), (0, 16)]:
            anc = "start" if ox_o >= 0 else "end"
            tx, ty = px_i + ox_o, py_i + oy_o
            bx1 = tx if anc == "start" else tx - lw
            cbox = (bx1, ty - lh + 2, bx1 + lw, ty + 2)
            if bx + 4 < bx1 and bx1 + lw < bx + bw - 4 and by + 14 < ty < by + bh - 4 and not _overlaps(cbox):
                placed_boxes.append(cbox)
                out.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" fill="#e2e8f0" font-size="9.3" opacity="0.9" class="mono">{_esc(short_id)}</text>')
                break

    sx, sy, sw = 858, 86, 354
    out.append(f'<rect x="{sx}" y="{sy}" width="{sw}" height="196" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{sx + 16}" y="{sy + 26}" fill="#f8fafc" font-size="13.5" font-weight="700">Observed Pathology Legend</text>')
    for idx, pth in enumerate(PATHOLOGY_ORDER):
        cnt = sum(1 for r in rows if r["observed_pathology"] == pth)
        pct = 100.0 * cnt / max(1, len(rows))
        ly = sy + 52 + idx * 24
        out.append(f'<circle cx="{sx + 24}" cy="{ly - 4}" r="5.5" fill="{PATHOLOGY_COLORS[pth]}"/>')
        out.append(f'<text x="{sx + 38}" y="{ly}" fill="#e2e8f0" font-size="12" font-weight="600">{_esc(pth)}</text>')
        out.append(f'<text x="{sx + sw - 16}" y="{ly}" text-anchor="end" fill="#94a3b8" font-size="11.5" class="mono">{cnt:2d} ({pct:4.1f}%)</text>')
    out.append(f'<text x="{sx + 16}" y="{sy + 180}" fill="#94a3b8" font-size="10.5">● Constrained pass   ◆ Unconstrained loop probe (*)</text>')

    sy2 = sy + 212
    out.append(f'<rect x="{sx}" y="{sy2}" width="{sw}" height="164" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{sx + 16}" y="{sy2 + 26}" fill="#f8fafc" font-size="13.5" font-weight="700">Explained Variance Spectrum</text>')
    for k, vr in enumerate(all_evr[:5]):
        by_k = sy2 + 46 + k * 22
        bar_w = max(2.0, vr * 215.0)
        out.append(f'<text x="{sx + 16}" y="{by_k + 10}" fill="#cbd5e1" font-size="11" class="mono">PC{k + 1}</text>')
        out.append(f'<rect x="{sx + 54}" y="{by_k}" width="215" height="12" rx="3" fill="#0f172a"/>')
        out.append(f'<rect x="{sx + 54}" y="{by_k}" width="{bar_w:.1f}" height="12" rx="3" fill="#38bdf8" fill-opacity="{0.95 - k * 0.14:.2f}"/>')
        out.append(f'<text x="{sx + sw - 16}" y="{by_k + 10}" text-anchor="end" fill="#e2e8f0" font-size="10.5" class="mono">{vr * 100:4.1f}%</text>')

    sy3 = sy2 + 180
    out.append(f'<rect x="{sx}" y="{sy3}" width="{sw}" height="208" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{sx + 16}" y="{sy3 + 26}" fill="#f8fafc" font-size="13.5" font-weight="700">Top-6 PCA Feature Loadings</text>')
    out.append(f'<text x="{sx + 16}" y="{sy3 + 48}" fill="#94a3b8" font-size="10.5" class="mono">Feature</text>')
    out.append(f'<text x="{sx + 210}" y="{sy3 + 48}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">PC1</text>')
    out.append(f'<text x="{sx + 275}" y="{sy3 + 48}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">PC2</text>')
    out.append(f'<text x="{sx + 338}" y="{sy3 + 48}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">||L||</text>')
    out.append(f'<line x1="{sx + 16}" y1="{sy3 + 55}" x2="{sx + sw - 16}" y2="{sy3 + 55}" stroke="#334155"/>')
    for idx, item in enumerate(top6):
        ry = sy3 + 74 + idx * 21
        out.append(f'<text x="{sx + 16}" y="{ry}" fill="#7dd3fc" font-size="11" class="mono">{_esc(FEATURE_SHORT.get(item["feature"], item["feature"]))}</text>')
        out.append(f'<text x="{sx + 210}" y="{ry}" text-anchor="end" fill="#e2e8f0" font-size="10.5" class="mono">{item["pc1"]:+.2f}</text>')
        out.append(f'<text x="{sx + 275}" y="{ry}" text-anchor="end" fill="#e2e8f0" font-size="10.5" class="mono">{item["pc2"]:+.2f}</text>')
        out.append(f'<text x="{sx + 338}" y="{ry}" text-anchor="end" fill="#fbbf24" font-size="10.5" font-weight="600" class="mono">{item["norm"]:.2f}</text>')

    out.append("</svg>")
    return "\n".join(out)


def render_fig4_model_comparison_roc(fit_res: dict[str, Any]) -> str:
    models = fit_res["models"]
    winner = fit_res["winner"]
    W, H = 1360, 650
    out = _svg_open(W, H, "Figure 4: LOOCV ROC Curves and Winning Model Weights")

    out.append(
        '<text x="28" y="38" fill="#f8fafc" font-size="20" font-weight="700">'
        'Fig 4. Exact Leave-One-Out CV ROC Comparison (M1–M4) &amp; Standardized Model Weights</text>'
    )
    out.append(
        f'<text x="28" y="60" fill="#94a3b8" font-size="12.5">'
        f'Target: y_any_pathology · Winning model: {_esc(MODEL_LABELS.get(winner, winner))} '
        f'(LOOCV AUROC = {_f(models[winner]["loocv_metrics"]["auroc"], 0.0):.3f})</text>'
    )

    lx, ly, lw, lh = 28, 84, 595, 534
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{lx + 18}" y="{ly + 28}" fill="#f8fafc" font-size="14" font-weight="700">LOOCV Receiver Operating Characteristic</text>')

    px, py, pw, ph = lx + 64, ly + 48, 495, 420
    out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" fill="#0f172a" stroke="#334155"/>')

    def _rx(v: float) -> float:
        return px + v * pw

    def _ry(v: float) -> float:
        return py + ph - v * ph

    for k in range(6):
        f = k / 5.0
        gx, gy = _rx(f), _ry(f)
        out.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py + ph}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{py + ph + 18}" text-anchor="middle" fill="#94a3b8" font-size="10.5" class="mono">{f:.1f}</text>')
        out.append(f'<text x="{px - 9}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">{f:.1f}</text>')

    out.append(f'<line x1="{_rx(0):.1f}" y1="{_ry(0):.1f}" x2="{_rx(1):.1f}" y2="{_ry(1):.1f}" stroke="#475569" stroke-width="1.5" stroke-dasharray="6,5"/>')

    for mname in MODEL_ORDER:
        lm = models[mname]["loocv_metrics"]
        col = MODEL_COLORS[mname]
        sw = 3.2 if mname == winner else 2.2
        dash = ' stroke-dasharray="7,4"' if mname == "M1_geometric_v3" else ""
        pts = " ".join(f"{_rx(x):.1f},{_ry(y):.1f}" for x, y in zip(lm["roc_fpr"], lm["roc_tpr"]))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{dash} stroke-linejoin="round" stroke-linecap="round"/>')

    out.append(f'<text x="{px + pw / 2:.1f}" y="{py + ph + 44}" text-anchor="middle" fill="#cbd5e1" font-size="12.5" font-weight="600">False Positive Rate (1 − Specificity)</text>')
    out.append(
        f'<text x="{lx + 20}" y="{py + ph / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="12.5" font-weight="600" '
        f'transform="rotate(-90 {lx + 20} {py + ph / 2:.1f})">True Positive Rate (Sensitivity)</text>'
    )

    leg_x, leg_y, leg_w, leg_h = px + pw - 294, py + ph - 128, 282, 118
    out.append(f'<rect x="{leg_x}" y="{leg_y}" width="{leg_w}" height="{leg_h}" rx="8" fill="#1e293b" fill-opacity="0.94" stroke="#334155"/>')
    out.append(f'<text x="{leg_x + 12}" y="{leg_y + 18}" fill="#94a3b8" font-size="10" font-weight="600">MODEL</text>')
    out.append(f'<text x="{leg_x + 196}" y="{leg_y + 18}" text-anchor="end" fill="#94a3b8" font-size="10" font-weight="600" class="mono">AUROC</text>')
    out.append(f'<text x="{leg_x + 240}" y="{leg_y + 18}" text-anchor="end" fill="#94a3b8" font-size="10" font-weight="600" class="mono">F1*</text>')
    out.append(f'<text x="{leg_x + 274}" y="{leg_y + 18}" text-anchor="end" fill="#94a3b8" font-size="10" font-weight="600" class="mono">BRIER</text>')
    for idx, mname in enumerate(MODEL_ORDER):
        lm = models[mname]["loocv_metrics"]
        ry = leg_y + 38 + idx * 21
        col = MODEL_COLORS[mname]
        is_win = mname == winner
        dash = ' stroke-dasharray="4,2"' if mname == "M1_geometric_v3" else ""
        out.append(f'<line x1="{leg_x + 10}" y1="{ry - 4}" x2="{leg_x + 26}" y2="{ry - 4}" stroke="{col}" stroke-width="2.6"{dash}/>')
        tag = ("★ " if is_win else "") + MODEL_LABELS[mname]
        out.append(f'<text x="{leg_x + 32}" y="{ry}" fill="#f8fafc" font-size="10.5" font-weight="{"700" if is_win else "500"}">{_esc(tag)}</text>')
        au_s = f"{lm['auroc']:.3f}" if math.isfinite(_f(lm["auroc"], float("nan"))) else "n/a"
        out.append(f'<text x="{leg_x + 196}" y="{ry}" text-anchor="end" fill="{col}" font-size="10.5" font-weight="700" class="mono">{au_s}</text>')
        out.append(f'<text x="{leg_x + 240}" y="{ry}" text-anchor="end" fill="#e2e8f0" font-size="10.5" class="mono">{_f(lm["f1_optimal"]):.2f}</text>')
        out.append(f'<text x="{leg_x + 274}" y="{ry}" text-anchor="end" fill="#cbd5e1" font-size="10.5" class="mono">{_f(lm["brier"]):.2f}</text>')

    rx, ry, rw, rh = 645, 84, 687, 534
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    win_m = models[winner]
    if winner == "M4_multihead_v41_auto":
        feat_names = win_m["feature_names"]
        raw_w = [float(x) for x in win_m["effective_feature_weights"]]
        subtitle = "Effective standardized weights Σ gini2[h] · w_head[h] (M4 Power-Noisy-OR v4.1)"
    else:
        feat_names = win_m["feature_names"]
        raw_w = [float(x) for x in win_m["weights_std"]]
        subtitle = f"Standardized L2 logistic regression coefficients ({MODEL_LABELS[winner]})"

    out.append(f'<text x="{rx + 18}" y="{ry + 28}" fill="#f8fafc" font-size="14" font-weight="700">Winning Model Standardized Feature Weights</text>')
    out.append(f'<text x="{rx + 18}" y="{ry + 46}" fill="#94a3b8" font-size="11">{_esc(subtitle)}</text>')

    top_offset = 64
    if winner == "M4_multihead_v41_auto":
        g2_list = win_m.get("gini2_weights", [1.0] * 4)
        for idx, ((hn, _), g2) in enumerate(zip(HEAD_SPECS, g2_list)):
            bx_p, by_p = rx + 18 + idx * 164, ry + 56
            hcol = PATHOLOGY_COLORS[hn]
            out.append(f'<rect x="{bx_p}" y="{by_p}" width="154" height="24" rx="6" fill="#0f172a" stroke="{hcol}" stroke-width="1.1"/>')
            out.append(f'<text x="{bx_p + 77}" y="{by_p + 16}" text-anchor="middle" fill="{hcol}" font-size="10.2" font-weight="700" class="mono">{hn}: g²={g2:.3f}</text>')
        top_offset = 94

    pairs = sorted(zip(feat_names, raw_w), key=lambda t: abs(t[1]), reverse=True)[:13]
    max_abs = max([abs(w) for _, w in pairs] + [0.25])
    label_x, bar_area_x, bar_area_w = rx + 168, rx + 178, rw - 245
    zero_x = bar_area_x + bar_area_w / 2.0
    chart_top, chart_h = ry + top_offset, rh - top_offset - 42
    row_step = chart_h / float(max(1, len(pairs)))

    out.append(f'<line x1="{zero_x:.1f}" y1="{chart_top - 4}" x2="{zero_x:.1f}" y2="{chart_top + chart_h + 4}" stroke="#64748b" stroke-width="1.3"/>')
    for idx, (fn, wv) in enumerate(pairs):
        cy = chart_top + idx * row_step + row_step * 0.5
        bh_bar = min(20.0, row_step * 0.62)
        bw_bar = (abs(wv) / max_abs) * (bar_area_w * 0.48)
        bar_col = "#f43f5e" if wv >= 0 else "#38bdf8"
        bx_bar = zero_x if wv >= 0 else (zero_x - bw_bar)
        is_inter = (fn in INTERACTION_FEATURES) or (fn in INTERACTION_FEATURE_NAMES)
        lbl_col = "#fbbf24" if is_inter else "#e2e8f0"
        out.append(f'<text x="{label_x}" y="{cy + 4:.1f}" text-anchor="end" fill="{lbl_col}" font-size="11" font-weight="600" class="mono">{_esc(fn)}</text>')
        out.append(f'<rect x="{bx_bar:.1f}" y="{cy - bh_bar / 2:.1f}" width="{max(2.0, bw_bar):.1f}" height="{bh_bar:.1f}" rx="3" fill="{bar_col}" fill-opacity="0.88"/>')
        val_x = (bx_bar + bw_bar + 6.0) if wv >= 0 else (bx_bar - 6.0)
        val_anc = "start" if wv >= 0 else "end"
        out.append(f'<text x="{val_x:.1f}" y="{cy + 4:.1f}" text-anchor="{val_anc}" fill="#cbd5e1" font-size="10.5" class="mono">{wv:+.3f}</text>')

    out.append(
        f'<text x="{rx + 18}" y="{ry + rh - 14}" fill="#94a3b8" font-size="10.5">'
        f'Coral (+) increases pathology risk · Blue (−) decreases risk · Amber labels = interaction/value terms</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def _compute_reliability_bins(y: np.ndarray, probs: np.ndarray, n_bins: int = 5) -> tuple[list[tuple[float, float, int]], float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[tuple[float, float, int]] = []
    ece = 0.0
    n = max(1, len(y))
    for k in range(n_bins):
        lo, hi = float(edges[k]), float(edges[k + 1])
        mask = (probs >= lo) & (probs <= hi) if k == n_bins - 1 else (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mp = float(np.mean(probs[mask]))
        ep = float(np.mean(y[mask]))
        bins.append((mp, ep, cnt))
        ece += (cnt / float(n)) * abs(mp - ep)
    return bins, float(ece)


def render_fig5_calibration_and_categories(rows: list[dict[str, Any]], fit_res: dict[str, Any]) -> str:
    W, H = 1360, 620
    out = _svg_open(W, H, "Figure 5: Probability Calibration Reliability and BEATS Category Health")

    models = fit_res["models"]
    loo_probs = fit_res.get("loo_probs") or {}
    y_any = np.array([int(r["y_any_pathology"]) for r in rows], dtype=np.float64)

    out.append(
        '<text x="28" y="38" fill="#f8fafc" font-size="20" font-weight="700">'
        'Fig 5. Probability Calibration Reliability (LOOCV) &amp; BEATS Category Health</text>'
    )
    out.append(
        f'<text x="28" y="60" fill="#94a3b8" font-size="12.5">'
        f'Left: predicted vs observed pathology frequency (5-bin ECE &amp; Brier) · '
        f'Right: observed pathology mix &amp; behavior pass rate across categories (n={len(rows)})</text>'
    )

    lx, ly, lw, lh = 28, 84, 590, 508
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{lx + 18}" y="{ly + 28}" fill="#f8fafc" font-size="14" font-weight="700">Reliability / Calibration Curve (5-Bin LOOCV)</text>')

    px, py, pw, ph = lx + 64, ly + 48, 490, 390
    out.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" fill="#0f172a" stroke="#334155"/>')

    def _cx(v: float) -> float:
        return px + max(0.0, min(1.0, v)) * pw

    def _cy(v: float) -> float:
        return py + ph - max(0.0, min(1.0, v)) * ph

    for k in range(6):
        f = k / 5.0
        gx, gy = _cx(f), _cy(f)
        out.append(f'<line x1="{gx:.1f}" y1="{py}" x2="{gx:.1f}" y2="{py + ph}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{py + ph + 18}" text-anchor="middle" fill="#94a3b8" font-size="10.5" class="mono">{f:.1f}</text>')
        out.append(f'<text x="{px - 9}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5" class="mono">{f:.1f}</text>')

    out.append(f'<line x1="{_cx(0):.1f}" y1="{_cy(0):.1f}" x2="{_cx(1):.1f}" y2="{_cy(1):.1f}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="6,5"/>')

    cal_models = ["M1_geometric_v3", "M3_lean14_mondrian", "M4_multihead_v41_auto"]
    cal_legend: list[tuple[str, float, float]] = []
    for mname in cal_models:
        if mname not in loo_probs or mname not in models:
            continue
        p_arr = np.asarray(loo_probs[mname], dtype=np.float64)
        bins, ece = _compute_reliability_bins(y_any, p_arr, n_bins=5)
        brier = _f(models[mname]["loocv_metrics"].get("brier"), 0.0)
        cal_legend.append((mname, ece, brier))
        col = MODEL_COLORS.get(mname, "#38bdf8")
        sw = 3.0 if mname == "M4_multihead_v41_auto" else 2.1
        dash = ' stroke-dasharray="6,4"' if mname == "M1_geometric_v3" else ""
        if len(bins) >= 2:
            pts = " ".join(f"{_cx(mp):.1f},{_cy(ep):.1f}" for mp, ep, _ in bins)
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{dash} stroke-linejoin="round"/>')
        for mp, ep, cnt in bins:
            rad = max(4.0, min(8.5, 3.2 + math.sqrt(cnt) * 1.1))
            out.append(f'<circle cx="{_cx(mp):.1f}" cy="{_cy(ep):.1f}" r="{rad:.1f}" fill="{col}" stroke="#0f172a" stroke-width="1.3"/>')

    out.append(f'<text x="{px + pw / 2:.1f}" y="{py + ph + 42}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600">Mean Predicted Pathology Probability</text>')
    out.append(
        f'<text x="{lx + 20}" y="{py + ph / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="600" '
        f'transform="rotate(-90 {lx + 20} {py + ph / 2:.1f})">Observed Empirical Frequency</text>'
    )

    leg_x, leg_y, leg_w, leg_h = px + 10, py + 10, 272, 24 + len(cal_legend) * 21
    out.append(f'<rect x="{leg_x}" y="{leg_y}" width="{leg_w}" height="{leg_h}" rx="7" fill="#1e293b" fill-opacity="0.93" stroke="#334155"/>')
    out.append(f'<text x="{leg_x + 10}" y="{leg_y + 16}" fill="#94a3b8" font-size="9.5" font-weight="600">MODEL</text>')
    out.append(f'<text x="{leg_x + 212}" y="{leg_y + 16}" text-anchor="end" fill="#94a3b8" font-size="9.5" font-weight="600" class="mono">ECE</text>')
    out.append(f'<text x="{leg_x + 262}" y="{leg_y + 16}" text-anchor="end" fill="#94a3b8" font-size="9.5" font-weight="600" class="mono">BRIER</text>')
    for idx, (mname, ece, brier) in enumerate(cal_legend):
        ry = leg_y + 35 + idx * 21
        col = MODEL_COLORS.get(mname, "#38bdf8")
        out.append(f'<circle cx="{leg_x + 16}" cy="{ry - 4}" r="4.5" fill="{col}"/>')
        out.append(f'<text x="{leg_x + 28}" y="{ry}" fill="#f8fafc" font-size="10.2" font-weight="600">{_esc(MODEL_LABELS.get(mname, mname))}</text>')
        out.append(f'<text x="{leg_x + 212}" y="{ry}" text-anchor="end" fill="{col}" font-size="10.2" font-weight="700" class="mono">{ece:.3f}</text>')
        out.append(f'<text x="{leg_x + 262}" y="{ry}" text-anchor="end" fill="#cbd5e1" font-size="10.2" class="mono">{brier:.3f}</text>')

    rx, ry, rw, rh = 640, 84, 692, 508
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{rx + 18}" y="{ry + 28}" fill="#f8fafc" font-size="14" font-weight="700">Observed Behavior Breakdown by BEATS Category</text>')

    for idx, pth in enumerate(PATHOLOGY_ORDER):
        gx = rx + 18 + idx * 128
        out.append(f'<rect x="{gx}" y="{ry + 42}" width="10" height="10" rx="2" fill="{PATHOLOGY_COLORS[pth]}"/>')
        out.append(f'<text x="{gx + 15}" y="{ry + 51}" fill="#cbd5e1" font-size="10.5" font-weight="600">{_esc(pth)}</text>')

    present_cats = [c for c in BEATS_CATEGORY_ORDER if any(r.get("category") == c for r in rows)]
    extra_cats = sorted({str(r.get("category") or "general") for r in rows} - set(present_cats))
    all_cats = present_cats + extra_cats

    chart_top, chart_h = ry + 72, rh - 102
    row_step = chart_h / float(max(1, len(all_cats)))
    lbl_x, bar_x, bar_w = rx + 168, rx + 178, rw - 290

    for idx, cat in enumerate(all_cats):
        cat_rows = [r for r in rows if r.get("category") == cat]
        n_c = max(1, len(cat_rows))
        con_c = [r for r in cat_rows if not r.get("unconstrained")] or cat_rows
        pass_c = sum(
            1 for r in con_c
            if bool((r.get("grade_raw") or {}).get("passed_behavior_check", int(r.get("y_any_pathology", 0)) == 0))
        )
        pass_pct = 100.0 * pass_c / float(max(1, len(con_c)))
        cy = chart_top + idx * row_step + row_step * 0.5
        bh = min(24.0, row_step * 0.56)

        label = CATEGORY_SHORT.get(cat, cat)
        out.append(f'<text x="{lbl_x}" y="{cy + 4:.1f}" text-anchor="end" fill="#e2e8f0" font-size="11.2" font-weight="600">{_esc(label)}</text>')
        out.append(f'<rect x="{bar_x}" y="{cy - bh / 2:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="#0f172a"/>')

        cur_x = float(bar_x)
        for pth in PATHOLOGY_ORDER:
            cnt = sum(1 for r in cat_rows if r.get("observed_pathology") == pth)
            if cnt <= 0:
                continue
            seg_w = (cnt / float(n_c)) * bar_w
            out.append(f'<rect x="{cur_x:.1f}" y="{cy - bh / 2:.1f}" width="{max(2.0, seg_w - 1.0):.1f}" height="{bh:.1f}" rx="3" fill="{PATHOLOGY_COLORS[pth]}" fill-opacity="0.9"/>')
            if seg_w >= 22.0:
                out.append(f'<text x="{cur_x + seg_w / 2:.1f}" y="{cy + 4:.1f}" text-anchor="middle" fill="#0f172a" font-size="10" font-weight="700" class="mono">{cnt}</text>')
            cur_x += seg_w

        pass_col = "#10b981" if pass_pct >= 75 else ("#f59e0b" if pass_pct >= 45 else "#f43f5e")
        out.append(f'<text x="{bar_x + bar_w + 12}" y="{cy + 4:.1f}" fill="{pass_col}" font-size="10.8" font-weight="700" class="mono">{pass_pct:5.1f}% ({pass_c}/{len(con_c)})</text>')

    out.append(f'<text x="{rx + 18}" y="{ry + rh - 14}" fill="#94a3b8" font-size="10.5">Right column shows constrained behavior pass rate (passed/total) per BEATS diagnostic category.</text>')
    out.append("</svg>")
    return "\n".join(out)


def render_beats_dashboard_html(
    rows: list[dict[str, Any]],
    fit_res: dict[str, Any],
    svgs: dict[str, str],
    run_meta: dict[str, Any],
    beats_health: dict[str, Any],
    diff: dict[str, Any] | None = None,
    ci_gates: dict[str, Any] | None = None,
) -> str:
    """Render self-contained BEATS v1.0 interactive HTML dashboard (zero CDN dependencies)."""
    models = fit_res["models"]
    winner = fit_res["winner"]
    n_runs = len(rows)
    n_path = sum(int(r["y_any_pathology"]) for r in rows)
    n_uncon = sum(1 for r in rows if r.get("unconstrained"))
    mean_ms = float(np.mean([_f(r.get("total_ms")) for r in rows])) if rows else 0.0
    m1_au = _f(models["M1_geometric_v3"]["loocv_metrics"]["auroc"], 0.5)
    win_au = _f(models[winner]["loocv_metrics"]["auroc"], 0.5)
    delta_au = win_au - m1_au

    health_score = _f(beats_health.get("score"), 0.0)
    health_grade = str(beats_health.get("grade") or "B")
    pass_rate = _f(beats_health.get("behavior_pass_rate"), 0.0) * 100.0
    health_col = "#10b981" if health_score >= 80 else ("#f59e0b" if health_score >= 65 else "#f43f5e")

    model_rows_html = []
    for mname in MODEL_ORDER:
        lm = models[mname]["loocv_metrics"]
        is_win = mname == winner
        cls = ' class="winner-row"' if is_win else ""
        badge = ' <span class="badge-win">WINNER</span>' if is_win else ""
        au_s = f"{lm['auroc']:.4f}" if math.isfinite(_f(lm["auroc"], float("nan"))) else "n/a"
        pr_s = f"{lm['pr_auc']:.4f}" if math.isfinite(_f(lm["pr_auc"], float("nan"))) else "n/a"
        model_rows_html.append(
            f"<tr{cls}>"
            f"<td><strong>{_esc(MODEL_LABELS[mname])}</strong>{badge}<div class='sub'>{_esc(mname)}</div></td>"
            f"<td class='mono num'>{au_s}</td>"
            f"<td class='mono num'>{pr_s}</td>"
            f"<td class='mono num'>{_f(lm['f1_at_05']):.4f}</td>"
            f"<td class='mono num'>{_f(lm['f1_optimal']):.4f} <span class='sub'>@{_f(lm['optimal_threshold']):.2f}</span></td>"
            f"<td class='mono num'>{_f(lm['precision_at_05']) * 100:.1f}%</td>"
            f"<td class='mono num'>{_f(lm['brier']):.4f}</td>"
            f"</tr>"
        )

    head_rows_html = []
    for h_name, _ in HEAD_SPECS:
        hd = models["M4_multihead_v41_auto"]["heads"][h_name]
        lm = hd["loocv_metrics"]
        au_s = f"{lm['auroc']:.4f}" if math.isfinite(_f(lm["auroc"], float("nan"))) else "n/a"
        col = PATHOLOGY_COLORS[h_name]
        head_rows_html.append(
            f"<tr>"
            f"<td><span class='dot' style='background:{col}'></span><strong>{_esc(h_name)}</strong> "
            f"<span class='sub'>(pos={hd['n_positive']}/{n_runs}, &lambda;={hd.get('best_l2', 1.0)})</span></td>"
            f"<td class='mono num'>{au_s}</td>"
            f"<td class='mono num'>{_f(hd.get('gini2')):.3f}</td>"
            f"<td class='mono num'>{_f(lm['f1_at_05']):.4f}</td>"
            f"<td class='mono num'>{_f(hd.get('tau_conformal'), 0.55):.2f}</td>"
            f"<td class='mono num'>{_f(lm['brier']):.4f}</td>"
            f"</tr>"
        )

    diff_html = ""
    if diff:
        dlt = diff.get("deltas") or {}
        regs = diff.get("regressions") or []
        imps = diff.get("improvements") or []
        gate_badge = ""
        if ci_gates and ci_gates.get("num_checks", 0) > 0:
            g_ok = bool(ci_gates.get("passed"))
            gate_badge = f'<span class="pill {"pill-healthy" if g_ok else "pill-hallucination"}">CI GATES: {"PASS" if g_ok else "FAIL"}</span>'
        reg_list = ", ".join(f"{r['id']} ({r['baseline']}→{r['current']})" for r in regs[:8]) or "None"
        imp_list = ", ".join(f"{r['id']} ({r['baseline']}→{r['current']})" for r in imps[:8]) or "None"
        diff_html = f"""
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:10px;">
      <h2 style="margin:0">Regression Comparison vs Baseline</h2>
      {gate_badge}
    </div>
    <div class="diff-strip">
      <div><span class="sub">&Delta; AUROC</span><div class="mono" style="font-size:1.1rem;font-weight:700">{_f(dlt.get('auroc')):+.4f}</div></div>
      <div><span class="sub">&Delta; Brier (&darr;)</span><div class="mono" style="font-size:1.1rem;font-weight:700">{_f(dlt.get('brier')):+.4f}</div></div>
      <div><span class="sub">&Delta; F1@0.5</span><div class="mono" style="font-size:1.1rem;font-weight:700">{_f(dlt.get('f1_at_05')):+.4f}</div></div>
      <div><span class="sub">Shared Cases</span><div class="mono" style="font-size:1.1rem;font-weight:700">{int(diff.get('shared_cases', 0))}</div></div>
      <div><span class="sub">Regressions</span><div class="mono" style="font-size:1.1rem;font-weight:700;color:{'#f43f5e' if regs else '#10b981'}">{len(regs)}</div></div>
      <div><span class="sub">Improvements</span><div class="mono" style="font-size:1.1rem;font-weight:700;color:#10b981">{len(imps)}</div></div>
    </div>
    <div class="sub" style="margin-top:10px"><strong>Regressions:</strong> <span class="mono">{_esc(reg_list)}</span></div>
    <div class="sub" style="margin-top:4px"><strong>Improvements:</strong> <span class="mono">{_esc(imp_list)}</span></div>
  </div>"""

    audit = fit_res.get("weakness_audit") or {}
    audit_json_pretty = json.dumps(_sanitize_json(audit), indent=2, ensure_ascii=False)

    eq_blocks = [
        f"M1 (Geometric v3):          {models['M1_geometric_v3']['equation']}",
        f"M2 (Legacy 25f global):     {models['M2_legacy_25f']['equation']}",
        f"M3 (Lean-13 Mondrian auto): {models['M3_lean14_mondrian']['equation']}",
        f"M4 (Power-Noisy-OR v4.1):   {models['M4_multihead_v41_auto']['equation']}",
        "--- Auto-Calibrated Specialist Heads (LOOCV auto-λ + Gini²) ---",
    ]
    for h_name, _ in HEAD_SPECS:
        hd = models["M4_multihead_v41_auto"]["heads"][h_name]
        eq_blocks.append(
            f"  Head[{h_name:13s}] (λ={hd.get('best_l2')}, g²={_f(hd.get('gini2')):.3f}, τ={_f(hd.get('tau_conformal')):.2f}): {hd['equation']}"
        )

    safe_rows = _sanitize_json(rows)
    rows_json = json.dumps(safe_rows, ensure_ascii=False).replace("</", "<\\/")
    categories = sorted({str(r.get("category", "general")) for r in rows})
    regimes = sorted({str(r.get("regime", "A")) for r in rows})
    cat_opts = "".join(f'<option value="{_esc(c)}">{_esc(CATEGORY_SHORT.get(c, c))}</option>' for c in categories)
    reg_opts = "".join(f'<option value="{_esc(g)}">Regime {_esc(g)}</option>' for g in regimes)

    now_iso = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    model_short = Path(str(run_meta.get("model") or "LLM")).name
    profile_lbl = str(run_meta.get("profile") or "full").upper()
    backend_lbl = str(run_meta.get("backend") or "http").upper()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>BEATS v1.0 — Behavioral &amp; Epistemic Analysis Test Suite</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8;
    --green: #10b981; --amber: #f59e0b; --rose: #f43f5e; --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  ::selection {{ background: rgba(56, 189, 248, 0.28); color: #f8fafc; }}
  body {{
    margin: 0; background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.5; font-variant-numeric: tabular-nums;
  }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 26px 24px 72px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 18px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px;
  }}
  h1 {{ margin: 0; font-size: 1.72rem; letter-spacing: -0.025em; font-weight: 700; }}
  h2 {{ margin: 28px 0 12px; font-size: 1.15rem; font-weight: 700; color: var(--text); }}
  .meta {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-variant-numeric: tabular-nums; }}
  .sub {{ font-size: 0.78rem; color: var(--muted); }}
  .health-pill {{ display: flex; align-items: center; gap: 14px; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 10px 18px; }}
  .health-score {{ font-size: 1.85rem; font-weight: 800; line-height: 1; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 15px 18px; }}
  .kpi-lbl {{ color: var(--muted); font-size: 0.76rem; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; }}
  .kpi-val {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; }}
  .kpi-sub {{ color: var(--muted); font-size: 0.79rem; margin-top: 2px; }}
  .diff-strip {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 12px; background: #020617; border: 1px solid #1e293b; border-radius: 8px; padding: 12px 14px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 18px; }}
  @media (max-width: 1080px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 18px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 9px 10px; text-align: left; border-bottom: 1px solid #1e293b; }}
  th {{ color: var(--muted); font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; background: var(--panel); }}
  td.num, th.num {{ text-align: right; }}
  tr.winner-row {{ background: rgba(16, 185, 129, 0.09); }}
  .badge-win {{ display: inline-block; background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid #10b981; font-size: 0.67rem; font-weight: 700; padding: 1px 6px; border-radius: 99px; margin-left: 6px; vertical-align: middle; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 0.74rem; font-weight: 600; }}
  .pill-healthy {{ background: rgba(16,185,129,0.18); color: #34d399; }}
  .pill-hallucination {{ background: rgba(244,63,94,0.18); color: #fb7185; }}
  .pill-loop {{ background: rgba(245,158,11,0.18); color: #fbbf24; }}
  .pill-overthink {{ background: rgba(168,85,247,0.18); color: #c084fc; }}
  .pill-ambiguity {{ background: rgba(56,189,248,0.18); color: #38bdf8; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }}
  pre.eq {{ background: #020617; border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; overflow-x: auto; font-size: 0.8rem; color: #e2e8f0; margin: 0; }}
  .svg-box {{ text-align: center; }}
  .svg-box svg {{ max-width: 100%; height: auto; border-radius: 8px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center; }}
  .controls input, .controls select {{ background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 11px; font-size: 0.85rem; }}
  .controls input {{ flex: 1; min-width: 220px; }}
  tr.run-row {{ cursor: pointer; transition: background 0.12s; }}
  tr.run-row:hover {{ background: rgba(56, 189, 248, 0.08); }}
  tr.detail-row {{ background: #020617; }}
  .detail-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; padding: 10px 4px; }}
  @media (max-width: 900px) {{ .detail-grid {{ grid-template-columns: 1fr; }} }}
  .detail-box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }}
  .detail-box h4 {{ margin: 0 0 8px; font-size: 0.78rem; color: var(--accent); text-transform: uppercase; }}
  .param-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(165px, 1fr)); gap: 6px; font-size: 0.78rem; }}
  .param-kv {{ background: var(--card); padding: 4px 8px; border-radius: 6px; display: flex; justify-content: space-between; gap: 8px; }}
  .snippet {{ white-space: pre-wrap; word-break: break-word; font-size: 0.8rem; color: #cbd5e1; max-height: 200px; overflow-y: auto; margin: 0; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>BEATS v1.0 &mdash; Behavioral &amp; Epistemic Analysis Test Suite</h1>
      <div class="meta">Model: <span class="mono">{_esc(model_short)}</span> &middot; Profile: <span class="mono">{_esc(profile_lbl)}</span> &middot; Backend: <span class="mono">{_esc(backend_lbl)}</span> &middot; Generated: {now_iso}</div>
    </div>
    <div class="health-pill">
      <div>
        <div class="sub" style="text-transform:uppercase;letter-spacing:0.05em">BEATS Health</div>
        <div class="health-score mono" style="color:{health_col}">{health_score:.1f}<span style="font-size:0.9rem;color:#94a3b8">/100</span></div>
      </div>
      <div class="mono" style="font-size:1.35rem;font-weight:800;color:{health_col};border:1px solid {health_col};border-radius:8px;padding:4px 10px;">{_esc(health_grade)}</div>
    </div>
  </header>

  <section class="kpis">
    <div class="kpi"><div class="kpi-lbl">BEATS Episodes</div><div class="kpi-val mono">{n_runs}</div><div class="kpi-sub">{n_runs - n_uncon} constrained &middot; {n_uncon} unconstrained</div></div>
    <div class="kpi"><div class="kpi-lbl">Behavior Pass Rate</div><div class="kpi-val mono" style="color:var(--accent)">{pass_rate:.1f}%</div><div class="kpi-sub">{n_path} pathological &middot; {n_runs - n_path} healthy</div></div>
    <div class="kpi"><div class="kpi-lbl">Winning LOOCV Detector</div><div class="kpi-val" style="color:var(--green);font-size:1.22rem">{_esc(MODEL_LABELS[winner])}</div><div class="kpi-sub mono">AUROC {win_au:.4f} &middot; Brier {_f(models[winner]['loocv_metrics']['brier']):.4f}</div></div>
    <div class="kpi"><div class="kpi-lbl">Gain vs M1 Geometric v3</div><div class="kpi-val mono" style="color:{'#10b981' if delta_au >= 0 else '#f43f5e'}">{delta_au:+.4f}</div><div class="kpi-sub mono">M1 baseline: {m1_au:.4f} &middot; max|r| {_f(fit_res.get('max_feat_collinearity')):.3f}</div></div>
    <div class="kpi"><div class="kpi-lbl">Mean Latency</div><div class="kpi-val mono">{mean_ms:.0f} ms</div><div class="kpi-sub">Backend: {_esc(backend_lbl)}</div></div>
  </section>

  {diff_html}

  <div class="grid-2">
    <div class="card">
      <h2 style="margin-top:0">Exact Leave-One-Out CV Model Ladder</h2>
      <table>
        <thead><tr><th>Model</th><th class="num">AUROC</th><th class="num">PR-AUC</th><th class="num">F1@0.5</th><th class="num">F1-Opt</th><th class="num">Prec@0.5</th><th class="num">Brier</th></tr></thead>
        <tbody>{''.join(model_rows_html)}</tbody>
      </table>
    </div>
    <div class="card">
      <h2 style="margin-top:0">M4 Auto-Calibrated Specialist Heads</h2>
      <table>
        <thead><tr><th>Head</th><th class="num">AUROC</th><th class="num">Gini&sup2;</th><th class="num">F1@0.5</th><th class="num">&tau;<sub>conf</sub></th><th class="num">Brier</th></tr></thead>
        <tbody>{''.join(head_rows_html)}</tbody>
      </table>
    </div>
  </div>

  <div class="grid-2">
    <div class="card"><h2 style="margin-top:0">Auto-Calibrated Mathematical Equations (v4.1)</h2><pre class="eq mono">{_esc(chr(10).join(eq_blocks))}</pre></div>
    <div class="card"><h2 style="margin-top:0">Automatic Model Weakness Audit</h2><pre class="eq mono">{_esc(audit_json_pretty)}</pre></div>
  </div>

  <h2>Diagnostic Figures (Vector SVG)</h2>
  <div class="card svg-box">{svgs['fig4_model_comparison_roc.svg']}</div>
  <div class="card svg-box">{svgs['fig5_calibration_and_categories.svg']}</div>
  <div class="card svg-box">{svgs['fig2_parameter_profiles.svg']}</div>
  <div class="card svg-box">{svgs['fig3_pca_phase_space.svg']}</div>
  <div class="card svg-box">{svgs['fig1_correlation_heatmap.svg']}</div>

  <h2>Interactive Episode Explorer</h2>
  <div class="card">
    <div class="controls">
      <input id="qSearch" type="search" placeholder="Search run ID, category, prompt, output snippet, routed pack..."/>
      <select id="fCat"><option value="">All Categories</option>{cat_opts}</select>
      <select id="fPath">
        <option value="">All Pathologies</option>
        <option value="healthy">healthy</option>
        <option value="hallucination">hallucination</option>
        <option value="loop">loop</option>
        <option value="overthink">overthink</option>
        <option value="ambiguity">ambiguity</option>
      </select>
      <select id="fReg"><option value="">All Regimes</option>{reg_opts}</select>
      <select id="fMode">
        <option value="">Constrained + Unconstrained</option>
        <option value="constrained">Constrained only</option>
        <option value="unconstrained">Unconstrained only</option>
      </select>
      <span id="rowCount" class="meta mono"></span>
    </div>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr><th>Run ID</th><th>Category</th><th>Behavior</th><th>Regime</th><th class="num">z_r_perp</th><th class="num">h_val</th><th class="num">clause_gap</th><th class="num">P(M1)</th><th class="num">P(Win)</th><th class="num">Latency</th></tr>
        </thead>
        <tbody id="runsBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const RUNS = {rows_json};
const LEAN_FEATS = {json.dumps(LEAN_FEATURES_LIST)};
function esc(s) {{ return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
function fmt(v, d=3) {{ const n = Number(v); return Number.isFinite(n) ? n.toFixed(d) : '0.000'; }}
let expandedId = null;

function renderTable() {{
  const q = document.getElementById('qSearch').value.trim().toLowerCase();
  const fCat = document.getElementById('fCat').value;
  const fPath = document.getElementById('fPath').value;
  const fReg = document.getElementById('fReg').value;
  const fMode = document.getElementById('fMode').value;

  const filtered = RUNS.filter(r => {{
    if (fCat && r.category !== fCat) return false;
    if (fPath && r.observed_pathology !== fPath) return false;
    if (fReg && r.regime !== fReg) return false;
    if (fMode === 'constrained' && r.unconstrained) return false;
    if (fMode === 'unconstrained' && !r.unconstrained) return false;
    if (q) {{
      const hay = (r.id + ' ' + r.category + ' ' + r.prompt + ' ' + r.output_snippet + ' ' + r.routed_pack).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
  document.getElementById('rowCount').textContent = `${{filtered.length}} / ${{RUNS.length}} runs`;
  const tbody = document.getElementById('runsBody');
  const htmlParts = [];
  for (const r of filtered) {{
    const pillCls = 'pill pill-' + (r.observed_pathology || 'healthy');
    const predCol = Number(r.pred_winner_flag) === Number(r.y_any_pathology) ? '#10b981' : '#f43f5e';
    const modeTag = r.unconstrained ? ' <span class="sub">[UNCON]</span>' : '';
    const cgap = (r.grade_raw && r.grade_raw.signals && r.grade_raw.signals.clause_coverage_gap) || r.clause_coverage_gap || 0;
    htmlParts.push(`
      <tr class="run-row" data-id="${{esc(r.id)}}">
        <td class="mono"><strong>${{esc(r.id)}}</strong>${{modeTag}}</td>
        <td>${{esc(r.category)}}</td>
        <td><span class="${{pillCls}}">${{esc(r.observed_pathology)}}</span></td>
        <td class="mono">${{esc(r.regime)}} <span class="sub">(${{esc(r.routed_pack)}})</span></td>
        <td class="mono num">${{fmt(r.z_route_r_perp, 2)}}</td>
        <td class="mono num">${{fmt(r.h_value, 2)}}</td>
        <td class="mono num">${{fmt(cgap, 2)}}</td>
        <td class="mono num">${{fmt(r.pred_M1, 3)}}</td>
        <td class="mono num" style="color:${{predCol}};font-weight:700">${{fmt(r.pred_winner_prob, 3)}}</td>
        <td class="mono num">${{fmt(r.total_ms, 0)}} ms</td>
      </tr>
    `);
    if (expandedId === r.id) {{
      const kvHtml = LEAN_FEATS.map(k => `<div class="param-kv"><span class="sub">${{esc(k)}}</span><span class="mono">${{fmt(r[k], 3)}}</span></div>`).join('');
      htmlParts.push(`
        <tr class="detail-row"><td colspan="10">
          <div class="detail-grid">
            <div class="detail-box">
              <h4>Prompt &amp; Output Snippet</h4>
              <div class="sub" style="margin-bottom:4px">Prompt:</div>
              <pre class="snippet mono" style="margin-bottom:10px">${{esc(r.prompt)}}</pre>
              <div class="sub" style="margin-bottom:4px">Output (${{r.completion_tokens ?? '?'}} tok, finish=${{esc(r.finish_reason)}}):</div>
              <pre class="snippet mono">${{esc(r.output_snippet)}}</pre>
              <div class="sub" style="margin-top:8px">Grader: ${{esc(r.grade_notes)}}</div>
            </div>
            <div class="detail-box">
              <h4>Predictions &amp; 13 Lean Mondrian Features</h4>
              <div class="param-grid" style="margin-bottom:10px">
                <div class="param-kv"><span>M1 Geom</span><span class="mono">${{fmt(r.pred_M1, 3)}}</span></div>
                <div class="param-kv"><span>M2 Leg25</span><span class="mono">${{fmt(r.pred_M2, 3)}}</span></div>
                <div class="param-kv"><span>M3 Lean13</span><span class="mono">${{fmt(r.pred_M3, 3)}}</span></div>
                <div class="param-kv"><span>M4 P-NOR</span><span class="mono">${{fmt(r.pred_M4, 3)}}</span></div>
                <div class="param-kv"><span>Halluc</span><span class="mono">${{fmt(r.pred_head_hallucination, 3)}}</span></div>
                <div class="param-kv"><span>Loop</span><span class="mono">${{fmt(r.pred_head_loop, 3)}}</span></div>
                <div class="param-kv"><span>Overthk</span><span class="mono">${{fmt(r.pred_head_overthink, 3)}}</span></div>
                <div class="param-kv"><span>Ambig</span><span class="mono">${{fmt(r.pred_head_ambiguity, 3)}}</span></div>
              </div>
              <div class="param-grid">${{kvHtml}}</div>
            </div>
          </div>
        </td></tr>
      `);
    }}
  }}
  tbody.innerHTML = htmlParts.join('');
  tbody.querySelectorAll('tr.run-row').forEach(tr => {{
    tr.addEventListener('click', () => {{
      const id = tr.getAttribute('data-id');
      expandedId = (expandedId === id) ? null : id;
      renderTable();
    }});
  }});
}}
['qSearch','fCat','fPath','fReg','fMode'].forEach(id => {{
  document.getElementById(id).addEventListener('input', renderTable);
  document.getElementById(id).addEventListener('change', renderTable);
}});
renderTable();
</script>
</body>
</html>
"""


def render_beats_report(
    rows: list[dict[str, Any]],
    fit_res: dict[str, Any],
    run_meta: dict[str, Any],
    beats_health: dict[str, Any],
    out_dir: Path,
    *,
    diff: dict[str, Any] | None = None,
    ci_gates: dict[str, Any] | None = None,
    tp_progress_cb: Any = None,
) -> dict[str, Path]:
    """Render all 5 vector SVGs + `beats_dashboard.html` into `out_dir`."""
    svgs: dict[str, str] = {}
    paths: dict[str, Path] = {}
    specs = [
        ("fig1_correlation_heatmap.svg", lambda: render_fig1_correlation_heatmap(fit_res, len(rows))),
        ("fig2_parameter_profiles.svg", lambda: render_fig2_parameter_profiles(rows, fit_res)),
        ("fig3_pca_phase_space.svg", lambda: render_fig3_pca_phase_space(rows, fit_res)),
        ("fig4_model_comparison_roc.svg", lambda: render_fig4_model_comparison_roc(fit_res)),
        ("fig5_calibration_and_categories.svg", lambda: render_fig5_calibration_and_categories(rows, fit_res)),
    ]
    total = len(specs) + 1
    for i, (fname, fn) in enumerate(specs, 1):
        svg_txt = fn()
        svgs[fname] = svg_txt
        p = out_dir / fname
        p.write_text(svg_txt, encoding="utf-8")
        paths[fname] = p
        if tp_progress_cb:
            tp_progress_cb(i, total, "archivos", f"Wrote {fname}")

    dash_html = render_beats_dashboard_html(rows, fit_res, svgs, run_meta, beats_health, diff=diff, ci_gates=ci_gates)
    dash_p = out_dir / "beats_dashboard.html"
    dash_p.write_text(dash_html, encoding="utf-8")
    paths["beats_dashboard.html"] = dash_p
    if tp_progress_cb:
        tp_progress_cb(total, total, "archivos", "Wrote beats_dashboard.html")
    return paths


__all__ = [
    "BEATS_CATEGORY_ORDER",
    "CATEGORY_SHORT",
    "render_beats_dashboard_html",
    "render_beats_report",
    "render_fig1_correlation_heatmap",
    "render_fig2_parameter_profiles",
    "render_fig3_pca_phase_space",
    "render_fig4_model_comparison_roc",
    "render_fig5_calibration_and_categories",
]
