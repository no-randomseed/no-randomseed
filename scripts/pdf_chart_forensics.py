#!/usr/bin/env python3
"""General-purpose forensic scanner for detecting PRNG/synthetic chart data in PDFs.

Zero external dependencies beyond NumPy and the Python standard library.
Extracts vector scatter plots and polylines from PDF content/Form XObject streams,
runs PRNG-agnostic structural & statistical anomaly tests, and performs
affine-invariant sliding-offset PRNG seed searches (NumPy MT19937, NumPy PCG64,
Python stdlib random).
"""

import argparse
import json
import math
import random
import re
import sys
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Pure-Python PDF Stream Extraction (handles standard + Form XObjects)
# ---------------------------------------------------------------------------

def map_objects_to_pages(data: bytes) -> Dict[int, List[int]]:
    """Best-effort mapping from PDF object ID (content stream or Form XObject) to 1-indexed page numbers."""
    objs: Dict[int, bytes] = {}
    for m in re.finditer(rb"(\d+)\s+\d+\s+obj\b(.*?)\bendobj", data, re.S):
        objs[int(m.group(1))] = m.group(2)

    # Identify /Type /Page objects (not /Pages)
    page_oids = []
    for oid, body in objs.items():
        if re.search(rb"/Type\s*/Page\b(?!s)", body):
            page_oids.append(oid)

    # Follow /Pages /Kids tree if available for accurate page ordering
    ordered_pages: List[int] = []
    pages_roots = [
        oid for oid, body in objs.items()
        if re.search(rb"/Type\s*/Pages\b", body) and b"/Parent" not in body
    ]

    def walk_pages(node_oid: int, visited: set) -> None:
        if node_oid in visited or node_oid not in objs:
            return
        visited.add(node_oid)
        body = objs[node_oid]
        if re.search(rb"/Type\s*/Page\b(?!s)", body):
            ordered_pages.append(node_oid)
            return
        km = re.search(rb"/Kids\s*\[(.*?)\]", body, re.S)
        if km:
            for ref in re.findall(rb"(\d+)\s+\d+\s+R", km.group(1)):
                walk_pages(int(ref), visited)

    if pages_roots:
        walk_pages(pages_roots[0], set())
    if not ordered_pages:
        ordered_pages = sorted(page_oids)

    # For each page, collect directly referenced objects and 1-level /Resources /XObject refs
    obj_to_pages: Dict[int, List[int]] = defaultdict(list)
    for page_num, poid in enumerate(ordered_pages, start=1):
        pbody = objs.get(poid, b"")
        refs = {int(r) for r in re.findall(rb"(\d+)\s+\d+\s+R", pbody)}
        # Expand 2 hops (Page -> Resources -> XObject dict -> Form XObject)
        frontier = set(refs)
        for _ in range(2):
            nxt = set()
            for r in frontier:
                rbody = objs.get(r, b"")
                # Do not traverse back into /Parent or /Pages
                if re.search(rb"/Type\s*/Pages\b", rbody):
                    continue
                for r2 in re.findall(rb"(\d+)\s+\d+\s+R", rbody):
                    r2_int = int(r2)
                    if r2_int not in refs:
                        nxt.add(r2_int)
            refs |= nxt
            frontier = nxt
        for r in refs:
            obj_to_pages[r].append(page_num)
    return dict(obj_to_pages)


def extract_pdf_streams(pdf_path: str) -> Tuple[List[Tuple[int, bool, bytes, str]], Dict[int, List[int]]]:
    """Return (list of (obj_id, is_form, header_bytes, decoded_stream_str), obj_to_pages)."""
    with open(pdf_path, "rb") as f:
        data = f.read()

    obj_to_pages = map_objects_to_pages(data)
    results = []
    # Match indirect objects: "<id> <gen> obj ... endobj"
    obj_pattern = re.compile(rb"(\d+)\s+\d+\s+obj\b(.*?)\bendobj", re.S)
    stream_pattern = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)

    for m in obj_pattern.finditer(data):
        oid = int(m.group(1))
        body = m.group(2)
        sm = stream_pattern.search(body)
        if not sm:
            continue
        header = body[: sm.start()]
        # Skip raster images and fonts
        if b"/Subtype/Image" in header or b"/Subtype /Image" in header:
            continue
        if b"/FontFile" in header:
            continue
        raw = sm.group(1)
        if b"/FlateDecode" in header:
            try:
                dec = zlib.decompress(raw)
            except Exception:
                continue
        else:
            dec = raw
        is_form = (b"/Subtype/Form" in header) or (b"/Subtype /Form" in header)
        txt = dec.decode("latin1", errors="ignore")
        # Keep streams that contain non-trivial vector drawing operators
        if (" Do" in txt) or (" l\n" in txt) or (" l " in txt) or (" c\n" in txt) or (" c " in txt):
            results.append((oid, is_form, header, txt))
    return results, obj_to_pages


def extract_text_snippets(stream: str, limit: int = 12) -> List[str]:
    """Extract readable text snippets (axis labels, ticks, titles) from a stream."""
    raw_strs = re.findall(r"\(([^()\\]{1,60})\)", stream)
    cleaned = []
    for s in raw_strs:
        # Handle UTF-16BE-ish ASCII with NUL bytes
        s2 = s.replace("\x00", "").strip()
        if s2 and all(32 <= ord(ch) < 127 for ch in s2):
            cleaned.append(s2)
    # Deduplicate preserving order
    seen = set()
    out = []
    for s in cleaned:
        if s not in seen:
            seen.add(s)
            out.append(s)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------
# 2. Vector Chart Element Extraction (Scatter Markers & Polylines)
# ---------------------------------------------------------------------------

@dataclass
class ScatterSeries:
    obj_id: int
    marker_id: str
    block_idx: int
    points: np.ndarray  # shape (N, 2) in PDF coords


@dataclass
class PolylineSeries:
    obj_id: int
    path_idx: int
    points: np.ndarray  # shape (N, 2) in PDF coords
    color: str
    linewidth: float
    alpha_gs: str


def extract_inline_circle_scatters(obj_id: int, stream: str, min_points: int = 15) -> List[ScatterSeries]:
    """Fallback scatter extractor for R/ggplot2/Plotly/Cairo inline Bezier circles (4 cubic segments)."""
    # Match 4-segment closed Bezier loops: x0 y0 m (x1 y1 x2 y2 x3 y3 c){4} [h] [f|f*|B|S]
    circ_re = re.compile(
        r"([-\d.]+)\s+([-\d.]+)\s+m\s+"
        r"(?:[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+([-\d.]+)\s+([-\d.]+)\s+c\s+){3}"
        r"[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+([-\d.]+)\s+([-\d.]+)\s+c\s*(?:h\s*)?[fFBsS]\*?\b"
    )
    # Group small circle centroids by their preceding fill color
    by_color: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for m in circ_re.finditer(stream):
        # Extract all vertex endpoints in this match to compute bounding box & center
        nums = [float(v) for v in re.findall(r"[-\d.]+", m.group(0))]
        xs = nums[0::2]
        ys = nums[1::2]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        # Scatter markers are small and nearly circular/square (0.5pt .. 14pt)
        if not (0.5 <= w <= 14.0 and 0.5 <= h <= 14.0 and 0.7 <= (w / (h + 1e-9)) <= 1.4):
            continue
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        ctx = stream[max(0, m.start() - 200) : m.start()]
        rgb = re.findall(r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+rg\b", ctx)
        color = f"rgb({float(rgb[-1][0]):.3f},{float(rgb[-1][1]):.3f},{float(rgb[-1][2]):.3f})" if rgb else "default"
        by_color[color].append((cx, cy))

    out = []
    for bi, (color, pts) in enumerate(by_color.items()):
        if len(pts) >= min_points:
            arr = np.array(pts)
            # Exclude degenerate repeated decorative dots at identical coordinates
            if np.ptp(arr[:, 0]) > 20.0 and np.ptp(arr[:, 1]) > 20.0:
                out.append(ScatterSeries(obj_id=obj_id, marker_id=f"inline_circle:{color}", block_idx=bi, points=arr))
    return out


def extract_scatter_series(obj_id: int, stream: str, min_points: int = 15) -> List[ScatterSeries]:
    """Extract scatter point clouds via /M* Do XObjects, with inline Bezier circle fallback."""
    series_list: List[ScatterSeries] = []
    # Find all marker names invoked with Do
    marker_names = sorted(set(re.findall(r"/([A-Za-z0-9_]+)\s+Do\b", stream)))
    for mname in marker_names:
        # Matplotlib / Cairo style: q ... (1 0 0 1 dx dy cm /M0 Do)+ ... Q
        # Also support arbitrary 6-number cm blocks inside q ... Q
        block_re = re.compile(
            r"q\s+((?:[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+cm\s+/"
            + re.escape(mname)
            + r"\s+Do\s*)+)Q",
            re.S,
        )
        for bi, blk in enumerate(block_re.findall(stream)):
            pts = []
            # Maintain cumulative affine translation (standard matplotlib PDF backend)
            cx, cy = 0.0, 0.0
            for a, b, c, d, e, f in re.findall(
                r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+cm",
                blk,
            ):
                cx += float(e)
                cy += float(f)
                pts.append((cx, cy))
            if len(pts) >= min_points:
                series_list.append(
                    ScatterSeries(obj_id=obj_id, marker_id=f"/{mname}", block_idx=bi, points=np.array(pts))
                )
    if not series_list:
        series_list = extract_inline_circle_scatters(obj_id, stream, min_points=min_points)
    return series_list


def extract_polylines(obj_id: int, stream: str, min_points: int = 25) -> List[PolylineSeries]:
    """Extract multi-segment polylines (training curves, time series, CI bands)."""
    polylines: List[PolylineSeries] = []
    # Find paths: x y m (x y l){min_points-1,}
    path_re = re.compile(
        r"([-\d.]+\s+[-\d.]+\s+m\s*(?:[-\d.]+\s+[-\d.]+\s+l\s*){" + str(min_points - 1) + r",})"
    )
    coord_re = re.compile(r"([-\d.]+)\s+([-\d.]+)\s+[ml]")

    for pi, m in enumerate(path_re.finditer(stream)):
        ctx = stream[max(0, m.start() - 300) : m.start()]
        # Extract last RGB or Gray stroke color
        rgb_matches = re.findall(r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+RG\b", ctx)
        gray_matches = re.findall(r"([-\d.]+)\s+G\b", ctx)
        if rgb_matches:
            r, g, b = rgb_matches[-1]
            color = f"rgb({float(r):.3f},{float(g):.3f},{float(b):.3f})"
        elif gray_matches:
            color = f"gray({float(gray_matches[-1]):.3f})"
        else:
            color = "unknown"

        w_matches = re.findall(r"([-\d.]+)\s+w\b", ctx)
        lw = float(w_matches[-1]) if w_matches else -1.0

        gs_matches = re.findall(r"/([A-Za-z0-9_]+)\s+gs\b", ctx)
        gs = gs_matches[-1] if gs_matches else ""

        coords = np.array([(float(a), float(b)) for a, b in coord_re.findall(m.group(1))])
        # Skip closed polygons (e.g., shaded CI fill where x reverses direction)
        dx = np.diff(coords[:, 0])
        is_monotonic_x = (np.all(dx >= -1e-6) or np.all(dx <= 1e-6)) and (np.ptp(coords[:, 0]) > 1e-3)
        if is_monotonic_x:
            polylines.append(
                PolylineSeries(
                    obj_id=obj_id,
                    path_idx=pi,
                    points=coords,
                    color=color,
                    linewidth=lw,
                    alpha_gs=gs,
                )
            )
    return polylines


# ---------------------------------------------------------------------------
# 3. PRNG-Agnostic Statistical & Structural Anomaly Tests
# ---------------------------------------------------------------------------

def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def analyze_scatter_anomalies(series_list: List[ScatterSeries]) -> List[dict]:
    findings = []
    # 3A. Cross-series identical X or Y coordinate check
    for i in range(len(series_list)):
        for j in range(i + 1, len(series_list)):
            si, sj = series_list[i], series_list[j]
            if len(si.points) == len(sj.points):
                dx = float(np.max(np.abs(si.points[:, 0] - sj.points[:, 0])))
                dy = float(np.max(np.abs(si.points[:, 1] - sj.points[:, 1])))
                x_span = float(np.ptp(si.points[:, 0])) + 1e-12
                y_span = float(np.ptp(si.points[:, 1])) + 1e-12
                if dx / x_span < 1e-6:
                    findings.append({
                        "type": "identical_x_across_series",
                        "severity": "HIGH",
                        "detail": (
                            f"Series {si.marker_id} and {sj.marker_id} (N={len(si.points)}) "
                            f"share IDENTICAL x-coordinates (rel max diff = {dx/x_span:.2e})."
                        ),
                    })
                if dy / y_span < 1e-6:
                    findings.append({
                        "type": "identical_y_across_series",
                        "severity": "HIGH",
                        "detail": (
                            f"Series {si.marker_id} and {sj.marker_id} (N={len(si.points)}) "
                            f"share IDENTICAL y-coordinates (rel max diff = {dy/y_span:.2e})."
                        ),
                    })

    # 3B. Per-series parametric tightness & uniform-x + Gaussian-residual check
    for s in series_list:
        x, y = s.points[:, 0], s.points[:, 1]
        if len(x) < 20 or np.ptp(x) < 1e-6 or np.ptp(y) < 1e-6:
            continue
        xn = (x - x.min()) / np.ptp(x)
        yn = (y - y.min()) / np.ptp(y)
        coef = np.polyfit(xn, yn, 3)
        res = yn - np.polyval(coef, xn)
        r2 = 1.0 - float(np.var(res) / (np.var(yn) + 1e-12))
        res_std = float(np.std(res)) + 1e-12
        z = (res - np.mean(res)) / res_std
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4))

        # Check uniformity of x via 1-sample KS statistic against Uniform(0,1)
        xs = np.sort(xn)
        n = len(xs)
        ks_unif = float(max(np.max(np.abs(xs - np.arange(1, n + 1) / n)), np.max(np.abs(xs - np.arange(0, n) / n))))
        # Critical value at alpha=0.05 is ~1.36 / sqrt(n)
        unif_ok = ks_unif < 1.36 / math.sqrt(n)

        # Check if y appears continuous (no vertical ties/quantization)
        unique_y_ratio = len(np.unique(np.round(yn, 4))) / n

        if r2 > 0.92 and abs(skew) < 0.5 and 2.2 < kurt < 3.8 and unif_ok:
            findings.append({
                "type": "synthetic_parametric_scatter",
                "severity": "MEDIUM",
                "detail": (
                    f"Series {s.marker_id} (N={n}): deg-3 R^2={r2:.4f}, Gaussian-like residuals "
                    f"(skew={skew:.2f}, kurt={kurt:.2f}), Uniform-like x (KS={ks_unif:.3f}), "
                    f"continuous y ratio={unique_y_ratio:.2f}."
                ),
            })
    return findings


def group_bold_and_faint_curves(polylines: List[PolylineSeries]) -> List[Tuple[PolylineSeries, List[PolylineSeries]]]:
    """Group curves that share color & x-grid into (bold_curve, [faint_curves])."""
    by_color_len = defaultdict(list)
    for pl in polylines:
        key = (pl.color, len(pl.points))
        by_color_len[key].append(pl)

    groups = []
    for (_, _), curves in by_color_len.items():
        if len(curves) < 2:
            continue
        # Distinguish bold vs faint by linewidth (or graphics state)
        lws = [c.linewidth for c in curves]
        max_lw = max(lws)
        min_lw = min(lws)
        if max_lw > min_lw * 1.3:
            bolds = [c for c in curves if abs(c.linewidth - max_lw) < 1e-6]
            faints = [c for c in curves if c.linewidth < max_lw * 0.9]
            if len(bolds) == 1 and len(faints) >= 2:
                groups.append((bolds[0], faints))
    return groups


def analyze_polyline_anomalies(polylines: List[PolylineSeries]) -> Tuple[List[dict], List[Tuple[PolylineSeries, List[PolylineSeries]]]]:
    findings = []
    groups = group_bold_and_faint_curves(polylines)

    # 3C. Shared exact start point across all curves
    if len(polylines) >= 4:
        y_starts = np.array([pl.points[0, 1] for pl in polylines])
        y_span = max(float(np.ptp(pl.points[:, 1])) for pl in polylines) + 1e-12
        if float(np.ptp(y_starts)) / y_span < 1e-6:
            findings.append({
                "type": "identical_start_point",
                "severity": "LOW",
                "detail": f"All {len(polylines)} curves share identical starting y (spread/span = {np.ptp(y_starts)/y_span:.2e}).",
            })

    # 3D. Bold-vs-faint replicate consistency check
    if groups:
        within_corrs = []
        lag1_acs = []
        causality_corrs = []
        out_of_env_count = 0
        all_diffs = []

        for bold, faints in groups:
            by = bold.points[:, 1]
            fys = np.array([f.points[:, 1] for f in faints])
            diffs = fys - by[None, :]
            all_diffs.append(diffs)

            # Check if bold endpoint lies outside [min(faint), max(faint)]
            if by[-1] < fys[:, -1].min() or by[-1] > fys[:, -1].max():
                out_of_env_count += 1

            # Pairwise residual correlation among faint curves
            k = len(faints)
            for i in range(k):
                for j in range(i + 1, k):
                    within_corrs.append(safe_corr(diffs[i, 1:], diffs[j, 1:]))

            # Lag-1 autocorrelation of (faint - bold)
            for i in range(k):
                lag1_acs.append(safe_corr(diffs[i, 1:-1], diffs[i, 2:]))

            # Causality check: corr(mean(faint - bold)[t], diff(bold)[t])
            avg_d = diffs[:, 1:].mean(axis=0)
            b_dy = np.diff(by)
            causality_corrs.append(safe_corr(avg_d, b_dy))

        k_typical = len(groups[0][1])
        expected_mean_corr = -1.0 / (k_typical - 1) if k_typical > 1 else 0.0
        mean_within = float(np.mean(within_corrs)) if within_corrs else 0.0
        mean_lag1 = float(np.mean(lag1_acs)) if lag1_acs else 0.0
        mean_causal = float(np.mean(causality_corrs)) if causality_corrs else 0.0

        # Check smooth decay envelope of RMS(faint - bold) across time
        stacked = np.vstack(all_diffs)
        rms_t = np.sqrt(np.mean(stacked[:, 1:] ** 2, axis=0))
        t_idx = np.arange(1, stacked.shape[1])
        lin_fit = np.polyfit(t_idx, rms_t, 1)
        env_r2 = 1.0 - float(np.var(rms_t - np.polyval(lin_fit, t_idx)) / (np.var(rms_t) + 1e-12))

        if abs(mean_lag1) < 0.20 and abs(mean_within) < 0.20 and abs(mean_causal) < 0.30:
            findings.append({
                "type": "synthetic_faint_replicates_around_bold",
                "severity": "HIGH",
                "detail": (
                    f"{len(groups)} bold+faint groups (K={k_typical} faint/group): "
                    f"faint-minus-bold residuals are temporally white (mean lag1_ac={mean_lag1:.3f}), "
                    f"mutually uncorrelated (mean pairwise corr={mean_within:.3f} vs {expected_mean_corr:.2f} if bold=mean), "
                    f"uncorrelated with diff(bold) (mean corr={mean_causal:.3f}), "
                    f"RMS envelope linear R^2={env_r2:.3f}, bold outside faint range at endpoint in {out_of_env_count}/{len(groups)} groups."
                ),
            })

    # 3E. Cross-polyline duplicated noise / shifted-copy check (same length, non-trivial jaggedness)
    if 2 <= len(polylines) <= 40:
        same_len = defaultdict(list)
        for pl in polylines:
            same_len[len(pl.points)].append(pl)
        dup_pairs = []
        for n_pts, pls in same_len.items():
            if len(pls) < 2 or n_pts < 30:
                continue
            t_grid = np.linspace(0.0, 1.0, n_pts)
            # Detrend with deg-3 polynomial and take first-differences of residuals to isolate actual noise
            noisy_pls = []
            for p in pls:
                y = p.points[:, 1]
                span = float(np.ptp(y)) + 1e-12
                res = y - np.polyval(np.polyfit(t_grid, y, 3), t_grid)
                d_res = np.diff(res)
                # Require genuine jaggedness (exclude smooth arcs, arrows, decorative curves)
                if float(np.std(d_res)) / span > 0.01:
                    noisy_pls.append((p, d_res))
            for i in range(len(noisy_pls)):
                for j in range(i + 1, len(noisy_pls)):
                    pi_obj, di = noisy_pls[i]
                    pj_obj, dj = noisy_pls[j]
                    r = abs(safe_corr(di, dj))
                    if r > 0.98:
                        if float(np.max(np.abs(pi_obj.points[:, 1] - pj_obj.points[:, 1]))) > 1e-2:
                            dup_pairs.append((pi_obj.path_idx, pj_obj.path_idx, round(r, 4)))
        if dup_pairs:
            findings.append({
                "type": "duplicated_noise_across_curves",
                "severity": "HIGH",
                "detail": f"Distinct noisy polylines share nearly identical detrended noise increments (r > 0.98): {dup_pairs[:5]}.",
            })

    return findings, groups


# ---------------------------------------------------------------------------
# 4. Affine-Invariant Sliding-Offset PRNG Seed Scanner
# ---------------------------------------------------------------------------

def default_seed_bank(deep: bool = False) -> List[int]:
    seeds = list(range(101))
    seeds += [
        111, 123, 200, 222, 256, 314, 333, 420, 500, 512, 666, 777, 888, 999,
        1000, 1024, 1234, 1337, 2000, 2020, 2021, 2022, 2023, 2024, 2025, 2026,
        2027, 2028, 3141, 3407, 4242, 5000, 9999, 10000, 12345, 42000, 123456,
    ]
    if deep:
        seeds += list(range(101, 501))
    return sorted(set(seeds))


def standardize(v: np.ndarray) -> Optional[np.ndarray]:
    v = np.asarray(v, dtype=np.float64)
    if len(v) < 20:
        return None
    s = np.std(v)
    if s < 1e-12:
        return None
    return (v - np.mean(v)) / s


def sliding_max_corr(stream: np.ndarray, target_z: np.ndarray) -> Tuple[float, int, float]:
    """Exact sliding Pearson correlation of standardized target_z against stream."""
    m = len(target_z)
    if len(stream) < m:
        return 0.0, 0, 0.0
    # Compute rolling sum and sum of squares via cumsum for exact Pearson r
    cs = np.concatenate([[0.0], np.cumsum(stream)])
    cs2 = np.concatenate([[0.0], np.cumsum(stream * stream)])
    win_mean = (cs[m:] - cs[:-m]) / m
    win_var = (cs2[m:] - cs2[:-m]) / m - win_mean * win_mean
    win_std = np.sqrt(np.maximum(win_var, 1e-18))

    # Since sum(target_z) == 0, dot(stream[i:i+m] - mean, target_z) == dot(stream[i:i+m], target_z)
    dots = np.correlate(stream, target_z, mode="valid")
    corrs = dots / (m * win_std)
    idx = int(np.argmax(np.abs(corrs)))
    return float(abs(corrs[idx])), idx, float(corrs[idx])


def scan_prng_targets(
    targets: List[Tuple[str, str, np.ndarray]],
    seeds: List[int],
    stream_len: int = 3000,
    min_corr: float = 0.60,
) -> List[dict]:
    """Scan standardized target vectors against common PRNG streams.

    targets: list of (label, expected_dist_hint ['uniform'|'normal'|'both'], raw_vector)
    """
    std_targets = []
    for label, dist_hint, vec in targets:
        z = standardize(vec)
        if z is not None:
            std_targets.append((label, dist_hint, z))
    if not std_targets:
        return []

    hits = []
    generators = [
        ("numpy_legacy_MT19937", "uniform"),
        ("numpy_legacy_MT19937", "normal"),
        ("numpy_PCG64", "uniform"),
        ("numpy_PCG64", "normal"),
        ("python_random_MT19937", "uniform"),
        ("python_random_MT19937", "gauss"),
    ]

    for gen_name, dist in generators:
        dist_class = "uniform" if dist == "uniform" else "normal"
        active = [(lbl, z) for lbl, hint, z in std_targets if hint in ("both", dist_class)]
        if not active:
            continue
        for seed in seeds:
            if gen_name == "numpy_legacy_MT19937":
                rng = np.random.RandomState(seed)
                stream = rng.uniform(0, 1, stream_len) if dist == "uniform" else rng.normal(0, 1, stream_len)
            elif gen_name == "numpy_PCG64":
                rng = np.random.default_rng(seed)
                stream = rng.uniform(0, 1, stream_len) if dist == "uniform" else rng.normal(0, 1, stream_len)
            else:
                rng = random.Random(seed)
                if dist == "uniform":
                    stream = np.array([rng.random() for _ in range(stream_len)])
                else:
                    stream = np.array([rng.gauss(0, 1) for _ in range(stream_len)])

            for lbl, z in active:
                abs_r, offset, signed_r = sliding_max_corr(stream, z)
                # Significance threshold scaled by sample length N (Fisher z-score)
                n = len(z)
                # For N>=50, r>0.60 gives t > 5.2 (p < 1e-6); exact match has r > 0.999
                thresh = max(min_corr, min(0.88, 5.8 / math.sqrt(max(n - 2, 10))))
                if abs_r >= thresh:
                    hits.append({
                        "generator": gen_name,
                        "distribution": dist,
                        "seed": seed,
                        "target": lbl,
                        "offset": offset,
                        "n_points": n,
                        "pearson_r": round(signed_r, 6),
                        "abs_r": round(abs_r, 6),
                        "match_quality": (
                            "EXACT_MATCH" if abs_r > 0.995
                            else "STRONG_FILTERED_OR_ENVELOPE_MATCH" if abs_r > 0.70
                            else "CANDIDATE_MATCH"
                        ),
                    })

    # Sort strongest hits first
    hits.sort(key=lambda h: (h["abs_r"], h["n_points"]), reverse=True)
    return hits


# ---------------------------------------------------------------------------
# 5. End-to-End PDF Audit Runner
# ---------------------------------------------------------------------------

def audit_pdf(pdf_path: str, target_oid: Optional[int] = None, deep_prng: bool = False, stream_len: int = 3000) -> dict:
    streams, obj_to_pages = extract_pdf_streams(pdf_path)
    seeds = default_seed_bank(deep=deep_prng)
    report = {
        "pdf": pdf_path,
        "streams_scanned": len(streams),
        "figures": [],
    }

    for oid, is_form, _, stream in streams:
        if target_oid is not None and oid != target_oid:
            continue

        scatters = extract_scatter_series(oid, stream, min_points=15)
        polylines = extract_polylines(oid, stream, min_points=25)
        if not scatters and not polylines:
            continue

        fig_entry = {
            "obj_id": oid,
            "pages": obj_to_pages.get(oid, []),
            "is_form_xobject": is_form,
            "text_snippets": extract_text_snippets(stream, limit=10),
            "n_scatter_series": len(scatters),
            "scatter_counts": [len(s.points) for s in scatters],
            "n_polylines": len(polylines),
            "polyline_counts": [len(p.points) for p in polylines[:12]],
            "anomalies": [],
            "prng_hits": [],
        }

        # PRNG-agnostic anomaly checks
        if scatters:
            fig_entry["anomalies"].extend(analyze_scatter_anomalies(scatters))
        groups = []
        if polylines:
            pl_anoms, groups = analyze_polyline_anomalies(polylines)
            fig_entry["anomalies"].extend(pl_anoms)

        # Build PRNG search targets (all affine-invariant!)
        prng_targets: List[Tuple[str, str, np.ndarray]] = []
        seen_x_sig = set()
        for s in scatters:
            x, y = s.points[:, 0], s.points[:, 1]
            # Deduplicate identical x arrays before searching
            xsig = (len(x), round(float(x[0]), 4), round(float(x[-1]), 4))
            if xsig not in seen_x_sig:
                seen_x_sig.add(xsig)
                prng_targets.append((f"scatter_{s.marker_id}_x", "both", x))
            # Detrended y residuals (deg-3 polynomial)
            xn = (x - x.min()) / (np.ptp(x) + 1e-12)
            res = y - np.polyval(np.polyfit(xn, y, 3), xn)
            prng_targets.append((f"scatter_{s.marker_id}_y_res", "normal", res))

        if groups:
            # Build envelope-normalized (faint - bold) residuals + bold diffs
            all_diffs = np.vstack([
                np.array([f.points[:, 1] for f in faints]) - bold.points[:, 1][None, :]
                for bold, faints in groups
            ])
            rms_t = np.sqrt(np.mean(all_diffs[:, 1:] ** 2, axis=0)) + 1e-12
            # Search first 4 faint curves and first 3 bold curves (sufficient to identify shared RNG!)
            faint_added = 0
            for gi, (bold, faints) in enumerate(groups):
                if gi < 3:
                    prng_targets.append((f"group{gi}_bold_dy", "normal", np.diff(bold.points[:, 1])))
                for fi, f in enumerate(faints):
                    if faint_added < 4:
                        d = (f.points[1:, 1] - bold.points[1:, 1]) / rms_t
                        prng_targets.append((f"group{gi}_faint{fi}_minus_bold", "normal", d))
                        faint_added += 1
        elif polylines:
            # No bold/faint grouping: scan detrended residuals & first differences of up to 4 curves
            for pi, pl in enumerate(polylines[:4]):
                y = pl.points[:, 1]
                t = np.linspace(0, 1, len(y))
                res = y - np.polyval(np.polyfit(t, y, 3), t)
                prng_targets.append((f"polyline{pi}_res", "normal", res))
                prng_targets.append((f"polyline{pi}_dy", "normal", np.diff(y)))

        # Run PRNG scan (always run on scatter/grouped/anomalous objects, or if targeted)
        if prng_targets and (fig_entry["anomalies"] or scatters or groups or target_oid is not None):
            hits = scan_prng_targets(prng_targets, seeds=seeds, stream_len=stream_len)
            fig_entry["prng_hits"] = hits[:20]

        # Classify overall risk level
        exact_hits = [h for h in fig_entry["prng_hits"] if h["abs_r"] > 0.85]
        high_anoms = [a for a in fig_entry["anomalies"] if a["severity"] == "HIGH"]
        if exact_hits:
            fig_entry["verdict"] = "CONFIRMED_PRNG_MATCH"
        elif high_anoms or len(fig_entry["prng_hits"]) >= 2:
            fig_entry["verdict"] = "HIGH_SUSPICION"
        elif fig_entry["anomalies"]:
            fig_entry["verdict"] = "NEEDS_MANUAL_REVIEW"
        else:
            fig_entry["verdict"] = "CLEAN_OR_UNFLAGGED"

        report["figures"].append(fig_entry)

    return report


def print_human_report(report: dict) -> None:
    print(f"=== PDF Chart Forensics Report: {report['pdf']} ===")
    print(f"Vector streams scanned: {report['streams_scanned']} | Data figures extracted: {len(report['figures'])}")
    for fig in report["figures"]:
        pages_str = f"Pages={fig['pages']}" if fig.get("pages") else "Pages=unknown"
        print(f"\n--- Object {fig['obj_id']} ({pages_str}, Form={fig['is_form_xobject']}) | Verdict: {fig['verdict']} ---")
        if fig["text_snippets"]:
            print(f"  Text snippets: {fig['text_snippets'][:8]}")
        print(
            f"  Elements: scatter_series={fig['n_scatter_series']} {fig['scatter_counts']}, "
            f"polylines={fig['n_polylines']} {fig['polyline_counts'][:6]}"
        )
        for a in fig["anomalies"]:
            print(f"  [ANOMALY:{a['severity']}] ({a['type']}) {a['detail']}")
        if fig["prng_hits"]:
            print(f"  [PRNG HITS] Top matches:")
            for h in fig["prng_hits"][:8]:
                print(
                    f"    - {h['match_quality']}: {h['generator']}({h['seed']}).{h['distribution']} "
                    f"@ offset={h['offset']} vs {h['target']} (N={h['n_points']}, r={h['pearson_r']})"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Forensic detector for PRNG-generated PDF charts.")
    parser.add_argument("pdfs", nargs="+", help="One or more PDF file paths to audit.")
    parser.add_argument("--obj", type=int, default=None, help="Restrict audit to a specific PDF object ID.")
    parser.add_argument("--deep-prng", action="store_true", help="Expand seed bank (0..500 + iconic seeds).")
    parser.add_argument("--stream-len", type=int, default=3000, help="Draws per PRNG stream for sliding correlation.")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args()

    all_reports = []
    for pdf in args.pdfs:
        rep = audit_pdf(pdf, target_oid=args.obj, deep_prng=args.deep_prng, stream_len=args.stream_len)
        all_reports.append(rep)
        print_human_report(rep)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(all_reports if len(all_reports) > 1 else all_reports[0], f, indent=2)
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
