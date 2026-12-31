from __future__ import annotations

import math
from typing import Optional
import cv2
import numpy as np
from skimage.measure import regionprops

from backend.models import EggObject, SegmentationSettings


def mask_to_polygon(
    binary_mask: np.ndarray,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    epsilon_ratio: float = 0.0025,
    max_width: Optional[int] = None,
    max_height: Optional[int] = None,
) -> list[list[float]]:
    """Extract the largest external contour from a binary mask as native-coordinate [[x, y], ...]."""
    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3:
        return []
    peri = cv2.arcLength(contour, True)
    eps = max(0.5, epsilon_ratio * peri)
    approx = cv2.approxPolyDP(contour, eps, True)
    pts = approx.reshape(-1, 2).astype(float)
    if len(pts) < 3:
        pts = contour.reshape(-1, 2).astype(float)
    pts[:, 0] = (pts[:, 0] + 0.5) * scale_x - 0.5
    pts[:, 1] = (pts[:, 1] + 0.5) * scale_y - 0.5
    if max_width is not None:
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(max(0, max_width - 1)))
    else:
        pts[:, 0] = np.maximum(0.0, pts[:, 0])
    if max_height is not None:
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(max(0, max_height - 1)))
    else:
        pts[:, 1] = np.maximum(0.0, pts[:, 1])
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]


def _clipped_chord(
    mask: np.ndarray,
    ox: float,
    oy: float,
    ux: float,
    uy: float,
    min_x: int,
    min_y: int,
) -> tuple[list[list[float]], float, tuple[float, float]]:
    """Intersect a line through (ox, oy) in unit direction (ux, uy) strictly with binary mask pixels."""
    bh, bw = mask.shape[:2]
    max_r = math.hypot(bw, bh) + 2.0
    step = 0.5
    ts = np.arange(-max_r, max_r + step, step)
    xs = ox + ux * ts
    ys = oy + uy * ts
    ix = np.rint(xs).astype(np.int32)
    iy = np.rint(ys).astype(np.int32)

    in_bounds = (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh)
    inside = np.zeros_like(in_bounds, dtype=bool)
    inside[in_bounds] = mask[iy[in_bounds], ix[in_bounds]] > 0

    if not np.any(inside):
        return (
            [[round(ox + min_x, 1), round(oy + min_y, 1)], [round(ox + min_x, 1), round(oy + min_y, 1)]],
            0.0,
            (ox, oy),
        )

    padded = np.concatenate(([False], inside, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0] - 1

    zero_idx = int(np.argmin(np.abs(ts)))
    chosen = None
    for s, e in zip(starts, ends):
        if s <= zero_idx <= e:
            chosen = (s, e)
            break
    if chosen is None:
        lengths = ends - starts
        best_i = int(np.argmax(lengths))
        chosen = (int(starts[best_i]), int(ends[best_i]))

    s, e = chosen
    x1_l, y1_l = float(xs[s]), float(ys[s])
    x2_l, y2_l = float(xs[e]), float(ys[e])
    length = math.hypot(x2_l - x1_l, y2_l - y1_l)
    mid_l = ((x1_l + x2_l) / 2.0, (y1_l + y2_l) / 2.0)

    line_native = [
        [round(x1_l + min_x, 1), round(y1_l + min_y, 1)],
        [round(x2_l + min_x, 1), round(y2_l + min_y, 1)],
    ]
    return line_native, length, mid_l


def _segment_inside_mask(
    mask: np.ndarray, p1: np.ndarray, p2: np.ndarray, min_inside_ratio: float = 1.0
) -> bool:
    """Check whether the straight chord from p1 to p2 stays strictly inside the binary mask."""
    dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    n_steps = max(12, int(math.ceil(dist * 2.0)))
    ts = np.linspace(0.02, 0.98, n_steps)
    xs = np.rint(p1[0] + (p2[0] - p1[0]) * ts).astype(np.int32)
    ys = np.rint(p1[1] + (p2[1] - p1[1]) * ts).astype(np.int32)
    bh, bw = mask.shape[:2]
    xs = np.clip(xs, 0, bw - 1)
    ys = np.clip(ys, 0, bh - 1)
    return float(np.mean(mask[ys, xs] > 0)) >= min_inside_ratio


def _nearest_interior_point(mask: np.ndarray, x: float, y: float) -> Optional[tuple[float, float]]:
    """Return (x, y) if inside mask, else the nearest foreground pixel in mask."""
    bh, bw = mask.shape[:2]
    ix = int(np.clip(round(x), 0, bw - 1))
    iy = int(np.clip(round(y), 0, bh - 1))
    if mask[iy, ix] > 0:
        return x, y
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return None
    d2 = (xs - x) ** 2 + (ys - y) ** 2
    idx = int(np.argmin(d2))
    return float(xs[idx]), float(ys[idx])


def _interior_peak_point(mask: np.ndarray, fallback_x: float, fallback_y: float) -> tuple[float, float]:
    """Find a guaranteed interior anchor (distance-transform peak) for concave/crescent masks."""
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    if float(dist.max()) > 0:
        py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
        return float(px), float(py)
    pt = _nearest_interior_point(mask, fallback_x, fallback_y)
    return pt if pt is not None else (fallback_x, fallback_y)


def _compute_feret_axes(
    mask: np.ndarray,
    cx_l: float,
    cy_l: float,
    orientation_rad: float,
    min_x: int,
    min_y: int,
    nucleus_polygon: Optional[list[list[float]]] = None,
) -> tuple[list[list[float]], float, list[list[float]], float]:
    """Compute publication-standard Feret GMD axes strictly inside the segmented oocyte mask:
    - If a visible nucleus is present, D_max is the longest internal straight chord
      that cuts directly through the nucleus center.
    - Otherwise, D_max is the longest internal straight Feret chord.
    - D_perp is the longest internal chord strictly perpendicular (90 deg) to D_max.
    GMD = sqrt(D_max * D_perp).
    """
    maj_line: Optional[list[list[float]]] = None
    maj_len = 0.0
    ux = 1.0
    uy = 0.0
    anchor_x = cx_l
    anchor_y = cy_l
    nucleus_anchored = False

    # 1. If a nucleus polygon exists, find the longest internal chord cutting through the nucleus
    if nucleus_polygon and len(nucleus_polygon) >= 3:
        npts = np.array(nucleus_polygon, dtype=np.float64)
        nx_l = float(npts[:, 0].mean()) - min_x
        ny_l = float(npts[:, 1].mean()) - min_y
        snapped = _nearest_interior_point(mask, nx_l, ny_l)
        if snapped is not None:
            nx_l, ny_l = snapped
            best_len = -1.0
            best_line = None
            best_u = (1.0, 0.0)
            # Sweep 180 orientations (1-degree step) through the nucleus center
            for deg in range(180):
                rad = math.radians(deg)
                dux, duy = math.cos(rad), math.sin(rad)
                line_c, len_c, _ = _clipped_chord(mask, nx_l, ny_l, dux, duy, min_x, min_y)
                if len_c > best_len:
                    best_len = len_c
                    best_line = line_c
                    best_u = (dux, duy)
            if best_line is not None and best_len >= 2.0:
                maj_line = best_line
                maj_len = best_len
                ux, uy = best_u
                anchor_x, anchor_y = nx_l, ny_l
                nucleus_anchored = True

    # 2. If no nucleus was detected, compute standard longest internal Feret chord
    if maj_line is None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            px_in, py_in = _interior_peak_point(mask, cx_l, cy_l)
            ux, uy = math.sin(orientation_rad), math.cos(orientation_rad)
            maj_line, maj_len, mid_l = _clipped_chord(mask, px_in, py_in, ux, uy, min_x, min_y)
            min_line, min_len, _ = _clipped_chord(mask, mid_l[0], mid_l[1], -uy, ux, min_x, min_y)
            return maj_line, maj_len, min_line, min_len

        cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        n_cnt = len(cnt)
        if n_cnt > 96:
            idx = np.linspace(0, n_cnt - 1, 96, dtype=int)
            sample_pts = cnt[idx]
        else:
            sample_pts = cnt

        hull = cv2.convexHull(cnt.astype(np.float32)).reshape(-1, 2).astype(np.float64)
        cand_pts = np.vstack([sample_pts, hull]) if len(hull) > 0 else sample_pts

        diff = cand_pts[:, None, :] - cand_pts[None, :, :]
        dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])
        iu, ju = np.triu_indices(len(cand_pts), k=1)
        pair_dists = dist_mat[iu, ju]

        order = np.argsort(pair_dists)[::-1]
        best_p1 = None
        best_p2 = None
        best_major_len = 0.0

        # Check top candidate pairs with strict contiguous containment
        for k in order[:1200]:
            if float(pair_dists[k]) <= best_major_len:
                break
            i, j = int(iu[k]), int(ju[k])
            p1, p2 = cand_pts[i], cand_pts[j]
            if _segment_inside_mask(mask, p1, p2, min_inside_ratio=1.0):
                best_p1, best_p2 = p1, p2
                best_major_len = float(pair_dists[k])
                break

        if best_p1 is not None and best_p2 is not None and best_major_len >= 2.0:
            ux = (best_p2[0] - best_p1[0]) / best_major_len
            uy = (best_p2[1] - best_p1[1]) / best_major_len
            anchor_x = (best_p1[0] + best_p2[0]) / 2.0
            anchor_y = (best_p1[1] + best_p2[1]) / 2.0
            maj_line, maj_len, _ = _clipped_chord(mask, anchor_x, anchor_y, ux, uy, min_x, min_y)
        else:
            # Concave/crescent fallback: sweep orientations through interior distance-transform peak
            # plus a few interior midpoints so we always find a long true internal chord.
            px_in, py_in = _interior_peak_point(mask, cx_l, cy_l)
            anchors = [(px_in, py_in)]
            ys_m, xs_m = np.nonzero(mask > 0)
            if len(xs_m) > 20:
                for q in (0.2, 0.5, 0.8):
                    idx_q = min(len(xs_m) - 1, int(len(xs_m) * q))
                    anchors.append((float(xs_m[idx_q]), float(ys_m[idx_q])))
            best_len = -1.0
            best_line = None
            best_u = (math.sin(orientation_rad), math.cos(orientation_rad))
            best_anchor = (px_in, py_in)
            for ax, ay in anchors:
                for deg in range(0, 180, 3):
                    rad = math.radians(deg)
                    dux, duy = math.cos(rad), math.sin(rad)
                    line_c, len_c, _ = _clipped_chord(mask, ax, ay, dux, duy, min_x, min_y)
                    if len_c > best_len:
                        best_len = len_c
                        best_line = line_c
                        best_u = (dux, duy)
                        best_anchor = (ax, ay)
            if best_line is not None and best_len >= 2.0:
                maj_line = best_line
                maj_len = best_len
                ux, uy = best_u
                anchor_x, anchor_y = best_anchor
            else:
                ux, uy = math.sin(orientation_rad), math.cos(orientation_rad)
                maj_line, maj_len, mid_l = _clipped_chord(mask, px_in, py_in, ux, uy, min_x, min_y)
                min_line, min_len, _ = _clipped_chord(mask, mid_l[0], mid_l[1], -uy, ux, min_x, min_y)
                return maj_line, maj_len, min_line, min_len

    # 3. Sweep perpendicular chords (strictly 90 deg to maj_line) across [12%..88%] of maj_line
    px_u, py_u = -uy, ux
    p1_loc = np.array([maj_line[0][0] - min_x, maj_line[0][1] - min_y], dtype=np.float64)
    p2_loc = np.array([maj_line[1][0] - min_x, maj_line[1][1] - min_y], dtype=np.float64)

    best_min_line = None
    best_min_len = -1.0
    for frac in np.linspace(0.12, 0.88, 39):
        ox = p1_loc[0] + (p2_loc[0] - p1_loc[0]) * frac
        oy = p1_loc[1] + (p2_loc[1] - p1_loc[1]) * frac
        c_line, c_len, _ = _clipped_chord(mask, ox, oy, px_u, py_u, min_x, min_y)
        if c_len > best_min_len:
            best_min_len = c_len
            best_min_line = c_line

    if best_min_line is None or best_min_len <= 0:
        best_min_line, best_min_len, _ = _clipped_chord(mask, anchor_x, anchor_y, px_u, py_u, min_x, min_y)

    # Only swap if no nucleus constraint was active (when nucleus is present, keep the nucleus-cutting line as major_line)
    if not nucleus_anchored and best_min_len > maj_len:
        maj_line, best_min_line = best_min_line, maj_line
        maj_len, best_min_len = best_min_len, maj_len

    return maj_line, maj_len, best_min_line, best_min_len


def detect_nucleus(
    img_rgb: np.ndarray,
    polygon: list[list[float]],
) -> tuple[bool, list[list[float]]]:
    """Heuristic stain-invariant germinal vesicle (nucleus) detector inside a granular H&E oocyte."""
    if len(polygon) < 3:
        return False, []

    H, W = img_rgb.shape[:2]
    poly = np.round(np.array(polygon, dtype=np.float64)).astype(np.int32)
    raw_x0, raw_y0, raw_bw, raw_bh = cv2.boundingRect(poly)
    x0 = max(0, raw_x0)
    y0 = max(0, raw_y0)
    x1 = min(W, raw_x0 + raw_bw)
    y1 = min(H, raw_y0 + raw_bh)
    bw, bh = x1 - x0, y1 - y0
    if bw < 16 or bh < 16:
        return False, []

    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillPoly(mask, [poly - np.array([x0, y0])], 1)
    egg_area = float(mask.sum())
    if egg_area < 250:
        return False, []

    min_side = min(bw, bh)
    erode_r = max(1, min(18, int(min_side * 0.018)))
    inner_mask = cv2.erode(
        mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1)),
    )
    if int(inner_mask.sum()) < 120:
        return False, []

    patch_rgb = img_rgb[y0:y1, x0:x1]
    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    k = max(3, min(31, int(round(min_side * 0.025)) | 1))
    mean_g = cv2.blur(gray, (k, k))
    sq_mean_g = cv2.blur(gray * gray, (k, k))
    local_std = np.sqrt(np.maximum(0.0, sq_mean_g - mean_g * mean_g))

    egg_pixels = inner_mask == 1
    egg_med_std = float(np.median(local_std[egg_pixels]))
    egg_p75_std = float(np.percentile(local_std[egg_pixels], 75))
    cyto_mean_gray = float(gray[egg_pixels].mean())

    if egg_med_std < 8.0:
        return False, []

    std_thresh = min(38.0, max(10.0, 0.48 * egg_p75_std))
    smooth = (inner_mask == 1) & (local_std < std_thresh)

    close_k = max(3, min(35, int(round(min_side * 0.032)) | 1))
    open_k = max(3, min(19, int(round(min_side * 0.015)) | 1))
    cand_u8 = cv2.morphologyEx(
        smooth.astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)),
    )
    cand_u8 = cv2.morphologyEx(
        cand_u8,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)),
    )

    min_nuc_area = max(36, int(round(egg_area * 0.008)))
    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(cand_u8)
    best_score = 0.0
    best_lbl = -1
    for lbl in range(1, num_lbl):
        a = int(stats[lbl, cv2.CC_STAT_AREA])
        area_frac = a / egg_area
        if a < min_nuc_area or area_frac < 0.008 or area_frac > 0.42:
            continue
        comp = (lbls == lbl).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        peri = cv2.arcLength(cnts[0], True)
        circ = (4.0 * math.pi * a / (peri * peri)) if peri > 0 else 0.0
        blob_mean_gray = float(gray[lbls == lbl].mean())
        # Reject only pitch-black dirt/artifacts while permitting darkly stained basophilic nuclei
        if circ >= 0.22 and blob_mean_gray > 25.0 and abs(blob_mean_gray - cyto_mean_gray) < 150.0:
            score = a * circ
            if score > best_score:
                best_score = score
                best_lbl = lbl

    if best_lbl == -1:
        return False, []

    comp = (lbls == best_lbl).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, max(1.0, 0.01 * peri), True).reshape(-1, 2)
    nuc_poly = [[round(float(px + x0), 1), round(float(py + y0), 1)] for px, py in approx]
    return True, nuc_poly


def _clip_segment_to_polygon_mask(
    p0: np.ndarray,
    p1: np.ndarray,
    mask: np.ndarray,
    min_x: int,
    min_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip segment [p0, p1] (in native coords) so it never extends beyond the segmented mask."""
    d = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    if d < 1e-6:
        return p0, p1
    bh, bw = mask.shape[:2]
    n_steps = max(16, int(math.ceil(d * 2.0)))
    ts = np.linspace(0.0, 1.0, n_steps)
    xs = p0[0] + (p1[0] - p0[0]) * ts - min_x
    ys = p0[1] + (p1[1] - p0[1]) * ts - min_y
    ix = np.rint(xs).astype(np.int32)
    iy = np.rint(ys).astype(np.int32)
    in_bounds = (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh)
    inside = np.zeros_like(in_bounds, dtype=bool)
    inside[in_bounds] = mask[iy[in_bounds], ix[in_bounds]] > 0
    if not np.any(inside):
        return p0, p1

    padded = np.concatenate(([False], inside, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0] - 1
    lengths = ends - starts
    best = int(np.argmax(lengths))
    s, e = int(starts[best]), int(ends[best])
    c0 = np.array([xs[s] + min_x, ys[s] + min_y], dtype=np.float64)
    c1 = np.array([xs[e] + min_x, ys[e] + min_y], dtype=np.float64)
    return c0, c1


def apply_manual_axes(
    egg: EggObject,
    major_line: list[list[float]],
    minor_line: list[list[float]],
    scale_um_per_px: float,
    img_width: Optional[int] = None,
    img_height: Optional[int] = None,
) -> EggObject:
    """Apply user-adjusted major/minor axis endpoints:
    - Strictly orthogonalized at 90 degrees while preserving intended minor length
    - Clipped strictly inside egg.polygon (never extending outside segmented area)
    - Keeps major_line / minor_line paired with major_axis_px / minor_axis_px.
    """
    a0 = np.array(major_line[0], dtype=np.float64)
    a1 = np.array(major_line[1], dtype=np.float64)
    b0 = np.array(minor_line[0], dtype=np.float64)
    b1 = np.array(minor_line[1], dtype=np.float64)

    # Optional clip to egg polygon mask first so major axis stays within segmented egg
    mask = None
    min_x = 0
    min_y = 0
    if len(egg.polygon) >= 3:
        pts = np.array(egg.polygon, dtype=np.float64)
        min_x = max(0, int(math.floor(pts[:, 0].min())) - 2)
        min_y = max(0, int(math.floor(pts[:, 1].min())) - 2)
        max_x = int(math.ceil(pts[:, 0].max())) + 2
        max_y = int(math.ceil(pts[:, 1].max())) + 2
        if img_width is not None:
            max_x = min(img_width - 1, max_x)
        if img_height is not None:
            max_y = min(img_height - 1, max_y)
        bw = max(1, max_x - min_x + 1)
        bh = max(1, max_y - min_y + 1)
        local_pts = np.round(pts - np.array([min_x, min_y])).astype(np.int32)
        mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(mask, [local_pts], 1)
        a0, a1 = _clip_segment_to_polygon_mask(a0, a1, mask, min_x, min_y)

    d1 = float(np.hypot(a1[0] - a0[0], a1[1] - a0[1]))
    d2_raw = float(np.hypot(b1[0] - b0[0], b1[1] - b0[1]))

    # Enforce mathematical 90-degree perpendicularity of minor_line to major_line
    # while preserving the exact requested length d2_raw (never shrinking by cos(theta))
    if d1 > 1e-3 and d2_raw > 1e-3:
        u_maj = (a1 - a0) / d1
        u_perp = np.array([-u_maj[1], u_maj[0]], dtype=np.float64)
        if float(np.dot(u_perp, b1 - b0)) < 0:
            u_perp = -u_perp
        b_mid = 0.5 * (b0 + b1)
        s = float(np.clip(np.dot(b_mid - a0, u_maj), 0.0, d1))
        inter = a0 + s * u_maj
        t0_proj = float(np.dot(b0 - inter, u_perp))
        t1_proj = float(np.dot(b1 - inter, u_perp))
        span_proj = abs(t1_proj - t0_proj)
        if span_proj > 1e-3:
            t_mid = 0.5 * (t0_proj + t1_proj)
            scale_t = d2_raw / span_proj
            t0 = t_mid + (t0_proj - t_mid) * scale_t
            t1 = t_mid + (t1_proj - t_mid) * scale_t
        else:
            t0 = -0.5 * d2_raw
            t1 = 0.5 * d2_raw
        b0 = inter + t0 * u_perp
        b1 = inter + t1 * u_perp
        if mask is not None:
            b0, b1 = _clip_segment_to_polygon_mask(b0, b1, mask, min_x, min_y)

    if img_width is not None and img_height is not None:
        for pt in (a0, a1, b0, b1):
            pt[0] = float(np.clip(pt[0], 0.0, float(max(0, img_width - 1))))
            pt[1] = float(np.clip(pt[1], 0.0, float(max(0, img_height - 1))))

    d1 = float(np.hypot(a1[0] - a0[0], a1[1] - a0[1]))
    d2 = float(np.hypot(b1[0] - b0[0], b1[1] - b0[1]))
    if d2 > d1:
        a0, a1, b0, b1 = b0, b1, a0, a1
        d1, d2 = d2, d1

    major_px = d1
    minor_px = d2
    major_um = major_px * scale_um_per_px
    minor_um = minor_px * scale_um_per_px

    egg.axes_source = "manual"
    egg.major_line = [[round(float(a0[0]), 2), round(float(a0[1]), 2)], [round(float(a1[0]), 2), round(float(a1[1]), 2)]]
    egg.minor_line = [[round(float(b0[0]), 2), round(float(b0[1]), 2)], [round(float(b1[0]), 2), round(float(b1[1]), 2)]]
    egg.major_axis_px = round(major_px, 4)
    egg.minor_axis_px = round(minor_px, 4)
    egg.major_axis_um = round(major_um, 4)
    egg.minor_axis_um = round(minor_um, 4)
    egg.mean_diameter_um = round((major_um + minor_um) / 2.0, 4)
    egg.geom_mean_diameter_um = round(math.sqrt(max(0.0, major_um * minor_um)), 4)
    egg.aspect_ratio = round((major_px / minor_px) if minor_px > 0 else 1.0, 4)
    return egg


def compute_egg_metrics(
    egg: EggObject,
    img_width: int,
    img_height: int,
    scale_um_per_px: float,
    border_margin: int = 3,
    img_rgb: Optional[np.ndarray] = None,
    preserve_manual_axes: bool = True,
    touches_border_override: Optional[bool] = None,
) -> EggObject:
    """Compute publication-standard Feret GMD morphometrics strictly inside egg.polygon."""
    if len(egg.polygon) < 3:
        return egg

    pts = np.array(egg.polygon, dtype=np.float64)
    min_x = max(0, int(math.floor(pts[:, 0].min())) - 2)
    min_y = max(0, int(math.floor(pts[:, 1].min())) - 2)
    max_x = min(img_width - 1, int(math.ceil(pts[:, 0].max())) + 2)
    max_y = min(img_height - 1, int(math.ceil(pts[:, 1].max())) + 2)

    bw = max(1, max_x - min_x + 1)
    bh = max(1, max_y - min_y + 1)

    local_pts = np.round(pts - np.array([min_x, min_y])).astype(np.int32)
    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillPoly(mask, [local_pts], 1)

    props_list = regionprops(mask)
    if not props_list:
        return egg
    p = props_list[0]

    area_px = float(p.area)
    perimeter_px = (
        float(p.perimeter)
        if p.perimeter > 0
        else float(cv2.arcLength(local_pts.reshape(-1, 1, 2), True))
    )

    cy_l, cx_l = float(p.centroid[0]), float(p.centroid[1])
    cy = cy_l + min_y
    cx = cx_l + min_x

    # Detect nucleus BEFORE computing Feret axes so the longest axis cuts through the nucleus
    if img_rgb is not None:
        has_nuc, nuc_poly = detect_nucleus(img_rgb, egg.polygon)
        egg.nucleus_polygon = nuc_poly
        if egg.human_label is None:
            egg.has_nucleus = has_nuc
            if egg.ml_class is None:
                egg.ml_class = "oocyte_nucleus" if has_nuc else "oocyte_no_nucleus"
        else:
            egg.has_nucleus = egg.human_label == "oocyte_nucleus"

    if (
        preserve_manual_axes
        and egg.axes_source == "manual"
        and len(egg.major_line) == 2
        and len(egg.minor_line) == 2
    ):
        major_line = egg.major_line
        minor_line = egg.minor_line
        major_px = math.hypot(major_line[1][0] - major_line[0][0], major_line[1][1] - major_line[0][1])
        minor_px = math.hypot(minor_line[1][0] - minor_line[0][0], minor_line[1][1] - minor_line[0][1])
        if minor_px > major_px:
            major_line, minor_line = minor_line, major_line
            major_px, minor_px = minor_px, major_px
    else:
        egg.axes_source = "auto"
        major_line, major_px, minor_line, minor_px = _compute_feret_axes(
            mask,
            cx_l,
            cy_l,
            float(p.orientation),
            min_x,
            min_y,
            nucleus_polygon=egg.nucleus_polygon if egg.nucleus_polygon else None,
        )

    if major_px <= 0:
        major_px = 2.0 * math.sqrt(area_px / math.pi)
    if minor_px <= 0:
        minor_px = major_px

    area_um2 = area_px * (scale_um_per_px ** 2)
    # Keep major_axis_px/um strictly paired with major_line (and minor with minor_line)
    major_um = major_px * scale_um_per_px
    minor_um = minor_px * scale_um_per_px
    mean_d_um = (major_um + minor_um) / 2.0
    geom_d_um = math.sqrt(max(0.0, major_um * minor_um))
    equiv_d_um = 2.0 * math.sqrt(area_um2 / math.pi) if area_um2 > 0 else 0.0
    circularity = (4.0 * math.pi * area_px / (perimeter_px ** 2)) if perimeter_px > 0 else 0.0
    circularity = min(1.0, max(0.0, circularity))
    long_px = max(major_px, minor_px)
    short_px = min(major_px, minor_px)
    aspect_ratio = (long_px / short_px) if short_px > 0 else 1.0

    poly_touches_border = bool(
        pts[:, 0].min() <= border_margin
        or pts[:, 1].min() <= border_margin
        or pts[:, 0].max() >= img_width - 1 - border_margin
        or pts[:, 1].max() >= img_height - 1 - border_margin
    )
    touches_border = bool(touches_border_override) or poly_touches_border

    egg.touches_border = touches_border
    egg.centroid = [round(cx, 2), round(cy, 2)]
    egg.area_px = round(area_px, 4)
    egg.area_um2 = round(area_um2, 4)
    egg.perimeter_px = round(perimeter_px, 4)
    egg.major_axis_px = round(major_px, 4)
    egg.minor_axis_px = round(minor_px, 4)
    egg.major_axis_um = round(major_um, 4)
    egg.minor_axis_um = round(minor_um, 4)
    egg.mean_diameter_um = round(mean_d_um, 4)
    egg.geom_mean_diameter_um = round(geom_d_um, 4)
    egg.equiv_diameter_um = round(equiv_d_um, 4)
    egg.circularity = round(circularity, 4)
    egg.aspect_ratio = round(aspect_ratio, 4)
    egg.major_line = major_line
    egg.minor_line = minor_line
    return egg


def apply_filters_to_eggs(
    eggs: list[EggObject],
    min_diameter_um: float,
    max_diameter_um: float,
    exclude_border: bool,
    require_nucleus: bool = True,
    min_circularity: float = 0.0,
) -> list[EggObject]:
    """Re-evaluate automatic filters while preserving human labels and manual overrides."""
    for egg in eggs:
        # Respect explicit human class labels first
        if egg.human_label == "oocyte_nucleus":
            egg.has_nucleus = True
            if exclude_border and egg.touches_border and egg.excluded_reason != "manual_include":
                egg.included = False
                egg.excluded_reason = "border"
            else:
                egg.included = True
                if egg.excluded_reason != "manual_include":
                    egg.excluded_reason = None
            continue
        elif egg.human_label in ("oocyte_no_nucleus", "non_egg"):
            egg.has_nucleus = False
            egg.included = False
            egg.excluded_reason = "manual"
            continue

        if egg.excluded_reason == "manual":
            egg.included = False
            continue
        if egg.excluded_reason == "manual_include":
            egg.included = True
            continue

        # Use trained ML class when available, otherwise heuristic has_nucleus
        effective_has_nuc = (
            egg.ml_class == "oocyte_nucleus"
            if egg.ml_class is not None and egg.ml_confidence is not None
            else egg.has_nucleus
        )
        effective_non_egg = (
            egg.ml_class == "non_egg" and egg.ml_confidence is not None
        )

        if exclude_border and egg.touches_border:
            egg.included = False
            egg.excluded_reason = "border"
        elif effective_non_egg:
            egg.included = False
            egg.excluded_reason = "ml_non_egg"
        elif require_nucleus and not effective_has_nuc:
            egg.included = False
            egg.excluded_reason = "no_nucleus"
        elif egg.geom_mean_diameter_um < min_diameter_um or (
            max_diameter_um > 0 and egg.geom_mean_diameter_um > max_diameter_um
        ):
            egg.included = False
            egg.excluded_reason = "size"
        elif min_circularity > 0 and egg.circularity < min_circularity:
            egg.included = False
            egg.excluded_reason = "shape"
        else:
            egg.included = True
            egg.excluded_reason = None
    return eggs


def masks_to_eggs(
    masks: np.ndarray,
    orig_width: int,
    orig_height: int,
    scale_um_per_px: float,
    settings: SegmentationSettings,
    img_rgb: Optional[np.ndarray] = None,
) -> list[EggObject]:
    """Convert a 2D integer instance mask to EggObjects in native coords."""
    mh, mw = masks.shape[:2]
    scale_x = orig_width / float(mw)
    scale_y = orig_height / float(mh)
    scaled_border_margin = max(3, int(math.ceil(max(scale_x, scale_y))))

    unique_ids = np.unique(masks)
    eggs: list[EggObject] = []
    next_id = 1
    for mid in unique_ids:
        if mid == 0:
            continue
        binary = (masks == mid).astype(np.uint8)
        if int(binary.sum()) < 25:
            continue
        raw_touches_border = bool(
            binary[0, :].any()
            or binary[-1, :].any()
            or binary[:, 0].any()
            or binary[:, -1].any()
        )
        poly = mask_to_polygon(
            binary,
            scale_x=scale_x,
            scale_y=scale_y,
            max_width=orig_width,
            max_height=orig_height,
        )
        if len(poly) < 3:
            continue
        egg = EggObject(id=next_id, polygon=poly, source="cellpose-sam")
        egg = compute_egg_metrics(
            egg,
            orig_width,
            orig_height,
            scale_um_per_px,
            border_margin=scaled_border_margin,
            img_rgb=img_rgb,
            touches_border_override=raw_touches_border,
        )
        eggs.append(egg)
        next_id += 1

    eggs.sort(key=lambda e: (round(e.centroid[1] / max(1.0, orig_height * 0.12)), e.centroid[0]))
    for idx, egg in enumerate(eggs, start=1):
        egg.id = idx

    return apply_filters_to_eggs(
        eggs,
        min_diameter_um=settings.min_diameter_um,
        max_diameter_um=settings.max_diameter_um,
        exclude_border=settings.exclude_border,
        require_nucleus=settings.require_nucleus,
        min_circularity=settings.min_circularity,
    )


def merge_polygons(
    polygons: list[list[list[float]]], img_width: int, img_height: int
) -> Optional[list[list[float]]]:
    """Merge 2+ adjacent/overlapping polygons into a single unified polygon."""
    valid = [p for p in polygons if len(p) >= 3]
    if len(valid) < 2:
        return None
    all_pts = np.vstack([np.array(p, dtype=np.float64) for p in valid])
    if len(all_pts) < 3:
        return None
    pad = 12
    min_x = max(0, int(math.floor(all_pts[:, 0].min())) - pad)
    min_y = max(0, int(math.floor(all_pts[:, 1].min())) - pad)
    max_x = min(img_width - 1, int(math.ceil(all_pts[:, 0].max())) + pad)
    max_y = min(img_height - 1, int(math.ceil(all_pts[:, 1].max())) + pad)

    bw = max(1, max_x - min_x + 1)
    bh = max(1, max_y - min_y + 1)
    mask = np.zeros((bh, bw), dtype=np.uint8)
    for p in valid:
        local = np.round(np.array(p, dtype=np.float64) - np.array([min_x, min_y])).astype(np.int32)
        cv2.fillPoly(mask, [local], 1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Do not silently drop disconnected polygons if they are too far apart to form one contour
    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    fg_components = [lbl for lbl in range(1, num_lbl) if stats[lbl, cv2.CC_STAT_AREA] >= 10]
    if len(fg_components) != 1:
        return None

    poly_local = mask_to_polygon(closed, scale_x=1.0, scale_y=1.0)
    if len(poly_local) < 3:
        return None
    return [[round(x + min_x, 1), round(y + min_y, 1)] for x, y in poly_local]


def split_polygon(
    polygon: list[list[float]],
    cut_line: list[list[float]],
    img_width: int,
    img_height: int,
) -> list[list[list[float]]]:
    """Split a polygon into 2+ polygons along a user-drawn polyline."""
    if len(polygon) < 3 or len(cut_line) < 2:
        return []
    pts = np.array(polygon, dtype=np.float64)
    pad = 8
    min_x = max(0, int(math.floor(pts[:, 0].min())) - pad)
    min_y = max(0, int(math.floor(pts[:, 1].min())) - pad)
    max_x = min(img_width - 1, int(math.ceil(pts[:, 0].max())) + pad)
    max_y = min(img_height - 1, int(math.ceil(pts[:, 1].max())) + pad)

    bw = max(1, max_x - min_x + 1)
    bh = max(1, max_y - min_y + 1)
    mask = np.zeros((bh, bw), dtype=np.uint8)
    local_poly = np.round(pts - np.array([min_x, min_y])).astype(np.int32)
    cv2.fillPoly(mask, [local_poly], 1)

    cut_pts = np.round(np.array(cut_line, dtype=np.float64) - np.array([min_x, min_y])).astype(np.int32)
    if len(cut_pts) >= 2:
        d_start = cut_pts[0] - cut_pts[1]
        norm_s = np.linalg.norm(d_start)
        if norm_s > 0:
            cut_pts[0] = np.round(cut_pts[0] + (d_start / norm_s) * 20).astype(np.int32)
        d_end = cut_pts[-1] - cut_pts[-2]
        norm_e = np.linalg.norm(d_end)
        if norm_e > 0:
            cut_pts[-1] = np.round(cut_pts[-1] + (d_end / norm_e) * 20).astype(np.int32)

    cv2.polylines(mask, [cut_pts], isClosed=False, color=0, thickness=4)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    result: list[list[list[float]]] = []
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] < 30:
            continue
        comp = (labels == lbl).astype(np.uint8)
        poly_local = mask_to_polygon(comp, scale_x=1.0, scale_y=1.0)
        if len(poly_local) >= 3:
            result.append([[round(x + min_x, 1), round(y + min_y, 1)] for x, y in poly_local])
    return result
