from __future__ import annotations

from typing import Optional
import cv2
import numpy as np


def _is_box_frame_border(
    bar_mask: np.ndarray,
    x: int,
    y: int,
    bw: int,
    bh: int,
) -> bool:
    """Reject top/bottom borders of closed rectangular label boxes.

    A real I-beam end-tick extends only a few pixels above/below the bar and terminates cleanly.
    A rectangular box border has long vertical side walls continuing well past the bar ends.
    """
    H, W = bar_mask.shape[:2]
    max_tick_ext = max(18, bh * 4 + 6)
    wall_probe = max(24, bh * 5 + 10)

    def _vertical_run_from(col_start: int, col_end: int, direction: int) -> int:
        c0 = max(0, col_start)
        c1 = min(W, col_end)
        if c1 <= c0:
            return 0
        run = 0
        for step in range(1, wall_probe + 1):
            row = (y - step) if direction < 0 else (y + bh - 1 + step)
            if row < 0 or row >= H:
                break
            if np.any(bar_mask[row, c0:c1] > 0):
                run += 1
            else:
                break
        return run

    left_up = _vertical_run_from(x - 1, x + 4, -1)
    left_dn = _vertical_run_from(x - 1, x + 4, +1)
    right_up = _vertical_run_from(x + bw - 4, x + bw + 1, -1)
    right_dn = _vertical_run_from(x + bw - 4, x + bw + 1, +1)

    # Box top border: long downward walls on both left and right ends
    if left_dn > max_tick_ext and right_dn > max_tick_ext:
        return True
    # Box bottom border: long upward walls on both left and right ends
    if left_up > max_tick_ext and right_up > max_tick_ext:
        return True
    # Asymmetric long wall extending far on either side (> 2x tick allowance)
    if max(left_up, left_dn) > wall_probe - 2 and max(right_up, right_dn) > wall_probe - 2:
        return True
    return False


def _refine_tick_center(
    bar_mask: np.ndarray,
    x: int,
    y: int,
    bw: int,
    bh: int,
    is_left: bool,
) -> Optional[float]:
    """Find exact sub-pixel column center of a bar-attached vertical end-tick (above or below)."""
    H, W = bar_mask.shape[:2]
    c0 = max(0, x - 2) if is_left else max(0, x + bw - 5)
    c1 = min(W, x + 5) if is_left else min(W, x + bw + 2)
    if c1 <= c0:
        return None

    tick_cols_all: list[int] = []
    max_tick_scan = max(10, min(20, bh * 3 + 4))

    for direction in (-1, +1):
        # Trace contiguous rows directly attached to the bar so floating text never pulls the tick
        for step in range(1, max_tick_scan + 1):
            row = (y - step) if direction < 0 else (y + bh - 1 + step)
            if row < 0 or row >= H:
                break
            cols = np.where(bar_mask[row, c0:c1] > 0)[0]
            if len(cols) == 0:
                break
            # Ignore wide text blocks (a tick stroke is narrow, <= 5px)
            if len(cols) <= 5:
                tick_cols_all.extend((c0 + cols).tolist())

    if len(tick_cols_all) >= 2:
        return float(np.mean(tick_cols_all))
    return None


def _scan_bar_mask(
    bar_mask: np.ndarray,
    surround_mask: np.ndarray,
    H: int,
    W: int,
    min_bar_w: int,
    max_bar_w: int,
    max_bh: int,
    strategy_weight: float,
    require_clean_surround: bool = True,
) -> Optional[tuple[float, dict]]:
    """Evaluate horizontal connected components in bar_mask against surround_mask."""
    kernel_w = min_bar_w | 1  # Odd width prevents OpenCV even-kernel +1px right shift
    horiz = cv2.morphologyEx(
        bar_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
    )
    num, _lbls, stats, _ = cv2.connectedComponentsWithStats(horiz)

    best_score = 0.0
    best_cand: Optional[dict] = None

    for i in range(1, num):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])

        if bw < min_bar_w or bw > max_bar_w or bh < 1 or bh > max_bh:
            continue

        fill = area / float(max(1, bw * bh))
        if fill < 0.78:
            continue

        # Reject closed rectangular box frames
        if _is_box_frame_border(bar_mask, x, y, bw, bh):
            continue

        # Check clean surround strips directly above and below the bar
        pad_y = max(3, bh + 2)
        y_top0 = max(0, y - pad_y - 4)
        y_top1 = max(0, y - 1)
        y_bot0 = min(H, y + bh + 1)
        y_bot1 = min(H, y + bh + pad_y + 4)
        x_in0 = min(W - 1, x + 4)
        x_in1 = max(x_in0 + 1, x + bw - 4)

        above_strip = surround_mask[y_top0:y_top1, x_in0:x_in1]
        below_strip = surround_mask[y_bot0:y_bot1, x_in0:x_in1]
        if above_strip.size == 0 or below_strip.size == 0:
            continue

        sur_above = float(np.mean(above_strip > 0))
        sur_below = float(np.mean(below_strip > 0))

        if require_clean_surround:
            if min(sur_above, sur_below) < 0.55 or max(sur_above, sur_below) < 0.80:
                continue
        else:
            if min(sur_above, sur_below) < 0.50:
                continue

        # Check that the bar terminates cleanly on both left and right sides
        left_margin = surround_mask[y : y + bh, max(0, x - 12) : max(0, x - 2)]
        right_margin = surround_mask[y : y + bh, min(W, x + bw + 2) : min(W, x + bw + 12)]
        sur_sides = 0.0
        if left_margin.size > 0 and right_margin.size > 0:
            sur_sides = 0.5 * (
                float(np.mean(left_margin > 0)) + float(np.mean(right_margin > 0))
            )
        if sur_sides < 0.60:
            continue

        # Detect crisp bar-attached I-beam end-ticks (above and/or below)
        lt_center = _refine_tick_center(bar_mask, x, y, bw, bh, is_left=True)
        rt_center = _refine_tick_center(bar_mask, x, y, bw, bh, is_left=False)
        has_ticks = lt_center is not None and rt_center is not None
        tick_bonus = 1.45 if has_ticks else 1.0

        # Spatial prior: microscope scale bars sit near bottom/top edges or corners, not mid-slide
        cy_frac = (y + 0.5 * bh) / float(max(1, H))
        cx_frac = (x + 0.5 * bw) / float(max(1, W))
        near_edge = cy_frac >= 0.72 or cy_frac <= 0.25 or cx_frac <= 0.25 or cx_frac >= 0.75
        if near_edge:
            spatial_weight = 1.25
        elif has_ticks:
            spatial_weight = 0.90
        else:
            # Unticked dark horizontal line floating in the middle of the slide (likely dust/fiber)
            spatial_weight = 0.45

        score = (
            strategy_weight
            * spatial_weight
            * fill
            * (sur_above + sur_below)
            * sur_sides
            * tick_bonus
            * (1.0 + min(bw / max(200.0, W * 0.15), 1.0))
        )

        # Require higher minimum score for unticked mid-slide lines
        if not near_edge and not has_ticks and score < 2.2:
            continue

        if score > best_score:
            best_score = score
            mid_y = y + (bh - 1) / 2.0
            if has_ticks and lt_center is not None and rt_center is not None:
                x_start = lt_center
                x_end = rt_center
            else:
                # Exact physical pixel span of an unticked bar of width bw is float(bw)
                x_start = float(x)
                x_end = float(x + bw)

            pixel_len = max(1.0, x_end - x_start)
            best_cand = {
                "line": [
                    [round(x_start, 2), round(mid_y, 2)],
                    [round(x_end, 2), round(mid_y, 2)],
                ],
                "pixel_length": round(pixel_len, 2),
                "has_ticks": has_ticks,
                "confidence": round(min(0.99, best_score / 5.2), 3),
                "box": [x, y, bw, bh],
            }

    if best_cand is None:
        return None
    return best_score, best_cand


def detect_printed_scale_bar(img_rgb: np.ndarray) -> Optional[dict]:
    """Detect a microscope-burned horizontal scale bar across bright/dark/tissue backgrounds.

    Returns dict with:
      - line: [[x1, y1], [x2, y2]] in native image pixels
      - pixel_length: float (exact bar span in pixels)
      - has_ticks: bool (whether I-beam end ticks were detected)
      - confidence: float (0..1)
      - box: [x, y, w, h] of the detected bar bounding box
    or None if no reliable scale bar is detected.
    """
    H, W = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    min_bar_w = max(35, int(W * 0.02)) | 1
    max_bar_w = int(W * 0.48)
    max_bh = max(16, int(round(H * 0.012)))

    candidates: list[tuple[float, dict]] = []

    # Strategy 1: Dark horizontal bar on bright/white background (classic brightfield box)
    dark_bar = (gray < 50).astype(np.uint8)
    bright_sur = (gray > 215).astype(np.uint8)
    c1 = _scan_bar_mask(dark_bar, bright_sur, H, W, min_bar_w, max_bar_w, max_bh, strategy_weight=1.05)
    if c1 is not None:
        candidates.append(c1)

    # Strategy 2: Bright/white horizontal bar on dark background (dark label box / fluorescence)
    white_bar = (gray > 220).astype(np.uint8)
    dark_sur = (gray < 75).astype(np.uint8)
    c2 = _scan_bar_mask(white_bar, dark_sur, H, W, min_bar_w, max_bar_w, max_bh, strategy_weight=1.0)
    if c2 is not None:
        candidates.append(c2)

    # Strategy 3: Pure black bar directly on H&E tissue (no white box) or pure white bar on medium tissue
    pure_black = (gray < 28).astype(np.uint8)
    non_black = (gray > 75).astype(np.uint8)
    c3 = _scan_bar_mask(
        pure_black,
        non_black,
        H,
        W,
        min_bar_w,
        max_bar_w,
        max_bh,
        strategy_weight=0.82,
        require_clean_surround=False,
    )
    if c3 is not None:
        candidates.append(c3)

    # Strategy 4: Highly saturated uniform colored bar (e.g., yellow/red/green burned-in overlay)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    sat_bar = ((hsv[:, :, 1] > 180) & (hsv[:, :, 2] > 150)).astype(np.uint8)
    non_sat = (hsv[:, :, 1] < 130).astype(np.uint8)
    c4 = _scan_bar_mask(
        sat_bar,
        non_sat,
        H,
        W,
        min_bar_w,
        max_bar_w,
        max_bh,
        strategy_weight=0.88,
        require_clean_surround=False,
    )
    if c4 is not None:
        candidates.append(c4)

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]
