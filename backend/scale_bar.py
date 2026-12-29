from __future__ import annotations

from typing import Optional
import cv2
import numpy as np


def detect_printed_scale_bar(img_rgb: np.ndarray) -> Optional[dict]:
    """Detect a microscope-burned horizontal scale bar (e.g., black bar inside a white label box).

    Returns dict with:
      - line: [[x1, y1], [x2, y2]] in native image pixels
      - pixel_length: float (exact bar span in pixels)
      - confidence: float (0..1)
      - box: [x, y, w, h] of the enclosing label box if found
    or None if no reliable scale bar is detected.
    """
    H, W = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Strategy 1: Black horizontal bar sitting on a clean bright/white background (standard microscope overlay)
    # Require near-black bar pixels (gray < 45) forming a straight horizontal line >= 70px wide
    dark = (gray < 45).astype(np.uint8)
    min_bar_w = max(60, int(W * 0.025))
    max_bar_w = int(W * 0.45)

    # Pure horizontal opening extracts only continuous straight horizontal segments
    horiz = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_bar_w, 1))
    )
    num, lbls, stats, _ = cv2.connectedComponentsWithStats(horiz)

    best_cand = None
    best_score = 0.0

    for i in range(1, num):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])

        if bw < min_bar_w or bw > max_bar_w or bh < 1 or bh > 16:
            continue

        # Must be a solid rectangular horizontal line (fill ratio > 0.78)
        fill = area / float(max(1, bw * bh))
        if fill < 0.78:
            continue

        # Check clean bright/white strips directly above and below the bar
        pad_y_above = max(4, bh + 3)
        pad_y_below = max(4, bh + 3)
        y_top0 = max(0, y - pad_y_above - 6)
        y_top1 = max(0, y - 2)
        y_bot0 = min(H, y + bh + 2)
        y_bot1 = min(H, y + bh + pad_y_below + 6)
        x_in0 = min(W - 1, x + 6)
        x_in1 = max(x_in0 + 1, x + bw - 6)

        above_strip = gray[y_top0:y_top1, x_in0:x_in1]
        below_strip = gray[y_bot0:y_bot1, x_in0:x_in1]
        if above_strip.size == 0 or below_strip.size == 0:
            continue

        white_above = float(np.mean(above_strip > 225))
        white_below = float(np.mean(below_strip > 225))

        # A microscope scale bar sits on a clean white background (at least one side > 0.85 white, both > 0.65)
        if min(white_above, white_below) < 0.60 or max(white_above, white_below) < 0.85:
            continue

        # Reject frame/box borders: check if the dark bar ends cleanly (left & right margins are bright)
        left_margin = gray[y : y + bh, max(0, x - 14) : max(0, x - 2)]
        right_margin = gray[y : y + bh, min(W, x + bw + 2) : min(W, x + bw + 14)]
        white_sides = 0.0
        if left_margin.size > 0 and right_margin.size > 0:
            white_sides = 0.5 * (
                float(np.mean(left_margin > 215)) + float(np.mean(right_margin > 215))
            )
        if white_sides < 0.65:
            continue

        # Bonus if crisp end-ticks exist at both left and right ends (classic I-beam microscope scale bar)
        tick_y0 = max(0, y - 10)
        tick_y1 = min(H, y + bh + 10)
        left_tick_col = gray[tick_y0:tick_y1, max(0, x - 1) : min(W, x + 4)]
        right_tick_col = gray[tick_y0:tick_y1, max(0, x + bw - 4) : min(W, x + bw + 1)]
        has_left_tick = bool(left_tick_col.size > 0 and np.sum(left_tick_col.min(axis=1) < 60) >= bh + 2)
        has_right_tick = bool(right_tick_col.size > 0 and np.sum(right_tick_col.min(axis=1) < 60) >= bh + 2)
        tick_bonus = 1.4 if (has_left_tick and has_right_tick) else 1.0

        # Score favors crisp white surround, clean sides, solid fill, and end-ticks
        score = fill * (white_above + white_below) * white_sides * tick_bonus * (1.0 + min(bw / 400.0, 1.0))

        if score > best_score:
            best_score = score
            # Sub-pixel endpoint refinement: find tick centers if ticks exist, else exact bar span
            mid_y = y + (bh - 1) / 2.0
            x_start = float(x)
            x_end = float(x + bw - 1)

            if has_left_tick and has_right_tick:
                # Find the exact center column of each vertical end-tick above/below the bar
                above_tick_rows = gray[max(0, y - 8) : max(0, y - 1), :]
                if above_tick_rows.shape[0] >= 2:
                    lt_slice = above_tick_rows[:, max(0, x - 2) : min(W, x + 6)]
                    rt_slice = above_tick_rows[:, max(0, x + bw - 6) : min(W, x + bw + 2)]
                    lt_cols = np.where(lt_slice.min(axis=0) < 80)[0]
                    rt_cols = np.where(rt_slice.min(axis=0) < 80)[0]
                    if len(lt_cols) > 0 and len(rt_cols) > 0:
                        x_start = float(max(0, x - 2) + lt_cols.mean())
                        x_end = float(max(0, x + bw - 6) + rt_cols.mean())

            pixel_len = max(1.0, x_end - x_start)
            best_cand = {
                "line": [
                    [round(x_start, 2), round(mid_y, 2)],
                    [round(x_end, 2), round(mid_y, 2)],
                ],
                "pixel_length": round(pixel_len, 2),
                "has_ticks": has_left_tick and has_right_tick,
                "confidence": round(min(0.99, best_score / 4.5), 3),
                "box": [x, y, bw, bh],
            }

    return best_cand
