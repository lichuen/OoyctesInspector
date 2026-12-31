from __future__ import annotations

import datetime
import re
from pathlib import Path
from backend.models import SlideMetadata


def _valid_date(yyyy: int, mm: int, dd: int) -> bool:
    if not (1900 <= yyyy <= 2099):
        return False
    try:
        datetime.date(yyyy, mm, dd)
        return True
    except ValueError:
        return False


def _parse_date_digits(digits: str) -> str:
    """Parse 8-digit YYYYMMDD, 6-digit YYMMDD, or 6-digit YYYYMM into validated ISO-like string."""
    if len(digits) == 8:
        yyyy, mm, dd = int(digits[0:4]), int(digits[4:6]), int(digits[6:8])
        if _valid_date(yyyy, mm, dd):
            return f"{yyyy:04d}-{mm:02d}-{dd:02d}"
        return ""

    if len(digits) == 6:
        yy = int(digits[0:2])
        mm_yy = int(digits[2:4])
        dd_yy = int(digits[4:6])

        yyyy = int(digits[0:4])
        mm_4 = int(digits[4:6])

        # Century heuristic for 2-digit years (50..99 -> 1950..1999, 00..49 -> 2000..2049)
        full_yy = (1900 + yy) if yy >= 50 else (2000 + yy)
        is_valid_yymmdd = _valid_date(full_yy, mm_yy, dd_yy)
        is_valid_yyyymm = (1990 <= yyyy <= 2039) and (1 <= mm_4 <= 12)

        # Unambiguous YYYYMM (e.g., 202004 where mm_yy=20 > 12, or 199904, or 201204 where yyyy < 2020)
        if is_valid_yyyymm and (not is_valid_yymmdd or yyyy < 2020):
            return f"{yyyy:04d}-{mm_4:02d}"

        if is_valid_yymmdd:
            return f"{full_yy:04d}-{mm_yy:02d}-{dd_yy:02d}"

        if is_valid_yyyymm:
            return f"{yyyy:04d}-{mm_4:02d}"

    return ""


def parse_slide_filename(filename: str) -> SlideMetadata:
    """Parse structured histological slide filenames such as:
    - '230425WLT_LP48_01C_egg1.tif'
        -> date='2023-04-25', location='WLT', colony_code='LP48', slide_code='01C', egg_code='egg1'
    - '230425_WLT_LP48_01C_egg1.tif'
        -> date='2023-04-25', location='WLT', colony_code='LP48', slide_code='01C', egg_code='egg1'
    - '230425-WLT-LP48-01C-egg1.tif'
        -> date='2023-04-25', location='WLT', colony_code='LP48', slide_code='01C', egg_code='egg1'
    - '202004OL_LP(R)26_02B_egg37,38,39.tif'
        -> date='2020-04', location='OL', colony_code='LP(R)26', slide_code='02B', egg_code='egg37,38,39'
    """
    stem = Path(filename).stem.strip()
    if not stem:
        return SlideMetadata()

    # Handle underscore-delimited stems (standard) or hyphen-delimited stems when '_' is absent
    if "_" in stem:
        parts = [p.strip() for p in stem.split("_") if p.strip()]
    else:
        # Preserve an ISO YYYY-MM-DD prefix before splitting hyphens
        iso_lead = re.match(r"^(\d{4}-\d{2}-\d{2})([\-\s].*)?$", stem)
        if iso_lead and iso_lead.group(2):
            rest = [p.strip() for p in iso_lead.group(2).lstrip("- ").split("-") if p.strip()]
            parts = [iso_lead.group(1), *rest]
        elif stem.count("-") >= 2:
            parts = [p.strip() for p in stem.split("-") if p.strip()]
        else:
            parts = [stem]

    sampling_date = ""
    location = ""
    colony_code = ""
    slide_code = ""
    egg_code = ""
    rest_idx = 1

    if len(parts) >= 1:
        p0 = parts[0]
        # Case A: ISO date YYYY-MM-DD with optional location suffix (supports CJK & parentheses)
        m_iso = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:[\-\s]?([^\d\s_][^\s_]*))?$", p0)
        if m_iso and _valid_date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))):
            sampling_date = f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"
            location = (m_iso.group(4) or "").strip()
        else:
            # Case B: Exactly 8 or 6 leading digits (never 7) + optional location suffix
            m_dig = re.match(r"^(\d{8}|\d{6})(?!\d)(?:[\-\s]?([^\d\s_][^\s_]*))?$", p0)
            if m_dig:
                parsed_date = _parse_date_digits(m_dig.group(1))
                if parsed_date:
                    sampling_date = parsed_date
                    location = (m_dig.group(2) or "").strip()
                else:
                    location = p0
            else:
                location = p0

    # If parts[0] was date-only (e.g., 230425_WLT_LP48_01C_egg1), read location from parts[1]
    if sampling_date and not location and len(parts) >= 2:
        location = parts[1]
        rest_idx = 2

    remaining = parts[rest_idx:]
    if len(remaining) >= 1:
        colony_code = remaining[0]
    if len(remaining) >= 2:
        slide_code = remaining[1]
    if len(remaining) >= 3:
        egg_code = "_".join(remaining[2:])

    return SlideMetadata(
        sampling_date=sampling_date,
        location=location,
        colony_code=colony_code,
        slide_code=slide_code,
        egg_code=egg_code,
    )
