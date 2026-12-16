from __future__ import annotations

import re
from pathlib import Path
from backend.models import SlideMetadata


def _parse_date_digits(digits: str) -> str:
    """Parse 8-digit YYYYMMDD, 6-digit YYMMDD, or 6-digit YYYYMM into ISO-like string."""
    if len(digits) == 8:
        yyyy, mm, dd = int(digits[0:4]), int(digits[4:6]), int(digits[6:8])
        if 1900 <= yyyy <= 2099 and 1 <= mm <= 12 and 1 <= dd <= 31:
            return f"{yyyy:04d}-{mm:02d}-{dd:02d}"
        return digits

    if len(digits) == 6:
        # Check if YYMMDD is valid (e.g. 230425 -> 2023-04-25, 230410 -> 2023-04-10)
        yy = int(digits[0:2])
        mm_yy = int(digits[2:4])
        dd_yy = int(digits[4:6])

        # Check if YYYYMM (e.g. 202004 -> 2020-04, where digits[2:4]=20 is not a valid month)
        yyyy = int(digits[0:4])
        mm_4 = int(digits[4:6])

        if 1990 <= yyyy <= 2039 and not (1 <= mm_yy <= 12) and 1 <= mm_4 <= 12:
            return f"{yyyy:04d}-{mm_4:02d}"

        if 1 <= mm_yy <= 12 and 1 <= dd_yy <= 31:
            return f"{2000 + yy:04d}-{mm_yy:02d}-{dd_yy:02d}"

        if 1990 <= yyyy <= 2039 and 1 <= mm_4 <= 12:
            return f"{yyyy:04d}-{mm_4:02d}"

    return digits


def parse_slide_filename(filename: str) -> SlideMetadata:
    """Parse structured histological slide filenames such as:
    - '230425WLT_LP48_01C_egg1.tif'
        -> date='2023-04-25', location='WLT', colony_code='LP48', slide_code='01C', egg_code='egg1'
    - '230410OL_LP24_01T_egg1-6.tif'
        -> date='2023-04-10', location='OL', colony_code='LP24', slide_code='01T', egg_code='egg1-6'
    - '202004OL_LP(R)26_02B_egg37,38,39.tif'
        -> date='2020-04', location='OL', colony_code='LP(R)26', slide_code='02B', egg_code='egg37,38,39'
    """
    stem = Path(filename).stem.strip()
    if not stem:
        return SlideMetadata()

    parts = [p.strip() for p in stem.split("_") if p.strip()]
    sampling_date = ""
    location = ""
    colony_code = ""
    slide_code = ""
    egg_code = ""

    if len(parts) >= 1:
        # Part 0: <date_digits><location_letters> (or optional hyphen/space separator)
        m = re.match(r"^(\d{6,8})[\-\s]?([A-Za-z][A-Za-z0-9\-]*)?$", parts[0])
        if m:
            sampling_date = _parse_date_digits(m.group(1))
            location = (m.group(2) or "").strip()
        else:
            # Try ISO date prefix like 2023-04-25WLT
            m_iso = re.match(r"^(\d{4}-\d{2}-\d{2})[\-\s]?([A-Za-z][A-Za-z0-9\-]*)?$", parts[0])
            if m_iso:
                sampling_date = m_iso.group(1)
                location = (m_iso.group(2) or "").strip()
            else:
                location = parts[0]

    if len(parts) >= 2:
        colony_code = parts[1]
    if len(parts) >= 3:
        slide_code = parts[2]
    if len(parts) >= 4:
        egg_code = "_".join(parts[3:])

    return SlideMetadata(
        sampling_date=sampling_date,
        location=location,
        colony_code=colony_code,
        slide_code=slide_code,
        egg_code=egg_code,
    )
