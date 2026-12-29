from __future__ import annotations

from collections import Counter
import csv
import io
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image

from backend.metadata_parser import parse_slide_filename
from backend.models import (
    ProjectDetail,
    ProjectMeta,
    ScalePreset,
    SlideData,
    SlideSummary,
)
from backend.paths import get_user_data_root
from backend.segmenter import segmenter

DATA_ROOT = get_user_data_root() / "projects"
DATA_ROOT.mkdir(parents=True, exist_ok=True)
GLOBAL_PRESETS_PATH = get_user_data_root() / "presets.json"

DEFAULT_PRESETS = [
    ScalePreset(name="4x (1.0550 µm/px)", um_per_px=1.0550),
    ScalePreset(name="10x (0.4220 µm/px)", um_per_px=0.4220),
    ScalePreset(name="20x (0.2110 µm/px)", um_per_px=0.2110),
    ScalePreset(name="40x (0.1055 µm/px)", um_per_px=0.1055),
]


def load_global_presets() -> list[ScalePreset]:
    if GLOBAL_PRESETS_PATH.exists():
        try:
            raw = GLOBAL_PRESETS_PATH.read_text(encoding="utf-8")
            import json
            items = json.loads(raw)
            parsed = [ScalePreset.model_validate(item) for item in items]
            if parsed:
                return parsed
        except Exception:
            pass
    return [p.model_copy() for p in DEFAULT_PRESETS]


def save_global_presets(presets: list[ScalePreset]) -> list[ScalePreset]:
    import json
    clean = [p for p in presets if p.name.strip() and p.um_per_px > 0]
    if not clean:
        clean = [p.model_copy() for p in DEFAULT_PRESETS]
    GLOBAL_PRESETS_PATH.write_text(
        json.dumps([p.model_dump() for p in clean], indent=2), encoding="utf-8"
    )
    return clean

STAGES_ORDERED = ["Stage I", "Stage II", "Stage III", "Stage IV", "Stage V", "Atretic"]
STAGE_SHORT = {
    "Stage I": "I",
    "Stage II": "II",
    "Stage III": "III",
    "Stage IV": "IV",
    "Stage V": "V",
    "Atretic": "Atr",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _project_dir(project_id: str) -> Path:
    return DATA_ROOT / project_id


def _project_meta_path(project_id: str) -> Path:
    return _project_dir(project_id) / "project.json"


def _slide_json_path(project_id: str, slide_id: str) -> Path:
    return _project_dir(project_id) / "slides" / f"{slide_id}.json"


def _slide_image_dir(project_id: str) -> Path:
    return _project_dir(project_id) / "images"


def _slide_preview_dir(project_id: str) -> Path:
    return _project_dir(project_id) / "previews"


def list_projects() -> list[ProjectDetail]:
    projects: list[ProjectDetail] = []
    if not DATA_ROOT.exists():
        return projects
    for pdir in sorted(DATA_ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        meta_file = pdir / "project.json"
        if meta_file.exists():
            try:
                projects.append(get_project_detail(pdir.name))
            except Exception:
                continue
    return projects


def create_project(name: str) -> ProjectDetail:
    project_id = uuid.uuid4().hex[:10]
    pdir = _project_dir(project_id)
    (pdir / "slides").mkdir(parents=True, exist_ok=True)
    (pdir / "images").mkdir(parents=True, exist_ok=True)
    (pdir / "previews").mkdir(parents=True, exist_ok=True)

    now = _now_iso()
    presets = load_global_presets()
    default_preset = next((p for p in presets if "10x" in p.name.lower()), presets[0])
    meta = ProjectMeta(
        project_id=project_id,
        name=name.strip() or "Untitled Project",
        created_at=now,
        updated_at=now,
        default_scale_um_per_px=default_preset.um_per_px,
        default_magnification_preset=default_preset.name,
        presets=presets,
    )
    save_project_meta(meta)
    return get_project_detail(project_id)


def delete_project(project_id: str) -> None:
    pdir = _project_dir(project_id)
    if pdir.exists():
        shutil.rmtree(pdir)


def load_project_meta(project_id: str) -> ProjectMeta:
    meta_file = _project_meta_path(project_id)
    if not meta_file.exists():
        raise FileNotFoundError(f"Project {project_id} not found")
    return ProjectMeta.model_validate_json(meta_file.read_text(encoding="utf-8"))


def save_project_meta(meta: ProjectMeta) -> None:
    meta.updated_at = _now_iso()
    _project_meta_path(meta.project_id).write_text(
        meta.model_dump_json(indent=2), encoding="utf-8"
    )


def load_slide(project_id: str, slide_id: str) -> SlideData:
    path = _slide_json_path(project_id, slide_id)
    if not path.exists():
        raise FileNotFoundError(f"Slide {slide_id} not found")
    slide = SlideData.model_validate_json(path.read_text(encoding="utf-8"))
    # Auto-populate parsed filename metadata for slides created before metadata parser existed
    m = slide.metadata
    if not any([m.sampling_date, m.location, m.colony_code, m.slide_code, m.egg_code]):
        parsed = parse_slide_filename(slide.filename)
        if any([parsed.sampling_date, parsed.location, parsed.colony_code, parsed.slide_code, parsed.egg_code]):
            slide.metadata = parsed
    return slide


def save_slide(project_id: str, slide: SlideData) -> None:
    path = _slide_json_path(project_id, slide.slide_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(slide.model_dump_json(indent=2), encoding="utf-8")
    try:
        meta = load_project_meta(project_id)
        save_project_meta(meta)
    except Exception:
        pass


def get_slide_image_path(project_id: str, slide_id: str) -> Path:
    img_dir = _slide_image_dir(project_id)
    matches = list(img_dir.glob(f"{slide_id}.*"))
    if not matches:
        raise FileNotFoundError(f"Image for slide {slide_id} not found")
    return matches[0]


def get_or_create_web_image(project_id: str, slide_id: str) -> Path:
    prev_dir = _slide_preview_dir(project_id)
    prev_dir.mkdir(parents=True, exist_ok=True)
    web_path = prev_dir / f"{slide_id}_web.jpg"
    if web_path.exists():
        return web_path
    src = get_slide_image_path(project_id, slide_id)
    rgb = segmenter.load_rgb_image(src)
    Image.fromarray(rgb).save(web_path, format="JPEG", quality=92)
    return web_path


def get_or_create_thumbnail(project_id: str, slide_id: str) -> Path:
    prev_dir = _slide_preview_dir(project_id)
    prev_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = prev_dir / f"{slide_id}_thumb.jpg"
    if thumb_path.exists():
        return thumb_path
    web_path = get_or_create_web_image(project_id, slide_id)
    with Image.open(web_path) as im:
        im.thumbnail((280, 280))
        im.save(thumb_path, format="JPEG", quality=85)
    return thumb_path


def add_slide_from_bytes(project_id: str, filename: str, content: bytes) -> SlideData:
    meta = load_project_meta(project_id)
    slide_id = uuid.uuid4().hex[:10]
    ext = Path(filename).suffix.lower() or ".tif"
    img_path = _slide_image_dir(project_id) / f"{slide_id}{ext}"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(content)

    rgb = segmenter.load_rgb_image(img_path)
    h, w = rgb.shape[:2]

    prev_dir = _slide_preview_dir(project_id)
    prev_dir.mkdir(parents=True, exist_ok=True)
    pil_im = Image.fromarray(rgb)
    pil_im.save(prev_dir / f"{slide_id}_web.jpg", format="JPEG", quality=92)
    thumb = pil_im.copy()
    thumb.thumbnail((280, 280))
    thumb.save(prev_dir / f"{slide_id}_thumb.jpg", format="JPEG", quality=85)

    slide = SlideData(
        slide_id=slide_id,
        filename=filename,
        width=w,
        height=h,
        scale_um_per_px=meta.default_scale_um_per_px,
        magnification_preset=meta.default_magnification_preset,
        metadata=parse_slide_filename(filename),
        status="pending",
    )
    save_slide(project_id, slide)

    if slide_id not in meta.slide_order:
        meta.slide_order.append(slide_id)
        save_project_meta(meta)

    return slide


def delete_slide(project_id: str, slide_id: str) -> None:
    meta = load_project_meta(project_id)
    meta.slide_order = [sid for sid in meta.slide_order if sid != slide_id]
    save_project_meta(meta)

    jpath = _slide_json_path(project_id, slide_id)
    if jpath.exists():
        jpath.unlink()
    for p in _slide_image_dir(project_id).glob(f"{slide_id}.*"):
        p.unlink()
    for p in _slide_preview_dir(project_id).glob(f"{slide_id}_*"):
        p.unlink()


def compute_dominant_stage(slide: SlideData) -> str:
    graded = [e.oogenesis_stage for e in slide.eggs if e.included and e.oogenesis_stage]
    if not graded:
        return ""
    return Counter(graded).most_common(1)[0][0]


def slide_to_summary(slide: SlideData) -> SlideSummary:
    inc = [e for e in slide.eggs if e.included]
    unc = [e for e in slide.eggs if e.is_uncertain]
    mean_geom = (
        round(sum(e.geom_mean_diameter_um for e in inc) / len(inc), 4)
        if inc
        else None
    )
    return SlideSummary(
        slide_id=slide.slide_id,
        filename=slide.filename,
        width=slide.width,
        height=slide.height,
        status=slide.status,
        scale_um_per_px=slide.scale_um_per_px,
        magnification_preset=slide.magnification_preset,
        total_eggs=len(slide.eggs),
        included_eggs=len(inc),
        uncertain_eggs=len(unc),
        mean_geom_diameter_um=mean_geom,
        dominant_stage=compute_dominant_stage(slide),
        metadata=slide.metadata,
    )


def get_project_detail(project_id: str) -> ProjectDetail:
    meta = load_project_meta(project_id)
    slides: list[SlideSummary] = []
    for sid in meta.slide_order:
        try:
            slides.append(slide_to_summary(load_slide(project_id, sid)))
        except FileNotFoundError:
            continue
    return ProjectDetail(**meta.model_dump(), slides=slides)


def render_annotated_overlay(project_id: str, slide_id: str, include_excluded: bool = False) -> bytes:
    """Render high-resolution annotated PNG with contours, clipped Feret axes, nuclei, stages, and GMD."""
    slide = load_slide(project_id, slide_id)
    rgb = segmenter.load_rgb_image(get_slide_image_path(project_id, slide_id))
    overlay = rgb.copy()
    canvas = rgb.copy()

    h, w = rgb.shape[:2]
    thickness = max(2, int(round(max(w, h) / 700)))
    font_scale = max(0.55, max(w, h) / 2600.0)
    font_thick = max(1, int(round(font_scale * 2)))

    palette = [
        (16, 185, 129),
        (14, 165, 233),
        (245, 158, 11),
        (236, 72, 153),
        (99, 102, 241),
        (20, 184, 166),
    ]

    for egg in slide.eggs:
        if not egg.included and not include_excluded:
            continue
        if len(egg.polygon) < 3:
            continue
        pts = np.round(np.array(egg.polygon, dtype=np.float64)).astype(np.int32)
        color = palette[(egg.id - 1) % len(palette)] if egg.included else (148, 163, 184)

        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=thickness)

        if egg.included and egg.has_nucleus and len(egg.nucleus_polygon) >= 3:
            npts = np.round(np.array(egg.nucleus_polygon, dtype=np.float64)).astype(np.int32)
            cv2.polylines(canvas, [npts], isClosed=True, color=(217, 70, 239), thickness=max(1, thickness - 1))

        if egg.included and len(egg.major_line) == 2 and len(egg.minor_line) == 2:
            p1 = tuple(int(round(v)) for v in egg.major_line[0])
            p2 = tuple(int(round(v)) for v in egg.major_line[1])
            q1 = tuple(int(round(v)) for v in egg.minor_line[0])
            q2 = tuple(int(round(v)) for v in egg.minor_line[1])
            cv2.line(canvas, p1, p2, (239, 68, 68), max(1, thickness - 1), cv2.LINE_AA)
            cv2.line(canvas, q1, q2, (250, 204, 21), max(1, thickness - 1), cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0)

    for egg in slide.eggs:
        if not egg.included and not include_excluded:
            continue
        cx, cy = int(round(egg.centroid[0])), int(round(egg.centroid[1]))
        st = f" [{STAGE_SHORT.get(egg.oogenesis_stage, egg.oogenesis_stage)}]" if egg.oogenesis_stage else ""
        label = f"#{egg.id} {egg.geom_mean_diameter_um:.4f}um{st}" if egg.included else f"#{egg.id} (ex)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        tx = max(4, min(w - tw - 6, cx - tw // 2))
        ty = max(th + 6, min(h - 6, cy + th // 2))
        cv2.rectangle(blended, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (15, 23, 42), -1)
        cv2.putText(
            blended,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA,
        )

    ok, buf = cv2.imencode(".png", cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode annotated overlay PNG")
    return buf.tobytes()


def export_project_csv(project_id: str, include_excluded: bool = False) -> str:
    meta = load_project_meta(project_id)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "project_name",
        "slide_filename",
        "sampling_date",
        "location",
        "colony_code",
        "slide_code",
        "egg_code",
        "scale_um_per_px",
        "magnification",
        "egg_id",
        "included",
        "excluded_reason",
        "oogenesis_stage",
        "tag",
        "feret_gmd_um",
        "mean_diameter_um",
        "major_feret_um",
        "minor_perp_um",
        "equiv_diameter_um",
        "area_um2",
        "circularity",
        "aspect_ratio",
        "axes_source",
        "touches_border",
        "has_nucleus",
        "ml_class",
        "ml_confidence",
        "human_label",
        "centroid_x_px",
        "centroid_y_px",
        "source",
        "egg_note",
        "slide_dominant_oocyte_stage",
        "oogenesis_status",
        "oogenesis_atresia_level",
        "spermatogenesis_stage",
        "spermatogenesis_status",
        "slide_quality",
        "gametogenesis_assessment_notes",
    ])
    for sid in meta.slide_order:
        try:
            slide = load_slide(project_id, sid)
        except FileNotFoundError:
            continue
        m = slide.metadata
        a = slide.assessment
        dom_stage = compute_dominant_stage(slide)
        for egg in slide.eggs:
            if not egg.included and not include_excluded:
                continue
            writer.writerow([
                meta.name,
                slide.filename,
                m.sampling_date,
                m.location,
                m.colony_code,
                m.slide_code,
                m.egg_code,
                slide.scale_um_per_px,
                slide.magnification_preset,
                egg.id,
                egg.included,
                egg.excluded_reason or "",
                egg.oogenesis_stage,
                egg.tag,
                f"{egg.geom_mean_diameter_um:.4f}",
                f"{egg.mean_diameter_um:.4f}",
                f"{egg.major_axis_um:.4f}",
                f"{egg.minor_axis_um:.4f}",
                f"{egg.equiv_diameter_um:.4f}",
                f"{egg.area_um2:.4f}",
                f"{egg.circularity:.4f}",
                f"{egg.aspect_ratio:.4f}",
                egg.axes_source,
                egg.touches_border,
                egg.has_nucleus,
                egg.ml_class or "",
                egg.ml_confidence if egg.ml_confidence is not None else "",
                egg.human_label or "",
                egg.centroid[0],
                egg.centroid[1],
                egg.source,
                egg.note,
                dom_stage,
                a.oogenesis_status,
                a.atresia_level,
                a.spermary_stage,
                a.spermary_status,
                a.slide_quality,
                a.notes,
            ])
    return buf.getvalue()


def export_project_excel(project_id: str, include_excluded: bool = False) -> bytes:
    meta = load_project_meta(project_id)
    wb = Workbook()

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")

    def _style_header(sheet, cols: int) -> None:
        for col_idx in range(1, cols + 1):
            c = sheet.cell(row=1, column=col_idx)
            c.fill = header_fill
            c.font = header_font
            c.alignment = Alignment(horizontal="center")

    # Sheet 1: Per-Egg Measurements
    ws = wb.active
    ws.title = "Egg Measurements"
    headers = [
        "Slide Filename",
        "Date",
        "Location",
        "Colony Code",
        "Slide Code",
        "Egg Code",
        "Egg ID",
        "Included",
        "Oogenesis Stage",
        "Tag",
        "Feret GMD (µm)",
        "Mean Diameter (µm)",
        "Major Feret (µm)",
        "Minor Perp (µm)",
        "Equiv Circular Ø (µm)",
        "Area (µm²)",
        "Circularity",
        "Aspect Ratio",
        "Axes Source",
        "Visible Nucleus",
        "ML Class",
        "ML Confidence",
        "Human Label",
        "Touches Border",
        "Scale (µm/px)",
        "Source",
        "Egg Note",
    ]
    ws.append(headers)
    _style_header(ws, len(headers))

    # Sheet 2: Slide Summary & Oogenesis Assessment
    ws_sum = wb.create_sheet("Slide Summary")
    sum_headers = [
        "Slide Filename",
        "Date",
        "Location",
        "Colony Code",
        "Slide Code",
        "Egg Code",
        "Scale (µm/px)",
        "Included Eggs (n)",
        "Total Detected",
        "Mean Feret GMD (µm)",
        "SD Feret GMD (µm)",
        "Min GMD (µm)",
        "Max GMD (µm)",
        "Stage I",
        "Stage II",
        "Stage III",
        "Stage IV",
        "Stage V",
        "Atretic",
        "Dominant Oocyte Stage",
        "Oogenesis Status",
        "Atresia Level",
        "Spermatogenesis Stage",
        "Spermatogenesis Status",
        "Slide Quality",
        "Gametogenesis Assessment Notes",
    ]
    ws_sum.append(sum_headers)
    _style_header(ws_sum, len(sum_headers))

    # Sheet 3: Stage Breakdown
    ws_stg = wb.create_sheet("Stage Breakdown")
    stg_headers = [
        "Slide Filename",
        "Date",
        "Location",
        "Colony Code",
        "Slide Code",
        "Oogenesis Stage",
        "Count (n)",
        "% of Graded",
        "Mean Feret GMD (µm)",
        "SD Feret GMD (µm)",
    ]
    ws_stg.append(stg_headers)
    _style_header(ws_stg, len(stg_headers))

    for sid in meta.slide_order:
        try:
            slide = load_slide(project_id, sid)
        except FileNotFoundError:
            continue

        m = slide.metadata
        a = slide.assessment
        inc_eggs = [e for e in slide.eggs if e.included]
        dom_stage = compute_dominant_stage(slide)

        for egg in slide.eggs:
            if not egg.included and not include_excluded:
                continue
            ws.append([
                slide.filename,
                m.sampling_date,
                m.location,
                m.colony_code,
                m.slide_code,
                m.egg_code,
                egg.id,
                "Yes" if egg.included else "No",
                egg.oogenesis_stage,
                egg.tag,
                round(egg.geom_mean_diameter_um, 4),
                round(egg.mean_diameter_um, 4),
                round(egg.major_axis_um, 4),
                round(egg.minor_axis_um, 4),
                round(egg.equiv_diameter_um, 4),
                round(egg.area_um2, 4),
                round(egg.circularity, 4),
                round(egg.aspect_ratio, 4),
                egg.axes_source,
                "Yes" if egg.has_nucleus else "No",
                egg.ml_class or "",
                round(egg.ml_confidence, 4) if egg.ml_confidence is not None else "",
                egg.human_label or "",
                "Yes" if egg.touches_border else "No",
                round(slide.scale_um_per_px, 4),
                egg.source,
                egg.note,
            ])
            row_idx = ws.max_row
            for c_idx in (11, 12, 13, 14, 15, 16, 17, 18, 25):
                ws.cell(row=row_idx, column=c_idx).number_format = "0.0000"

        stage_counts = Counter(e.oogenesis_stage for e in inc_eggs if e.oogenesis_stage)
        total_graded = sum(stage_counts.values())

        if inc_eggs:
            gvals = np.array([e.geom_mean_diameter_um for e in inc_eggs], dtype=float)
            ws_sum.append([
                slide.filename,
                m.sampling_date,
                m.location,
                m.colony_code,
                m.slide_code,
                m.egg_code,
                round(slide.scale_um_per_px, 4),
                len(inc_eggs),
                len(slide.eggs),
                round(float(gvals.mean()), 4),
                round(float(gvals.std(ddof=1)), 4) if len(gvals) > 1 else 0.0,
                round(float(gvals.min()), 4),
                round(float(gvals.max()), 4),
                stage_counts.get("Stage I", 0),
                stage_counts.get("Stage II", 0),
                stage_counts.get("Stage III", 0),
                stage_counts.get("Stage IV", 0),
                stage_counts.get("Stage V", 0),
                stage_counts.get("Atretic", 0),
                dom_stage,
                a.oogenesis_status,
                a.atresia_level,
                a.spermary_stage,
                a.spermary_status,
                a.slide_quality,
                a.notes,
            ])
            s_row = ws_sum.max_row
            for c_idx in (7, 10, 11, 12, 13):
                ws_sum.cell(row=s_row, column=c_idx).number_format = "0.0000"
        else:
            ws_sum.append([
                slide.filename,
                m.sampling_date,
                m.location,
                m.colony_code,
                m.slide_code,
                m.egg_code,
                slide.scale_um_per_px,
                0,
                len(slide.eggs),
                None,
                None,
                None,
                None,
                0, 0, 0, 0, 0, 0,
                dom_stage,
                a.oogenesis_status,
                a.atresia_level,
                a.spermary_stage,
                a.spermary_status,
                a.slide_quality,
                a.notes,
            ])

        for st in STAGES_ORDERED:
            st_eggs = [e for e in inc_eggs if e.oogenesis_stage == st]
            if not st_eggs:
                continue
            vals = np.array([e.geom_mean_diameter_um for e in st_eggs], dtype=float)
            ws_stg.append([
                slide.filename,
                m.sampling_date,
                m.location,
                m.colony_code,
                m.slide_code,
                st,
                len(st_eggs),
                round(100.0 * len(st_eggs) / max(1, total_graded), 4),
                round(float(vals.mean()), 4),
                round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0,
            ])
            st_row = ws_stg.max_row
            for c_idx in (8, 9, 10):
                ws_stg.cell(row=st_row, column=c_idx).number_format = "0.0000"

    for sheet in (ws, ws_sum, ws_stg):
        for col in sheet.columns:
            max_len = max((len(str(cell.value or "")) for cell in col), default=10)
            sheet.column_dimensions[col[0].column_letter].width = min(40, max_len + 3)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
