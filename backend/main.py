from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import storage
from backend.geometry import (
    apply_filters_to_eggs,
    apply_manual_axes,
    compute_egg_metrics,
    merge_polygons,
    split_polygon,
)
from backend.metadata_parser import parse_slide_filename
from backend.ml_classifier import ml_classifier
from backend.paths import get_frontend_dist_dir
from backend.scale_bar import detect_printed_scale_bar
from backend.models import (
    AddEggRequest,
    ApplyFiltersRequest,
    BatchRunRequest,
    CreateProjectRequest,
    EggObject,
    MergeEggsRequest,
    MLClass,
    MLModelStatus,
    OogenesisAssessment,
    ProjectDetail,
    ScalePreset,
    SegmentationSettings,
    SlideData,
    SlideMetadata,
    SplitEggRequest,
    UpdateEggAxesRequest,
    UpdateEggRequest,
    UpdateScaleRequest,
)
from backend.segmenter import segmenter

app = FastAPI(title="OocyteLab — H&E Egg Segmentation & Morphometry API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_job_queue: queue.Queue[tuple[str, str, SegmentationSettings]] = queue.Queue()
_active_job: Optional[tuple[str, str]] = None
_active_filename: Optional[str] = None
_batch_total: int = 0
_batch_completed: int = 0
_batch_runtimes: list[float] = []
_cancelled_slides: set[tuple[str, str]] = set()
_queue_lock = threading.Lock()


class LabelEggRequest(BaseModel):
    label: MLClass


class TrainMLRequest(BaseModel):
    project_id: Optional[str] = None
    slide_id: Optional[str] = None
    repredict_project: bool = False


class ImportFolderRequest(BaseModel):
    folder_path: str
    recursive: bool = False
    auto_segment: bool = True
    settings: Optional[SegmentationSettings] = None


def _worker_loop() -> None:
    global _active_job, _active_filename, _batch_completed, _batch_total
    while True:
        project_id, slide_id, settings = _job_queue.get()
        try:
            with _queue_lock:
                if (project_id, slide_id) in _cancelled_slides:
                    _cancelled_slides.discard((project_id, slide_id))
                    try:
                        s_cancel = storage.load_slide(project_id, slide_id)
                        if s_cancel.status == "queued":
                            s_cancel.status = "pending"
                            storage.save_slide(project_id, s_cancel)
                    except Exception:
                        pass
                    continue
                _active_job = (project_id, slide_id)

            slide = storage.load_slide(project_id, slide_id)
            with _queue_lock:
                _active_filename = slide.filename
            slide.status = "running"
            slide.error_message = None
            slide.settings = settings
            storage.save_slide(project_id, slide)

            img_path = storage.get_slide_image_path(project_id, slide_id)
            eggs, runtime_sec, w, h = segmenter.segment_image(
                image_path=img_path,
                scale_um_per_px=slide.scale_um_per_px,
                settings=settings,
            )

            slide = storage.load_slide(project_id, slide_id)
            for egg in eggs:
                compute_egg_metrics(egg, w, h, slide.scale_um_per_px)
            slide.eggs = apply_filters_to_eggs(
                eggs,
                min_diameter_um=settings.min_diameter_um,
                max_diameter_um=settings.max_diameter_um,
                exclude_border=settings.exclude_border,
                require_nucleus=settings.require_nucleus,
                min_circularity=settings.min_circularity,
            )
            slide.status = "done"
            slide.runtime_sec = runtime_sec
            slide.error_message = None
            storage.save_slide(project_id, slide)
            with _queue_lock:
                _batch_completed += 1
                _batch_runtimes.append(runtime_sec)
                if len(_batch_runtimes) > 20:
                    _batch_runtimes.pop(0)
        except Exception as exc:
            try:
                slide = storage.load_slide(project_id, slide_id)
                slide.status = "error"
                slide.error_message = str(exc)
                storage.save_slide(project_id, slide)
            except Exception:
                pass
            with _queue_lock:
                _batch_completed += 1
        finally:
            with _queue_lock:
                _active_job = None
                _active_filename = None
                if _job_queue.empty():
                    _batch_total = 0
                    _batch_completed = 0
            _job_queue.task_done()


_worker_thread = threading.Thread(target=_worker_loop, daemon=True)
_worker_thread.start()


def _enqueue_slide(project_id: str, slide_id: str, settings: SegmentationSettings) -> SlideData:
    global _batch_total
    slide = storage.load_slide(project_id, slide_id)
    slide.status = "queued"
    slide.error_message = None
    slide.settings = settings
    storage.save_slide(project_id, slide)
    with _queue_lock:
        _cancelled_slides.discard((project_id, slide_id))
        _batch_total += 1
    _job_queue.put((project_id, slide_id, settings))
    return slide


@app.get("/api/status")
def get_status():
    with _queue_lock:
        active = (
            {
                "project_id": _active_job[0],
                "slide_id": _active_job[1],
                "filename": _active_filename,
            }
            if _active_job
            else None
        )
        qsize = _job_queue.qsize()
        avg_sec = (
            round(sum(_batch_runtimes) / len(_batch_runtimes), 1)
            if _batch_runtimes
            else None
        )
        remaining = qsize + (1 if active else 0)
        eta_sec = round(avg_sec * remaining, 0) if (avg_sec and remaining > 0) else None
        batch_progress = {
            "total": _batch_total,
            "completed": _batch_completed,
            "remaining": remaining,
            "avg_sec_per_slide": avg_sec,
            "eta_sec": eta_sec,
        }
    return {
        **segmenter.device_info,
        "queue_size": qsize,
        "active_job": active,
        "batch_progress": batch_progress,
    }


@app.post("/api/batch/cancel")
def cancel_batch_queue():
    """Cancel all queued (not yet running) slides in the batch queue."""
    global _batch_total, _batch_completed
    cancelled = 0
    drained: list[tuple[str, str, SegmentationSettings]] = []
    with _queue_lock:
        while True:
            try:
                item = _job_queue.get_nowait()
                drained.append(item)
                _job_queue.task_done()
            except queue.Empty:
                break
        for pid, sid, _ in drained:
            _cancelled_slides.add((pid, sid))
            cancelled += 1
            try:
                s = storage.load_slide(pid, sid)
                if s.status == "queued":
                    s.status = "pending"
                    storage.save_slide(pid, s)
            except Exception:
                pass
        _batch_total = 1 if _active_job else 0
        _batch_completed = 0
    return {"ok": True, "cancelled_queued": cancelled}


# ---------------- Projects ----------------

@app.get("/api/projects", response_model=list[ProjectDetail])
def list_projects():
    return storage.list_projects()


@app.post("/api/projects", response_model=ProjectDetail)
def create_project(req: CreateProjectRequest):
    return storage.create_project(req.name)


@app.get("/api/projects/{project_id}", response_model=ProjectDetail)
def get_project(project_id: str):
    try:
        return storage.get_project_detail(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str):
    storage.delete_project(project_id)
    return {"ok": True}


@app.put("/api/projects/{project_id}/presets", response_model=ProjectDetail)
def update_presets(project_id: str, presets: list[ScalePreset]):
    try:
        meta = storage.load_project_meta(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    saved = storage.save_global_presets(presets)
    meta.presets = saved
    storage.save_project_meta(meta)
    return storage.get_project_detail(project_id)


# ---------------- Slides & Metadata / Assessment ----------------

@app.post("/api/projects/{project_id}/slides", response_model=list[SlideData])
async def upload_slides(
    project_id: str,
    files: list[UploadFile] = File(...),
    auto_segment: bool = Query(default=False),
    max_dim: Optional[int] = Query(default=None),
):
    try:
        storage.load_project_meta(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    created: list[SlideData] = []
    rec_dim = max_dim or segmenter.device_info["recommended_max_dim"]
    for f in files:
        content = await f.read()
        if not content:
            continue
        slide = storage.add_slide_from_bytes(project_id, Path(f.filename or "slide.tif").name, content)
        slide.settings.max_dim = rec_dim
        storage.save_slide(project_id, slide)
        if auto_segment:
            slide = _enqueue_slide(project_id, slide.slide_id, slide.settings)
        created.append(slide)
    return created


@app.post("/api/projects/{project_id}/import-folder")
def import_folder(project_id: str, req: ImportFolderRequest):
    """Import all TIFF/PNG/JPG slides directly from a local Windows path or Colab Google Drive path."""
    try:
        storage.load_project_meta(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    folder = Path(req.folder_path.strip().strip('"').strip("'")).expanduser()
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder not found: {folder}")

    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    iterator = folder.rglob("*") if req.recursive else folder.iterdir()
    img_files = sorted(
        [p for p in iterator if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: p.name.lower(),
    )
    if not img_files:
        raise HTTPException(status_code=400, detail="No .tif/.tiff/.png/.jpg images found in that folder")

    default_settings = req.settings or SegmentationSettings(
        max_dim=segmenter.device_info["recommended_max_dim"]
    )

    imported: list[SlideData] = []
    skipped: list[str] = []
    for p in img_files:
        try:
            slide = storage.add_slide_from_bytes(project_id, p.name, p.read_bytes())
            slide.settings = default_settings.model_copy()
            storage.save_slide(project_id, slide)
            if req.auto_segment:
                slide = _enqueue_slide(project_id, slide.slide_id, slide.settings)
            imported.append(slide)
        except Exception:
            skipped.append(p.name)

    return {
        "imported_count": len(imported),
        "skipped_count": len(skipped),
        "project": storage.get_project_detail(project_id),
        "first_slide": imported[0] if imported else None,
    }


@app.get("/api/projects/{project_id}/slides/{slide_id}", response_model=SlideData)
def get_slide(project_id: str, slide_id: str):
    try:
        return storage.load_slide(project_id, slide_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide not found")


@app.put("/api/projects/{project_id}/slides/{slide_id}/restore", response_model=SlideData)
def restore_slide(project_id: str, slide_id: str, snapshot: SlideData):
    """Restore a slide to a previous snapshot for Undo/Redo persistence."""
    try:
        storage.load_slide(project_id, slide_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide not found")
    snapshot.slide_id = slide_id
    storage.save_slide(project_id, snapshot)
    return snapshot


@app.delete("/api/projects/{project_id}/slides/{slide_id}")
def delete_slide(project_id: str, slide_id: str):
    storage.delete_slide(project_id, slide_id)
    return {"ok": True}


@app.get("/api/projects/{project_id}/slides/{slide_id}/image")
def get_slide_image(project_id: str, slide_id: str):
    try:
        path = storage.get_or_create_web_image(project_id, slide_id)
        return FileResponse(path, media_type="image/jpeg")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide image not found")


@app.get("/api/projects/{project_id}/slides/{slide_id}/thumbnail")
def get_slide_thumbnail(project_id: str, slide_id: str):
    try:
        path = storage.get_or_create_thumbnail(project_id, slide_id)
        return FileResponse(path, media_type="image/jpeg")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide thumbnail not found")


@app.put("/api/projects/{project_id}/slides/{slide_id}/metadata", response_model=SlideData)
def update_slide_metadata(project_id: str, slide_id: str, metadata: SlideMetadata):
    try:
        slide = storage.load_slide(project_id, slide_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide not found")
    slide.metadata = metadata
    storage.save_slide(project_id, slide)
    return slide


@app.post("/api/projects/{project_id}/slides/{slide_id}/metadata/reparse", response_model=SlideData)
def reparse_slide_metadata(project_id: str, slide_id: str):
    try:
        slide = storage.load_slide(project_id, slide_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide not found")
    slide.metadata = parse_slide_filename(slide.filename)
    storage.save_slide(project_id, slide)
    return slide


@app.put("/api/projects/{project_id}/slides/{slide_id}/assessment", response_model=SlideData)
def update_slide_assessment(project_id: str, slide_id: str, assessment: OogenesisAssessment):
    try:
        slide = storage.load_slide(project_id, slide_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide not found")
    slide.assessment = assessment
    storage.save_slide(project_id, slide)
    return slide


@app.post("/api/projects/{project_id}/slides/{slide_id}/detect-scale-bar")
def detect_scale_bar(project_id: str, slide_id: str):
    """Auto-detect a microscope-burned horizontal scale bar on the slide."""
    try:
        img_path = storage.get_slide_image_path(project_id, slide_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide image not found")
    rgb = segmenter.load_rgb_image(img_path)
    result = detect_printed_scale_bar(rgb)
    if not result:
        return {"found": False}
    return {"found": True, **result}


@app.put("/api/projects/{project_id}/slides/{slide_id}/scale", response_model=SlideData)
def update_slide_scale(project_id: str, slide_id: str, req: UpdateScaleRequest):
    try:
        meta = storage.load_project_meta(project_id)
        slide = storage.load_slide(project_id, slide_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide or project not found")

    def _recalc(s: SlideData) -> SlideData:
        s.scale_um_per_px = req.scale_um_per_px
        s.magnification_preset = req.magnification_preset
        for egg in s.eggs:
            compute_egg_metrics(egg, s.width, s.height, s.scale_um_per_px, preserve_manual_axes=True)
        s.eggs = apply_filters_to_eggs(
            s.eggs,
            min_diameter_um=s.settings.min_diameter_um,
            max_diameter_um=s.settings.max_diameter_um,
            exclude_border=s.settings.exclude_border,
            require_nucleus=s.settings.require_nucleus,
            min_circularity=s.settings.min_circularity,
        )
        storage.save_slide(project_id, s)
        return s

    if req.apply_to_all:
        meta.default_scale_um_per_px = req.scale_um_per_px
        meta.default_magnification_preset = req.magnification_preset
        storage.save_project_meta(meta)
        for sid in meta.slide_order:
            try:
                other = storage.load_slide(project_id, sid)
                _recalc(other)
            except FileNotFoundError:
                continue
        return storage.load_slide(project_id, slide_id)
    else:
        return _recalc(slide)


# ---------------- Segmentation ----------------

@app.post("/api/projects/{project_id}/slides/{slide_id}/segment", response_model=SlideData)
def segment_slide(project_id: str, slide_id: str, settings: SegmentationSettings):
    try:
        return _enqueue_slide(project_id, slide_id, settings)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide not found")


@app.post("/api/projects/{project_id}/batch-segment", response_model=ProjectDetail)
def batch_segment(project_id: str, req: BatchRunRequest):
    try:
        meta = storage.load_project_meta(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")

    target_ids = req.slide_ids if req.slide_ids else meta.slide_order
    for sid in target_ids:
        try:
            slide = storage.load_slide(project_id, sid)
            if req.slide_ids is None and slide.status in ("done", "queued", "running"):
                continue
            settings = req.settings or slide.settings
            _enqueue_slide(project_id, sid, settings)
        except FileNotFoundError:
            continue
    return storage.get_project_detail(project_id)


# ---------------- Interactive Egg Editing & Draggable Axes ----------------

@app.post("/api/projects/{project_id}/slides/{slide_id}/eggs", response_model=SlideData)
def add_egg(project_id: str, slide_id: str, req: AddEggRequest):
    slide = storage.load_slide(project_id, slide_id)
    if len(req.polygon) < 3:
        raise HTTPException(status_code=400, detail="Polygon needs at least 3 points")
    img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
    next_id = max((e.id for e in slide.eggs), default=0) + 1
    egg = EggObject(
        id=next_id,
        polygon=req.polygon,
        tag=req.tag,
        source="manual",
        included=True,
        excluded_reason="manual_include",
    )
    compute_egg_metrics(egg, slide.width, slide.height, slide.scale_um_per_px, img_rgb=img_rgb)
    ml_classifier.predict_eggs(img_rgb, [egg])
    slide.eggs.append(egg)
    storage.save_slide(project_id, slide)
    return slide


@app.patch("/api/projects/{project_id}/slides/{slide_id}/eggs/{egg_id}", response_model=SlideData)
def update_egg(project_id: str, slide_id: str, egg_id: int, req: UpdateEggRequest):
    slide = storage.load_slide(project_id, slide_id)
    target = next((e for e in slide.eggs if e.id == egg_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Egg not found")

    if req.polygon is not None and len(req.polygon) >= 3:
        target.polygon = req.polygon
        img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
        compute_egg_metrics(
            target, slide.width, slide.height, slide.scale_um_per_px,
            img_rgb=img_rgb, preserve_manual_axes=False
        )
    if req.included is not None:
        target.included = req.included
        if not req.included:
            target.excluded_reason = req.excluded_reason or "manual"
        else:
            target.excluded_reason = "manual_include"
    if req.tag is not None:
        target.tag = req.tag
    if req.oogenesis_stage is not None:
        target.oogenesis_stage = req.oogenesis_stage
    if req.note is not None:
        target.note = req.note
    if req.human_label is not None:
        img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
        target.human_label = req.human_label
        target.is_uncertain = False
        target.has_nucleus = req.human_label == "oocyte_nucleus"
        target.included = req.human_label == "oocyte_nucleus"
        target.excluded_reason = None if target.included else "manual"
        ml_classifier.record_human_label(project_id, slide_id, target, req.human_label, img_rgb)

    storage.save_slide(project_id, slide)
    return slide


@app.put("/api/projects/{project_id}/slides/{slide_id}/eggs/{egg_id}/axes", response_model=SlideData)
def update_egg_axes(project_id: str, slide_id: str, egg_id: int, req: UpdateEggAxesRequest):
    slide = storage.load_slide(project_id, slide_id)
    target = next((e for e in slide.eggs if e.id == egg_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Egg not found")
    apply_manual_axes(target, req.major_line, req.minor_line, slide.scale_um_per_px)
    storage.save_slide(project_id, slide)
    return slide


@app.post("/api/projects/{project_id}/slides/{slide_id}/eggs/{egg_id}/axes/reset", response_model=SlideData)
def reset_egg_axes(project_id: str, slide_id: str, egg_id: int):
    slide = storage.load_slide(project_id, slide_id)
    target = next((e for e in slide.eggs if e.id == egg_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Egg not found")
    target.axes_source = "auto"
    compute_egg_metrics(target, slide.width, slide.height, slide.scale_um_per_px, preserve_manual_axes=False)
    storage.save_slide(project_id, slide)
    return slide


@app.delete("/api/projects/{project_id}/slides/{slide_id}/eggs/{egg_id}", response_model=SlideData)
def delete_egg(project_id: str, slide_id: str, egg_id: int):
    slide = storage.load_slide(project_id, slide_id)
    slide.eggs = [e for e in slide.eggs if e.id != egg_id]
    storage.save_slide(project_id, slide)
    return slide


@app.post("/api/projects/{project_id}/slides/{slide_id}/eggs/merge", response_model=SlideData)
def merge_eggs(project_id: str, slide_id: str, req: MergeEggsRequest):
    slide = storage.load_slide(project_id, slide_id)
    id_set = set(req.egg_ids)
    selected = [e for e in slide.eggs if e.id in id_set]
    if len(selected) < 2:
        raise HTTPException(status_code=400, detail="Select at least 2 valid eggs to merge")

    merged_poly = merge_polygons([e.polygon for e in selected], slide.width, slide.height)
    if not merged_poly:
        raise HTTPException(status_code=400, detail="Failed to merge polygons")

    kept_id = min(e.id for e in selected)
    img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
    slide.eggs = [e for e in slide.eggs if e.id not in id_set]
    new_egg = EggObject(id=kept_id, polygon=merged_poly, source="merged", included=True)
    compute_egg_metrics(new_egg, slide.width, slide.height, slide.scale_um_per_px, img_rgb=img_rgb)
    ml_classifier.predict_eggs(img_rgb, [new_egg])
    slide.eggs.append(new_egg)
    slide.eggs.sort(key=lambda e: e.id)
    storage.save_slide(project_id, slide)
    return slide


@app.post("/api/projects/{project_id}/slides/{slide_id}/eggs/split", response_model=SlideData)
def split_egg(project_id: str, slide_id: str, req: SplitEggRequest):
    slide = storage.load_slide(project_id, slide_id)
    target = next((e for e in slide.eggs if e.id == req.egg_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Egg not found")

    pieces = split_polygon(target.polygon, req.line, slide.width, slide.height)
    if len(pieces) < 2:
        raise HTTPException(
            status_code=400,
            detail="Cut line did not split the egg into two pieces. Draw across the entire egg.",
        )

    img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
    slide.eggs = [e for e in slide.eggs if e.id != req.egg_id]
    next_id = max((e.id for e in slide.eggs), default=0) + 1
    children: list[EggObject] = []
    for idx, poly in enumerate(pieces):
        eid = target.id if idx == 0 else next_id
        if idx > 0:
            next_id += 1
        child = EggObject(id=eid, polygon=poly, tag=target.tag, source="split", included=True)
        compute_egg_metrics(child, slide.width, slide.height, slide.scale_um_per_px, img_rgb=img_rgb)
        children.append(child)
    ml_classifier.predict_eggs(img_rgb, children)
    slide.eggs.extend(children)
    slide.eggs.sort(key=lambda e: e.id)
    storage.save_slide(project_id, slide)
    return slide


@app.post("/api/projects/{project_id}/slides/{slide_id}/filters", response_model=SlideData)
def apply_filters(project_id: str, slide_id: str, req: ApplyFiltersRequest):
    slide = storage.load_slide(project_id, slide_id)
    img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
    for egg in slide.eggs:
        compute_egg_metrics(
            egg, slide.width, slide.height, slide.scale_um_per_px,
            img_rgb=img_rgb, preserve_manual_axes=True
        )
    ml_classifier.predict_eggs(img_rgb, slide.eggs)
    slide.settings.min_diameter_um = req.min_diameter_um
    slide.settings.max_diameter_um = req.max_diameter_um
    slide.settings.exclude_border = req.exclude_border
    slide.settings.require_nucleus = req.require_nucleus
    slide.settings.min_circularity = req.min_circularity
    slide.eggs = apply_filters_to_eggs(
        slide.eggs,
        min_diameter_um=req.min_diameter_um,
        max_diameter_um=req.max_diameter_um,
        exclude_border=req.exclude_border,
        require_nucleus=req.require_nucleus,
        min_circularity=req.min_circularity,
    )
    storage.save_slide(project_id, slide)
    return slide


# ---------------- Human-in-the-Loop ML Endpoints ----------------

@app.get("/api/ml/status", response_model=MLModelStatus)
def get_ml_status():
    return ml_classifier.get_status()


@app.post("/api/projects/{project_id}/slides/{slide_id}/eggs/{egg_id}/label")
def label_egg_for_ml(project_id: str, slide_id: str, egg_id: int, req: LabelEggRequest):
    slide = storage.load_slide(project_id, slide_id)
    target = next((e for e in slide.eggs if e.id == egg_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Egg not found")

    img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
    target.human_label = req.label
    target.is_uncertain = False
    target.has_nucleus = req.label == "oocyte_nucleus"
    if req.label == "oocyte_nucleus":
        target.included = True
        target.excluded_reason = "manual_include"
        target.tag = "oocyte"
    elif req.label == "oocyte_no_nucleus":
        target.included = False
        target.excluded_reason = "manual"
        target.tag = "non-equatorial"
    else:
        target.included = False
        target.excluded_reason = "manual"
        target.tag = "spermary"

    ml_status = ml_classifier.record_human_label(project_id, slide_id, target, req.label, img_rgb)
    storage.save_slide(project_id, slide)
    return {"slide": slide, "ml_status": ml_status}


def _repredict_slide(project_id: str, slide_id: str) -> SlideData:
    slide = storage.load_slide(project_id, slide_id)
    if not slide.eggs:
        return slide
    img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
    ml_classifier.predict_eggs(img_rgb, slide.eggs)
    slide.eggs = apply_filters_to_eggs(
        slide.eggs,
        min_diameter_um=slide.settings.min_diameter_um,
        max_diameter_um=slide.settings.max_diameter_um,
        exclude_border=slide.settings.exclude_border,
        require_nucleus=slide.settings.require_nucleus,
        min_circularity=slide.settings.min_circularity,
    )
    storage.save_slide(project_id, slide)
    return slide


@app.post("/api/ml/train")
def train_ml_model(req: TrainMLRequest):
    try:
        status = ml_classifier.train()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    updated_slide = None
    if req.project_id and req.repredict_project:
        meta = storage.load_project_meta(req.project_id)
        for sid in meta.slide_order:
            try:
                s = _repredict_slide(req.project_id, sid)
                if sid == req.slide_id:
                    updated_slide = s
            except FileNotFoundError:
                continue
    elif req.project_id and req.slide_id:
        try:
            updated_slide = _repredict_slide(req.project_id, req.slide_id)
        except FileNotFoundError:
            pass

    return {"ml_status": status, "slide": updated_slide}


@app.post("/api/projects/{project_id}/slides/{slide_id}/ml-predict", response_model=SlideData)
def predict_slide_ml(project_id: str, slide_id: str):
    try:
        return _repredict_slide(project_id, slide_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide not found")


@app.delete("/api/ml/reset", response_model=MLModelStatus)
def reset_ml_model():
    return ml_classifier.reset_model()


# ---------------- Exports ----------------

@app.get("/api/projects/{project_id}/export/csv")
def export_csv(project_id: str, include_excluded: bool = Query(default=False)):
    try:
        meta = storage.load_project_meta(project_id)
        csv_text = storage.export_project_csv(project_id, include_excluded=include_excluded)
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in meta.name)
        return Response(
            content=csv_text.encode("utf-8-sig"),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_eggs.csv"'},
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")


@app.get("/api/projects/{project_id}/export/excel")
def export_excel(project_id: str, include_excluded: bool = Query(default=False)):
    try:
        meta = storage.load_project_meta(project_id)
        xlsx_bytes = storage.export_project_excel(project_id, include_excluded=include_excluded)
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in meta.name)
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}_eggs.xlsx"'},
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")


@app.get("/api/projects/{project_id}/slides/{slide_id}/export/overlay")
def export_overlay(project_id: str, slide_id: str, include_excluded: bool = Query(default=False)):
    try:
        slide = storage.load_slide(project_id, slide_id)
        png_bytes = storage.render_annotated_overlay(
            project_id, slide_id, include_excluded=include_excluded
        )
        stem = Path(slide.filename).stem
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{stem}_annotated.png"'},
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Slide not found")


_DIST_DIR = get_frontend_dist_dir()
if _DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="frontend")
