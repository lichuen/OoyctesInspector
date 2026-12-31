from __future__ import annotations

import asyncio
from collections import deque
import logging
import os
import threading
from pathlib import Path
from typing import Optional
from urllib.parse import quote
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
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

MAX_UPLOAD_FILE_BYTES = 250 * 1024 * 1024  # 250 MB per image
MAX_IMPORT_FOLDER_FILES = 500

app = FastAPI(title="OocyteLab — H&E Egg Segmentation & Morphometry API")

_extra_origins = [
    o.strip()
    for o in os.environ.get("OOCYTELAB_CORS_ORIGINS", "").split(",")
    if o.strip()
]
_allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    *_extra_origins,
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(FileNotFoundError)
async def _handle_not_found(_request: Request, exc: FileNotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(exc) or "Resource not found"})


@app.exception_handler(ValueError)
async def _handle_value_error(_request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc) or "Invalid request"})


# ---------------- Atomic Worker Queue ----------------

_queue_cond = threading.Condition()
_pending_queue: deque[tuple[str, str, SegmentationSettings]] = deque()
_queued_keys: set[tuple[str, str]] = set()
_active_job: Optional[tuple[str, str]] = None
_active_filename: Optional[str] = None
_batch_total: int = 0
_batch_completed: int = 0
_batch_runtimes: list[float] = []
_worker_stop = False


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


def _is_slide_busy(project_id: str, slide_id: str) -> bool:
    key = (project_id, slide_id)
    with _queue_cond:
        return _active_job == key or key in _queued_keys


def _apply_human_label_to_egg(target: EggObject, label: MLClass) -> None:
    target.human_label = label
    target.is_uncertain = False
    target.has_nucleus = label == "oocyte_nucleus"
    if label == "oocyte_nucleus":
        target.included = True
        target.excluded_reason = "manual_include"
        target.tag = "oocyte"
    elif label == "oocyte_no_nucleus":
        target.included = False
        target.excluded_reason = "manual"
        target.tag = "non-equatorial"
    else:
        target.included = False
        target.excluded_reason = "manual"
        target.tag = "spermary"


def _content_disposition(base_name: str, suffix: str) -> str:
    ascii_base = "".join(c if (c.isascii() and (c.isalnum() or c in "-_")) else "_" for c in base_name).strip("_")
    if not ascii_base:
        ascii_base = "export"
    full_utf8 = f"{base_name}{suffix}".replace('"', "").replace("\r", "").replace("\n", "")
    return f'attachment; filename="{ascii_base}{suffix}"; filename*=UTF-8\'\'{quote(full_utf8)}'


def _worker_loop() -> None:
    global _active_job, _active_filename, _batch_completed, _batch_total
    while True:
        with _queue_cond:
            while not _pending_queue and not _worker_stop:
                _queue_cond.wait()
            if _worker_stop and not _pending_queue:
                return
            project_id, slide_id, settings = _pending_queue.popleft()
            _queued_keys.discard((project_id, slide_id))
            _active_job = (project_id, slide_id)
            _active_filename = None

        try:
            slide = storage.load_slide(project_id, slide_id)
            with _queue_cond:
                _active_filename = slide.filename
            slide.status = "running"
            slide.error_message = None
            slide.settings = settings
            if not storage.save_slide_if_exists(project_id, slide):
                continue

            img_path = storage.get_slide_image_path(project_id, slide_id)
            eggs, runtime_sec, w, h = segmenter.segment_image(
                image_path=img_path,
                scale_um_per_px=slide.scale_um_per_px,
                settings=settings,
            )

            # Re-load latest slide metadata/assessment/scale and ensure it wasn't deleted mid-run
            slide = storage.load_slide(project_id, slide_id)
            for egg in eggs:
                compute_egg_metrics(egg, w, h, slide.scale_um_per_px, preserve_manual_axes=True)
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
            if storage.save_slide_if_exists(project_id, slide):
                ml_classifier.remove_slide_samples(project_id, slide_id)
            with _queue_cond:
                _batch_completed += 1
                _batch_runtimes.append(runtime_sec)
                if len(_batch_runtimes) > 20:
                    _batch_runtimes.pop(0)
        except FileNotFoundError:
            # Slide or project deleted while queued/running — do not resurrect
            with _queue_cond:
                _batch_completed += 1
        except Exception as exc:
            logging.exception("Segmentation failed for project=%s slide=%s", project_id, slide_id)
            try:
                slide = storage.load_slide(project_id, slide_id)
                slide.status = "error"
                slide.error_message = str(exc)
                storage.save_slide_if_exists(project_id, slide)
            except Exception:
                pass
            with _queue_cond:
                _batch_completed += 1
        finally:
            with _queue_cond:
                _active_job = None
                _active_filename = None
                if not _pending_queue:
                    _batch_total = 0
                    _batch_completed = 0
                _queue_cond.notify_all()


def shutdown_worker(timeout_sec: float = 4.0) -> None:
    """Gracefully drain queued items and allow any active disk write to finish before exit."""
    global _worker_stop, _batch_total, _batch_completed
    drained: list[tuple[str, str]] = []
    with _queue_cond:
        _worker_stop = True
        while _pending_queue:
            pid, sid, _ = _pending_queue.popleft()
            _queued_keys.discard((pid, sid))
            drained.append((pid, sid))
        _batch_total = 1 if _active_job else 0
        _batch_completed = 0
        _queue_cond.notify_all()
    for pid, sid in drained:
        try:
            s = storage.load_slide(pid, sid)
            if s.status == "queued":
                s.status = "pending"
                storage.save_slide_if_exists(pid, s)
        except Exception:
            pass
    _worker_thread.join(timeout=timeout_sec)


# Reset any slides left stuck in running/queued by a previous crash or desktop exit
storage.recover_stale_jobs()

_worker_thread = threading.Thread(target=_worker_loop, daemon=True)
_worker_thread.start()


def _enqueue_slide(project_id: str, slide_id: str, settings: SegmentationSettings) -> SlideData:
    global _batch_total
    key = (project_id, slide_id)
    with _queue_cond:
        already_busy = _active_job == key or key in _queued_keys
    if already_busy:
        return storage.load_slide(project_id, slide_id)

    slide = storage.load_slide(project_id, slide_id)
    slide.status = "queued"
    slide.error_message = None
    slide.settings = settings
    storage.save_slide(project_id, slide)

    with _queue_cond:
        if _active_job == key or key in _queued_keys:
            busy_after_save = True
        else:
            busy_after_save = False
            _queued_keys.add(key)
            _pending_queue.append((project_id, slide_id, settings.model_copy()))
            _batch_total += 1
            _queue_cond.notify()
    if busy_after_save:
        return storage.load_slide(project_id, slide_id)
    return slide


@app.get("/api/status")
def get_status():
    with _queue_cond:
        active = (
            {
                "project_id": _active_job[0],
                "slide_id": _active_job[1],
                "filename": _active_filename,
            }
            if _active_job
            else None
        )
        qsize = len(_pending_queue)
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
    drained: list[tuple[str, str]] = []
    with _queue_cond:
        while _pending_queue:
            pid, sid, _ = _pending_queue.popleft()
            _queued_keys.discard((pid, sid))
            drained.append((pid, sid))
        _batch_total = 1 if _active_job else 0
        _batch_completed = 0

    for pid, sid in drained:
        try:
            s = storage.load_slide(pid, sid)
            if s.status == "queued":
                s.status = "pending"
                storage.save_slide_if_exists(pid, s)
        except Exception:
            pass
    return {"ok": True, "cancelled_queued": len(drained)}


# ---------------- Projects ----------------

@app.get("/api/projects", response_model=list[ProjectDetail])
def list_projects():
    return storage.list_projects()


@app.post("/api/projects", response_model=ProjectDetail)
def create_project(req: CreateProjectRequest):
    return storage.create_project(req.name)


@app.get("/api/projects/{project_id}", response_model=ProjectDetail)
def get_project(project_id: str):
    return storage.get_project_detail(project_id)


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str):
    # Remove any queued jobs for this project before deleting files
    with _queue_cond:
        kept = deque()
        while _pending_queue:
            item = _pending_queue.popleft()
            if item[0] == project_id:
                _queued_keys.discard((item[0], item[1]))
            else:
                kept.append(item)
        _pending_queue.extend(kept)
    storage.delete_project(project_id)
    ml_classifier.remove_project_samples(project_id)
    return {"ok": True}


@app.put("/api/projects/{project_id}/presets", response_model=ProjectDetail)
def update_presets(project_id: str, presets: list[ScalePreset]):
    meta = storage.load_project_meta(project_id)
    saved = storage.save_global_presets(presets)
    meta.presets = saved
    storage.save_project_meta(meta)
    return storage.get_project_detail(project_id)


# ---------------- Slides & Metadata / Assessment ----------------

async def _read_upload_capped(upload: UploadFile, max_bytes: int = MAX_UPLOAD_FILE_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File '{upload.filename}' exceeds {max_bytes // (1024 * 1024)} MB limit",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/api/projects/{project_id}/slides", response_model=list[SlideData])
async def upload_slides(
    project_id: str,
    files: list[UploadFile] = File(...),
    auto_segment: bool = Query(default=False),
    max_dim: Optional[int] = Query(default=None, ge=256, le=4096),
):
    storage.load_project_meta(project_id)

    created: list[SlideData] = []
    rec_dim = max_dim if max_dim is not None else segmenter.device_info["recommended_max_dim"]
    for f in files:
        content = await _read_upload_capped(f)
        if not content:
            continue
        fname = Path(f.filename or "slide.tif").name
        slide = await asyncio.to_thread(storage.add_slide_from_bytes, project_id, fname, content)
        slide.settings.max_dim = rec_dim
        await asyncio.to_thread(storage.save_slide, project_id, slide)
        if auto_segment:
            slide = await asyncio.to_thread(_enqueue_slide, project_id, slide.slide_id, slide.settings)
        created.append(slide)
    return created


def _validate_import_folder(folder: Path) -> Path:
    if os.environ.get("OOCYTELAB_DISABLE_IMPORT_FOLDER", "").strip().lower() in ("1", "true", "yes"):
        raise HTTPException(
            status_code=403,
            detail="Server folder import is disabled on public tunnel sessions. Use browser file upload instead.",
        )
    resolved = folder.resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder not found: {folder}")

    roots_env = os.environ.get("OOCYTELAB_IMPORT_ROOTS", "").strip()
    if roots_env:
        allowed_roots = [Path(r.strip()).expanduser().resolve() for r in roots_env.split(os.pathsep) if r.strip()]
        if allowed_roots and not any(resolved.is_relative_to(ar) for ar in allowed_roots):
            raise HTTPException(
                status_code=403,
                detail="Folder path is outside the allowed import directories.",
            )
    return resolved


@app.post("/api/projects/{project_id}/import-folder")
def import_folder(project_id: str, req: ImportFolderRequest):
    """Import TIFF/PNG/JPG slides from a local Windows path or allowed Colab Google Drive path."""
    storage.load_project_meta(project_id)

    raw_folder = Path(req.folder_path.strip().strip('"').strip("'")).expanduser()
    folder = _validate_import_folder(raw_folder)

    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    img_files: list[Path] = []
    visited_dirs: set[Path] = set()

    def _collect(dir_path: Path) -> None:
        rdir = dir_path.resolve()
        if rdir in visited_dirs or not rdir.is_relative_to(folder):
            return
        visited_dirs.add(rdir)
        for entry in sorted(dir_path.iterdir(), key=lambda p: p.name.lower()):
            if len(img_files) >= MAX_IMPORT_FOLDER_FILES:
                return
            if entry.is_symlink():
                target = entry.resolve()
                if not target.is_relative_to(folder):
                    continue
            if entry.is_dir() and req.recursive:
                _collect(entry)
            elif entry.is_file() and entry.suffix.lower() in exts:
                img_files.append(entry)

    _collect(folder)
    if not img_files:
        raise HTTPException(status_code=400, detail="No .tif/.tiff/.png/.jpg images found in that folder")

    default_settings = req.settings or SegmentationSettings(
        max_dim=segmenter.device_info["recommended_max_dim"]
    )

    imported: list[SlideData] = []
    skipped: list[str] = []
    for p in img_files:
        try:
            if p.stat().st_size > MAX_UPLOAD_FILE_BYTES:
                skipped.append(p.name)
                continue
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
    return storage.load_slide(project_id, slide_id)


@app.put("/api/projects/{project_id}/slides/{slide_id}/restore", response_model=SlideData)
def restore_slide(project_id: str, slide_id: str, snapshot: SlideData):
    """Restore a slide to a previous snapshot for Undo/Redo persistence (preserving server-owned fields)."""
    if _is_slide_busy(project_id, slide_id):
        raise HTTPException(status_code=409, detail="Cannot undo/redo while slide is queued or segmenting")
    current = storage.load_slide(project_id, slide_id)

    # Restore only user-editable content; keep server-owned image identity & non-transient status
    current.scale_um_per_px = snapshot.scale_um_per_px
    current.magnification_preset = snapshot.magnification_preset
    current.metadata = snapshot.metadata
    current.metadata_initialized = True
    current.assessment = snapshot.assessment
    current.settings = snapshot.settings
    current.eggs = snapshot.eggs
    if current.status in ("queued", "running"):
        current.status = "done" if current.eggs else "pending"

    storage.save_slide(project_id, current)
    try:
        img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
        ml_classifier.sync_slide_samples(project_id, slide_id, current.eggs, img_rgb=img_rgb)
    except Exception:
        ml_classifier.sync_slide_samples(project_id, slide_id, current.eggs, img_rgb=None)
    return current


@app.delete("/api/projects/{project_id}/slides/{slide_id}")
def delete_slide(project_id: str, slide_id: str):
    key = (project_id, slide_id)
    with _queue_cond:
        if key in _queued_keys:
            _queued_keys.discard(key)
            kept = deque(item for item in _pending_queue if (item[0], item[1]) != key)
            _pending_queue.clear()
            _pending_queue.extend(kept)
    storage.delete_slide(project_id, slide_id)
    ml_classifier.remove_slide_samples(project_id, slide_id)
    return {"ok": True}


@app.get("/api/projects/{project_id}/slides/{slide_id}/image")
def get_slide_image(project_id: str, slide_id: str):
    path = storage.get_or_create_web_image(project_id, slide_id)
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/projects/{project_id}/slides/{slide_id}/thumbnail")
def get_slide_thumbnail(project_id: str, slide_id: str):
    path = storage.get_or_create_thumbnail(project_id, slide_id)
    return FileResponse(path, media_type="image/jpeg")


@app.put("/api/projects/{project_id}/slides/{slide_id}/metadata", response_model=SlideData)
def update_slide_metadata(project_id: str, slide_id: str, metadata: SlideMetadata):
    slide = storage.load_slide(project_id, slide_id)
    slide.metadata = metadata
    slide.metadata_initialized = True
    storage.save_slide(project_id, slide)
    return slide


@app.post("/api/projects/{project_id}/slides/{slide_id}/metadata/reparse", response_model=SlideData)
def reparse_slide_metadata(project_id: str, slide_id: str):
    slide = storage.load_slide(project_id, slide_id)
    slide.metadata = parse_slide_filename(slide.filename)
    slide.metadata_initialized = True
    storage.save_slide(project_id, slide)
    return slide


@app.put("/api/projects/{project_id}/slides/{slide_id}/assessment", response_model=SlideData)
def update_slide_assessment(project_id: str, slide_id: str, assessment: OogenesisAssessment):
    slide = storage.load_slide(project_id, slide_id)
    slide.assessment = assessment
    storage.save_slide(project_id, slide)
    return slide


@app.post("/api/projects/{project_id}/slides/{slide_id}/detect-scale-bar")
def detect_scale_bar(project_id: str, slide_id: str):
    """Auto-detect a microscope-burned horizontal scale bar on the slide."""
    img_path = storage.get_slide_image_path(project_id, slide_id)
    rgb = segmenter.load_rgb_image(img_path)
    result = detect_printed_scale_bar(rgb)
    if not result:
        return {"found": False}
    return {"found": True, **result}


@app.put("/api/projects/{project_id}/slides/{slide_id}/scale", response_model=SlideData)
def update_slide_scale(project_id: str, slide_id: str, req: UpdateScaleRequest):
    meta = storage.load_project_meta(project_id)
    slide = storage.load_slide(project_id, slide_id)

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
        # Re-sync cached ML features if any eggs on this slide were human-labeled (size features changed)
        if any(e.human_label is not None for e in s.eggs):
            try:
                img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, s.slide_id))
                ml_classifier.sync_slide_samples(project_id, s.slide_id, s.eggs, img_rgb=img_rgb)
            except Exception:
                pass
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
    return _enqueue_slide(project_id, slide_id, settings)


@app.post("/api/projects/{project_id}/batch-segment", response_model=ProjectDetail)
def batch_segment(project_id: str, req: BatchRunRequest):
    meta = storage.load_project_meta(project_id)
    target_ids = req.slide_ids if req.slide_ids is not None else meta.slide_order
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

    img_rgb = None
    if req.polygon is not None:
        target.polygon = req.polygon
        img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
        compute_egg_metrics(
            target,
            slide.width,
            slide.height,
            slide.scale_um_per_px,
            img_rgb=img_rgb,
            preserve_manual_axes=False,
        )
        ml_classifier.predict_eggs(img_rgb, [target])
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
        if img_rgb is None:
            img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
        _apply_human_label_to_egg(target, req.human_label)
        ml_classifier.record_human_label(project_id, slide_id, target, req.human_label, img_rgb)
    elif req.polygon is not None and target.human_label is not None and img_rgb is not None:
        # Refresh cached ML feature vector when a labeled egg's polygon is edited
        ml_classifier.record_human_label(project_id, slide_id, target, target.human_label, img_rgb)

    storage.save_slide(project_id, slide)
    return slide


@app.put("/api/projects/{project_id}/slides/{slide_id}/eggs/{egg_id}/axes", response_model=SlideData)
def update_egg_axes(project_id: str, slide_id: str, egg_id: int, req: UpdateEggAxesRequest):
    slide = storage.load_slide(project_id, slide_id)
    target = next((e for e in slide.eggs if e.id == egg_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Egg not found")
    apply_manual_axes(
        target,
        req.major_line,
        req.minor_line,
        slide.scale_um_per_px,
        img_width=slide.width,
        img_height=slide.height,
    )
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
    ml_classifier.remove_egg_sample(project_id, slide_id, egg_id)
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
        raise HTTPException(
            status_code=400,
            detail="Selected eggs are too far apart to merge into a single contour",
        )

    kept_id = min(e.id for e in selected)
    img_rgb = segmenter.load_rgb_image(storage.get_slide_image_path(project_id, slide_id))
    slide.eggs = [e for e in slide.eggs if e.id not in id_set]
    for old_id in id_set:
        ml_classifier.remove_egg_sample(project_id, slide_id, old_id)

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
    ml_classifier.remove_egg_sample(project_id, slide_id, req.egg_id)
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
            egg,
            slide.width,
            slide.height,
            slide.scale_um_per_px,
            img_rgb=img_rgb,
            preserve_manual_axes=True,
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
    _apply_human_label_to_egg(target, req.label)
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
    return _repredict_slide(project_id, slide_id)


@app.delete("/api/ml/reset", response_model=MLModelStatus)
def reset_ml_model():
    return ml_classifier.reset_model()


# ---------------- Exports ----------------

@app.get("/api/projects/{project_id}/export/csv")
def export_csv(project_id: str, include_excluded: bool = Query(default=False)):
    meta = storage.load_project_meta(project_id)
    csv_text = storage.export_project_csv(project_id, include_excluded=include_excluded)
    return Response(
        content=csv_text.encode("utf-8-sig"),
        media_type="text/csv",
        headers={"Content-Disposition": _content_disposition(meta.name, "_eggs.csv")},
    )


@app.get("/api/projects/{project_id}/export/excel")
def export_excel(project_id: str, include_excluded: bool = Query(default=False)):
    meta = storage.load_project_meta(project_id)
    xlsx_bytes = storage.export_project_excel(project_id, include_excluded=include_excluded)
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": _content_disposition(meta.name, "_eggs.xlsx")},
    )


@app.get("/api/projects/{project_id}/slides/{slide_id}/export/overlay")
def export_overlay(project_id: str, slide_id: str, include_excluded: bool = Query(default=False)):
    slide = storage.load_slide(project_id, slide_id)
    png_bytes = storage.render_annotated_overlay(
        project_id, slide_id, include_excluded=include_excluded
    )
    stem = Path(slide.filename).stem or slide.slide_id
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": _content_disposition(stem, "_annotated.png")},
    )


_DIST_DIR = get_frontend_dist_dir()
if _DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="frontend")
