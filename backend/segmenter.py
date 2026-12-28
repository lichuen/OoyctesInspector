from __future__ import annotations

import importlib.metadata
import threading
import time
from pathlib import Path
import cv2
import numpy as np
import tifffile
from PIL import Image
import torch

from backend.geometry import apply_filters_to_eggs, masks_to_eggs
from backend.ml_classifier import ml_classifier
from backend.models import EggObject, SegmentationSettings


class CellposeSAMSegmenter:
    """Thread-safe lazy singleton wrapper around Cellpose 4 (Cellpose-SAM / cpsam)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._use_gpu = torch.cuda.is_available()
        self._use_bf16 = bool(
            self._use_gpu and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        )
        self._run_count = 0

    @property
    def device_info(self) -> dict:
        try:
            cp_ver = importlib.metadata.version("cellpose")
        except Exception:
            cp_ver = "unknown"
        pretrained = getattr(self._model, "pretrained_model", None) if self._model is not None else None
        model_name = Path(str(pretrained)).name if pretrained else "cpsam"
        return {
            "device": "cuda" if self._use_gpu else "cpu",
            "cuda_available": self._use_gpu,
            "gpu_name": torch.cuda.get_device_name(0) if self._use_gpu else None,
            "model_loaded": self._model is not None,
            "cellpose_version": cp_ver,
            "cellpose_model": model_name,
            "recommended_max_dim": 1024 if self._use_gpu else 512,
        }

    def _get_model(self):
        if self._model is None:
            from cellpose import models

            # Only use bfloat16 on GPUs with native BF16 support (Ampere+); T4 & CPUs run faster in float32
            self._model = models.CellposeModel(
                gpu=self._use_gpu,
                use_bfloat16=self._use_bf16,
            )
        return self._model

    def load_rgb_image(self, image_path: Path) -> np.ndarray:
        """Load TIFF/PNG/JPG as uint8 RGB numpy array."""
        suffix = image_path.suffix.lower()
        if suffix in (".tif", ".tiff"):
            arr = tifffile.imread(str(image_path))
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if arr.dtype != np.uint8:
                arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            return np.ascontiguousarray(arr)
        else:
            with Image.open(image_path) as im:
                return np.array(im.convert("RGB"))

    def segment_image(
        self,
        image_path: Path,
        scale_um_per_px: float,
        settings: SegmentationSettings,
    ) -> tuple[list[EggObject], float, int, int]:
        """Run Cellpose-SAM on an image file and return (eggs, runtime_sec, width, height)."""
        img = self.load_rgb_image(image_path)
        orig_h, orig_w = img.shape[:2]

        # Downscale for faster inference if requested
        max_dim = settings.max_dim
        if max_dim and max(orig_h, orig_w) > max_dim:
            scale = max_dim / float(max(orig_h, orig_w))
            new_w = max(64, int(round(orig_w * scale)))
            new_h = max(64, int(round(orig_h * scale)))
            work_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            work_img = img

        with self._lock:
            model = self._get_model()
            t0 = time.time()
            masks, _flows, _styles = model.eval(
                work_img,
                diameter=settings.diameter,
                flow_threshold=settings.flow_threshold,
                cellprob_threshold=settings.cellprob_threshold,
                batch_size=16 if self._use_gpu else 1,
                tile_overlap=0.1 if self._use_gpu else 0.05,
            )
            runtime_sec = round(time.time() - t0, 2)
            self._run_count += 1
            if self._use_gpu and self._run_count % 10 == 0:
                torch.cuda.empty_cache()

        eggs = masks_to_eggs(
            masks=masks,
            orig_width=orig_w,
            orig_height=orig_h,
            scale_um_per_px=scale_um_per_px,
            settings=settings,
            img_rgb=img,
        )
        # Apply global human-in-the-loop ML classifier if trained
        eggs = ml_classifier.predict_eggs(img, eggs)
        eggs = apply_filters_to_eggs(
            eggs,
            min_diameter_um=settings.min_diameter_um,
            max_diameter_um=settings.max_diameter_um,
            exclude_border=settings.exclude_border,
            require_nucleus=settings.require_nucleus,
            min_circularity=settings.min_circularity,
        )
        return eggs, runtime_sec, orig_w, orig_h


segmenter = CellposeSAMSegmenter()
