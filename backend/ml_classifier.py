from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import joblib
import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.models import EggObject, MLClass, MLModelStatus
from backend.paths import get_user_data_root

ML_ROOT = get_user_data_root() / "ml_model"
ML_ROOT.mkdir(parents=True, exist_ok=True)
SAMPLES_META_PATH = ML_ROOT / "samples.json"
FEATURES_NPZ_PATH = ML_ROOT / "features.npz"
MODEL_PATH = ML_ROOT / "model.joblib"
STATUS_PATH = ML_ROOT / "status.json"

CLASSES: list[MLClass] = ["oocyte_nucleus", "oocyte_no_nucleus", "non_egg"]
MIN_SAMPLES_TO_TRAIN = 12
ENG_DIM = 34


class HybridFeatureProjector(BaseEstimator, TransformerMixin):
    """Keeps engineered H&E histology features raw and compresses CNN embeddings with fold-safe PCA."""

    def __init__(self, eng_dim: int = ENG_DIM, max_pca_components: int = 16) -> None:
        self.eng_dim = eng_dim
        self.max_pca_components = max_pca_components
        self._scaler: Optional[StandardScaler] = None
        self._pca: Optional[PCA] = None
        self._has_cnn = False

    def fit(self, X: np.ndarray, y=None):
        X = np.asarray(X, dtype=np.float32)
        cnn_dim = X.shape[1] - self.eng_dim
        self._has_cnn = cnn_dim > 0 and float(np.abs(X[:, self.eng_dim :]).sum()) > 1e-6
        if self._has_cnn:
            cnn = X[:, self.eng_dim :]
            self._scaler = StandardScaler()
            cnn_s = self._scaler.fit_transform(cnn)
            n_comp = min(self.max_pca_components, cnn_s.shape[0] - 1, cnn_s.shape[1])
            if n_comp >= 2:
                self._pca = PCA(n_components=n_comp, random_state=42)
                self._pca.fit(cnn_s)
            else:
                self._pca = None
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        eng = X[:, : self.eng_dim]
        if not self._has_cnn or self._scaler is None:
            return eng
        cnn_s = self._scaler.transform(X[:, self.eng_dim :])
        if self._pca is not None:
            cnn_proj = self._pca.transform(cnn_s)
        else:
            cnn_proj = cnn_s[:, : min(8, cnn_s.shape[1])]
        return np.hstack([eng, cnn_proj])


class HybridEggClassifier:
    """Global human-in-the-loop Random Forest + MobileNetV3-Small classifier for H&E eggs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cnn = None
        self._cnn_failed = False
        self._cnn_dim = 576
        self._pipeline: Optional[Pipeline] = None
        self._classes: list[str] = []
        self._status = self._load_status()
        self._load_model_if_exists()

    def _load_status(self) -> MLModelStatus:
        if STATUS_PATH.exists():
            try:
                return MLModelStatus.model_validate_json(STATUS_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return self._compute_untrained_status()

    def _save_status(self, status: MLModelStatus) -> None:
        self._status = status
        STATUS_PATH.write_text(status.model_dump_json(indent=2), encoding="utf-8")

    def _load_model_if_exists(self) -> None:
        if MODEL_PATH.exists():
            try:
                bundle = joblib.load(MODEL_PATH)
                self._pipeline = bundle["pipeline"]
                self._classes = bundle["classes"]
            except Exception:
                self._pipeline = None
                self._classes = []

    def _get_cnn(self):
        if self._cnn is not None:
            return self._cnn
        if self._cnn_failed:
            return None
        try:
            from torchvision import models

            net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
            net.classifier = torch.nn.Identity()
            net.eval()
            self._cnn = net
            return self._cnn
        except Exception:
            self._cnn_failed = True
            return None

    def extract_engineered_features(self, img_rgb: np.ndarray, egg: EggObject) -> np.ndarray:
        """Extract 34 domain-engineered H&E histology, yolk texture, smooth-nucleus, and shape features."""
        H, W = img_rgb.shape[:2]
        poly = np.round(np.array(egg.polygon, dtype=np.float64)).astype(np.int32)
        if len(poly) < 3:
            return np.zeros(ENG_DIM, dtype=np.float32)

        x0, y0, bw, bh = cv2.boundingRect(poly)
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(W, x0 + bw)
        y1 = min(H, y0 + bh)
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)

        mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(mask, [poly - np.array([x0, y0])], 1)
        egg_area = float(max(1, int(mask.sum())))

        patch_rgb = img_rgb[y0:y1, x0:x1]
        pix_mask = mask == 1
        if int(pix_mask.sum()) < 10:
            return np.zeros(ENG_DIM, dtype=np.float32)

        # Color spaces
        rgb_vals = patch_rgb[pix_mask].astype(np.float32)
        r_mean, g_mean, b_mean = rgb_vals.mean(axis=0)
        r_std, g_std, b_std = rgb_vals.std(axis=0)
        eosin_pink = float(r_mean - g_mean)
        hema_purple = float(b_mean - g_mean)

        hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV)[pix_mask].astype(np.float32)
        h_mean, s_mean, v_mean = hsv.mean(axis=0)
        s_std = float(hsv[:, 1].std())

        lab = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2LAB)[pix_mask].astype(np.float32)
        l_mean, a_mean, lab_b_mean = lab.mean(axis=0)
        l_p10, l_p50, l_p90 = np.percentile(lab[:, 0], [10, 50, 90])

        # Multi-scale local texture (yolk granularity vs smooth germinal vesicle)
        gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        erode_r = max(2, min(10, int(min(bw, bh) * 0.018)))
        inner = cv2.erode(
            mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1)),
        )
        inner_sel = (inner == 1) if int(inner.sum()) >= 50 else pix_mask

        def _local_std(k_sz: int) -> np.ndarray:
            mg = cv2.blur(gray, (k_sz, k_sz))
            sq = cv2.blur(gray * gray, (k_sz, k_sz))
            return np.sqrt(np.maximum(0.0, sq - mg * mg))

        ls_small = _local_std(9)[inner_sel]
        ls_large = _local_std(17)[inner_sel]

        std9_p10, std9_p50, std9_p75 = np.percentile(ls_small, [10, 50, 75])
        std17_p10, std17_p25, std17_p50, std17_p75 = np.percentile(ls_large, [10, 25, 50, 75])
        bimodal_ratio_10 = float(std17_p10 / max(1.0, std17_p75))
        bimodal_ratio_25 = float(std17_p25 / max(1.0, std17_p75))

        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F)[inner_sel].var())

        # Smooth-patch candidate stats (germinal vesicle signature)
        std_thresh = min(38.0, max(12.0, 0.48 * float(std17_p75)))
        ls17_full = _local_std(17)
        smooth = (inner == 1) & (ls17_full < std_thresh)
        close_k = max(9, min(19, int(round(min(bw, bh) * 0.03)) | 1))
        open_k = max(5, min(11, int(round(min(bw, bh) * 0.015)) | 1))
        cand = cv2.morphologyEx(
            smooth.astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)),
        )
        cand = cv2.morphologyEx(
            cand,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)),
        )

        best_area_frac = 0.0
        best_circ = 0.0
        best_bright_diff = 0.0
        best_pink_diff = 0.0
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(cand)
        best_score = 0.0
        for lbl in range(1, n_lbl):
            a = int(stats[lbl, cv2.CC_STAT_AREA])
            af = a / egg_area
            if a < 400 or af > 0.50:
                continue
            comp = (lbls == lbl).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            peri = cv2.arcLength(cnts[0], True)
            circ = (4.0 * math.pi * a / (peri * peri)) if peri > 0 else 0.0
            score = af * circ
            if score > best_score:
                best_score = score
                best_area_frac = af
                best_circ = circ
                blob_rgb = patch_rgb[lbls == lbl].astype(np.float32)
                blob_gray = float(gray[lbls == lbl].mean())
                best_bright_diff = blob_gray - float(gray[inner_sel].mean())
                best_pink_diff = float((blob_rgb[:, 0] - blob_rgb[:, 1]).mean()) - eosin_pink

        feats = np.array(
            [
                float(egg.geom_mean_diameter_um),
                math.log1p(max(0.0, float(egg.area_um2))),
                float(egg.circularity),
                float(egg.aspect_ratio),
                1.0 if egg.touches_border else 0.0,
                float(r_mean),
                float(g_mean),
                float(b_mean),
                float(r_std),
                float(g_std),
                float(b_std),
                eosin_pink,
                hema_purple,
                float(h_mean),
                float(s_mean),
                float(v_mean),
                s_std,
                float(l_mean),
                float(a_mean),
                float(lab_b_mean),
                float(l_p10),
                float(l_p50),
                float(l_p90),
                float(std9_p10),
                float(std9_p50),
                float(std9_p75),
                float(std17_p10),
                float(std17_p50),
                bimodal_ratio_10,
                bimodal_ratio_25,
                math.log1p(max(0.0, lap_var)),
                best_area_frac,
                best_circ,
                best_bright_diff + 0.25 * best_pink_diff,
            ],
            dtype=np.float32,
        )
        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    def extract_cnn_embedding(self, img_rgb: np.ndarray, egg: EggObject) -> np.ndarray:
        """Extract 576-dim MobileNetV3-Small embedding from masked 128x128 egg crop."""
        net = self._get_cnn()
        if net is None or len(egg.polygon) < 3:
            return np.zeros(self._cnn_dim, dtype=np.float32)

        H, W = img_rgb.shape[:2]
        poly = np.round(np.array(egg.polygon, dtype=np.float64)).astype(np.int32)
        x0, y0, bw, bh = cv2.boundingRect(poly)
        pad = max(6, int(0.08 * max(bw, bh)))
        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(W, x0 + bw + 2 * pad)
        y1 = min(H, y0 + bh + 2 * pad)
        cw, ch = max(1, x1 - x0), max(1, y1 - y0)

        crop = img_rgb[y0:y1, x0:x1].copy()
        mask = np.zeros((ch, cw), dtype=np.uint8)
        cv2.fillPoly(mask, [poly - np.array([x0, y0])], 1)
        # Softly mute exterior background so neighboring eggs don't distract the CNN
        crop[mask == 0] = (0.35 * crop[mask == 0] + 0.65 * 225).astype(np.uint8)

        resized = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = (resized - mean) / std
        tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)

        with torch.no_grad():
            emb = net(tensor).squeeze(0).cpu().numpy().astype(np.float32)
        return np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)

    def extract_hybrid_vector(self, img_rgb: np.ndarray, egg: EggObject) -> np.ndarray:
        eng = self.extract_engineered_features(img_rgb, egg)
        cnn = self.extract_cnn_embedding(img_rgb, egg)
        return np.concatenate([eng, cnn], axis=0)

    # ---------------- Dataset Storage ----------------

    def _load_dataset(self) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
        meta: dict[str, dict] = {}
        feats: dict[str, np.ndarray] = {}
        if SAMPLES_META_PATH.exists():
            try:
                meta = json.loads(SAMPLES_META_PATH.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        if FEATURES_NPZ_PATH.exists():
            try:
                data = np.load(FEATURES_NPZ_PATH, allow_pickle=False)
                for k in data.files:
                    feats[k] = data[k]
            except Exception:
                feats = {}
        return meta, feats

    def _save_dataset(self, meta: dict[str, dict], feats: dict[str, np.ndarray]) -> None:
        SAMPLES_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if feats:
            np.savez_compressed(FEATURES_NPZ_PATH, **feats)
        elif FEATURES_NPZ_PATH.exists():
            FEATURES_NPZ_PATH.unlink()

    def _compute_untrained_status(self) -> MLModelStatus:
        meta, _ = self._load_dataset()
        counts = {c: 0 for c in CLASSES}
        for v in meta.values():
            lbl = v.get("label")
            if lbl in counts:
                counts[lbl] += 1
        return MLModelStatus(
            trained=self._pipeline is not None,
            total_samples=len(meta),
            class_counts=counts,
            cv_accuracy=None,
            cv_macro_f1=None,
            last_trained_at=None,
            feature_dim=ENG_DIM + self._cnn_dim,
            min_samples_needed=MIN_SAMPLES_TO_TRAIN,
        )

    def get_status(self) -> MLModelStatus:
        with self._lock:
            meta, _ = self._load_dataset()
            counts = {c: 0 for c in CLASSES}
            for v in meta.values():
                lbl = v.get("label")
                if lbl in counts:
                    counts[lbl] += 1
            self._status.total_samples = len(meta)
            self._status.class_counts = counts
            self._status.trained = self._pipeline is not None
            return self._status

    def record_human_label(
        self,
        project_id: str,
        slide_id: str,
        egg: EggObject,
        label: MLClass,
        img_rgb: np.ndarray,
    ) -> MLModelStatus:
        """Record or update a human-verified egg label and cache its hybrid feature vector."""
        key = f"{project_id}__{slide_id}__egg{egg.id}"
        vec = self.extract_hybrid_vector(img_rgb, egg)
        with self._lock:
            meta, feats = self._load_dataset()
            meta[key] = {
                "project_id": project_id,
                "slide_id": slide_id,
                "egg_id": egg.id,
                "label": label,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            feats[key] = vec
            self._save_dataset(meta, feats)
        return self.get_status()

    def train(self) -> MLModelStatus:
        """Train the global Hybrid Random Forest classifier and compute stratified CV metrics."""
        with self._lock:
            meta, feats = self._load_dataset()
            X_list: list[np.ndarray] = []
            y_list: list[str] = []
            for k, info in meta.items():
                if k in feats and info.get("label") in CLASSES:
                    X_list.append(feats[k])
                    y_list.append(info["label"])

            counts = {c: y_list.count(c) for c in CLASSES}
            present_classes = [c for c, cnt in counts.items() if cnt >= 2]
            if len(X_list) < MIN_SAMPLES_TO_TRAIN or len(present_classes) < 2:
                raise ValueError(
                    f"Need at least {MIN_SAMPLES_TO_TRAIN} labeled eggs across at least 2 classes "
                    f"(minimum 2 samples per class). Currently have {len(X_list)} labeled eggs."
                )

            X = np.vstack(X_list).astype(np.float32)
            y = np.array(y_list)

            pipeline = Pipeline(
                [
                    ("proj", HybridFeatureProjector(eng_dim=ENG_DIM, max_pca_components=16)),
                    (
                        "rf",
                        RandomForestClassifier(
                            n_estimators=220,
                            max_depth=10,
                            min_samples_leaf=2,
                            class_weight="balanced_subsample",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )

            # Leak-free stratified cross-validation (only on classes with >=2 samples)
            min_cls_cnt = min(counts[c] for c in present_classes)
            cv_acc: Optional[float] = None
            cv_f1: Optional[float] = None
            if min_cls_cnt >= 2:
                n_splits = min(5, min_cls_cnt)
                valid_mask = np.isin(y, present_classes)
                X_cv, y_cv = X[valid_mask], y[valid_mask]
                if len(np.unique(y_cv)) >= 2 and len(y_cv) >= n_splits * 2:
                    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                    preds = cross_val_predict(pipeline, X_cv, y_cv, cv=skf)
                    cv_acc = round(float(accuracy_score(y_cv, preds)), 4)
                    cv_f1 = round(float(f1_score(y_cv, preds, average="macro")), 4)

            pipeline.fit(X, y)
            classes = list(pipeline.classes_)
            joblib.dump({"pipeline": pipeline, "classes": classes}, MODEL_PATH)
            self._pipeline = pipeline
            self._classes = classes

            status = MLModelStatus(
                trained=True,
                total_samples=len(X_list),
                class_counts=counts,
                cv_accuracy=cv_acc,
                cv_macro_f1=cv_f1,
                last_trained_at=datetime.now(timezone.utc).isoformat(),
                feature_dim=int(X.shape[1]),
                min_samples_needed=MIN_SAMPLES_TO_TRAIN,
            )
            self._save_status(status)
            return status

    def reset_model(self) -> MLModelStatus:
        """Clear trained weights and saved training samples."""
        with self._lock:
            self._pipeline = None
            self._classes = []
            for p in (MODEL_PATH, SAMPLES_META_PATH, FEATURES_NPZ_PATH, STATUS_PATH):
                if p.exists():
                    p.unlink()
            status = self._compute_untrained_status()
            self._save_status(status)
            return status

    def predict_eggs(self, img_rgb: np.ndarray, eggs: list[EggObject]) -> list[EggObject]:
        """Run hybrid ML predictions on all eggs in a slide (if model is trained)."""
        if not eggs:
            return eggs
        with self._lock:
            pipeline = self._pipeline
            classes = list(self._classes)

        if pipeline is None or not classes:
            # Untrained fallback: use heuristic has_nucleus
            for egg in eggs:
                egg.ml_class = "oocyte_nucleus" if egg.has_nucleus else "oocyte_no_nucleus"
                egg.ml_confidence = None
                egg.ml_probs = {}
                egg.is_uncertain = False
            return eggs

        vecs = np.vstack([self.extract_hybrid_vector(img_rgb, egg) for egg in eggs]).astype(
            np.float32
        )
        probs = pipeline.predict_proba(vecs)

        for egg, p_row in zip(eggs, probs):
            prob_map = {str(c): round(float(p), 4) for c, p in zip(classes, p_row)}
            best_idx = int(np.argmax(p_row))
            best_cls = str(classes[best_idx])
            best_conf = float(p_row[best_idx])
            sorted_p = np.sort(p_row)[::-1]
            margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else 1.0

            egg.ml_class = best_cls  # type: ignore[assignment]
            egg.ml_confidence = round(best_conf, 4)
            egg.ml_probs = prob_map
            egg.has_nucleus = best_cls == "oocyte_nucleus"
            # Flag unlabeled uncertain eggs for active-learning review
            egg.is_uncertain = (egg.human_label is None) and (
                best_conf < 0.72 or margin < 0.25
            )
            # Keep tag helpful when unlabeled
            if egg.human_label is None and egg.tag in ("oocyte", "non-equatorial", "spermary"):
                if best_cls == "oocyte_nucleus":
                    egg.tag = "oocyte"
                elif best_cls == "oocyte_no_nucleus":
                    egg.tag = "non-equatorial"
                else:
                    egg.tag = "spermary"
        return eggs


ml_classifier = HybridEggClassifier()
