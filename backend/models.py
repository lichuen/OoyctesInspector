from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

MLClass = Literal["oocyte_nucleus", "oocyte_no_nucleus", "non_egg"]
OogenesisStage = Literal[
    "",
    "Stage I",
    "Stage II",
    "Stage III",
    "Stage IV",
    "Stage V",
    "Atretic",
]


class ScalePreset(BaseModel):
    name: str
    um_per_px: float


class SlideMetadata(BaseModel):
    sampling_date: str = ""
    location: str = ""
    colony_code: str = ""
    slide_code: str = ""
    egg_code: str = ""


class OogenesisAssessment(BaseModel):
    oogenesis_status: str = ""  # Early, Vitellogenesis, Priming, Spawned, Atretic
    atresia_level: str = ""  # None, Mild, Moderate, Extensive
    spermary_stage: str = ""  # None, Stage I (Early), Stage II (Maturing), Stage III (Late / Pre-spawning), Stage IV (Mature / Spent)
    spermary_status: str = ""  # None, Early, Maturing, Pre-spawning, Mature, Spent
    slide_quality: str = ""  # Good, Fair, Poor
    notes: str = ""


class SegmentationSettings(BaseModel):
    max_dim: int = Field(default=512, ge=256, le=4096)
    diameter: Optional[float] = Field(default=None)
    flow_threshold: float = Field(default=0.4, ge=0.0, le=3.0)
    cellprob_threshold: float = Field(default=0.0, ge=-6.0, le=6.0)
    min_diameter_um: float = Field(default=30.0, ge=0.0)
    max_diameter_um: float = Field(default=1000.0, ge=0.0)
    exclude_border: bool = Field(default=True)
    require_nucleus: bool = Field(default=True)
    min_circularity: float = Field(default=0.0, ge=0.0, le=1.0)


class EggObject(BaseModel):
    id: int
    polygon: list[list[float]]  # [[x, y], ...] in native image pixels
    included: bool = True
    excluded_reason: Optional[str] = None
    tag: str = "oocyte"
    oogenesis_stage: str = ""
    note: str = ""
    source: Literal["cellpose-sam", "manual", "merged", "split"] = "cellpose-sam"
    axes_source: Literal["auto", "manual"] = "auto"
    touches_border: bool = False
    has_nucleus: bool = False
    nucleus_polygon: list[list[float]] = Field(default_factory=list)
    # Human-in-the-loop ML fields
    ml_class: Optional[MLClass] = None
    ml_confidence: Optional[float] = None
    ml_probs: dict[str, float] = Field(default_factory=dict)
    human_label: Optional[MLClass] = None
    is_uncertain: bool = False
    # Morphometrics (Feret-based publication GMD)
    centroid: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    area_px: float = 0.0
    area_um2: float = 0.0
    perimeter_px: float = 0.0
    major_axis_px: float = 0.0
    minor_axis_px: float = 0.0
    major_axis_um: float = 0.0
    minor_axis_um: float = 0.0
    mean_diameter_um: float = 0.0
    geom_mean_diameter_um: float = 0.0
    equiv_diameter_um: float = 0.0
    circularity: float = 0.0
    aspect_ratio: float = 1.0
    major_line: list[list[float]] = Field(default_factory=list)
    minor_line: list[list[float]] = Field(default_factory=list)


class SlideData(BaseModel):
    slide_id: str
    filename: str
    width: int
    height: int
    scale_um_per_px: float = 0.415
    magnification_preset: str = "10x (0.415 µm/px)"
    status: Literal["pending", "queued", "running", "done", "error"] = "pending"
    error_message: Optional[str] = None
    runtime_sec: Optional[float] = None
    metadata: SlideMetadata = Field(default_factory=SlideMetadata)
    assessment: OogenesisAssessment = Field(default_factory=OogenesisAssessment)
    settings: SegmentationSettings = Field(default_factory=SegmentationSettings)
    eggs: list[EggObject] = Field(default_factory=list)


class SlideSummary(BaseModel):
    slide_id: str
    filename: str
    width: int
    height: int
    status: str
    scale_um_per_px: float
    magnification_preset: str
    total_eggs: int
    included_eggs: int
    uncertain_eggs: int = 0
    mean_geom_diameter_um: Optional[float] = None
    dominant_stage: str = ""
    metadata: SlideMetadata = Field(default_factory=SlideMetadata)


class ProjectMeta(BaseModel):
    project_id: str
    name: str
    created_at: str
    updated_at: str
    default_scale_um_per_px: float = 0.415
    default_magnification_preset: str = "10x (0.415 µm/px)"
    presets: list[ScalePreset] = Field(
        default_factory=lambda: [
            ScalePreset(name="4x (1.038 µm/px)", um_per_px=1.038),
            ScalePreset(name="10x (0.415 µm/px)", um_per_px=0.415),
            ScalePreset(name="20x (0.208 µm/px)", um_per_px=0.208),
            ScalePreset(name="40x (0.104 µm/px)", um_per_px=0.104),
        ]
    )
    slide_order: list[str] = Field(default_factory=list)


class ProjectDetail(ProjectMeta):
    slides: list[SlideSummary] = Field(default_factory=list)


class MLModelStatus(BaseModel):
    trained: bool = False
    total_samples: int = 0
    class_counts: dict[str, int] = Field(default_factory=dict)
    cv_accuracy: Optional[float] = None
    cv_macro_f1: Optional[float] = None
    last_trained_at: Optional[str] = None
    feature_dim: int = 0
    min_samples_needed: int = 12
    cnn_backbone: str = "mobilenet_v3_small"


class CreateProjectRequest(BaseModel):
    name: str


class UpdateScaleRequest(BaseModel):
    scale_um_per_px: float = Field(gt=0)
    magnification_preset: str = "Custom"
    apply_to_all: bool = False


class AddEggRequest(BaseModel):
    polygon: list[list[float]]
    tag: str = "oocyte"


class UpdateEggRequest(BaseModel):
    included: Optional[bool] = None
    excluded_reason: Optional[str] = None
    tag: Optional[str] = None
    oogenesis_stage: Optional[str] = None
    note: Optional[str] = None
    polygon: Optional[list[list[float]]] = None
    human_label: Optional[MLClass] = None


class UpdateEggAxesRequest(BaseModel):
    major_line: list[list[float]] = Field(min_length=2, max_length=2)
    minor_line: list[list[float]] = Field(min_length=2, max_length=2)


class MergeEggsRequest(BaseModel):
    egg_ids: list[int] = Field(min_length=2)


class SplitEggRequest(BaseModel):
    egg_id: int
    line: list[list[float]] = Field(min_length=2)


class ApplyFiltersRequest(BaseModel):
    min_diameter_um: float = 0.0
    max_diameter_um: float = 10000.0
    exclude_border: bool = True
    require_nucleus: bool = True
    min_circularity: float = 0.0


class BatchRunRequest(BaseModel):
    slide_ids: Optional[list[str]] = None
    settings: Optional[SegmentationSettings] = None
