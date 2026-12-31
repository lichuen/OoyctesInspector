import React, { useEffect, useState } from 'react';
import {
  Brain,
  Check,
  FileText,
  Filter,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  Ruler,
  ScanLine,
  Settings2,
  SlidersHorizontal,
  Sparkles,
  Trash2,
} from 'lucide-react';
import type {
  CanvasTool,
  EggObject,
  MLClass,
  MLModelStatus,
  OogenesisAssessment,
  ProjectDetail,
  SegmentationSettings,
  SlideData,
  SlideMetadata,
  SystemStatus,
} from '../types';

interface InspectorPanelProps {
  project: ProjectDetail | null;
  slide: SlideData | null;
  systemStatus: SystemStatus | null;
  mlStatus: MLModelStatus | null;
  trainingML: boolean;
  selectedEggId: number | null;
  onSelectEgg: (id: number | null) => void;
  onActivateScaleTool: () => void;
  onAutoDetectScaleBar: () => void;
  detectingScaleBar: boolean;
  onOpenPresetsModal: () => void;
  onUpdateScale: (umPerPx: number, presetName: string, applyToAll: boolean) => void;
  onRunSegment: (settings: SegmentationSettings) => void;
  onApplyFilters: (filters: {
    min_diameter_um: number;
    max_diameter_um: number;
    exclude_border: boolean;
    require_nucleus: boolean;
    min_circularity: number;
  }) => void;
  onUpdateEgg: (
    eggId: number,
    patch: { included?: boolean; tag?: string; oogenesis_stage?: string; note?: string }
  ) => void;
  onResetEggAxes: (eggId: number) => void;
  onDeleteEgg: (eggId: number) => void;
  onLabelEgg: (eggId: number, label: MLClass) => void;
  onTrainML: (repredictProject: boolean) => void;
  onPredictSlideML: () => void;
  onResetML: () => void;
  onSaveMetadata: (metadata: SlideMetadata) => void;
  onReparseMetadata: () => void;
  onSaveAssessment: (assessment: OogenesisAssessment) => void;
  activeTool: CanvasTool;
}

const STAGES: Array<{ value: string; short: string }> = [
  { value: 'Stage I', short: 'I' },
  { value: 'Stage II', short: 'II' },
  { value: 'Stage III', short: 'III' },
  { value: 'Stage IV', short: 'IV' },
  { value: 'Stage V', short: 'V' },
  { value: 'Atretic', short: 'Atr' },
];

const ML_CLASS_LABELS: Record<MLClass, string> = {
  oocyte_nucleus: 'Nucleus',
  oocyte_no_nucleus: 'No-nuc',
  non_egg: 'Non-egg',
};

const OOGENESIS_STATUSES = ['Early', 'Vitellogenesis', 'Priming', 'Spawned', 'Atretic'];

const SPERMARY_STAGES: Array<{ value: string; desc: string }> = [
  {
    value: 'Stage I (Early)',
    desc: 'Small spermaries containing early spermatocytes.',
  },
  {
    value: 'Stage II (Maturing)',
    desc: 'Growing spermaries with secondary spermatocytes and early developing sperm.',
  },
  {
    value: 'Stage III (Late / Pre-spawning)',
    desc: 'Enlarged spermaries densely packed with spermatids and/or maturing sperm.',
  },
  {
    value: 'Stage IV (Mature / Spent)',
    desc: 'Mature, motile-ready sperm with tails (often with a central lumen or looser packing near release), followed by post-spawning/spent state.',
  },
];

const SPERMARY_STATUSES = ['None', 'Early', 'Maturing', 'Pre-spawning', 'Mature', 'Spent'];

export const InspectorPanel: React.FC<InspectorPanelProps> = ({
  project,
  slide,
  systemStatus,
  mlStatus,
  trainingML,
  selectedEggId,
  onSelectEgg,
  onActivateScaleTool,
  onAutoDetectScaleBar,
  detectingScaleBar,
  onOpenPresetsModal,
  onUpdateScale,
  onRunSegment,
  onApplyFilters,
  onUpdateEgg,
  onResetEggAxes,
  onDeleteEgg,
  onLabelEgg,
  onTrainML,
  onPredictSlideML,
  onResetML,
  onSaveMetadata,
  onReparseMetadata,
  onSaveAssessment,
}) => {
  const [tab, setTab] = useState<'setup' | 'eggs' | 'meta'>('setup');
  const [eggListFilter, setEggListFilter] = useState<'all' | 'included' | 'uncertain'>('all');

  // Scale state
  const [presetName, setPresetName] = useState('10x (0.415 µm/px)');
  const [scaleInput, setScaleInput] = useState('0.415');
  const [applyAll, setApplyAll] = useState(false);

  // Segmentation settings state (string drafts allow 0 and negative values cleanly)
  const [maxDim, setMaxDim] = useState(512);
  const [flowThreshStr, setFlowThreshStr] = useState('0.4');
  const [cellprobThreshStr, setCellprobThreshStr] = useState('0');

  // Filter state (string drafts allow clearing/editing freely)
  const [excludeBorder, setExcludeBorder] = useState(true);
  const [requireNucleus, setRequireNucleus] = useState(true);
  const [minDiamStr, setMinDiamStr] = useState('30');
  const [maxDiamStr, setMaxDiamStr] = useState('1000');
  const [minCircStr, setMinCircStr] = useState('0');

  // Selected egg note local draft (commit on blur/Enter to avoid per-keystroke API + Undo spam)
  const [eggNoteDraft, setEggNoteDraft] = useState('');

  // Metadata & Assessment local drafts
  const [metaDraft, setMetaDraft] = useState<SlideMetadata>({
    sampling_date: '',
    location: '',
    colony_code: '',
    slide_code: '',
    egg_code: '',
  });
  const [assessDraft, setAssessDraft] = useState<OogenesisAssessment>({
    oogenesis_status: '',
    atresia_level: '',
    spermary_stage: '',
    spermary_status: '',
    slide_quality: '',
    notes: '',
  });

  // 1. Sync scale fields independently
  useEffect(() => {
    if (!slide) return;
    setPresetName(slide.magnification_preset);
    setScaleInput(String(slide.scale_um_per_px));
  }, [slide?.slide_id, slide?.scale_um_per_px, slide?.magnification_preset]);

  // 2. Sync segmentation & filter settings independently (reverts cleanly on Undo/Redo)
  useEffect(() => {
    if (!slide) return;
    setMaxDim(slide.settings.max_dim);
    setFlowThreshStr(String(slide.settings.flow_threshold));
    setCellprobThreshStr(String(slide.settings.cellprob_threshold));
    setExcludeBorder(slide.settings.exclude_border);
    setRequireNucleus(slide.settings.require_nucleus ?? true);
    setMinDiamStr(String(slide.settings.min_diameter_um));
    setMaxDiamStr(String(slide.settings.max_diameter_um));
    setMinCircStr(String(slide.settings.min_circularity));
  }, [
    slide?.slide_id,
    slide?.settings.max_dim,
    slide?.settings.flow_threshold,
    slide?.settings.cellprob_threshold,
    slide?.settings.exclude_border,
    slide?.settings.require_nucleus,
    slide?.settings.min_diameter_um,
    slide?.settings.max_diameter_um,
    slide?.settings.min_circularity,
  ]);

  // 3. Sync metadata independently
  useEffect(() => {
    if (!slide) return;
    setMetaDraft(slide.metadata);
  }, [
    slide?.slide_id,
    slide?.metadata.sampling_date,
    slide?.metadata.location,
    slide?.metadata.colony_code,
    slide?.metadata.slide_code,
    slide?.metadata.egg_code,
  ]);

  // 4. Sync assessment independently (reverts cleanly on Undo/Redo)
  useEffect(() => {
    if (!slide) return;
    setAssessDraft(slide.assessment);
  }, [
    slide?.slide_id,
    slide?.assessment.oogenesis_status,
    slide?.assessment.atresia_level,
    slide?.assessment.spermary_stage,
    slide?.assessment.spermary_status,
    slide?.assessment.slide_quality,
    slide?.assessment.notes,
  ]);

  // 5. Sync selected egg note draft
  const selectedEggObj = slide?.eggs.find((e) => e.id === selectedEggId);
  useEffect(() => {
    setEggNoteDraft(selectedEggObj?.note ?? '');
  }, [slide?.slide_id, selectedEggObj?.id, selectedEggObj?.note]);

  const parseFinite = (raw: string, fallback: number, minVal?: number, maxVal?: number): number => {
    const parsed = Number(raw);
    if (raw.trim() === '' || !Number.isFinite(parsed)) return fallback;
    let v = parsed;
    if (minVal !== undefined) v = Math.max(minVal, v);
    if (maxVal !== undefined) v = Math.min(maxVal, v);
    return v;
  };

  const isMetaDirty = (draft: SlideMetadata, saved: SlideMetadata) =>
    draft.sampling_date !== saved.sampling_date ||
    draft.location !== saved.location ||
    draft.colony_code !== saved.colony_code ||
    draft.slide_code !== saved.slide_code ||
    draft.egg_code !== saved.egg_code;

  const isAssessDirty = (draft: OogenesisAssessment, saved: OogenesisAssessment) =>
    draft.oogenesis_status !== saved.oogenesis_status ||
    draft.atresia_level !== saved.atresia_level ||
    draft.spermary_stage !== saved.spermary_stage ||
    draft.spermary_status !== saved.spermary_status ||
    draft.slide_quality !== saved.slide_quality ||
    draft.notes !== saved.notes;

  useEffect(() => {
    if (selectedEggId !== null && tab === 'setup') {
      setTab('eggs');
    }
  }, [selectedEggId]);

  if (!slide || !project) {
    return (
      <aside className="sidebar-right">
        <div className="panel-header">
          <span className="panel-title">Inspector</span>
        </div>
        <div className="inspector-body" style={{ color: 'var(--text-muted)' }}>
          Select or upload a slide to parse filename metadata, run Cellpose-SAM, train the nucleus ML classifier, and grade oogenesis stages.
        </div>
      </aside>
    );
  }

  const includedEggs = slide.eggs.filter((e) => e.included);
  const uncertainEggs = slide.eggs.filter((e) => e.is_uncertain);
  const geomVals = includedEggs.map((e) => e.geom_mean_diameter_um);
  const meanGeom =
    geomVals.length > 0
      ? geomVals.reduce((a, b) => a + b, 0) / geomVals.length
      : null;
  const sdGeom =
    geomVals.length > 1 && meanGeom !== null
      ? Math.sqrt(
          geomVals.reduce((acc, v) => acc + (v - meanGeom) ** 2, 0) /
            (geomVals.length - 1)
        )
      : null;

  // Stage counts across included eggs
  const stageCounts: Record<string, number> = {};
  let totalGraded = 0;
  for (const e of includedEggs) {
    if (e.oogenesis_stage) {
      stageCounts[e.oogenesis_stage] = (stageCounts[e.oogenesis_stage] || 0) + 1;
      totalGraded += 1;
    }
  }
  const autoDominantStage =
    Object.entries(stageCounts).sort((a, b) => b[1] - a[1])[0]?.[0] ?? '';

  const filteredTableEggs = slide.eggs.filter((e) => {
    if (eggListFilter === 'included') return e.included;
    if (eggListFilter === 'uncertain') return e.is_uncertain;
    return true;
  });

  const selectedEgg: EggObject | undefined = slide.eggs.find(
    (e) => e.id === selectedEggId
  );
  const isBusy = slide.status === 'queued' || slide.status === 'running';

  const mlSamples = mlStatus?.total_samples ?? 0;
  const mlMinNeeded = mlStatus?.min_samples_needed ?? 12;
  const mlProgressPct = Math.min(100, Math.round((mlSamples / mlMinNeeded) * 100));

  return (
    <aside className="sidebar-right">
      <div className="tab-bar">
        <button
          className={`tab-btn ${tab === 'setup' ? 'active' : ''}`}
          onClick={() => setTab('setup')}
        >
          Segment & ML
        </button>
        <button
          className={`tab-btn ${tab === 'eggs' ? 'active' : ''}`}
          onClick={() => setTab('eggs')}
        >
          Eggs ({includedEggs.length})
        </button>
        <button
          className={`tab-btn ${tab === 'meta' ? 'active' : ''}`}
          onClick={() => setTab('meta')}
        >
          Meta & Notes
        </button>
      </div>

      <div className="inspector-body">
        {tab === 'setup' && (
          <>
            {/* Human-in-the-Loop Hybrid ML Classifier */}
            <div
              className="section"
              style={{
                background: 'var(--bg-subtle)',
                padding: 12,
                borderRadius: 8,
                border: '1px solid var(--border)',
              }}
            >
              <div className="section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <Brain size={15} color="var(--accent)" />
                  Nucleus ML (RF + CNN)
                </span>
                {mlStatus?.trained ? (
                  <span
                    className="tabular"
                    style={{ fontSize: '0.78rem', color: 'var(--accent)', fontWeight: 600 }}
                  >
                    {mlStatus.cv_accuracy !== null
                      ? `CV ${(mlStatus.cv_accuracy * 100).toFixed(1)}%`
                      : 'Trained'}
                  </span>
                ) : (
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    Heuristic fallback
                  </span>
                )}
              </div>

              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }} className="tabular">
                Labeled eggs (global): <strong>{mlSamples}</strong>
                {mlStatus && (
                  <>
                    {' '}
                    · Nuc {mlStatus.class_counts.oocyte_nucleus ?? 0} · No-nuc{' '}
                    {mlStatus.class_counts.oocyte_no_nucleus ?? 0} · Non-egg{' '}
                    {mlStatus.class_counts.non_egg ?? 0}
                  </>
                )}
              </div>

              {!mlStatus?.trained && (
                <div>
                  <div className="ml-progress-track">
                    <div
                      className="ml-progress-fill"
                      style={{ width: `${mlProgressPct}%` }}
                    />
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 4 }}>
                    Label at least {mlMinNeeded} eggs (≥2 classes) in the Eggs tab or press{' '}
                    <strong>N / X / S</strong> on selected eggs to train.
                  </div>
                </div>
              )}

              {mlStatus?.trained && mlStatus.cv_macro_f1 !== null && (
                <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }} className="tabular">
                  Macro F1: <strong>{mlStatus.cv_macro_f1.toFixed(2)}</strong> · Hybrid 34 H&E + MobileNetV3 features
                </div>
              )}

              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <button
                  className="btn btn-primary btn-sm"
                  style={{ flex: 1 }}
                  disabled={trainingML || mlSamples < mlMinNeeded}
                  onClick={() => onTrainML(false)}
                >
                  {trainingML ? (
                    <>
                      <Loader2 size={13} className="spin" />
                      Training...
                    </>
                  ) : (
                    <>
                      <Sparkles size={13} />
                      Retrain & re-predict
                    </>
                  )}
                </button>
                {mlStatus?.trained && (
                  <button
                    className="btn btn-sm"
                    disabled={trainingML}
                    onClick={onPredictSlideML}
                    title="Run current ML model on this slide"
                  >
                    Re-predict
                  </button>
                )}
                {mlSamples > 0 && (
                  <button
                    className="btn btn-sm"
                    title="Clear all saved ML training samples and model"
                    onClick={onResetML}
                  >
                    <RotateCcw size={12} />
                  </button>
                )}
              </div>
            </div>

            {/* Scale Calibration */}
            <div className="section">
              <div className="section-title">
                <span>Scale calibration</span>
                <button
                  className="btn btn-sm"
                  onClick={onOpenPresetsModal}
                  title="Edit & save Objective Stage-Micrometer presets"
                >
                  <Settings2 size={13} />
                  Presets
                </button>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                <button
                  className="btn btn-sm"
                  disabled={detectingScaleBar}
                  onClick={onAutoDetectScaleBar}
                  title="Auto-detect the printed horizontal scale bar on this slide"
                >
                  {detectingScaleBar ? (
                    <>
                      <Loader2 size={13} className="spin" />
                      Scanning...
                    </>
                  ) : (
                    <>
                      <ScanLine size={13} />
                      Auto bar
                    </>
                  )}
                </button>
                <button
                  className="btn btn-sm"
                  onClick={onActivateScaleTool}
                  title="Manually draw a line along the printed scale bar"
                >
                  <Ruler size={13} />
                  Draw bar
                </button>
              </div>

              <div className="field">
                <label className="label">Objective stage-micrometer preset</label>
                <select
                  className="select"
                  value={
                    project.presets.some((p) => p.name === presetName)
                      ? presetName
                      : 'Custom'
                  }
                  onChange={(e) => {
                    const val = e.target.value;
                    setPresetName(val);
                    const found = project.presets.find((p) => p.name === val);
                    if (found) {
                      setScaleInput(String(found.um_per_px));
                      onUpdateScale(found.um_per_px, found.name, applyAll);
                    }
                  }}
                >
                  {project.presets.map((p) => (
                    <option key={p.name} value={p.name}>
                      {p.name}
                    </option>
                  ))}
                  <option value="Custom">Custom calibration</option>
                </select>
              </div>

              <div className="field">
                <label className="label">Resolution (µm / pixel)</label>
                <div style={{ display: 'flex', gap: 6 }}>
                  <input
                    className="input tabular"
                    style={{ flex: 1 }}
                    type="number"
                    step="0.0001"
                    value={scaleInput}
                    onChange={(e) => {
                      setScaleInput(e.target.value);
                      setPresetName('Custom');
                    }}
                  />
                  <button
                    className="btn"
                    onClick={() => {
                      const v = parseFloat(scaleInput);
                      if (v > 0) onUpdateScale(v, presetName, applyAll);
                    }}
                  >
                    <Check size={14} />
                    Apply
                  </button>
                </div>
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={applyAll}
                  onChange={(e) => setApplyAll(e.target.checked)}
                />
                Apply scale to all slides in project
              </label>
            </div>

            {/* Cellpose-SAM Settings */}
            <div className="section">
              <div className="section-title">
                <span>
                  Cellpose-SAM
                  {systemStatus?.cellpose_version && (
                    <span
                      className="tabular"
                      style={{
                        fontSize: '0.74rem',
                        color: 'var(--text-muted)',
                        fontWeight: 500,
                        marginLeft: 6,
                      }}
                    >
                      v{systemStatus.cellpose_version}
                      {systemStatus.cellpose_model ? ` · ${systemStatus.cellpose_model}` : ''}
                    </span>
                  )}
                </span>
                <SlidersHorizontal size={14} color="var(--text-muted)" />
              </div>

              <div className="field">
                <label className="label">Inference resolution</label>
                <select
                  className="select"
                  value={maxDim}
                  onChange={(e) => setMaxDim(Number(e.target.value))}
                >
                  <option value={384}>384 px — Fast CPU (~25s)</option>
                  <option value={512}>512 px — Balanced CPU (~45s)</option>
                  <option value={768}>768 px — High detail (~90s CPU)</option>
                  <option value={1024}>1024 px — Very high (GPU recommended)</option>
                  <option value={4096}>Full native resolution</option>
                </select>
              </div>

              <div className="field-row">
                <div className="field">
                  <label className="label">Flow threshold</label>
                  <input
                    className="input tabular"
                    type="number"
                    step="0.05"
                    min="0"
                    max="3"
                    value={flowThreshStr}
                    onChange={(e) => setFlowThreshStr(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label className="label">Cellprob threshold</label>
                  <input
                    className="input tabular"
                    type="number"
                    step="0.5"
                    min="-6"
                    max="6"
                    value={cellprobThreshStr}
                    onChange={(e) => setCellprobThreshStr(e.target.value)}
                  />
                </div>
              </div>

              <button
                className="btn btn-primary"
                disabled={isBusy}
                onClick={() => {
                  const flowVal = parseFinite(flowThreshStr, 0.4, 0, 3);
                  const cpVal = parseFinite(cellprobThreshStr, 0.0, -6, 6);
                  const minD = parseFinite(minDiamStr, 30, 0);
                  const maxD = parseFinite(maxDiamStr, 1000, 0);
                  const minC = parseFinite(minCircStr, 0, 0, 1);
                  setFlowThreshStr(String(flowVal));
                  setCellprobThreshStr(String(cpVal));
                  onRunSegment({
                    max_dim: maxDim,
                    diameter: null,
                    flow_threshold: flowVal,
                    cellprob_threshold: cpVal,
                    min_diameter_um: minD,
                    max_diameter_um: maxD,
                    exclude_border: excludeBorder,
                    require_nucleus: requireNucleus,
                    min_circularity: minC,
                  });
                }}
              >
                {isBusy ? (
                  <>
                    <Loader2 size={15} className="spin" />
                    {slide.status === 'queued'
                      ? 'Queued for Cellpose-SAM...'
                      : 'Running Cellpose-SAM...'}
                  </>
                ) : (
                  <>
                    <Play size={15} />
                    {slide.eggs.length > 0 ? 'Re-run Cellpose-SAM' : 'Run Cellpose-SAM'}
                  </>
                )}
              </button>

              {slide.runtime_sec !== null && slide.status === 'done' && (
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }} className="tabular">
                  Last run: {slide.runtime_sec}s · {slide.eggs.length} objects ({includedEggs.length} included)
                </div>
              )}

              {slide.status === 'error' && slide.error_message && (
                <div
                  style={{
                    fontSize: '0.8rem',
                    color: 'var(--danger)',
                    background: 'var(--danger-soft)',
                    padding: '8px 10px',
                    borderRadius: 6,
                  }}
                >
                  {slide.error_message}
                </div>
              )}
            </div>

            {/* Post-segmentation Filters */}
            <div className="section">
              <div className="section-title">
                <span>Post-segmentation filters</span>
                <Filter size={14} color="var(--text-muted)" />
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={requireNucleus}
                  onChange={(e) => setRequireNucleus(e.target.checked)}
                />
                Only measure eggs with visible nucleus
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={excludeBorder}
                  onChange={(e) => setExcludeBorder(e.target.checked)}
                />
                Exclude eggs touching image border
              </label>

              <div className="field-row">
                <div className="field">
                  <label className="label">Min GMD (µm)</label>
                  <input
                    className="input tabular"
                    type="number"
                    min="0"
                    step="5"
                    value={minDiamStr}
                    onChange={(e) => setMinDiamStr(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label className="label">Max GMD (µm)</label>
                  <input
                    className="input tabular"
                    type="number"
                    min="0"
                    step="10"
                    value={maxDiamStr}
                    onChange={(e) => setMaxDiamStr(e.target.value)}
                  />
                </div>
              </div>

              <div className="field">
                <label className="label">Min circularity (0 – 1)</label>
                <input
                  className="input tabular"
                  type="number"
                  min="0"
                  max="1"
                  step="0.05"
                  value={minCircStr}
                  onChange={(e) => setMinCircStr(e.target.value)}
                />
              </div>

              <button
                className="btn"
                onClick={() => {
                  const minD = parseFinite(minDiamStr, 0, 0);
                  const maxD = parseFinite(maxDiamStr, 1000, 0);
                  const minC = parseFinite(minCircStr, 0, 0, 1);
                  setMinDiamStr(String(minD));
                  setMaxDiamStr(String(maxD));
                  setMinCircStr(String(minC));
                  onApplyFilters({
                    min_diameter_um: minD,
                    max_diameter_um: maxD,
                    exclude_border: excludeBorder,
                    require_nucleus: requireNucleus,
                    min_circularity: minC,
                  });
                }}
              >
                Apply filters
              </button>
            </div>
          </>
        )}

        {tab === 'eggs' && (
          <>
            {/* Summary stats */}
            <div className="stats-grid tabular">
              <div className="stat-box">
                <div className="stat-label">Included eggs</div>
                <div className="stat-value">
                  {includedEggs.length} / {slide.eggs.length}
                </div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Mean Feret GMD</div>
                <div className="stat-value" style={{ fontSize: '0.92rem' }}>
                  {meanGeom !== null
                    ? `${meanGeom.toFixed(4)}${sdGeom !== null ? ` ± ${sdGeom.toFixed(4)}` : ''} µm`
                    : '—'}
                </div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Dominant stage</div>
                <div className="stat-value">
                  {autoDominantStage || '—'}
                </div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Scale</div>
                <div className="stat-value">{slide.scale_um_per_px.toFixed(4)} µm/px</div>
              </div>
            </div>

            {/* Active-learning / list filter bar */}
            <div className="seg-group">
              <button
                className={`seg-btn ${eggListFilter === 'all' ? 'active' : ''}`}
                onClick={() => setEggListFilter('all')}
              >
                All ({slide.eggs.length})
              </button>
              <button
                className={`seg-btn ${eggListFilter === 'included' ? 'active' : ''}`}
                onClick={() => setEggListFilter('included')}
              >
                Included ({includedEggs.length})
              </button>
              <button
                className={`seg-btn ${eggListFilter === 'uncertain' ? 'active-warn' : ''}`}
                onClick={() => setEggListFilter('uncertain')}
              >
                Uncertain ({uncertainEggs.length})
              </button>
            </div>

            {/* Selected Egg Inspector */}
            {selectedEgg && (
              <div
                className="section"
                style={{
                  background: 'var(--bg-subtle)',
                  padding: 12,
                  borderRadius: 8,
                  border: '1px solid var(--border)',
                }}
              >
                <div className="section-title">
                  <span>
                    Egg #{selectedEgg.id}
                    {selectedEgg.axes_source === 'manual' && (
                      <span
                        style={{
                          fontSize: '0.72rem',
                          color: 'var(--accent)',
                          marginLeft: 6,
                          fontWeight: 500,
                        }}
                      >
                        (manual axes)
                      </span>
                    )}
                  </span>
                  <div style={{ display: 'flex', gap: 5 }}>
                    {selectedEgg.axes_source === 'manual' && (
                      <button
                        className="btn btn-sm"
                        title="Reset axes to auto Feret"
                        onClick={() => onResetEggAxes(selectedEgg.id)}
                      >
                        <RotateCcw size={12} />
                        Auto axes
                      </button>
                    )}
                    <button
                      className="btn btn-danger btn-sm btn-icon"
                      title="Delete egg permanently"
                      onClick={() => {
                        onDeleteEgg(selectedEgg.id);
                        onSelectEgg(null);
                      }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                </div>

                {/* Teach ML 3-class label bar */}
                <div className="field">
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                    }}
                  >
                    <label className="label">Nucleus class (teaches ML)</label>
                    <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }} className="tabular">
                      {selectedEgg.human_label
                        ? 'Human verified'
                        : selectedEgg.ml_confidence !== null && selectedEgg.ml_class
                          ? `ML: ${ML_CLASS_LABELS[selectedEgg.ml_class]} ${Math.round(
                              selectedEgg.ml_confidence * 100
                            )}%`
                          : selectedEgg.has_nucleus
                            ? 'Heuristic: Nucleus'
                            : 'Heuristic: No-nuc'}
                    </span>
                  </div>
                  <div className="seg-group">
                    <button
                      className={`seg-btn ${
                        (selectedEgg.human_label ??
                          (selectedEgg.included ? 'oocyte_nucleus' : null)) ===
                        'oocyte_nucleus'
                          ? 'active'
                          : ''
                      }`}
                      onClick={() => onLabelEgg(selectedEgg.id, 'oocyte_nucleus')}
                      title="Label as oocyte with visible nucleus (shortcut: N)"
                    >
                      Nucleus (N)
                    </button>
                    <button
                      className={`seg-btn ${
                        selectedEgg.human_label === 'oocyte_no_nucleus'
                          ? 'active-warn'
                          : ''
                      }`}
                      onClick={() => onLabelEgg(selectedEgg.id, 'oocyte_no_nucleus')}
                      title="Label as oocyte without visible nucleus (shortcut: X)"
                    >
                      No-nuc (X)
                    </button>
                    <button
                      className={`seg-btn ${
                        selectedEgg.human_label === 'non_egg' ? 'active-danger' : ''
                      }`}
                      onClick={() => onLabelEgg(selectedEgg.id, 'non_egg')}
                      title="Label as spermary / non-egg / debris (shortcut: S)"
                    >
                      Non-egg (S)
                    </button>
                  </div>
                </div>

                {/* Oogenesis stage grading bar */}
                <div className="field">
                  <label className="label">Oogenesis stage (keys 1–5, A)</label>
                  <div className="stage-group">
                    {STAGES.map((st) => {
                      const active = selectedEgg.oogenesis_stage === st.value;
                      return (
                        <button
                          key={st.value}
                          className={`seg-btn ${
                            active
                              ? st.value === 'Atretic'
                                ? 'active-danger'
                                : 'active'
                              : ''
                          }`}
                          onClick={() =>
                            onUpdateEgg(selectedEgg.id, {
                              oogenesis_stage: active ? '' : st.value,
                            })
                          }
                        >
                          {st.short}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Feret GMD metrics */}
                <div className="field-row tabular" style={{ fontSize: '0.78rem' }}>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Feret GMD: </span>
                    <strong>{selectedEgg.geom_mean_diameter_um.toFixed(4)} µm</strong>
                  </div>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Mean Ø: </span>
                    {selectedEgg.mean_diameter_um.toFixed(4)} µm
                  </div>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>D_max: </span>
                    {selectedEgg.major_axis_um.toFixed(4)} µm
                  </div>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>D_perp: </span>
                    {selectedEgg.minor_axis_um.toFixed(4)} µm
                  </div>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Area: </span>
                    {selectedEgg.area_um2.toFixed(4)} µm²
                  </div>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Circ: </span>
                    {selectedEgg.circularity.toFixed(4)}
                  </div>
                </div>

                <div className="field">
                  <label className="label">Egg note</label>
                  <input
                    className="input"
                    placeholder="Optional per-egg observation"
                    value={eggNoteDraft}
                    onChange={(e) => setEggNoteDraft(e.target.value)}
                    onBlur={() => {
                      if (eggNoteDraft !== selectedEgg.note) {
                        onUpdateEgg(selectedEgg.id, { note: eggNoteDraft });
                      }
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.currentTarget.blur();
                      }
                    }}
                  />
                </div>
              </div>
            )}

            {/* Table */}
            {filteredTableEggs.length === 0 ? (
              <div
                style={{
                  color: 'var(--text-muted)',
                  textAlign: 'center',
                  padding: '20px 0',
                }}
              >
                No eggs match this filter.
              </div>
            ) : (
              <table className="egg-table tabular">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>GMD (µm)</th>
                    <th>Stage</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredTableEggs.map((egg) => (
                    <tr
                      key={egg.id}
                      className={`${egg.id === selectedEggId ? 'selected' : ''} ${
                        !egg.included ? 'excluded' : ''
                      }`}
                      onClick={() => onSelectEgg(egg.id)}
                    >
                      <td>{egg.id}</td>
                      <td>
                        <strong>{egg.geom_mean_diameter_um.toFixed(4)}</strong>
                      </td>
                      <td>
                        {egg.oogenesis_stage
                          ? STAGES.find((s) => s.value === egg.oogenesis_stage)?.short ??
                            egg.oogenesis_stage
                          : '—'}
                      </td>
                      <td style={{ fontSize: '0.76rem' }}>
                        {egg.human_label
                          ? `✓ ${ML_CLASS_LABELS[egg.human_label]}`
                          : egg.is_uncertain
                            ? `? ${egg.ml_confidence ? Math.round(egg.ml_confidence * 100) + '%' : ''}`
                            : egg.included
                              ? 'Nuc'
                              : egg.excluded_reason ?? 'Excl'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </>
        )}

        {tab === 'meta' && (
          <>
            {/* Parsed Filename Metadata */}
            <div className="section">
              <div className="section-title">
                <span>Slide metadata</span>
                <button
                  className="btn btn-sm"
                  onClick={onReparseMetadata}
                  title="Re-parse fields from slide filename"
                >
                  <RefreshCw size={12} />
                  Re-parse
                </button>
              </div>
              <div
                style={{
                  fontSize: '0.76rem',
                  color: 'var(--text-muted)',
                  wordBreak: 'break-all',
                }}
              >
                File: {slide.filename}
              </div>

              <div className="field-row">
                <div className="field">
                  <label className="label">Date</label>
                  <input
                    className="input tabular"
                    placeholder="YYYY-MM-DD"
                    value={metaDraft.sampling_date}
                    onChange={(e) =>
                      setMetaDraft((m) => ({ ...m, sampling_date: e.target.value }))
                    }
                    onBlur={() => {
                      if (isMetaDirty(metaDraft, slide.metadata)) onSaveMetadata(metaDraft);
                    }}
                  />
                </div>
                <div className="field">
                  <label className="label">Location</label>
                  <input
                    className="input"
                    placeholder="e.g. WLT, OL"
                    value={metaDraft.location}
                    onChange={(e) =>
                      setMetaDraft((m) => ({ ...m, location: e.target.value }))
                    }
                    onBlur={() => {
                      if (isMetaDirty(metaDraft, slide.metadata)) onSaveMetadata(metaDraft);
                    }}
                  />
                </div>
              </div>

              <div className="field-row">
                <div className="field">
                  <label className="label">Colony code</label>
                  <input
                    className="input"
                    placeholder="e.g. LP48"
                    value={metaDraft.colony_code}
                    onChange={(e) =>
                      setMetaDraft((m) => ({ ...m, colony_code: e.target.value }))
                    }
                    onBlur={() => {
                      if (isMetaDirty(metaDraft, slide.metadata)) onSaveMetadata(metaDraft);
                    }}
                  />
                </div>
                <div className="field">
                  <label className="label">Slide code</label>
                  <input
                    className="input"
                    placeholder="e.g. 01C"
                    value={metaDraft.slide_code}
                    onChange={(e) =>
                      setMetaDraft((m) => ({ ...m, slide_code: e.target.value }))
                    }
                    onBlur={() => {
                      if (isMetaDirty(metaDraft, slide.metadata)) onSaveMetadata(metaDraft);
                    }}
                  />
                </div>
              </div>

              <div className="field">
                <label className="label">Egg code</label>
                <div style={{ display: 'flex', gap: 6 }}>
                  <input
                    className="input"
                    style={{ flex: 1 }}
                    placeholder="e.g. egg1"
                    value={metaDraft.egg_code}
                    onChange={(e) =>
                      setMetaDraft((m) => ({ ...m, egg_code: e.target.value }))
                    }
                    onBlur={() => {
                      if (isMetaDirty(metaDraft, slide.metadata)) onSaveMetadata(metaDraft);
                    }}
                  />
                  <button
                    className="btn"
                    onClick={() => {
                      if (isMetaDirty(metaDraft, slide.metadata)) onSaveMetadata(metaDraft);
                    }}
                  >
                    <Check size={14} />
                    Save
                  </button>
                </div>
              </div>
            </div>

            {/* Stage Distribution Summary */}
            <div className="section">
              <div className="section-title">
                <span>Oogenesis stage distribution</span>
                <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }} className="tabular">
                  {totalGraded} / {includedEggs.length} graded
                </span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }} className="tabular">
                {STAGES.map((st) => {
                  const cnt = stageCounts[st.value] || 0;
                  const pct = totalGraded > 0 ? Math.round((100 * cnt) / totalGraded) : 0;
                  return (
                    <div key={st.value} className="stage-bar-row">
                      <span>{st.value}</span>
                      <div className="stage-bar-track">
                        <div
                          className="stage-bar-fill"
                          style={{
                            width: `${pct}%`,
                            background:
                              st.value === 'Atretic' ? 'var(--danger)' : 'var(--accent)',
                          }}
                        />
                      </div>
                      <span style={{ textAlign: 'right', color: 'var(--text-secondary)' }}>
                        {cnt} ({pct}%)
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Gametogenesis Assessment (Oogenesis + Spermatogenesis) */}
            <div className="section">
              <div className="section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <FileText size={14} color="var(--accent)" />
                  Gametogenesis assessment
                </span>
              </div>

              {/* Subsection 1: Oogenesis */}
              <div
                style={{
                  background: 'var(--bg-subtle)',
                  padding: 10,
                  borderRadius: 6,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 8,
                }}
              >
                <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                  Oogenesis
                </div>
                <div className="field-row">
                  <div className="field">
                    <label className="label">Status</label>
                    <select
                      className="select"
                      value={assessDraft.oogenesis_status}
                      onChange={(e) => {
                        const next = { ...assessDraft, oogenesis_status: e.target.value };
                        setAssessDraft(next);
                        onSaveAssessment(next);
                      }}
                    >
                      <option value="">— Select —</option>
                      {OOGENESIS_STATUSES.map((st) => (
                        <option key={st} value={st}>
                          {st}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="field">
                    <label className="label">Atresia</label>
                    <select
                      className="select"
                      value={assessDraft.atresia_level}
                      onChange={(e) => {
                        const next = { ...assessDraft, atresia_level: e.target.value };
                        setAssessDraft(next);
                        onSaveAssessment(next);
                      }}
                    >
                      <option value="">— Select —</option>
                      <option value="None">None</option>
                      <option value="Mild">Mild</option>
                      <option value="Moderate">Moderate</option>
                      <option value="Extensive">Extensive</option>
                    </select>
                  </div>
                </div>
              </div>

              {/* Subsection 2: Spermatogenesis */}
              <div
                style={{
                  background: 'var(--bg-subtle)',
                  padding: 10,
                  borderRadius: 6,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 8,
                }}
              >
                <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                  Spermatogenesis
                </div>
                <div className="field">
                  <label className="label">Overall spermaries stage</label>
                  <select
                    className="select"
                    value={assessDraft.spermary_stage}
                    onChange={(e) => {
                      const next = { ...assessDraft, spermary_stage: e.target.value };
                      setAssessDraft(next);
                      onSaveAssessment(next);
                    }}
                  >
                    <option value="">— Select —</option>
                    <option value="None">None observed</option>
                    {SPERMARY_STAGES.map((st) => (
                      <option key={st.value} value={st.value}>
                        {st.value}
                      </option>
                    ))}
                  </select>
                  {assessDraft.spermary_stage &&
                    SPERMARY_STAGES.find((s) => s.value === assessDraft.spermary_stage) && (
                      <div
                        style={{
                          fontSize: '0.74rem',
                          color: 'var(--text-muted)',
                          lineHeight: 1.35,
                          marginTop: 2,
                        }}
                      >
                        {
                          SPERMARY_STAGES.find((s) => s.value === assessDraft.spermary_stage)
                            ?.desc
                        }
                      </div>
                    )}
                </div>

                <div className="field">
                  <label className="label">Spermatogenesis status</label>
                  <select
                    className="select"
                    value={assessDraft.spermary_status}
                    onChange={(e) => {
                      const next = { ...assessDraft, spermary_status: e.target.value };
                      setAssessDraft(next);
                      onSaveAssessment(next);
                    }}
                  >
                    <option value="">— Select —</option>
                    {SPERMARY_STATUSES.map((st) => (
                      <option key={st} value={st}>
                        {st}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="field">
                <label className="label">Slide / stain quality</label>
                <select
                  className="select"
                  value={assessDraft.slide_quality}
                  onChange={(e) => {
                    const next = { ...assessDraft, slide_quality: e.target.value };
                    setAssessDraft(next);
                    onSaveAssessment(next);
                  }}
                >
                  <option value="">— Select —</option>
                  <option value="Good">Good</option>
                  <option value="Fair">Fair</option>
                  <option value="Poor">Poor</option>
                </select>
              </div>

              <div className="field">
                <label className="label">Gametogenesis assessment notes</label>
                <textarea
                  className="textarea"
                  placeholder="Record yolk maturation, germinal vesicle migration, spermary packing/tails, mesentery condition, spawning readiness, or resorption observations..."
                  value={assessDraft.notes}
                  onChange={(e) =>
                    setAssessDraft((a) => ({ ...a, notes: e.target.value }))
                  }
                  onBlur={() => {
                    if (isAssessDirty(assessDraft, slide.assessment)) onSaveAssessment(assessDraft);
                  }}
                />
              </div>

              <button
                className="btn btn-primary"
                onClick={() => {
                  if (isAssessDirty(assessDraft, slide.assessment)) onSaveAssessment(assessDraft);
                }}
              >
                <Check size={14} />
                Save assessment notes
              </button>
            </div>
          </>
        )}
      </div>
    </aside>
  );
};
