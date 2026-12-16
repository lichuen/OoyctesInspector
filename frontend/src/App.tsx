import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Cpu,
  Download,
  FileSpreadsheet,
  FolderPlus,
  Image as ImageIcon,
  Microscope,
  PlayCircle,
  Trash2,
  Upload,
} from 'lucide-react';
import { api } from './api';
import { InspectorPanel } from './components/InspectorPanel';
import { SlideCanvas } from './components/SlideCanvas';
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
} from './types';

export default function App() {
  const [projects, setProjects] = useState<ProjectDetail[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectDetail | null>(null);
  const [activeSlide, setActiveSlide] = useState<SlideData | null>(null);
  const [selectedEggId, setSelectedEggId] = useState<number | null>(null);
  const [tool, setTool] = useState<CanvasTool>('select');
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [mlStatus, setMlStatus] = useState<MLModelStatus | null>(null);
  const [trainingML, setTrainingML] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [showNewProjModal, setShowNewProjModal] = useState(false);
  const [newProjName, setNewProjName] = useState('');
  const [uploading, setUploading] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const notify = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3400);
  }, []);

  const loadProjects = useCallback(async (selectId?: string) => {
    const list = await api.listProjects();
    setProjects(list);
    if (list.length === 0) {
      const created = await api.createProject('ASTG Oocyte Measurement');
      setProjects([created]);
      setActiveProject(created);
      setActiveSlide(null);
      return;
    }
    const target =
      (selectId ? list.find((p) => p.project_id === selectId) : null) ??
      list[0];
    setActiveProject(target);
  }, []);

  const refreshProject = useCallback(async (projectId: string) => {
    const detail = await api.getProject(projectId);
    setActiveProject(detail);
    setProjects((prev) =>
      prev.map((p) => (p.project_id === projectId ? detail : p))
    );
    return detail;
  }, []);

  const loadSlide = useCallback(async (projectId: string, slideId: string) => {
    const data = await api.getSlide(projectId, slideId);
    setActiveSlide(data);
    setSelectedEggId(null);
  }, []);

  useEffect(() => {
    loadProjects().catch((e) => notify(`Failed to connect: ${e.message}`));
    api.getStatus().then(setStatus).catch(() => {});
    api.getMLStatus().then(setMlStatus).catch(() => {});
  }, [loadProjects, notify]);

  useEffect(() => {
    if (!activeProject) return;
    if (activeProject.slides.length === 0) {
      setActiveSlide(null);
      return;
    }
    if (
      !activeSlide ||
      !activeProject.slides.some((s) => s.slide_id === activeSlide.slide_id)
    ) {
      loadSlide(activeProject.project_id, activeProject.slides[0].slide_id).catch(
        () => {}
      );
    }
  }, [activeProject?.project_id]);

  useEffect(() => {
    const hasBusy =
      activeProject?.slides.some(
        (s) => s.status === 'queued' || s.status === 'running'
      ) ||
      activeSlide?.status === 'queued' ||
      activeSlide?.status === 'running';

    if (!hasBusy) return;

    const timer = setInterval(async () => {
      try {
        const st = await api.getStatus();
        setStatus(st);
        if (activeProject) {
          await refreshProject(activeProject.project_id);
        }
        if (activeProject && activeSlide) {
          const updated = await api.getSlide(
            activeProject.project_id,
            activeSlide.slide_id
          );
          setActiveSlide(updated);
          if (updated.status === 'done' && activeSlide.status !== 'done') {
            notify(
              `Segmented ${updated.eggs.length} objects in ${updated.runtime_sec}s`
            );
          }
        }
      } catch {
        // ignore transient errors
      }
    }, 2000);

    return () => clearInterval(timer);
  }, [activeProject, activeSlide, refreshProject, notify]);

  const handleCreateProject = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newProjName.trim()) return;
    try {
      const created = await api.createProject(newProjName.trim());
      setNewProjName('');
      setShowNewProjModal(false);
      await loadProjects(created.project_id);
      setActiveSlide(null);
      notify(`Created project "${created.name}"`);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleUploadFiles = async (files: FileList | null) => {
    if (!files || files.length === 0 || !activeProject) return;
    setUploading(true);
    try {
      const created = await api.uploadSlides(activeProject.project_id, files);
      await refreshProject(activeProject.project_id);
      if (created.length > 0) {
        setActiveSlide(created[0]);
        setSelectedEggId(null);
      }
      notify(`Added ${created.length} slide${created.length > 1 ? 's' : ''} (metadata parsed)`);
    } catch (err) {
      notify(`Upload failed: ${(err as Error).message}`);
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleDeleteSlide = async (e: React.MouseEvent, slideId: string) => {
    e.stopPropagation();
    if (!activeProject) return;
    await api.deleteSlide(activeProject.project_id, slideId);
    const updated = await refreshProject(activeProject.project_id);
    if (activeSlide?.slide_id === slideId) {
      if (updated.slides.length > 0) {
        await loadSlide(activeProject.project_id, updated.slides[0].slide_id);
      } else {
        setActiveSlide(null);
      }
    }
  };

  const handleRunSegment = async (settings: SegmentationSettings) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.segmentSlide(
        activeProject.project_id,
        activeSlide.slide_id,
        settings
      );
      setActiveSlide(updated);
      await refreshProject(activeProject.project_id);
      notify('Queued slide for Cellpose-SAM');
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleBatchRun = async () => {
    if (!activeProject) return;
    try {
      const detail = await api.batchSegment(
        activeProject.project_id,
        activeSlide?.settings
      );
      setActiveProject(detail);
      if (activeSlide) {
        const s = await api.getSlide(activeProject.project_id, activeSlide.slide_id);
        setActiveSlide(s);
      }
      notify('Queued pending slides for batch Cellpose-SAM');
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleUpdateScale = async (
    umPerPx: number,
    presetName: string,
    applyToAll: boolean
  ) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.updateScale(
        activeProject.project_id,
        activeSlide.slide_id,
        umPerPx,
        presetName,
        applyToAll
      );
      setActiveSlide(updated);
      await refreshProject(activeProject.project_id);
      notify(
        `Scale set to ${umPerPx.toFixed(4)} µm/px${applyToAll ? ' (all slides)' : ''}`
      );
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleCalibrateScale = (
    pixelLength: number,
    knownUm: number,
    applyToAll: boolean
  ) => {
    const umPerPx = Number((knownUm / pixelLength).toFixed(5));
    handleUpdateScale(umPerPx, `Calibrated (${umPerPx.toFixed(3)} µm/px)`, applyToAll);
  };

  const handleToggleExclude = async (egg: EggObject, permanentDelete: boolean) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = permanentDelete
        ? await api.deleteEgg(activeProject.project_id, activeSlide.slide_id, egg.id)
        : await api.updateEgg(activeProject.project_id, activeSlide.slide_id, egg.id, {
            included: !egg.included,
            excluded_reason: !egg.included ? undefined : 'manual',
          });
      setActiveSlide(updated);
      await refreshProject(activeProject.project_id);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleMergeEggs = async (eggIds: number[]) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.mergeEggs(
        activeProject.project_id,
        activeSlide.slide_id,
        eggIds
      );
      setActiveSlide(updated);
      await refreshProject(activeProject.project_id);
      notify(`Merged ${eggIds.length} masks`);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleSplitEgg = async (eggId: number, line: [number, number][]) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.splitEgg(
        activeProject.project_id,
        activeSlide.slide_id,
        eggId,
        line
      );
      setActiveSlide(updated);
      await refreshProject(activeProject.project_id);
      notify(`Split egg #${eggId}`);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleAddEgg = async (polygon: [number, number][]) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.addEgg(
        activeProject.project_id,
        activeSlide.slide_id,
        polygon
      );
      setActiveSlide(updated);
      const newest = updated.eggs[updated.eggs.length - 1];
      if (newest) setSelectedEggId(newest.id);
      await refreshProject(activeProject.project_id);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleUpdateEgg = async (
    eggId: number,
    patch: { included?: boolean; tag?: string; oogenesis_stage?: string; note?: string }
  ) => {
    if (!activeProject || !activeSlide) return;
    const updated = await api.updateEgg(
      activeProject.project_id,
      activeSlide.slide_id,
      eggId,
      patch
    );
    setActiveSlide(updated);
    await refreshProject(activeProject.project_id);
  };

  const handleUpdateEggAxes = async (
    eggId: number,
    majorLine: [number, number][],
    minorLine: [number, number][]
  ) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.updateEggAxes(
        activeProject.project_id,
        activeSlide.slide_id,
        eggId,
        majorLine,
        minorLine
      );
      setActiveSlide(updated);
      await refreshProject(activeProject.project_id);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleResetEggAxes = async (eggId: number) => {
    if (!activeProject || !activeSlide) return;
    const updated = await api.resetEggAxes(
      activeProject.project_id,
      activeSlide.slide_id,
      eggId
    );
    setActiveSlide(updated);
    await refreshProject(activeProject.project_id);
    notify(`Reset egg #${eggId} to auto Feret axes`);
  };

  const handleDeleteEgg = async (eggId: number) => {
    if (!activeProject || !activeSlide) return;
    const updated = await api.deleteEgg(
      activeProject.project_id,
      activeSlide.slide_id,
      eggId
    );
    setActiveSlide(updated);
    await refreshProject(activeProject.project_id);
  };

  const handleApplyFilters = async (filters: {
    min_diameter_um: number;
    max_diameter_um: number;
    exclude_border: boolean;
    require_nucleus: boolean;
    min_circularity: number;
  }) => {
    if (!activeProject || !activeSlide) return;
    const updated = await api.applyFilters(
      activeProject.project_id,
      activeSlide.slide_id,
      filters
    );
    setActiveSlide(updated);
    await refreshProject(activeProject.project_id);
    notify('Filters applied');
  };

  // Human-in-the-loop ML actions
  const handleLabelEgg = async (eggId: number, label: MLClass) => {
    if (!activeProject || !activeSlide) return;
    try {
      const res = await api.labelEgg(
        activeProject.project_id,
        activeSlide.slide_id,
        eggId,
        label
      );
      setActiveSlide(res.slide);
      setMlStatus(res.ml_status);
      await refreshProject(activeProject.project_id);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleTrainML = async (repredictProject: boolean) => {
    setTrainingML(true);
    try {
      const res = await api.trainML(
        activeProject?.project_id,
        activeSlide?.slide_id,
        repredictProject
      );
      setMlStatus(res.ml_status);
      if (res.slide) setActiveSlide(res.slide);
      if (activeProject) await refreshProject(activeProject.project_id);
      const acc =
        res.ml_status.cv_accuracy !== null
          ? ` (CV ${(res.ml_status.cv_accuracy * 100).toFixed(1)}%)`
          : '';
      notify(`ML model retrained on ${res.ml_status.total_samples} eggs${acc}`);
    } catch (err) {
      notify((err as Error).message);
    } finally {
      setTrainingML(false);
    }
  };

  const handlePredictSlideML = async () => {
    if (!activeProject || !activeSlide) return;
    setTrainingML(true);
    try {
      const updated = await api.predictSlideML(
        activeProject.project_id,
        activeSlide.slide_id
      );
      setActiveSlide(updated);
      await refreshProject(activeProject.project_id);
      notify('Updated slide predictions from ML model');
    } catch (err) {
      notify((err as Error).message);
    } finally {
      setTrainingML(false);
    }
  };

  const handleResetML = async () => {
    if (!window.confirm('Clear all saved ML training labels and reset the classifier?')) {
      return;
    }
    const st = await api.resetML();
    setMlStatus(st);
    notify('ML model reset');
  };

  // Metadata & Assessment actions
  const handleSaveMetadata = async (metadata: SlideMetadata) => {
    if (!activeProject || !activeSlide) return;
    const updated = await api.updateMetadata(
      activeProject.project_id,
      activeSlide.slide_id,
      metadata
    );
    setActiveSlide(updated);
    await refreshProject(activeProject.project_id);
  };

  const handleReparseMetadata = async () => {
    if (!activeProject || !activeSlide) return;
    const updated = await api.reparseMetadata(
      activeProject.project_id,
      activeSlide.slide_id
    );
    setActiveSlide(updated);
    await refreshProject(activeProject.project_id);
    notify('Re-parsed metadata from filename');
  };

  const handleSaveAssessment = async (assessment: OogenesisAssessment) => {
    if (!activeProject || !activeSlide) return;
    const updated = await api.updateAssessment(
      activeProject.project_id,
      activeSlide.slide_id,
      assessment
    );
    setActiveSlide(updated);
    await refreshProject(activeProject.project_id);
  };

  const pendingCount =
    activeProject?.slides.filter((s) => s.status === 'pending').length ?? 0;

  return (
    <div className="app-shell">
      {/* Top Bar */}
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand">
            <div className="brand-mark">
              <Microscope size={15} />
            </div>
            OocyteLab
          </div>

          <select
            className="select"
            style={{ minWidth: 210 }}
            value={activeProject?.project_id ?? ''}
            onChange={(e) => {
              const p = projects.find((item) => item.project_id === e.target.value);
              if (p) setActiveProject(p);
            }}
          >
            {projects.map((p) => (
              <option key={p.project_id} value={p.project_id}>
                {p.name} ({p.slides.length} slides)
              </option>
            ))}
          </select>

          <button
            className="btn btn-sm"
            onClick={() => setShowNewProjModal(true)}
            title="Create new project"
          >
            <FolderPlus size={14} />
            New project
          </button>
        </div>

        <div className="topbar-right">
          {status && (
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                fontSize: '0.8rem',
                color: 'var(--text-muted)',
                marginRight: 4,
              }}
            >
              <Cpu size={14} />
              {status.cuda_available ? `GPU (${status.gpu_name})` : 'CPU mode'}
              {status.active_job ? ' · Segmenting...' : ''}
            </span>
          )}

          {pendingCount > 0 && (
            <button className="btn btn-sm" onClick={handleBatchRun}>
              <PlayCircle size={14} />
              Run {pendingCount} pending
            </button>
          )}

          {activeProject && (
            <>
              <a
                className="btn btn-sm"
                href={api.exportCsvUrl(activeProject.project_id)}
                download
              >
                <Download size={14} />
                CSV
              </a>
              <a
                className="btn btn-sm"
                href={api.exportExcelUrl(activeProject.project_id)}
                download
              >
                <FileSpreadsheet size={14} />
                Excel
              </a>
            </>
          )}

          {activeProject && activeSlide && (
            <a
              className="btn btn-sm"
              href={api.exportOverlayUrl(
                activeProject.project_id,
                activeSlide.slide_id
              )}
              download
            >
              <ImageIcon size={14} />
              Overlay PNG
            </a>
          )}
        </div>
      </header>

      {/* Main 3-Pane Workbench */}
      <div className="workbench">
        {/* Left Sidebar: Slides */}
        <aside className="sidebar-left">
          <div className="panel-header">
            <span className="panel-title">Slides</span>
            <button
              className="btn btn-primary btn-sm"
              disabled={uploading || !activeProject}
              onClick={() => fileInputRef.current?.click()}
            >
              <Upload size={13} />
              {uploading ? 'Adding...' : 'Add slides'}
            </button>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".tif,.tiff,.png,.jpg,.jpeg"
              style={{ display: 'none' }}
              onChange={(e) => handleUploadFiles(e.target.files)}
            />
          </div>

          <div className="slide-list">
            {activeProject?.slides.length === 0 && (
              <div
                style={{
                  padding: '24px 12px',
                  textAlign: 'center',
                  color: 'var(--text-muted)',
                  fontSize: '0.8125rem',
                }}
              >
                No slides yet. Click <strong>Add slides</strong> to load JPG, PNG, or TIFF images.
              </div>
            )}

            {activeProject?.slides.map((s) => {
              const metaSummary = [s.metadata.colony_code, s.metadata.slide_code]
                .filter(Boolean)
                .join(' · ');
              return (
                <div
                  key={s.slide_id}
                  role="button"
                  tabIndex={0}
                  className={`slide-card ${
                    activeSlide?.slide_id === s.slide_id ? 'active' : ''
                  }`}
                  onClick={() => loadSlide(activeProject.project_id, s.slide_id)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter')
                      loadSlide(activeProject.project_id, s.slide_id);
                  }}
                >
                  <img
                    className="slide-thumb"
                    src={api.slideThumbUrl(activeProject.project_id, s.slide_id)}
                    alt={s.filename}
                  />
                  <div className="slide-info">
                    <div className="slide-name" title={s.filename}>
                      {metaSummary || s.filename}
                    </div>
                    <div className="slide-meta tabular">
                      <span className={`status-dot ${s.status}`} />
                      {s.status === 'done' ? (
                        <span>
                          {s.included_eggs} eggs
                          {s.mean_geom_diameter_um !== null
                            ? ` · ${s.mean_geom_diameter_um.toFixed(0)} µm`
                            : ''}
                          {s.dominant_stage ? ` · ${s.dominant_stage.replace('Stage ', 'S')}` : ''}
                        </span>
                      ) : (
                        <span>{s.status}</span>
                      )}
                    </div>
                  </div>
                  <button
                    className="btn btn-icon"
                    style={{ border: 'none', background: 'transparent' }}
                    title="Remove slide"
                    onClick={(e) => handleDeleteSlide(e, s.slide_id)}
                  >
                    <Trash2 size={13} color="var(--text-muted)" />
                  </button>
                </div>
              );
            })}
          </div>
        </aside>

        {/* Center Canvas */}
        <SlideCanvas
          imageUrl={
            activeProject && activeSlide
              ? api.slideImageUrl(activeProject.project_id, activeSlide.slide_id)
              : null
          }
          slide={activeSlide}
          tool={tool}
          onToolChange={setTool}
          selectedEggId={selectedEggId}
          onSelectEgg={setSelectedEggId}
          onToggleExclude={handleToggleExclude}
          onMergeEggs={handleMergeEggs}
          onSplitEgg={handleSplitEgg}
          onAddEgg={handleAddEgg}
          onCalibrateScale={handleCalibrateScale}
          onUpdateEggAxes={handleUpdateEggAxes}
          onQuickStage={(eggId, stage) =>
            handleUpdateEgg(eggId, { oogenesis_stage: stage })
          }
          onQuickLabel={handleLabelEgg}
        />

        {/* Right Inspector */}
        <InspectorPanel
          project={activeProject}
          slide={activeSlide}
          mlStatus={mlStatus}
          trainingML={trainingML}
          selectedEggId={selectedEggId}
          onSelectEgg={setSelectedEggId}
          onActivateScaleTool={() => setTool('scale_bar')}
          onUpdateScale={handleUpdateScale}
          onRunSegment={handleRunSegment}
          onApplyFilters={handleApplyFilters}
          onUpdateEgg={handleUpdateEgg}
          onResetEggAxes={handleResetEggAxes}
          onDeleteEgg={handleDeleteEgg}
          onLabelEgg={handleLabelEgg}
          onTrainML={handleTrainML}
          onPredictSlideML={handlePredictSlideML}
          onResetML={handleResetML}
          onSaveMetadata={handleSaveMetadata}
          onReparseMetadata={handleReparseMetadata}
          onSaveAssessment={handleSaveAssessment}
          activeTool={tool}
        />
      </div>

      {/* New Project Modal */}
      {showNewProjModal && (
        <div
          className="modal-backdrop"
          onClick={() => setShowNewProjModal(false)}
        >
          <form
            className="modal-card"
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleCreateProject}
          >
            <div className="panel-title">Create new project</div>
            <div className="field">
              <label className="label">Project name</label>
              <input
                className="input"
                autoFocus
                placeholder="e.g. 2023 WLT Coral Oocytes"
                value={newProjName}
                onChange={(e) => setNewProjName(e.target.value)}
              />
            </div>
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              <button
                type="button"
                className="btn"
                onClick={() => setShowNewProjModal(false)}
              >
                Cancel
              </button>
              <button type="submit" className="btn btn-primary">
                Create
              </button>
            </div>
          </form>
        </div>
      )}

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
