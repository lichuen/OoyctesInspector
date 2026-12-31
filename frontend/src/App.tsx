import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Cpu,
  Download,
  FileSpreadsheet,
  FolderInput,
  FolderOpen,
  FolderPlus,
  Image as ImageIcon,
  Microscope,
  PlayCircle,
  Square,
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
  ScalePreset,
  SegmentationSettings,
  SlideData,
  SlideMetadata,
  SystemStatus,
} from './types';

const IMAGE_EXT_RE = /\.(tif|tiff|png|jpg|jpeg)$/i;
const UPLOAD_CHUNK_SIZE = 5;

function formatEta(sec: number | null | undefined): string {
  if (!sec || sec <= 0) return '';
  if (sec < 60) return `~${Math.round(sec)}s left`;
  const mins = Math.ceil(sec / 60);
  return `~${mins}m left`;
}

export default function App() {
  const [projects, setProjects] = useState<ProjectDetail[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectDetail | null>(null);
  const [activeSlide, setActiveSlide] = useState<SlideData | null>(null);
  const [undoStack, setUndoStack] = useState<SlideData[]>([]);
  const [redoStack, setRedoStack] = useState<SlideData[]>([]);
  const [selectedEggId, setSelectedEggId] = useState<number | null>(null);
  const [tool, setTool] = useState<CanvasTool>('select');
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [mlStatus, setMlStatus] = useState<MLModelStatus | null>(null);
  const [trainingML, setTrainingML] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [showNewProjModal, setShowNewProjModal] = useState(false);
  const [newProjName, setNewProjName] = useState('');

  // Batch upload & folder import state
  const [autoSegmentOnUpload, setAutoSegmentOnUpload] = useState(true);
  const [uploadProgress, setUploadProgress] = useState<{ done: number; total: number } | null>(
    null
  );
  const [isDragOver, setIsDragOver] = useState(false);
  const [showImportFolderModal, setShowImportFolderModal] = useState(false);
  const [folderPathInput, setFolderPathInput] = useState('');
  const [folderRecursive, setFolderRecursive] = useState(false);
  const [importingFolder, setImportingFolder] = useState(false);

  // Objective Stage-Micrometer Presets & Auto Scale-Bar state
  const [showPresetsModal, setShowPresetsModal] = useState(false);
  const [presetsDraft, setPresetsDraft] = useState<ScalePreset[]>([]);
  const [calcName, setCalcName] = useState('10x Objective');
  const [calcUm, setCalcUm] = useState('100');
  const [calcPx, setCalcPx] = useState('');
  const [savingPresets, setSavingPresets] = useState(false);
  const [detectingScaleBar, setDetectingScaleBar] = useState(false);
  const [detectedScaleBar, setDetectedScaleBar] = useState<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    seq: number;
  } | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const activeSlideRef = useRef<SlideData | null>(null);
  const slideReqSeqRef = useRef(0);
  const undoBusyRef = useRef(false);

  useEffect(() => {
    activeSlideRef.current = activeSlide;
  }, [activeSlide]);

  const anyModalOpen = showNewProjModal || showImportFolderModal || showPresetsModal;

  const notify = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3600);
  }, []);

  const selectActiveSlide = useCallback((next: SlideData | null) => {
    slideReqSeqRef.current += 1;
    activeSlideRef.current = next;
    setActiveSlide(next);
    setUndoStack([]);
    setRedoStack([]);
    setSelectedEggId(null);
    setDetectedScaleBar(null);
  }, []);

  const loadProjects = useCallback(async (selectId?: string) => {
    const list = await api.listProjects();
    setProjects(list);
    if (list.length === 0) {
      const created = await api.createProject('ASTG Oocyte Measurement');
      setProjects([created]);
      setActiveProject(created);
      selectActiveSlide(null);
      return;
    }
    const target =
      (selectId ? list.find((p) => p.project_id === selectId) : null) ??
      list[0];
    setActiveProject(target);
  }, [selectActiveSlide]);

  const refreshProject = useCallback(async (projectId: string) => {
    const detail = await api.getProject(projectId);
    setActiveProject((cur) => (cur?.project_id === projectId || !cur ? detail : cur));
    setProjects((prev) =>
      prev.map((p) => (p.project_id === projectId ? detail : p))
    );
    return detail;
  }, []);

  const loadSlide = useCallback(async (projectId: string, slideId: string) => {
    const reqSeq = ++slideReqSeqRef.current;
    try {
      const data = await api.getSlide(projectId, slideId);
      if (slideReqSeqRef.current !== reqSeq) return;
      activeSlideRef.current = data;
      setActiveSlide(data);
      setUndoStack([]);
      setRedoStack([]);
      setSelectedEggId(null);
      setDetectedScaleBar(null);
    } catch (err) {
      if (slideReqSeqRef.current === reqSeq) {
        notify(`Failed to load slide: ${(err as Error).message}`);
      }
    }
  }, [notify]);

  const commitSlideChange = useCallback((nextSlide: SlideData) => {
    const prev = activeSlideRef.current;
    if (prev && prev.slide_id === nextSlide.slide_id) {
      const snap = structuredClone(prev);
      setUndoStack((stack) => [...stack.slice(-39), snap]);
      setRedoStack([]);
    }
    activeSlideRef.current = nextSlide;
    setActiveSlide(nextSlide);
    setSelectedEggId((curId) =>
      curId !== null && nextSlide.eggs.some((e) => e.id === curId) ? curId : null
    );
  }, []);

  const handleUndo = useCallback(async () => {
    if (undoBusyRef.current || !activeProject || !activeSlide || undoStack.length === 0) return;
    const prevSnapshot = undoStack[undoStack.length - 1];
    if (prevSnapshot.slide_id !== activeSlide.slide_id) return;

    undoBusyRef.current = true;
    const prevUndo = undoStack;
    const prevRedo = redoStack;
    const currentSnapshot = structuredClone(activeSlide);
    const targetSlideId = activeSlide.slide_id;
    const targetProjectId = activeProject.project_id;

    setUndoStack((stack) => stack.slice(0, -1));
    setRedoStack((stack) => [...stack.slice(-39), currentSnapshot]);
    activeSlideRef.current = prevSnapshot;
    setActiveSlide(prevSnapshot);
    setSelectedEggId((curId) =>
      curId !== null && prevSnapshot.eggs.some((e) => e.id === curId) ? curId : null
    );

    try {
      const restored = await api.restoreSlide(
        targetProjectId,
        targetSlideId,
        prevSnapshot
      );
      if (activeSlideRef.current?.slide_id === targetSlideId) {
        activeSlideRef.current = restored;
        setActiveSlide(restored);
        setSelectedEggId((curId) =>
          curId !== null && restored.eggs.some((e) => e.id === curId) ? curId : null
        );
      }
      await refreshProject(targetProjectId);
      api.getMLStatus().then(setMlStatus).catch(() => {});
      notify('Undid last change');
    } catch (err) {
      // Roll back optimistic state on backend failure
      setUndoStack(prevUndo);
      setRedoStack(prevRedo);
      if (activeSlideRef.current?.slide_id === targetSlideId) {
        activeSlideRef.current = currentSnapshot;
        setActiveSlide(currentSnapshot);
      }
      notify(`Undo failed: ${(err as Error).message}`);
    } finally {
      undoBusyRef.current = false;
    }
  }, [activeProject, activeSlide, undoStack, redoStack, refreshProject, notify]);

  const handleRedo = useCallback(async () => {
    if (undoBusyRef.current || !activeProject || !activeSlide || redoStack.length === 0) return;
    const nextSnapshot = redoStack[redoStack.length - 1];
    if (nextSnapshot.slide_id !== activeSlide.slide_id) return;

    undoBusyRef.current = true;
    const prevUndo = undoStack;
    const prevRedo = redoStack;
    const currentSnapshot = structuredClone(activeSlide);
    const targetSlideId = activeSlide.slide_id;
    const targetProjectId = activeProject.project_id;

    setRedoStack((stack) => stack.slice(0, -1));
    setUndoStack((stack) => [...stack.slice(-39), currentSnapshot]);
    activeSlideRef.current = nextSnapshot;
    setActiveSlide(nextSnapshot);
    setSelectedEggId((curId) =>
      curId !== null && nextSnapshot.eggs.some((e) => e.id === curId) ? curId : null
    );

    try {
      const restored = await api.restoreSlide(
        targetProjectId,
        targetSlideId,
        nextSnapshot
      );
      if (activeSlideRef.current?.slide_id === targetSlideId) {
        activeSlideRef.current = restored;
        setActiveSlide(restored);
        setSelectedEggId((curId) =>
          curId !== null && restored.eggs.some((e) => e.id === curId) ? curId : null
        );
      }
      await refreshProject(targetProjectId);
      api.getMLStatus().then(setMlStatus).catch(() => {});
      notify('Redid change');
    } catch (err) {
      setUndoStack(prevUndo);
      setRedoStack(prevRedo);
      if (activeSlideRef.current?.slide_id === targetSlideId) {
        activeSlideRef.current = currentSnapshot;
        setActiveSlide(currentSnapshot);
      }
      notify(`Redo failed: ${(err as Error).message}`);
    } finally {
      undoBusyRef.current = false;
    }
  }, [activeProject, activeSlide, undoStack, redoStack, refreshProject, notify]);

  // Global Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z shortcuts (respecting modals & text inputs)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (anyModalOpen) return;
      const el = document.activeElement;
      if (
        el instanceof HTMLTextAreaElement ||
        (el instanceof HTMLInputElement &&
          !['checkbox', 'radio', 'button', 'submit', 'reset'].includes(el.type))
      ) {
        return;
      }
      if ((e.ctrlKey || e.metaKey) && !e.altKey) {
        if (e.key.toLowerCase() === 'z' && !e.shiftKey) {
          e.preventDefault();
          handleUndo();
        } else if (
          e.key.toLowerCase() === 'y' ||
          (e.key.toLowerCase() === 'z' && e.shiftKey)
        ) {
          e.preventDefault();
          handleRedo();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [anyModalOpen, handleUndo, handleRedo]);

  useEffect(() => {
    loadProjects().catch((e) => notify(`Failed to connect: ${e.message}`));
    api.getStatus().then(setStatus).catch(() => {});
    api.getMLStatus().then(setMlStatus).catch(() => {});
  }, [loadProjects, notify]);

  useEffect(() => {
    if (!activeProject) return;
    if (activeProject.slides.length === 0) {
      selectActiveSlide(null);
      return;
    }
    if (
      !activeSlideRef.current ||
      !activeProject.slides.some((s) => s.slide_id === activeSlideRef.current?.slide_id)
    ) {
      loadSlide(activeProject.project_id, activeProject.slides[0].slide_id);
    }
  }, [activeProject?.project_id, loadSlide, selectActiveSlide]);

  // Poll live status + active slide while batch queue is busy (with cancellation & active-edit protection)
  const projectHasBusySlides = Boolean(
    activeProject?.slides.some((s) => s.status === 'queued' || s.status === 'running')
  );
  const activeSlideBusy =
    activeSlide?.status === 'queued' || activeSlide?.status === 'running';
  const queueRemaining = (status?.batch_progress?.remaining ?? 0) > 0;
  const hasBusy = projectHasBusySlides || activeSlideBusy || queueRemaining;

  useEffect(() => {
    if (!hasBusy) return;

    let cancelled = false;
    let inFlight = false;
    const pollProjectId = activeProject?.project_id ?? null;

    const pollOnce = async () => {
      if (inFlight || cancelled) return;
      inFlight = true;
      try {
        const st = await api.getStatus();
        if (cancelled) return;
        setStatus(st);
        const detail = pollProjectId ? await refreshProject(pollProjectId) : null;
        if (cancelled) return;
        const curSlide = activeSlideRef.current;
        if (pollProjectId && curSlide) {
          const summaryStatus = detail?.slides.find(
            (s) => s.slide_id === curSlide.slide_id
          )?.status;
          const isTransient =
            curSlide.status === 'queued' || curSlide.status === 'running';
          const statusChanged =
            summaryStatus !== undefined && summaryStatus !== curSlide.status;
          if (isTransient || statusChanged) {
            const watchedId = curSlide.slide_id;
            const prevStatus = curSlide.status;
            const updated = await api.getSlide(pollProjectId, watchedId);
            if (cancelled || activeSlideRef.current?.slide_id !== watchedId) return;
            activeSlideRef.current = updated;
            setActiveSlide(updated);
            if (updated.status === 'done' && prevStatus !== 'done') {
              notify(
                `Segmented ${updated.eggs.length} objects in ${updated.runtime_sec}s`
              );
            } else if (updated.status === 'error' && prevStatus !== 'error') {
              notify(
                `Segmentation failed: ${updated.error_message || 'Unknown error'}`
              );
            }
          }
        }
      } catch {
        // ignore transient polling errors
      } finally {
        inFlight = false;
      }
    };

    void pollOnce();
    const timer = setInterval(pollOnce, 2000);

    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [hasBusy, activeProject?.project_id, refreshProject, notify]);

  const handleCreateProject = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newProjName.trim()) return;
    try {
      const created = await api.createProject(newProjName.trim());
      setNewProjName('');
      setShowNewProjModal(false);
      await loadProjects(created.project_id);
      selectActiveSlide(null);
      notify(`Created project "${created.name}"`);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  // Chunked batch upload (5 slides/request so 100+ slides never time out on Colab/proxy)
  const handleUploadFiles = async (fileList: FileList | File[] | null) => {
    if (!fileList || !activeProject || uploadProgress) return;
    const validFiles = Array.from(fileList).filter((f) => IMAGE_EXT_RE.test(f.name));
    if (validFiles.length === 0) {
      notify('No supported image files (.tif, .tiff, .png, .jpg) selected');
      return;
    }

    const targetProjectId = activeProject.project_id;
    setUploadProgress({ done: 0, total: validFiles.length });
    const recDim = status?.recommended_max_dim ?? 512;
    let firstCreated: SlideData | null = null;
    let uploadedCount = 0;
    let hadError = false;

    try {
      for (let i = 0; i < validFiles.length; i += UPLOAD_CHUNK_SIZE) {
        const chunk = validFiles.slice(i, i + UPLOAD_CHUNK_SIZE);
        const created = await api.uploadSlides(
          targetProjectId,
          chunk,
          autoSegmentOnUpload,
          recDim
        );
        if (!firstCreated && created.length > 0) {
          firstCreated = created[0];
        }
        uploadedCount += created.length;
        setUploadProgress({ done: uploadedCount, total: validFiles.length });
      }
    } catch (err) {
      hadError = true;
      notify(`Batch upload stopped at ${uploadedCount}/${validFiles.length}: ${(err as Error).message}`);
    } finally {
      if (uploadedCount > 0) {
        try {
          await refreshProject(targetProjectId);
          const st = await api.getStatus();
          setStatus(st);
        } catch {
          // ignore secondary refresh errors
        }
        if (firstCreated && (!activeSlideRef.current || validFiles.length === 1)) {
          await loadSlide(targetProjectId, firstCreated.slide_id);
        }
        if (!hadError) {
          notify(
            autoSegmentOnUpload
              ? `Uploaded ${uploadedCount} slide${uploadedCount > 1 ? 's' : ''} & queued Cellpose-SAM`
              : `Uploaded ${uploadedCount} slide${uploadedCount > 1 ? 's' : ''} (metadata parsed)`
          );
        }
      }
      setUploadProgress(null);
      if (fileInputRef.current) fileInputRef.current.value = '';
      if (folderInputRef.current) folderInputRef.current.value = '';
    }
  };

  const handleImportFolderPath = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeProject || !folderPathInput.trim()) return;
    setImportingFolder(true);
    try {
      const res = await api.importFolder(
        activeProject.project_id,
        folderPathInput.trim(),
        folderRecursive,
        autoSegmentOnUpload,
        activeSlide?.settings
      );
      setActiveProject(res.project);
      setProjects((prev) =>
        prev.map((p) => (p.project_id === res.project.project_id ? res.project : p))
      );
      if (res.first_slide && !activeSlideRef.current) {
        await loadSlide(res.project.project_id, res.first_slide.slide_id);
      }
      const st = await api.getStatus();
      setStatus(st);
      setShowImportFolderModal(false);
      notify(
        `Imported ${res.imported_count} slides${
          autoSegmentOnUpload ? ' & queued Cellpose-SAM' : ''
        }`
      );
    } catch (err) {
      notify(`Folder import failed: ${(err as Error).message}`);
    } finally {
      setImportingFolder(false);
    }
  };

  const handleCancelBatch = async () => {
    try {
      const res = await api.cancelBatch();
      const st = await api.getStatus();
      setStatus(st);
      if (activeProject) await refreshProject(activeProject.project_id);
      notify(`Stopped queue (${res.cancelled_queued} queued slides cancelled)`);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleDeleteSlide = async (e: React.MouseEvent, slideId: string) => {
    e.stopPropagation();
    if (!activeProject) return;
    try {
      await api.deleteSlide(activeProject.project_id, slideId);
      const updated = await refreshProject(activeProject.project_id);
      api.getMLStatus().then(setMlStatus).catch(() => {});
      if (activeSlideRef.current?.slide_id === slideId) {
        if (updated.slides.length > 0) {
          await loadSlide(activeProject.project_id, updated.slides[0].slide_id);
        } else {
          selectActiveSlide(null);
        }
      }
    } catch (err) {
      notify(`Delete slide failed: ${(err as Error).message}`);
    }
  };

  const handleRunSegment = async (settings: SegmentationSettings) => {
    if (!activeProject || !activeSlide) return;
    try {
      const preRunSnapshot = structuredClone(activeSlide);
      const updated = await api.segmentSlide(
        activeProject.project_id,
        activeSlide.slide_id,
        settings
      );
      setUndoStack((stack) => [...stack.slice(-39), preRunSnapshot]);
      setRedoStack([]);
      activeSlideRef.current = updated;
      setActiveSlide(updated);
      await refreshProject(activeProject.project_id);
      const st = await api.getStatus();
      setStatus(st);
      notify('Queued slide for Cellpose-SAM');
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleBatchRun = async (rerunAll = false) => {
    if (!activeProject) return;
    try {
      const slideIds = rerunAll
        ? activeProject.slides.map((s) => s.slide_id)
        : undefined;
      const detail = await api.batchSegment(
        activeProject.project_id,
        activeSlide?.settings,
        slideIds
      );
      setActiveProject(detail);
      if (activeSlide) {
        const s = await api.getSlide(activeProject.project_id, activeSlide.slide_id);
        activeSlideRef.current = s;
        setActiveSlide(s);
      }
      const st = await api.getStatus();
      setStatus(st);
      notify(
        rerunAll
          ? `Queued all ${activeProject.slides.length} slides for batch Cellpose-SAM`
          : 'Queued pending slides for batch Cellpose-SAM'
      );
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
      commitSlideChange(updated);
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
    const umPerPx = Number((knownUm / pixelLength).toFixed(6));
    handleUpdateScale(umPerPx, `Calibrated (${umPerPx.toFixed(4)} µm/px)`, applyToAll);
  };

  const handleOpenPresetsModal = (prefillUmPerPx?: number) => {
    if (!activeProject) return;
    const base = activeProject.presets.map((p) => ({ ...p }));
    if (prefillUmPerPx && prefillUmPerPx > 0) {
      base.push({
        name: `Objective (${prefillUmPerPx.toFixed(4)} µm/px)`,
        um_per_px: prefillUmPerPx,
      });
    }
    setPresetsDraft(base);
    setShowPresetsModal(true);
  };

  const handleSavePresets = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeProject) return;
    const valid = presetsDraft.filter((p) => p.name.trim() && p.um_per_px > 0);
    if (valid.length === 0) {
      notify('Keep at least one valid objective preset');
      return;
    }
    setSavingPresets(true);
    try {
      const updated = await api.updatePresets(activeProject.project_id, valid);
      setActiveProject(updated);
      // Presets are global, so propagate saved presets across all cached projects too
      setProjects((prev) =>
        prev.map((p) =>
          p.project_id === updated.project_id
            ? updated
            : { ...p, presets: updated.presets }
        )
      );
      setShowPresetsModal(false);
      notify(`Saved ${valid.length} objective stage-micrometer presets`);
    } catch (err) {
      notify(`Failed to save presets: ${(err as Error).message}`);
    } finally {
      setSavingPresets(false);
    }
  };

  const handleAutoDetectScaleBar = async () => {
    if (!activeProject || !activeSlide) return;
    const targetSlideId = activeSlide.slide_id;
    const targetProjectId = activeProject.project_id;
    setDetectingScaleBar(true);
    try {
      const res = await api.detectScaleBar(targetProjectId, targetSlideId);
      if (activeSlideRef.current?.slide_id !== targetSlideId) return;
      if (!res.found || !res.line) {
        notify('No printed horizontal scale bar found — use Draw bar or Objective Presets');
        return;
      }
      setTool('scale_bar');
      setDetectedScaleBar({
        x1: res.line[0][0],
        y1: res.line[0][1],
        x2: res.line[1][0],
        y2: res.line[1][1],
        seq: Date.now(),
      });
      notify(
        `Detected scale bar (${res.pixel_length?.toFixed(2)} px) — verify µm value and click Apply`
      );
    } catch (err) {
      if (activeSlideRef.current?.slide_id === targetSlideId) {
        notify(`Auto-detect failed: ${(err as Error).message}`);
      }
    } finally {
      setDetectingScaleBar(false);
    }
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
      commitSlideChange(updated);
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
      commitSlideChange(updated);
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
      commitSlideChange(updated);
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
      commitSlideChange(updated);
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
    try {
      const updated = await api.updateEgg(
        activeProject.project_id,
        activeSlide.slide_id,
        eggId,
        patch
      );
      commitSlideChange(updated);
      await refreshProject(activeProject.project_id);
    } catch (err) {
      notify(`Update egg failed: ${(err as Error).message}`);
    }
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
      commitSlideChange(updated);
      await refreshProject(activeProject.project_id);
    } catch (err) {
      notify((err as Error).message);
    }
  };

  const handleResetEggAxes = async (eggId: number) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.resetEggAxes(
        activeProject.project_id,
        activeSlide.slide_id,
        eggId
      );
      commitSlideChange(updated);
      await refreshProject(activeProject.project_id);
      notify(`Reset egg #${eggId} to auto Feret axes`);
    } catch (err) {
      notify(`Reset axes failed: ${(err as Error).message}`);
    }
  };

  const handleDeleteEgg = async (eggId: number) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.deleteEgg(
        activeProject.project_id,
        activeSlide.slide_id,
        eggId
      );
      commitSlideChange(updated);
      await refreshProject(activeProject.project_id);
      api.getMLStatus().then(setMlStatus).catch(() => {});
    } catch (err) {
      notify(`Delete egg failed: ${(err as Error).message}`);
    }
  };

  const handleApplyFilters = async (filters: {
    min_diameter_um: number;
    max_diameter_um: number;
    exclude_border: boolean;
    require_nucleus: boolean;
    min_circularity: number;
  }) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.applyFilters(
        activeProject.project_id,
        activeSlide.slide_id,
        filters
      );
      commitSlideChange(updated);
      await refreshProject(activeProject.project_id);
      notify('Filters applied');
    } catch (err) {
      notify(`Apply filters failed: ${(err as Error).message}`);
    }
  };

  const handleLabelEgg = async (eggId: number, label: MLClass) => {
    if (!activeProject || !activeSlide) return;
    try {
      const res = await api.labelEgg(
        activeProject.project_id,
        activeSlide.slide_id,
        eggId,
        label
      );
      commitSlideChange(res.slide);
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
      if (res.slide) commitSlideChange(res.slide);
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
      commitSlideChange(updated);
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
    try {
      const st = await api.resetML();
      setMlStatus(st);
      notify('ML model reset');
    } catch (err) {
      notify(`Reset ML failed: ${(err as Error).message}`);
    }
  };

  const handleSaveMetadata = async (metadata: SlideMetadata) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.updateMetadata(
        activeProject.project_id,
        activeSlide.slide_id,
        metadata
      );
      commitSlideChange(updated);
      await refreshProject(activeProject.project_id);
    } catch (err) {
      notify(`Save metadata failed: ${(err as Error).message}`);
    }
  };

  const handleReparseMetadata = async () => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.reparseMetadata(
        activeProject.project_id,
        activeSlide.slide_id
      );
      commitSlideChange(updated);
      await refreshProject(activeProject.project_id);
      notify('Re-parsed metadata from filename');
    } catch (err) {
      notify(`Re-parse metadata failed: ${(err as Error).message}`);
    }
  };

  const handleSaveAssessment = async (assessment: OogenesisAssessment) => {
    if (!activeProject || !activeSlide) return;
    try {
      const updated = await api.updateAssessment(
        activeProject.project_id,
        activeSlide.slide_id,
        assessment
      );
      commitSlideChange(updated);
      await refreshProject(activeProject.project_id);
    } catch (err) {
      notify(`Save assessment failed: ${(err as Error).message}`);
    }
  };

  const pendingCount =
    activeProject?.slides.filter((s) => s.status === 'pending').length ?? 0;
  const batchProg = status?.batch_progress;
  const batchBusy = (batchProg?.remaining ?? 0) > 0;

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
            style={{ minWidth: 200 }}
            value={activeProject?.project_id ?? ''}
            onChange={(e) => {
              const p = projects.find((item) => item.project_id === e.target.value);
              if (p) {
                setActiveProject(p);
                refreshProject(p.project_id).catch(() => {});
              }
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
          {batchBusy && batchProg ? (
            <div
              className="tabular"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 8,
                background: 'var(--accent-soft)',
                border: '1px solid var(--accent)',
                padding: '3px 8px',
                borderRadius: 6,
                fontSize: '0.78rem',
                color: 'var(--accent)',
                fontWeight: 500,
              }}
            >
              <span>
                Batch {batchProg.completed}/{batchProg.total}
                {batchProg.eta_sec ? ` · ${formatEta(batchProg.eta_sec)}` : ''}
              </span>
              <button
                className="btn btn-danger btn-sm"
                style={{ height: 22, padding: '0 6px', fontSize: '0.72rem' }}
                onClick={handleCancelBatch}
                title="Cancel remaining queued slides"
              >
                <Square size={10} />
                Stop
              </button>
            </div>
          ) : (
            status && (
              <span
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  fontSize: '0.8rem',
                  color: status.cuda_available ? 'var(--accent)' : 'var(--text-muted)',
                  fontWeight: status.cuda_available ? 600 : 400,
                  marginRight: 4,
                }}
              >
                <Cpu size={14} />
                {status.cuda_available ? `GPU (${status.gpu_name})` : 'CPU mode'}
              </span>
            )
          )}

          {pendingCount > 0 && !batchBusy && (
            <button className="btn btn-primary btn-sm" onClick={() => handleBatchRun(false)}>
              <PlayCircle size={14} />
              Batch run ({pendingCount})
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
        {/* Left Sidebar: Slides + Batch Upload */}
        <aside
          className="sidebar-left"
          onDragOver={(e) => {
            e.preventDefault();
            if (!uploadProgress) setIsDragOver(true);
          }}
          onDragLeave={(e) => {
            if (e.currentTarget.contains(e.relatedTarget as Node)) return;
            setIsDragOver(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragOver(false);
            if (uploadProgress) return;
            handleUploadFiles(e.dataTransfer.files);
          }}
          style={
            isDragOver
              ? { outline: '2px dashed var(--accent)', outlineOffset: -4, background: 'var(--accent-soft)' }
              : undefined
          }
        >
          <div
            className="panel-header"
            style={{ flexDirection: 'column', alignItems: 'stretch', gap: 8 }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <span className="panel-title">Slides ({activeProject?.slides.length ?? 0})</span>
              <button
                className="btn btn-primary btn-sm"
                disabled={!!uploadProgress || !activeProject}
                onClick={() => fileInputRef.current?.click()}
                title="Select one or multiple slide images"
              >
                <Upload size={13} />
                Add files
              </button>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
              <button
                className="btn btn-sm"
                disabled={!!uploadProgress || !activeProject}
                onClick={() => folderInputRef.current?.click()}
                title="Upload an entire folder of slides from your computer"
              >
                <FolderOpen size={13} />
                Add folder
              </button>
              <button
                className="btn btn-sm"
                disabled={!!uploadProgress || !activeProject}
                onClick={() => setShowImportFolderModal(true)}
                title="Import instantly from a local folder path or Google Drive path (Colab)"
              >
                <FolderInput size={13} />
                Import path
              </button>
            </div>

            <label className="checkbox-row" style={{ fontSize: '0.76rem' }}>
              <input
                type="checkbox"
                checked={autoSegmentOnUpload}
                onChange={(e) => setAutoSegmentOnUpload(e.target.checked)}
              />
              Auto-run Cellpose-SAM on upload
            </label>

            {uploadProgress && (
              <div style={{ fontSize: '0.76rem', color: 'var(--accent)' }} className="tabular">
                Uploading {uploadProgress.done} / {uploadProgress.total}...
                <div className="ml-progress-track" style={{ marginTop: 4 }}>
                  <div
                    className="ml-progress-fill"
                    style={{
                      width: `${Math.round((100 * uploadProgress.done) / Math.max(1, uploadProgress.total))}%`,
                    }}
                  />
                </div>
              </div>
            )}

            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".tif,.tiff,.png,.jpg,.jpeg"
              style={{ display: 'none' }}
              onChange={(e) => handleUploadFiles(e.target.files)}
            />
            <input
              ref={folderInputRef}
              type="file"
              multiple
              webkitdirectory=""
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
                Drop slide images here, click <strong>Add folder</strong> for batch upload, or use{' '}
                <strong>Import path</strong> for instant local / Google Drive import.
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
          onSaveScaleAsPreset={(umPerPx) => handleOpenPresetsModal(umPerPx)}
          detectedScaleBar={detectedScaleBar}
          onUpdateEggAxes={handleUpdateEggAxes}
          onQuickStage={(eggId, stage) =>
            handleUpdateEgg(eggId, { oogenesis_stage: stage })
          }
          onQuickLabel={handleLabelEgg}
          canUndo={undoStack.length > 0}
          canRedo={redoStack.length > 0}
          undoCount={undoStack.length}
          redoCount={redoStack.length}
          onUndo={handleUndo}
          onRedo={handleRedo}
          shortcutsDisabled={anyModalOpen}
          onRetrySegment={() => activeSlide && handleRunSegment(activeSlide.settings)}
        />

        {/* Right Inspector */}
        <InspectorPanel
          project={activeProject}
          slide={activeSlide}
          systemStatus={status}
          mlStatus={mlStatus}
          trainingML={trainingML}
          selectedEggId={selectedEggId}
          onSelectEgg={setSelectedEggId}
          onActivateScaleTool={() => setTool('scale_bar')}
          onAutoDetectScaleBar={handleAutoDetectScaleBar}
          detectingScaleBar={detectingScaleBar}
          onOpenPresetsModal={() => handleOpenPresetsModal()}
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

      {/* Import Folder Path Modal (instant local / Google Drive batch import) */}
      {showImportFolderModal && (
        <div
          className="modal-backdrop"
          onClick={() => setShowImportFolderModal(false)}
        >
          <form
            className="modal-card"
            style={{ width: 440 }}
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleImportFolderPath}
          >
            <div className="panel-title">Batch import from folder path</div>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', lineHeight: 1.4 }}>
              Imports all <code>.tif</code>, <code>.png</code>, and <code>.jpg</code> slides directly from disk with zero browser upload overhead.
              <br />
              Local example: <code>C:\Users\...\Slides</code>
              <br />
              Colab Drive example: <code>/content/drive/MyDrive/Slides</code>
            </p>
            <div className="field">
              <label className="label">Folder path</label>
              <input
                className="input"
                autoFocus
                placeholder="/content/drive/MyDrive/MySlides  or  C:\Slides"
                value={folderPathInput}
                onChange={(e) => setFolderPathInput(e.target.value)}
              />
            </div>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={folderRecursive}
                onChange={(e) => setFolderRecursive(e.target.checked)}
              />
              Include subfolders recursively
            </label>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={autoSegmentOnUpload}
                onChange={(e) => setAutoSegmentOnUpload(e.target.checked)}
              />
              Auto-queue all imported slides for Cellpose-SAM
            </label>
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              <button
                type="button"
                className="btn"
                onClick={() => setShowImportFolderModal(false)}
              >
                Cancel
              </button>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={importingFolder || !folderPathInput.trim()}
              >
                {importingFolder ? 'Importing...' : 'Import slides'}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Objective Stage-Micrometer Presets Modal */}
      {showPresetsModal && (
        <div
          className="modal-backdrop"
          onClick={() => setShowPresetsModal(false)}
        >
          <form
            className="modal-card"
            style={{ width: 520, maxHeight: '85vh', overflowY: 'auto' }}
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleSavePresets}
          >
            <div className="panel-title">Objective Stage-Micrometer Presets</div>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', lineHeight: 1.4 }}>
              Enter your microscope software&apos;s exact calibrated <strong>µm / pixel</strong> for each objective. Saved presets persist globally across all projects.
            </p>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {presetsDraft.map((preset, idx) => (
                <div
                  key={idx}
                  style={{ display: 'grid', gridTemplateColumns: '1fr 140px 30px', gap: 6, alignItems: 'center' }}
                >
                  <input
                    className="input"
                    placeholder="Objective name (e.g. 10x)"
                    value={preset.name}
                    onChange={(e) =>
                      setPresetsDraft((prev) =>
                        prev.map((item, i) =>
                          i === idx ? { ...item, name: e.target.value } : item
                        )
                      )
                    }
                  />
                  <input
                    className="input tabular"
                    type="number"
                    step="0.000001"
                    min="0.000001"
                    placeholder="µm/px"
                    value={preset.um_per_px}
                    onChange={(e) =>
                      setPresetsDraft((prev) =>
                        prev.map((item, i) =>
                          i === idx
                            ? { ...item, um_per_px: parseFloat(e.target.value) || 0 }
                            : item
                        )
                      )
                    }
                  />
                  <button
                    type="button"
                    className="btn btn-danger btn-sm btn-icon"
                    title="Delete preset"
                    onClick={() =>
                      setPresetsDraft((prev) => prev.filter((_, i) => i !== idx))
                    }
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ))}
            </div>

            <button
              type="button"
              className="btn btn-sm"
              style={{ alignSelf: 'flex-start' }}
              onClick={() =>
                setPresetsDraft((prev) => [
                  ...prev,
                  { name: 'New objective', um_per_px: 0.422 },
                ])
              }
            >
              + Add objective row
            </button>

            {/* Stage-micrometer calculator */}
            <div
              style={{
                background: 'var(--bg-subtle)',
                padding: 10,
                borderRadius: 6,
                border: '1px solid var(--border)',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}
            >
              <div style={{ fontSize: '0.8rem', fontWeight: 600 }}>
                Stage-micrometer calculator (optional)
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 90px 90px', gap: 6 }}>
                <input
                  className="input"
                  placeholder="Label (e.g. 10x)"
                  value={calcName}
                  onChange={(e) => setCalcName(e.target.value)}
                />
                <input
                  className="input tabular"
                  type="number"
                  step="any"
                  placeholder="Known µm"
                  value={calcUm}
                  onChange={(e) => setCalcUm(e.target.value)}
                />
                <input
                  className="input tabular"
                  type="number"
                  step="any"
                  placeholder="Pixels"
                  value={calcPx}
                  onChange={(e) => setCalcPx(e.target.value)}
                />
              </div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '0.78rem' }}>
                <span className="tabular" style={{ color: 'var(--text-secondary)' }}>
                  {parseFloat(calcUm) > 0 && parseFloat(calcPx) > 0
                    ? `= ${(parseFloat(calcUm) / parseFloat(calcPx)).toFixed(6)} µm/px`
                    : 'Enter known µm and measured pixels'}
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={!(parseFloat(calcUm) > 0 && parseFloat(calcPx) > 0)}
                  onClick={() => {
                    const val = Number((parseFloat(calcUm) / parseFloat(calcPx)).toFixed(6));
                    const label = `${calcName.trim() || 'Objective'} (${val.toFixed(4)} µm/px)`;
                    setPresetsDraft((prev) => [...prev, { name: label, um_per_px: val }]);
                    setCalcPx('');
                  }}
                >
                  Add calculated preset
                </button>
              </div>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
              <button
                type="button"
                className="btn"
                onClick={() => setShowPresetsModal(false)}
              >
                Cancel
              </button>
              <button type="submit" className="btn btn-primary" disabled={savingPresets}>
                {savingPresets ? 'Saving...' : 'Save presets'}
              </button>
            </div>
          </form>
        </div>
      )}

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
