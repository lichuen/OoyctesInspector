import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Circle,
  Crosshair,
  Eye,
  EyeOff,
  Loader2,
  Maximize2,
  Merge,
  MousePointer2,
  Pentagon,
  Redo2,
  RefreshCw,
  Ruler,
  Scissors,
  Trash2,
  Undo2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { CanvasTool, EggObject, MLClass, SlideData } from '../types';

interface SlideCanvasProps {
  imageUrl: string | null;
  slide: SlideData | null;
  tool: CanvasTool;
  onToolChange: (tool: CanvasTool) => void;
  selectedEggId: number | null;
  onSelectEgg: (eggId: number | null) => void;
  onToggleExclude: (egg: EggObject, permanentDelete: boolean) => void;
  onMergeEggs: (eggIds: number[]) => void;
  onSplitEgg: (eggId: number, line: [number, number][]) => void;
  onAddEgg: (polygon: [number, number][]) => void;
  onCalibrateScale: (pixelLength: number, knownUm: number, applyToAll: boolean) => void;
  onSaveScaleAsPreset: (umPerPx: number) => void;
  detectedScaleBar: { x1: number; y1: number; x2: number; y2: number; seq: number } | null;
  onUpdateEggAxes: (
    eggId: number,
    majorLine: [number, number][],
    minorLine: [number, number][]
  ) => void;
  onQuickStage: (eggId: number, stage: string) => void;
  onQuickLabel: (eggId: number, label: MLClass) => void;
  canUndo: boolean;
  canRedo: boolean;
  undoCount: number;
  redoCount: number;
  onUndo: () => void;
  onRedo: () => void;
  shortcutsDisabled?: boolean;
  onRetrySegment?: () => void;
}

const PALETTE = [
  '#10b981',
  '#0ea5e9',
  '#f59e0b',
  '#ec4899',
  '#8b5cf6',
  '#14b8a6',
];

const STAGE_SHORT: Record<string, string> = {
  'Stage I': 'I',
  'Stage II': 'II',
  'Stage III': 'III',
  'Stage IV': 'IV',
  'Stage V': 'V',
  Atretic: 'Atr',
};

function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersect =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

type AxisHandle = {
  eggId: number;
  which: 'major' | 'minor';
  endpointIdx: 0 | 1;
};

export const SlideCanvas: React.FC<SlideCanvasProps> = ({
  imageUrl,
  slide,
  tool,
  onToolChange,
  selectedEggId,
  onSelectEgg,
  onToggleExclude,
  onMergeEggs,
  onSplitEgg,
  onAddEgg,
  onCalibrateScale,
  onSaveScaleAsPreset,
  detectedScaleBar,
  onUpdateEggAxes,
  onQuickStage,
  onQuickLabel,
  canUndo,
  canRedo,
  undoCount,
  redoCount,
  onUndo,
  onRedo,
  shortcutsDisabled = false,
  onRetrySegment,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const [imgLoaded, setImgLoaded] = useState(false);
  const [imgError, setImgError] = useState(false);
  const [imgReloadSeq, setImgReloadSeq] = useState(0);
  const [view, setView] = useState({ x: 0, y: 0, scale: 1 });
  const [hoveredEggId, setHoveredEggId] = useState<number | null>(null);
  const [hoveredHandle, setHoveredHandle] = useState<AxisHandle | null>(null);

  // Display toggles
  const [showMasks, setShowMasks] = useState(true);
  const [showAxes, setShowAxes] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showExcluded, setShowExcluded] = useState(true);

  // Interactive tool states
  const [isPanning, setIsPanning] = useState(false);
  const panStartRef = useRef({ mx: 0, my: 0, vx: 0, vy: 0 });
  const [mergeIds, setMergeIds] = useState<number[]>([]);
  const [splitLine, setSplitLine] = useState<[number, number][] | null>(null);
  const [polyDraft, setPolyDraft] = useState<[number, number][]>([]);
  const [cursorImgPos, setCursorImgPos] = useState<[number, number] | null>(null);
  const [ellipseDraft, setEllipseDraft] = useState<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
  } | null>(null);
  const [scaleLine, setScaleLine] = useState<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    finalized: boolean;
  } | null>(null);
  const [knownScaleUm, setKnownScaleUm] = useState('100');

  // Draggable axis endpoint state (strictly 90-degree orthogonalized)
  const [axisDrag, setAxisDrag] = useState<{
    handle: AxisHandle;
    majorLine: [number, number][];
    minorLine: [number, number][];
    // Saved initial orthogonal basis for drift-free 90-deg dragging
    interFrac: number;
    t0: number;
    t1: number;
    prevPerp: [number, number];
    moved: boolean;
  } | null>(null);

  useEffect(() => {
    setMergeIds([]);
    setSplitLine(null);
    setPolyDraft([]);
    setEllipseDraft(null);
    setAxisDrag(null);
    if (tool !== 'scale_bar') setScaleLine(null);
  }, [tool]);

  // Always reset transient tool drafts & scale bar when switching slides (never leak scale bar across slides)
  useEffect(() => {
    setMergeIds([]);
    setSplitLine(null);
    setPolyDraft([]);
    setEllipseDraft(null);
    setAxisDrag(null);
    setScaleLine(null);
  }, [slide?.slide_id]);

  // Populate scaleLine and zoom in cleanly when Auto-detect scale bar finds a printed bar
  useEffect(() => {
    if (!detectedScaleBar) return;
    setScaleLine({
      x1: detectedScaleBar.x1,
      y1: detectedScaleBar.y1,
      x2: detectedScaleBar.x2,
      y2: detectedScaleBar.y2,
      finalized: true,
    });
    const container = containerRef.current;
    if (container) {
      const cw = container.clientWidth;
      const ch = container.clientHeight;
      const mx = (detectedScaleBar.x1 + detectedScaleBar.x2) / 2;
      const my = (detectedScaleBar.y1 + detectedScaleBar.y2) / 2;
      const zoom = 1.6;
      setView({
        scale: zoom,
        x: cw / 2 - mx * zoom,
        y: ch / 2 - my * zoom,
      });
    }
  }, [detectedScaleBar]);

  const fitToView = useCallback(() => {
    const container = containerRef.current;
    const img = imgRef.current;
    if (!container || !img || !img.naturalWidth) return;
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    const pad = 28;
    const scale = Math.min(
      (cw - pad * 2) / img.naturalWidth,
      (ch - pad * 2) / img.naturalHeight
    );
    const x = (cw - img.naturalWidth * scale) / 2;
    const y = (ch - img.naturalHeight * scale) / 2;
    setView({ x, y, scale: Math.max(0.05, scale) });
  }, []);

  useEffect(() => {
    if (!imageUrl) {
      imgRef.current = null;
      setImgLoaded(false);
      setImgError(false);
      return;
    }
    let cancelled = false;
    setImgLoaded(false);
    setImgError(false);
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      imgRef.current = img;
      setImgLoaded(true);
      setImgError(false);
      requestAnimationFrame(() => {
        if (!cancelled) fitToView();
      });
    };
    img.onerror = () => {
      if (cancelled) return;
      imgRef.current = null;
      setImgLoaded(false);
      setImgError(true);
    };
    const srcUrl =
      imgReloadSeq > 0
        ? `${imageUrl}${imageUrl.includes('?') ? '&' : '?'}r=${imgReloadSeq}`
        : imageUrl;
    img.src = srcUrl;
    return () => {
      cancelled = true;
    };
  }, [imageUrl, imgReloadSeq, fitToView]);

  const screenToImg = useCallback(
    (clientX: number, clientY: number): [number, number] => {
      const canvas = canvasRef.current;
      if (!canvas) return [0, 0];
      const rect = canvas.getBoundingClientRect();
      const sx = clientX - rect.left;
      const sy = clientY - rect.top;
      return [(sx - view.x) / view.scale, (sy - view.y) / view.scale];
    },
    [view]
  );

  const hitTestEgg = useCallback(
    (ix: number, iy: number): EggObject | null => {
      if (!slide) return null;
      let hit: EggObject | null = null;
      for (const egg of slide.eggs) {
        if (!egg.included && !showExcluded) continue;
        if (egg.polygon.length >= 3 && pointInPolygon(ix, iy, egg.polygon)) {
          if (!hit || egg.area_px < hit.area_px) {
            hit = egg;
          }
        }
      }
      return hit;
    },
    [slide, showExcluded]
  );

  const hitTestAxisHandle = useCallback(
    (ix: number, iy: number): AxisHandle | null => {
      if (!slide || tool !== 'select' || !showAxes || selectedEggId === null) return null;
      const egg = slide.eggs.find((e) => e.id === selectedEggId);
      if (!egg || egg.major_line.length !== 2 || egg.minor_line.length !== 2) return null;
      const thresh = 10 / view.scale;
      const candidates: Array<{ handle: AxisHandle; pt: [number, number] }> = [
        { handle: { eggId: egg.id, which: 'major', endpointIdx: 0 }, pt: egg.major_line[0] },
        { handle: { eggId: egg.id, which: 'major', endpointIdx: 1 }, pt: egg.major_line[1] },
        { handle: { eggId: egg.id, which: 'minor', endpointIdx: 0 }, pt: egg.minor_line[0] },
        { handle: { eggId: egg.id, which: 'minor', endpointIdx: 1 }, pt: egg.minor_line[1] },
      ];
      for (const c of candidates) {
        if (Math.hypot(ix - c.pt[0], iy - c.pt[1]) <= thresh) {
          return c.handle;
        }
      }
      return null;
    },
    [slide, tool, showAxes, selectedEggId, view.scale]
  );

  // Keyboard shortcuts (fit, stage grading 1-5/A, ML labeling N/X/S, Tab to cycle eggs)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (shortcutsDisabled) return;
      // Never hijack browser/system shortcuts (Ctrl+S, Ctrl+F, Ctrl+A, Ctrl+1..5, etc.)
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      const el = document.activeElement;
      const isTextControl =
        el instanceof HTMLTextAreaElement ||
        el instanceof HTMLSelectElement ||
        (el instanceof HTMLElement && el.isContentEditable) ||
        (el instanceof HTMLInputElement &&
          !['checkbox', 'radio', 'button', 'submit', 'reset'].includes(el.type));
      if (isTextControl) return;

      if (e.key === 'f' || e.key === 'F') {
        fitToView();
      } else if (e.key === 'Escape') {
        setPolyDraft([]);
        setSplitLine(null);
        setEllipseDraft(null);
        setMergeIds([]);
        setScaleLine(null);
        setAxisDrag(null);
      } else if (e.key === 'Enter' && tool === 'draw_poly' && polyDraft.length >= 3) {
        if (el instanceof HTMLButtonElement) return;
        e.preventDefault();
        onAddEgg(polyDraft);
        setPolyDraft([]);
      } else if (e.key === 'Tab' && slide && slide.eggs.length > 0) {
        // Only cycle eggs with Tab when focus is on body or canvas stage (preserve Tab navigation elsewhere)
        const inCanvas =
          el === document.body ||
          el === null ||
          (containerRef.current !== null && containerRef.current.contains(el));
        if (!inCanvas) return;
        e.preventDefault();
        const visible = slide.eggs.filter((egg) => showExcluded || egg.included);
        if (visible.length === 0) return;
        const idx = visible.findIndex((egg) => egg.id === selectedEggId);
        const next = visible[(idx + 1) % visible.length];
        onSelectEgg(next.id);
      } else if (selectedEggId !== null) {
        const stageMap: Record<string, string> = {
          '1': 'Stage I',
          '2': 'Stage II',
          '3': 'Stage III',
          '4': 'Stage IV',
          '5': 'Stage V',
          a: 'Atretic',
          A: 'Atretic',
        };
        if (stageMap[e.key]) {
          onQuickStage(selectedEggId, stageMap[e.key]);
        } else if (e.key === 'n' || e.key === 'N') {
          onQuickLabel(selectedEggId, 'oocyte_nucleus');
        } else if (e.key === 'x' || e.key === 'X') {
          onQuickLabel(selectedEggId, 'oocyte_no_nucleus');
        } else if (e.key === 's' || e.key === 'S') {
          onQuickLabel(selectedEggId, 'non_egg');
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    shortcutsDisabled,
    fitToView,
    tool,
    polyDraft,
    onAddEgg,
    slide,
    showExcluded,
    selectedEggId,
    onSelectEgg,
    onQuickStage,
    onQuickLabel,
  ]);

  // Render canvas
  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const dpr = window.devicePixelRatio || 1;
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0f1419';
    ctx.fillRect(0, 0, cw, ch);

    const img = imgRef.current;
    if (!img || !imgLoaded) return;

    ctx.save();
    ctx.translate(view.x, view.y);
    ctx.scale(view.scale, view.scale);
    ctx.drawImage(img, 0, 0);

    const invScale = 1 / view.scale;

    if (slide) {
      if (showMasks) {
        for (const egg of slide.eggs) {
          if (!egg.included && !showExcluded) continue;
          if (egg.polygon.length < 3) continue;

          const isSelected = egg.id === selectedEggId;
          const isHovered = egg.id === hoveredEggId;
          const isMergePicked = mergeIds.includes(egg.id);
          const baseColor = egg.is_uncertain
            ? '#f59e0b'
            : egg.included
              ? PALETTE[(egg.id - 1) % PALETTE.length]
              : '#94a3b8';

          ctx.beginPath();
          ctx.moveTo(egg.polygon[0][0], egg.polygon[0][1]);
          for (let i = 1; i < egg.polygon.length; i++) {
            ctx.lineTo(egg.polygon[i][0], egg.polygon[i][1]);
          }
          ctx.closePath();

          ctx.fillStyle = isMergePicked
            ? 'rgba(56, 189, 248, 0.38)'
            : isSelected
              ? 'rgba(15, 118, 110, 0.32)'
              : egg.is_uncertain
                ? 'rgba(245, 158, 11, 0.22)'
                : egg.included
                  ? isHovered
                    ? 'rgba(16, 185, 129, 0.28)'
                    : 'rgba(16, 185, 129, 0.14)'
                  : 'rgba(148, 163, 184, 0.14)';
          ctx.fill();

          ctx.lineWidth =
            (isSelected || isMergePicked ? 3 : egg.is_uncertain || isHovered ? 2.5 : 1.8) * invScale;
          ctx.strokeStyle = isMergePicked
            ? '#38bdf8'
            : isSelected
              ? '#ffffff'
              : baseColor;
          if (!egg.included) {
            ctx.setLineDash([6 * invScale, 5 * invScale]);
          } else {
            ctx.setLineDash([]);
          }
          ctx.stroke();
          ctx.setLineDash([]);

          // Detected nucleus outline
          if (egg.included && egg.has_nucleus && egg.nucleus_polygon && egg.nucleus_polygon.length >= 3) {
            ctx.beginPath();
            ctx.moveTo(egg.nucleus_polygon[0][0], egg.nucleus_polygon[0][1]);
            for (let i = 1; i < egg.nucleus_polygon.length; i++) {
              ctx.lineTo(egg.nucleus_polygon[i][0], egg.nucleus_polygon[i][1]);
            }
            ctx.closePath();
            ctx.strokeStyle = '#e879f9';
            ctx.lineWidth = 1.6 * invScale;
            ctx.setLineDash([4 * invScale, 3 * invScale]);
            ctx.stroke();
            ctx.setLineDash([]);
          }
        }
      }

      if (showAxes) {
        for (const egg of slide.eggs) {
          if (!egg.included && !showExcluded) continue;
          const isSelected = egg.id === selectedEggId;
          const majLine =
            axisDrag && axisDrag.handle.eggId === egg.id ? axisDrag.majorLine : egg.major_line;
          const minLine =
            axisDrag && axisDrag.handle.eggId === egg.id ? axisDrag.minorLine : egg.minor_line;

          if ((egg.included || isSelected) && majLine.length === 2 && minLine.length === 2) {
            ctx.lineWidth = (isSelected ? 2.2 : 1.6) * invScale;
            ctx.setLineDash(isSelected ? [] : [5 * invScale, 3 * invScale]);

            ctx.beginPath();
            ctx.strokeStyle = '#ef4444';
            ctx.moveTo(majLine[0][0], majLine[0][1]);
            ctx.lineTo(majLine[1][0], majLine[1][1]);
            ctx.stroke();

            ctx.beginPath();
            ctx.strokeStyle = '#facc15';
            ctx.moveTo(minLine[0][0], minLine[0][1]);
            ctx.lineTo(minLine[1][0], minLine[1][1]);
            ctx.stroke();

            ctx.setLineDash([]);

            // Draw draggable endpoint handles on the selected egg in select mode
            if (isSelected && tool === 'select') {
              const drawHandle = (pt: [number, number], fill: string, active: boolean) => {
                ctx.beginPath();
                ctx.arc(pt[0], pt[1], (active ? 6.5 : 5) * invScale, 0, Math.PI * 2);
                ctx.fillStyle = fill;
                ctx.fill();
                ctx.lineWidth = 1.8 * invScale;
                ctx.strokeStyle = '#ffffff';
                ctx.stroke();
              };
              drawHandle(
                majLine[0],
                '#ef4444',
                hoveredHandle?.which === 'major' && hoveredHandle.endpointIdx === 0
              );
              drawHandle(
                majLine[1],
                '#ef4444',
                hoveredHandle?.which === 'major' && hoveredHandle.endpointIdx === 1
              );
              drawHandle(
                minLine[0],
                '#facc15',
                hoveredHandle?.which === 'minor' && hoveredHandle.endpointIdx === 0
              );
              drawHandle(
                minLine[1],
                '#facc15',
                hoveredHandle?.which === 'minor' && hoveredHandle.endpointIdx === 1
              );
            }
          }
        }
      }

      if (showLabels) {
        const fontSize = 11.5 * invScale;
        ctx.font = `600 ${fontSize}px "IBM Plex Sans", sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';

        for (const egg of slide.eggs) {
          if (!egg.included && !showExcluded) continue;
          const [cx, cy] = egg.centroid;
          const stShort = egg.oogenesis_stage
            ? ` · ${STAGE_SHORT[egg.oogenesis_stage] ?? egg.oogenesis_stage}`
            : '';
          const uncMark = egg.is_uncertain ? ' ?' : '';
          const text = egg.included
            ? `#${egg.id} · ${egg.geom_mean_diameter_um.toFixed(4)} µm${stShort}${uncMark}`
            : `#${egg.id} (ex${uncMark})`;
          const metrics = ctx.measureText(text);
          const padX = 5 * invScale;
          const padY = 3 * invScale;
          const bw = metrics.width + padX * 2;
          const bh = fontSize + padY * 2;

          ctx.fillStyle =
            egg.id === selectedEggId
              ? 'rgba(15, 118, 110, 0.94)'
              : egg.is_uncertain
                ? 'rgba(180, 83, 9, 0.92)'
                : egg.included
                  ? 'rgba(15, 23, 42, 0.84)'
                  : 'rgba(51, 65, 85, 0.72)';
          ctx.beginPath();
          ctx.roundRect(cx - bw / 2, cy - bh / 2, bw, bh, 4 * invScale);
          ctx.fill();

          ctx.fillStyle = '#ffffff';
          ctx.fillText(text, cx, cy);
        }
      }
    }

    if (splitLine && splitLine.length >= 2) {
      ctx.beginPath();
      ctx.moveTo(splitLine[0][0], splitLine[0][1]);
      for (let i = 1; i < splitLine.length; i++) {
        ctx.lineTo(splitLine[i][0], splitLine[i][1]);
      }
      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 2.5 * invScale;
      ctx.setLineDash([6 * invScale, 4 * invScale]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (polyDraft.length > 0) {
      ctx.beginPath();
      ctx.moveTo(polyDraft[0][0], polyDraft[0][1]);
      for (let i = 1; i < polyDraft.length; i++) {
        ctx.lineTo(polyDraft[i][0], polyDraft[i][1]);
      }
      if (cursorImgPos) {
        ctx.lineTo(cursorImgPos[0], cursorImgPos[1]);
      }
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2 * invScale;
      ctx.stroke();

      for (const [px, py] of polyDraft) {
        ctx.beginPath();
        ctx.arc(px, py, 4 * invScale, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.strokeStyle = '#0284c7';
        ctx.lineWidth = 1.5 * invScale;
        ctx.stroke();
      }
    }

    if (ellipseDraft) {
      const cx = (ellipseDraft.x1 + ellipseDraft.x2) / 2;
      const cy = (ellipseDraft.y1 + ellipseDraft.y2) / 2;
      const rx = Math.abs(ellipseDraft.x2 - ellipseDraft.x1) / 2;
      const ry = Math.abs(ellipseDraft.y2 - ellipseDraft.y1) / 2;
      if (rx > 1 && ry > 1) {
        ctx.beginPath();
        ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(56, 189, 248, 0.25)';
        ctx.fill();
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2 * invScale;
        ctx.stroke();
      }
    }

    if (scaleLine) {
      const { x1, y1, x2, y2 } = scaleLine;
      const dist = Math.hypot(x2 - x1, y2 - y1);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 3 * invScale;
      ctx.stroke();

      for (const [tx, ty] of [
        [x1, y1],
        [x2, y2],
      ]) {
        ctx.beginPath();
        ctx.arc(tx, ty, 4.5 * invScale, 0, Math.PI * 2);
        ctx.fillStyle = '#facc15';
        ctx.fill();
      }

      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 - 14 * invScale;
      const lbl = `${dist.toFixed(1)} px`;
      const fs = 12 * invScale;
      ctx.font = `600 ${fs}px "IBM Plex Sans", sans-serif`;
      const tw = ctx.measureText(lbl).width + 10 * invScale;
      const th = fs + 6 * invScale;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
      ctx.fillRect(mx - tw / 2, my - th / 2, tw, th);
      ctx.fillStyle = '#facc15';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(lbl, mx, my);
    }

    ctx.restore();
  }, [
    imgLoaded,
    view,
    slide,
    showMasks,
    showAxes,
    showLabels,
    showExcluded,
    selectedEggId,
    hoveredEggId,
    hoveredHandle,
    mergeIds,
    splitLine,
    polyDraft,
    cursorImgPos,
    ellipseDraft,
    scaleLine,
    axisDrag,
    tool,
  ]);

  useEffect(() => {
    const id = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(id);
  }, [draw]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const ro = new ResizeObserver(() => draw());
    ro.observe(container);
    return () => ro.disconnect();
  }, [draw]);

  // Non-passive wheel listener so preventDefault works cleanly and blocks Ctrl+wheel browser zoom
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      setView((prev) => {
        const nextScale = Math.min(12, Math.max(0.05, prev.scale * factor));
        const ratio = nextScale / prev.scale;
        return {
          scale: nextScale,
          x: mx - (mx - prev.x) * ratio,
          y: my - (my - prev.y) * ratio,
        };
      });
    };
    canvas.addEventListener('wheel', onWheel, { passive: false });
    return () => canvas.removeEventListener('wheel', onWheel);
  }, [slide?.slide_id]);

  const zoomAtCenter = useCallback((factor: number) => {
    const container = containerRef.current;
    if (!container) return;
    const cx = container.clientWidth / 2;
    const cy = container.clientHeight / 2;
    setView((prev) => {
      const nextScale = Math.min(12, Math.max(0.05, prev.scale * factor));
      const ratio = nextScale / prev.scale;
      return {
        scale: nextScale,
        x: cx - (cx - prev.x) * ratio,
        y: cy - (cy - prev.y) * ratio,
      };
    });
  }, []);

  const handleMouseDown = (e: React.MouseEvent) => {
    if (!slide) return;
    const [ix, iy] = screenToImg(e.clientX, e.clientY);

    if (e.button === 1 || e.button === 2) {
      setIsPanning(true);
      panStartRef.current = { mx: e.clientX, my: e.clientY, vx: view.x, vy: view.y };
      return;
    }

    if (tool === 'select') {
      // Check axis endpoint handles first for selected egg
      const handle = hitTestAxisHandle(ix, iy);
      if (handle) {
        const egg = slide.eggs.find((item) => item.id === handle.eggId);
        if (egg && egg.major_line.length === 2 && egg.minor_line.length === 2) {
          const a0 = egg.major_line[0];
          const a1 = egg.major_line[1];
          const b0 = egg.minor_line[0];
          const b1 = egg.minor_line[1];
          const la = Math.max(1e-3, Math.hypot(a1[0] - a0[0], a1[1] - a0[1]));
          const ux = (a1[0] - a0[0]) / la;
          const uy = (a1[1] - a0[1]) / la;
          let px = -uy;
          let py = ux;
          if (px * (b1[0] - b0[0]) + py * (b1[1] - b0[1]) < 0) {
            px = -px;
            py = -py;
          }
          const bmx = 0.5 * (b0[0] + b1[0]);
          const bmy = 0.5 * (b0[1] + b1[1]);
          const s = Math.max(0, Math.min(la, (bmx - a0[0]) * ux + (bmy - a0[1]) * uy));
          const interFrac = s / la;
          const ix0 = a0[0] + s * ux;
          const iy0 = a0[1] + s * uy;
          const t0 = (b0[0] - ix0) * px + (b0[1] - iy0) * py;
          const t1 = (b1[0] - ix0) * px + (b1[1] - iy0) * py;

          setAxisDrag({
            handle,
            majorLine: [
              [a0[0], a0[1]],
              [a1[0], a1[1]],
            ],
            minorLine: [
              [b0[0], b0[1]],
              [b1[0], b1[1]],
            ],
            interFrac,
            t0,
            t1,
            prevPerp: [px, py],
            moved: false,
          });
          return;
        }
      }

      const hit = hitTestEgg(ix, iy);
      if (hit) {
        onSelectEgg(hit.id);
      } else {
        onSelectEgg(null);
        setIsPanning(true);
        panStartRef.current = { mx: e.clientX, my: e.clientY, vx: view.x, vy: view.y };
      }
    } else if (tool === 'exclude') {
      const hit = hitTestEgg(ix, iy);
      if (hit) {
        onToggleExclude(hit, e.shiftKey);
      }
    } else if (tool === 'merge') {
      const hit = hitTestEgg(ix, iy);
      if (hit) {
        setMergeIds((prev) =>
          prev.includes(hit.id) ? prev.filter((id) => id !== hit.id) : [...prev, hit.id]
        );
      }
    } else if (tool === 'split') {
      setSplitLine([[ix, iy]]);
    } else if (tool === 'draw_ellipse') {
      setEllipseDraft({ x1: ix, y1: iy, x2: ix, y2: iy });
    } else if (tool === 'draw_poly') {
      const rx = Math.round(ix * 10) / 10;
      const ry = Math.round(iy * 10) / 10;
      if (polyDraft.length >= 3) {
        const [fx, fy] = polyDraft[0];
        if (Math.hypot(ix - fx, iy - fy) < 12 / view.scale) {
          onAddEgg(polyDraft);
          setPolyDraft([]);
          return;
        }
      }
      // Deduplicate rapid double-click vertices within 2 screen pixels of previous vertex
      if (polyDraft.length > 0) {
        const [lx, ly] = polyDraft[polyDraft.length - 1];
        if (Math.hypot(rx - lx, ry - ly) < Math.max(1.5, 2 / view.scale)) {
          return;
        }
      }
      setPolyDraft((prev) => [...prev, [rx, ry]]);
    } else if (tool === 'scale_bar') {
      setScaleLine({ x1: ix, y1: iy, x2: ix, y2: iy, finalized: false });
    }
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    const [ix, iy] = screenToImg(e.clientX, e.clientY);
    setCursorImgPos([ix, iy]);

    if (axisDrag && slide) {
      const clampedX = Math.max(0, Math.min(slide.width - 1, ix));
      const clampedY = Math.max(0, Math.min(slide.height - 1, iy));
      const pt: [number, number] = [
        Math.round(clampedX * 10) / 10,
        Math.round(clampedY * 10) / 10,
      ];
      setAxisDrag((prev) => {
        if (!prev) return null;
        if (prev.handle.which === 'major') {
          // Dragging red major endpoint rotates & resizes major freely, and rotates yellow minor strictly at 90 deg
          const nextMajor: [number, number][] = [prev.majorLine[0], prev.majorLine[1]];
          nextMajor[prev.handle.endpointIdx] = pt;
          const [a0, a1] = nextMajor;
          const la = Math.hypot(a1[0] - a0[0], a1[1] - a0[1]);
          if (la < 2) return prev;
          const ux = (a1[0] - a0[0]) / la;
          const uy = (a1[1] - a0[1]) / la;
          let px = -uy;
          let py = ux;
          if (px * prev.prevPerp[0] + py * prev.prevPerp[1] < 0) {
            px = -px;
            py = -py;
          }
          const intX = a0[0] + prev.interFrac * (a1[0] - a0[0]);
          const intY = a0[1] + prev.interFrac * (a1[1] - a0[1]);
          const clampPt = (x: number, y: number): [number, number] => [
            Math.round(Math.max(0, Math.min(slide.width - 1, x)) * 10) / 10,
            Math.round(Math.max(0, Math.min(slide.height - 1, y)) * 10) / 10,
          ];
          const nextMinor: [number, number][] = [
            clampPt(intX + prev.t0 * px, intY + prev.t0 * py),
            clampPt(intX + prev.t1 * px, intY + prev.t1 * py),
          ];
          return {
            ...prev,
            majorLine: nextMajor,
            minorLine: nextMinor,
            prevPerp: [px, py],
            moved: true,
          };
        } else {
          // Dragging yellow minor endpoint slides & resizes strictly perpendicular (90 deg) to red major axis
          const [a0, a1] = prev.majorLine;
          const la = Math.hypot(a1[0] - a0[0], a1[1] - a0[1]);
          if (la < 2) return prev;
          const ux = (a1[0] - a0[0]) / la;
          const uy = (a1[1] - a0[1]) / la;
          const [px, py] = prev.prevPerp;

          const s = Math.max(0, Math.min(la, (pt[0] - a0[0]) * ux + (pt[1] - a0[1]) * uy));
          const tDragged = (pt[0] - a0[0]) * px + (pt[1] - a0[1]) * py;
          const intX = a0[0] + s * ux;
          const intY = a0[1] + s * uy;

          const nextT0 = prev.handle.endpointIdx === 0 ? tDragged : prev.t0;
          const nextT1 = prev.handle.endpointIdx === 1 ? tDragged : prev.t1;
          // Prevent zero-length minor axis collapse
          if (Math.abs(nextT1 - nextT0) < 2) return prev;

          const clampPt = (x: number, y: number): [number, number] => [
            Math.round(Math.max(0, Math.min(slide.width - 1, x)) * 10) / 10,
            Math.round(Math.max(0, Math.min(slide.height - 1, y)) * 10) / 10,
          ];
          const nextMinor: [number, number][] = [
            clampPt(intX + nextT0 * px, intY + nextT0 * py),
            clampPt(intX + nextT1 * px, intY + nextT1 * py),
          ];
          return {
            ...prev,
            minorLine: nextMinor,
            interFrac: s / la,
            t0: nextT0,
            t1: nextT1,
            moved: true,
          };
        }
      });
      return;
    }

    if (isPanning) {
      const dx = e.clientX - panStartRef.current.mx;
      const dy = e.clientY - panStartRef.current.my;
      setView((prev) => ({
        ...prev,
        x: panStartRef.current.vx + dx,
        y: panStartRef.current.vy + dy,
      }));
      return;
    }

    if (splitLine) {
      setSplitLine((prev) => (prev ? [...prev, [ix, iy]] : null));
      return;
    }

    if (ellipseDraft) {
      setEllipseDraft((prev) => (prev ? { ...prev, x2: ix, y2: iy } : null));
      return;
    }

    if (scaleLine && !scaleLine.finalized) {
      let x2 = ix;
      let y2 = iy;
      if (e.shiftKey) {
        if (Math.abs(ix - scaleLine.x1) >= Math.abs(iy - scaleLine.y1)) {
          y2 = scaleLine.y1;
        } else {
          x2 = scaleLine.x1;
        }
      }
      setScaleLine((prev) => (prev ? { ...prev, x2, y2 } : null));
      return;
    }

    const handle = hitTestAxisHandle(ix, iy);
    setHoveredHandle(handle);
    if (!handle) {
      const hit = hitTestEgg(ix, iy);
      setHoveredEggId(hit ? hit.id : null);
    }
  };

  const finishPointerInteraction = useCallback(() => {
    if (axisDrag) {
      if (axisDrag.moved) {
        onUpdateEggAxes(axisDrag.handle.eggId, axisDrag.majorLine, axisDrag.minorLine);
      }
      setAxisDrag(null);
      return;
    }

    if (isPanning) {
      setIsPanning(false);
      return;
    }

    if (splitLine && slide) {
      if (splitLine.length >= 2) {
        let target: EggObject | null = null;
        // Sample interpolated points along every cut segment so fast drags never miss small eggs
        outer: for (let i = 0; i < splitLine.length - 1; i++) {
          const [x1, y1] = splitLine[i];
          const [x2, y2] = splitLine[i + 1];
          const segLen = Math.hypot(x2 - x1, y2 - y1);
          const steps = Math.max(2, Math.ceil(segLen / 4));
          for (let s = 0; s <= steps; s++) {
            const f = s / steps;
            const hit = hitTestEgg(x1 + (x2 - x1) * f, y1 + (y2 - y1) * f);
            if (hit) {
              target = hit;
              break outer;
            }
          }
        }
        if (target) {
          onSplitEgg(target.id, splitLine);
        }
      }
      setSplitLine(null);
      return;
    }

    if (ellipseDraft) {
      const cx = (ellipseDraft.x1 + ellipseDraft.x2) / 2;
      const cy = (ellipseDraft.y1 + ellipseDraft.y2) / 2;
      const rx = Math.abs(ellipseDraft.x2 - ellipseDraft.x1) / 2;
      const ry = Math.abs(ellipseDraft.y2 - ellipseDraft.y1) / 2;
      if (rx >= 4 && ry >= 4) {
        const pts: [number, number][] = [];
        const steps = 36;
        for (let i = 0; i < steps; i++) {
          const a = (i / steps) * Math.PI * 2;
          pts.push([
            Math.round((cx + Math.cos(a) * rx) * 10) / 10,
            Math.round((cy + Math.sin(a) * ry) * 10) / 10,
          ]);
        }
        onAddEgg(pts);
      }
      setEllipseDraft(null);
      return;
    }

    if (scaleLine && !scaleLine.finalized) {
      const dist = Math.hypot(scaleLine.x2 - scaleLine.x1, scaleLine.y2 - scaleLine.y1);
      if (dist >= 5) {
        setScaleLine((prev) => (prev ? { ...prev, finalized: true } : null));
      } else {
        setScaleLine(null);
      }
    }
  }, [
    axisDrag,
    isPanning,
    splitLine,
    slide,
    ellipseDraft,
    scaleLine,
    hitTestEgg,
    onUpdateEggAxes,
    onSplitEgg,
    onAddEgg,
  ]);

  // Attach window-level mouseup/blur while dragging or panning so releases outside canvas never stick
  const isPointerActive = Boolean(
    axisDrag || isPanning || splitLine || ellipseDraft || (scaleLine && !scaleLine.finalized)
  );
  useEffect(() => {
    if (!isPointerActive) return;
    const onWinUp = () => finishPointerInteraction();
    window.addEventListener('mouseup', onWinUp);
    window.addEventListener('blur', onWinUp);
    return () => {
      window.removeEventListener('mouseup', onWinUp);
      window.removeEventListener('blur', onWinUp);
    };
  }, [isPointerActive, finishPointerInteraction]);

  const handleMouseUp = () => {
    finishPointerInteraction();
  };

  const handleDoubleClick = () => {
    if (tool === 'draw_poly' && polyDraft.length >= 3) {
      // Ensure at least 3 distinct points before submitting
      const deduped = polyDraft.filter((pt, idx) => {
        if (idx === 0) return true;
        const prev = polyDraft[idx - 1];
        return Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) >= 1.0;
      });
      if (deduped.length >= 3) {
        onAddEgg(deduped);
        setPolyDraft([]);
      }
    }
  };

  const scalePixelDist = scaleLine
    ? Math.hypot(scaleLine.x2 - scaleLine.x1, scaleLine.y2 - scaleLine.y1)
    : 0;

  // Live Feret GMD readout while dragging axis handles
  const liveAxisInfo =
    axisDrag && slide
      ? (() => {
          const d1 =
            Math.hypot(
              axisDrag.majorLine[1][0] - axisDrag.majorLine[0][0],
              axisDrag.majorLine[1][1] - axisDrag.majorLine[0][1]
            ) * slide.scale_um_per_px;
          const d2 =
            Math.hypot(
              axisDrag.minorLine[1][0] - axisDrag.minorLine[0][0],
              axisDrag.minorLine[1][1] - axisDrag.minorLine[0][1]
            ) * slide.scale_um_per_px;
          const maj = Math.max(d1, d2);
          const min = Math.min(d1, d2);
          const gmd = Math.sqrt(maj * min);
          return { maj, min, gmd };
        })()
      : null;

  const cursorStyle = axisDrag
    ? 'move'
    : hoveredHandle
      ? 'move'
      : isPanning
        ? 'grabbing'
        : tool === 'select'
          ? hoveredEggId
            ? 'pointer'
            : 'grab'
          : 'crosshair';

  return (
    <div className="canvas-stage">
      {/* Toolbar */}
      <div className="canvas-toolbar">
        <div className="tool-group">
          <button
            className={`tool-btn ${tool === 'select' ? 'active' : ''}`}
            onClick={() => onToolChange('select')}
            title="Select egg, drag red/yellow axis handles, or drag background to pan"
          >
            <MousePointer2 size={15} />
            Select
          </button>
          <button
            className={`tool-btn ${tool === 'exclude' ? 'active' : ''}`}
            onClick={() => onToolChange('exclude')}
            title="Click egg to exclude/include (Shift+click to permanently delete)"
          >
            <Trash2 size={15} />
            Exclude
          </button>
          <button
            className={`tool-btn ${tool === 'merge' ? 'active' : ''}`}
            onClick={() => onToolChange('merge')}
            title="Click 2+ split pieces to merge into one egg"
          >
            <Merge size={15} />
            Merge
          </button>
          <button
            className={`tool-btn ${tool === 'split' ? 'active' : ''}`}
            onClick={() => onToolChange('split')}
            title="Drag a cut line across a merged egg to split it"
          >
            <Scissors size={15} />
            Split
          </button>
          <div className="tool-divider" />
          <button
            className={`tool-btn ${tool === 'draw_ellipse' ? 'active' : ''}`}
            onClick={() => onToolChange('draw_ellipse')}
            title="Click and drag to add an elliptical egg"
          >
            <Circle size={15} />
            Ellipse
          </button>
          <button
            className={`tool-btn ${tool === 'draw_poly' ? 'active' : ''}`}
            onClick={() => onToolChange('draw_poly')}
            title="Click vertices around a missed egg, double-click to close"
          >
            <Pentagon size={15} />
            Polygon
          </button>
          <div className="tool-divider" />
          <button
            className={`tool-btn ${tool === 'scale_bar' ? 'active' : ''}`}
            onClick={() => onToolChange('scale_bar')}
            title="Drag along the microscope scale bar to calibrate µm/px (hold Shift to snap horizontal)"
          >
            <Ruler size={15} />
            Scale bar
          </button>
          <div className="tool-divider" />
          <button
            className="tool-btn"
            disabled={!canUndo}
            style={!canUndo ? { opacity: 0.4, cursor: 'not-allowed' } : undefined}
            onClick={onUndo}
            title={`Undo (Ctrl+Z)${undoCount > 0 ? ` — ${undoCount} step${undoCount > 1 ? 's' : ''}` : ''}`}
          >
            <Undo2 size={15} />
            Undo
          </button>
          <button
            className="tool-btn"
            disabled={!canRedo}
            style={!canRedo ? { opacity: 0.4, cursor: 'not-allowed' } : undefined}
            onClick={onRedo}
            title={`Redo (Ctrl+Y)${redoCount > 0 ? ` — ${redoCount} step${redoCount > 1 ? 's' : ''}` : ''}`}
          >
            <Redo2 size={15} />
          </button>
        </div>

        <div className="tool-group">
          <button
            className={`tool-btn ${showMasks ? 'active' : ''}`}
            onClick={() => setShowMasks((v) => !v)}
            title="Toggle mask overlay"
          >
            {showMasks ? <Eye size={14} /> : <EyeOff size={14} />}
            Masks
          </button>
          <button
            className={`tool-btn ${showAxes ? 'active' : ''}`}
            onClick={() => setShowAxes((v) => !v)}
            title="Toggle Feret major/minor axis crosshairs"
          >
            <Crosshair size={14} />
            Axes
          </button>
          <button
            className={`tool-btn ${showLabels ? 'active' : ''}`}
            onClick={() => setShowLabels((v) => !v)}
            title="Toggle egg ID, GMD, and stage labels"
          >
            Labels
          </button>
          <button
            className={`tool-btn ${showExcluded ? 'active' : ''}`}
            onClick={() => setShowExcluded((v) => !v)}
            title="Show or hide excluded eggs"
          >
            Excluded
          </button>
          <div className="tool-divider" />
          <button
            className="tool-btn"
            onClick={() => zoomAtCenter(1 / 1.25)}
            title="Zoom out"
          >
            <ZoomOut size={14} />
          </button>
          <span
            className="tabular"
            style={{ fontSize: '0.8rem', minWidth: 42, textAlign: 'center' }}
          >
            {Math.round(view.scale * 100)}%
          </span>
          <button
            className="tool-btn"
            onClick={() => zoomAtCenter(1.25)}
            title="Zoom in"
          >
            <ZoomIn size={14} />
          </button>
          <button className="tool-btn" onClick={fitToView} title="Fit slide to view (F)">
            <Maximize2 size={14} />
          </button>
        </div>
      </div>

      {/* Viewport */}
      <div ref={containerRef} className="canvas-viewport">
        {!slide ? (
          <div className="canvas-empty">
            <p style={{ fontSize: '1rem', fontWeight: 500, color: '#e2e8f0' }}>
              Upload H&E histological slides to begin
            </p>
            <p style={{ maxWidth: 380 }}>
              Add JPG, PNG, or TIFF microscope photos in the left panel. Filenames like{' '}
              <code>230425WLT_LP48_01C_egg1</code> are parsed automatically into metadata.
            </p>
          </div>
        ) : (
          <canvas
            ref={canvasRef}
            style={{ cursor: cursorStyle }}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onDoubleClick={handleDoubleClick}
            onContextMenu={(e) => e.preventDefault()}
          />
        )}

        {/* Slide image loading overlay */}
        {slide && !imgLoaded && !imgError && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 10,
              color: '#cbd5e1',
              background: 'rgba(15, 20, 25, 0.55)',
              pointerEvents: 'none',
              zIndex: 8,
            }}
          >
            <Loader2 size={24} className="spin" />
            <span style={{ fontSize: '0.875rem', fontWeight: 500 }}>
              Loading slide image…
            </span>
          </div>
        )}

        {/* Slide image error overlay */}
        {slide && imgError && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 12,
              color: '#f8fafc',
              background: 'rgba(15, 20, 25, 0.82)',
              zIndex: 9,
              padding: 24,
              textAlign: 'center',
            }}
          >
            <AlertCircle size={26} color="#f87171" />
            <span style={{ fontSize: '0.9375rem', fontWeight: 500 }}>
              Failed to load slide preview
            </span>
            <button
              className="btn btn-primary btn-sm"
              onClick={() => setImgReloadSeq((n) => n + 1)}
            >
              <RefreshCw size={13} />
              Retry image
            </button>
          </div>
        )}

        {/* Top status pill for queued / running / error */}
        {slide && (slide.status === 'queued' || slide.status === 'running') && (
          <div
            style={{
              position: 'absolute',
              top: 12,
              left: '50%',
              transform: 'translateX(-50%)',
              zIndex: 10,
              display: 'inline-flex',
              alignItems: 'center',
              gap: 8,
              padding: '6px 14px',
              borderRadius: 999,
              background: 'rgba(15, 23, 42, 0.92)',
              border: '1px solid rgba(56, 189, 248, 0.4)',
              color: '#f8fafc',
              fontSize: '0.8125rem',
              fontWeight: 500,
              boxShadow: '0 6px 20px rgba(0, 0, 0, 0.35)',
              whiteSpace: 'nowrap',
              pointerEvents: 'none',
            }}
          >
            <span className={`status-dot ${slide.status}`} />
            <Loader2 size={14} className="spin" color="#38bdf8" />
            <span>
              {slide.status === 'running'
                ? 'Running Cellpose-SAM segmentation…'
                : 'Queued for Cellpose-SAM…'}
            </span>
          </div>
        )}

        {slide && slide.status === 'error' && (
          <div
            style={{
              position: 'absolute',
              top: 12,
              left: '50%',
              transform: 'translateX(-50%)',
              zIndex: 10,
              maxWidth: 'calc(100% - 24px)',
              display: 'inline-flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 10,
              padding: '7px 14px',
              borderRadius: 8,
              background: 'rgba(127, 29, 29, 0.94)',
              border: '1px solid rgba(248, 113, 113, 0.55)',
              color: '#fef2f2',
              fontSize: '0.8125rem',
              fontWeight: 500,
              boxShadow: '0 6px 20px rgba(0, 0, 0, 0.4)',
            }}
          >
            <AlertCircle size={15} color="#fca5a5" style={{ flexShrink: 0 }} />
            <span>
              Segmentation failed: {slide.error_message || 'Unknown error'}
            </span>
            {onRetrySegment && (
              <button
                className="btn btn-sm"
                style={{
                  height: 24,
                  padding: '0 8px',
                  background: '#ffffff',
                  color: '#991b1b',
                  borderColor: '#fecaca',
                  fontWeight: 600,
                }}
                onClick={onRetrySegment}
              >
                <RefreshCw size={12} />
                Retry
              </button>
            )}
          </div>
        )}

        {/* Live axis drag readout */}
        {liveAxisInfo && (
          <div className="canvas-banner tabular">
            <span>
              90° locked · D_max: <strong>{liveAxisInfo.maj.toFixed(4)} µm</strong> ⊥ D_perp:{' '}
              <strong>{liveAxisInfo.min.toFixed(4)} µm</strong> · Feret GMD:{' '}
              <strong>{liveAxisInfo.gmd.toFixed(4)} µm</strong>
            </span>
          </div>
        )}

        {/* Contextual bottom banners */}
        {!liveAxisInfo && tool === 'select' && selectedEggId !== null && (
          <div className="canvas-banner">
            <span>
              Drag red/yellow dots to adjust axes · Keys: <strong>1–5</strong> stage ·{' '}
              <strong>A</strong> atretic · <strong>N / X / S</strong> teach ML ·{' '}
              <strong>Tab</strong> next
            </span>
          </div>
        )}

        {tool === 'merge' && (
          <div className="canvas-banner">
            <span>
              Click 2 or more egg masks to merge ({mergeIds.length} selected)
            </span>
            <button
              className="btn btn-primary btn-sm"
              disabled={mergeIds.length < 2}
              onClick={() => {
                onMergeEggs(mergeIds);
                setMergeIds([]);
              }}
            >
              Merge selected
            </button>
            {mergeIds.length > 0 && (
              <button className="btn btn-sm" onClick={() => setMergeIds([])}>
                Clear
              </button>
            )}
          </div>
        )}

        {tool === 'split' && (
          <div className="canvas-banner">
            <span>Drag a cut line across an egg to split it into two pieces</span>
          </div>
        )}

        {tool === 'draw_poly' && (
          <div className="canvas-banner">
            <span>
              Click vertices around a missed egg ({polyDraft.length} pts) — double-click or press Enter to finish
            </span>
            {polyDraft.length >= 3 && (
              <button
                className="btn btn-primary btn-sm"
                onClick={() => {
                  onAddEgg(polyDraft);
                  setPolyDraft([]);
                }}
              >
                Finish egg
              </button>
            )}
            {polyDraft.length > 0 && (
              <button className="btn btn-sm" onClick={() => setPolyDraft([])}>
                Cancel
              </button>
            )}
          </div>
        )}

        {tool === 'exclude' && (
          <div className="canvas-banner">
            <span>
              Click an egg to toggle exclude/include · Hold Shift + click to permanently delete
            </span>
          </div>
        )}

        {tool === 'scale_bar' && (
          <div className="canvas-banner">
            {!scaleLine?.finalized ? (
              <span>
                Drag a line along the printed scale bar (hold Shift to snap horizontal; zoom in 200%+ for sub-pixel accuracy)
              </span>
            ) : (
              <>
                <span className="tabular">
                  Measured <strong>{scalePixelDist.toFixed(2)} px</strong> =
                </span>
                <input
                  className="input tabular"
                  style={{ width: 78, height: 28 }}
                  type="number"
                  step="any"
                  value={knownScaleUm}
                  onChange={(e) => setKnownScaleUm(e.target.value)}
                />
                <span>µm</span>
                {parseFloat(knownScaleUm) > 0 && scalePixelDist > 0 && (
                  <span className="tabular" style={{ color: '#94a3b8', fontSize: '0.78rem' }}>
                    ({(parseFloat(knownScaleUm) / scalePixelDist).toFixed(6)} µm/px)
                  </span>
                )}
                <button
                  className="btn btn-primary btn-sm"
                  onClick={() => {
                    const um = parseFloat(knownScaleUm);
                    if (um > 0 && scalePixelDist > 0) {
                      onCalibrateScale(scalePixelDist, um, false);
                      setScaleLine(null);
                      onToolChange('select');
                    }
                  }}
                >
                  Apply to slide
                </button>
                <button
                  className="btn btn-sm"
                  onClick={() => {
                    const um = parseFloat(knownScaleUm);
                    if (um > 0 && scalePixelDist > 0) {
                      onCalibrateScale(scalePixelDist, um, true);
                      setScaleLine(null);
                      onToolChange('select');
                    }
                  }}
                >
                  Apply to all
                </button>
                <button
                  className="btn btn-sm"
                  title="Save this calibrated µm/px as a reusable Objective Preset"
                  onClick={() => {
                    const um = parseFloat(knownScaleUm);
                    if (um > 0 && scalePixelDist > 0) {
                      onSaveScaleAsPreset(Number((um / scalePixelDist).toFixed(6)));
                    }
                  }}
                >
                  Save preset
                </button>
                <button className="btn btn-sm" onClick={() => setScaleLine(null)}>
                  Redo
                </button>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
