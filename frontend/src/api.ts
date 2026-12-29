import type {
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

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) msg = String(body.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getStatus: () => request<SystemStatus>('/api/status'),

  listProjects: () => request<ProjectDetail[]>('/api/projects'),

  createProject: (name: string) =>
    request<ProjectDetail>('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    }),

  getProject: (projectId: string) =>
    request<ProjectDetail>(`/api/projects/${projectId}`),

  deleteProject: (projectId: string) =>
    request<{ ok: boolean }>(`/api/projects/${projectId}`, {
      method: 'DELETE',
    }),

  updatePresets: (projectId: string, presets: ScalePreset[]) =>
    request<ProjectDetail>(`/api/projects/${projectId}/presets`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(presets),
    }),

  detectScaleBar: (projectId: string, slideId: string) =>
    request<{
      found: boolean;
      line?: [[number, number], [number, number]];
      pixel_length?: number;
      has_ticks?: boolean;
      confidence?: number;
    }>(`/api/projects/${projectId}/slides/${slideId}/detect-scale-bar`, {
      method: 'POST',
    }),

  uploadSlides: (
    projectId: string,
    files: FileList | File[],
    autoSegment = false,
    maxDim?: number
  ) => {
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append('files', f));
    const params = new URLSearchParams();
    if (autoSegment) params.set('auto_segment', 'true');
    if (maxDim) params.set('max_dim', String(maxDim));
    const qs = params.toString() ? `?${params.toString()}` : '';
    return request<SlideData[]>(`/api/projects/${projectId}/slides${qs}`, {
      method: 'POST',
      body: fd,
    });
  },

  importFolder: (
    projectId: string,
    folder_path: string,
    recursive: boolean,
    auto_segment: boolean,
    settings?: SegmentationSettings
  ) =>
    request<{
      imported_count: number;
      skipped_count: number;
      project: ProjectDetail;
      first_slide: SlideData | null;
    }>(`/api/projects/${projectId}/import-folder`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        folder_path,
        recursive,
        auto_segment,
        settings: settings ?? null,
      }),
    }),

  cancelBatch: () =>
    request<{ ok: boolean; cancelled_queued: number }>('/api/batch/cancel', {
      method: 'POST',
    }),

  getSlide: (projectId: string, slideId: string) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}`),

  restoreSlide: (projectId: string, slideId: string, snapshot: SlideData) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/restore`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(snapshot),
    }),

  deleteSlide: (projectId: string, slideId: string) =>
    request<{ ok: boolean }>(`/api/projects/${projectId}/slides/${slideId}`, {
      method: 'DELETE',
    }),

  slideImageUrl: (projectId: string, slideId: string) =>
    `/api/projects/${projectId}/slides/${slideId}/image`,

  slideThumbUrl: (projectId: string, slideId: string) =>
    `/api/projects/${projectId}/slides/${slideId}/thumbnail`,

  updateMetadata: (projectId: string, slideId: string, metadata: SlideMetadata) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/metadata`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(metadata),
    }),

  reparseMetadata: (projectId: string, slideId: string) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/metadata/reparse`, {
      method: 'POST',
    }),

  updateAssessment: (
    projectId: string,
    slideId: string,
    assessment: OogenesisAssessment
  ) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/assessment`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(assessment),
    }),

  updateScale: (
    projectId: string,
    slideId: string,
    scale_um_per_px: number,
    magnification_preset: string,
    apply_to_all: boolean
  ) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/scale`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scale_um_per_px, magnification_preset, apply_to_all }),
    }),

  segmentSlide: (
    projectId: string,
    slideId: string,
    settings: SegmentationSettings
  ) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/segment`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    }),

  batchSegment: (
    projectId: string,
    settings?: SegmentationSettings,
    slide_ids?: string[]
  ) =>
    request<ProjectDetail>(`/api/projects/${projectId}/batch-segment`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ settings: settings ?? null, slide_ids: slide_ids ?? null }),
    }),

  addEgg: (projectId: string, slideId: string, polygon: [number, number][], tag = 'oocyte') =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/eggs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ polygon, tag }),
    }),

  updateEgg: (
    projectId: string,
    slideId: string,
    eggId: number,
    patch: {
      included?: boolean;
      excluded_reason?: string;
      tag?: string;
      oogenesis_stage?: string;
      note?: string;
      human_label?: MLClass;
    }
  ) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/eggs/${eggId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }),

  updateEggAxes: (
    projectId: string,
    slideId: string,
    eggId: number,
    major_line: [number, number][],
    minor_line: [number, number][]
  ) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/eggs/${eggId}/axes`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ major_line, minor_line }),
    }),

  resetEggAxes: (projectId: string, slideId: string, eggId: number) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/eggs/${eggId}/axes/reset`, {
      method: 'POST',
    }),

  deleteEgg: (projectId: string, slideId: string, eggId: number) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/eggs/${eggId}`, {
      method: 'DELETE',
    }),

  mergeEggs: (projectId: string, slideId: string, eggIds: number[]) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/eggs/merge`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ egg_ids: eggIds }),
    }),

  splitEgg: (projectId: string, slideId: string, eggId: number, line: [number, number][]) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/eggs/split`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ egg_id: eggId, line }),
    }),

  applyFilters: (
    projectId: string,
    slideId: string,
    filters: {
      min_diameter_um: number;
      max_diameter_um: number;
      exclude_border: boolean;
      require_nucleus: boolean;
      min_circularity: number;
    }
  ) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/filters`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(filters),
    }),

  // ML human-in-the-loop endpoints
  getMLStatus: () => request<MLModelStatus>('/api/ml/status'),

  labelEgg: (projectId: string, slideId: string, eggId: number, label: MLClass) =>
    request<{ slide: SlideData; ml_status: MLModelStatus }>(
      `/api/projects/${projectId}/slides/${slideId}/eggs/${eggId}/label`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ label }),
      }
    ),

  trainML: (projectId?: string, slideId?: string, repredictProject = false) =>
    request<{ ml_status: MLModelStatus; slide: SlideData | null }>('/api/ml/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project_id: projectId ?? null,
        slide_id: slideId ?? null,
        repredict_project: repredictProject,
      }),
    }),

  predictSlideML: (projectId: string, slideId: string) =>
    request<SlideData>(`/api/projects/${projectId}/slides/${slideId}/ml-predict`, {
      method: 'POST',
    }),

  resetML: () =>
    request<MLModelStatus>('/api/ml/reset', {
      method: 'DELETE',
    }),

  exportCsvUrl: (projectId: string, includeExcluded = false) =>
    `/api/projects/${projectId}/export/csv?include_excluded=${includeExcluded}`,

  exportExcelUrl: (projectId: string, includeExcluded = false) =>
    `/api/projects/${projectId}/export/excel?include_excluded=${includeExcluded}`,

  exportOverlayUrl: (projectId: string, slideId: string, includeExcluded = false) =>
    `/api/projects/${projectId}/slides/${slideId}/export/overlay?include_excluded=${includeExcluded}`,
};
