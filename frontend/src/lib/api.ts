export type GeographicInfo = {
  crs: string | null;
  affine_transform: number[] | null;
  bounds: number[] | null;
  resolution: number[] | null;
  driver: string | null;
};

export type ImageInspection = {
  format: string;
  width: number;
  height: number;
  channel_count: number;
  dtype: string;
  bit_depth_per_channel: number[];
  category: string;
  spectral_bands: (string | null)[];
  spectral_band: string | null;
  geographic: GeographicInfo;
  nodata_values: (number | null)[];
  valid_pixel_percent: number;
  metadata: Record<string, string>;
};

export type ModelCapability = {
  id: string;
  label: string;
  categories: string[];
  scales: number[];
  native_ai_scales: number[];
  limitations: string[];
  available: boolean;
};

export type SystemInfo = {
  python_version: string;
  platform: string;
  pytorch_version: string;
  cuda_available: boolean;
  gpu_name: string | null;
  gpu_vram_bytes: number | null;
  device_default: "cpu" | "cuda";
};

export type HealthInfo = {
  status: "ok" | "not_ready";
  queue_depth: number;
  active_job: boolean;
};

export type ImageResource = {
  image_id: string;
  access_token: string;
  inspection: ImageInspection;
  file_name: string;
  saved_at: number;
};

export type ReferenceMetrics = {
  pooled?: { psnr_db?: number; ssim?: number; mae?: number } | null;
} | null;

export type JobResult = {
  input_dimensions: [number, number];
  output_dimensions: [number, number];
  selected_model: string;
  scaling_factor: number;
  native_ai_scaling: boolean;
  processing_method: string;
  elapsed_seconds: number;
  device: string;
  warnings: string[];
  reference_metrics?: ReferenceMetrics;
};

export type Job = {
  job_id: string;
  image_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  created_at: string;
  updated_at: string;
  request: Record<string, unknown>;
  result: JobResult | null;
  error: string | null;
};

export type UploadResponse = {
  image_id: string;
  access_token: string;
  inspection: ImageInspection;
};

export type EnhancePayload = {
  image_id: string;
  reference_image_id?: string;
  confirm_reference_pairing?: boolean;
  model: string;
  scale: number;
  device: "auto" | "cpu" | "cuda";
  confirm_nir: boolean;
};

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

const API_BASE = (process.env.NEXT_PUBLIC_SATVISION_API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

async function request<T>(path: string, init: RequestInit = {}, token?: string, passStatuses: number[] = []): Promise<T> {
  const headers = new Headers(init.headers);
  if (token) headers.set("X-Resource-Token", token);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers, cache: "no-store" });
  } catch {
    throw new ApiError("SatVision backend is offline. Start the local FastAPI service and retry.", 0);
  }
  if (!response.ok && !passStatuses.includes(response.status)) {
    let detail = `Backend request failed (${response.status}).`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // Use the bounded generic error when the backend did not return JSON.
    }
    throw new ApiError(detail, response.status);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

async function requestBlob(path: string, token: string): Promise<Blob> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "X-Resource-Token": token },
    cache: "no-store",
  }).catch(() => {
    throw new ApiError("SatVision backend is offline. Start the local FastAPI service and retry.", 0);
  });
  if (!response.ok) throw new ApiError(`File request failed (${response.status}).`, response.status);
  return response.blob();
}

export const api = {
  health: () => request<HealthInfo>("/api/v1/health", {}, undefined, [503]),
  system: () => request<SystemInfo>("/api/v1/system"),
  models: () => request<{ models: ModelCapability[] }>("/api/v1/models"),
  upload: async (file: File): Promise<UploadResponse> => {
    const body = new FormData();
    body.append("file", file, file.name);
    return request<UploadResponse>("/api/v1/images/upload", { method: "POST", body });
  },
  sourcePreview: (imageId: string, token: string) =>
    requestBlob(`/api/v1/images/${encodeURIComponent(imageId)}/preview`, token),
  image: (imageId: string, token: string) =>
    request<{ image_id: string; inspection: ImageInspection; uploaded_at: string; file_size_bytes: number }>(
      `/api/v1/images/${encodeURIComponent(imageId)}`,
      {},
      token,
    ),
  enhance: async (payload: EnhancePayload, token: string, referenceToken?: string) => {
    const headers = new Headers({ "X-Resource-Token": token });
    if (referenceToken) headers.set("X-Reference-Token", referenceToken);
    return request<{ job_id: string; status: "queued"; queue_position: number }>(
      "/api/v1/enhance",
      { method: "POST", headers, body: JSON.stringify(payload) },
    );
  },
  job: (jobId: string, token: string) =>
    request<Job>(`/api/v1/jobs/${encodeURIComponent(jobId)}`, {}, token),
  outputPreview: (jobId: string, token: string) =>
    requestBlob(`/api/v1/jobs/${encodeURIComponent(jobId)}/preview`, token),
  download: (jobId: string, token: string) =>
    requestBlob(`/api/v1/jobs/${encodeURIComponent(jobId)}/download`, token),
  history: (token: string, limit = 100, offset = 0) =>
    request<{ items: Job[]; limit: number; offset: number; total: number }>(
      `/api/v1/history?limit=${limit}&offset=${offset}`,
      {},
      token,
    ),
  deleteJob: (jobId: string, token: string) =>
    request<void>(`/api/v1/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" }, token),
};

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return "Not reported";
  const gib = bytes / 1024 ** 3;
  return gib >= 0.1 ? `${gib.toFixed(2)} GiB` : `${(bytes / 1024 ** 2).toFixed(0)} MiB`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "Not reported";
  if (seconds < 60) return `${seconds.toFixed(2)} s`;
  return `${Math.floor(seconds / 60)}m ${(seconds % 60).toFixed(0)}s`;
}
