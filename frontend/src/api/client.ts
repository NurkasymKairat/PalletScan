import { en, type Messages } from '../i18n';
import type {
  AnalyzeResponse,
  Meta,
  ModelMode,
  PhotoResult,
  RepriceRequest,
  RepriceResponse,
  TextLanguage,
} from '../types/api';

const DEFAULT_API_URL = 'http://localhost:8000';

/**
 * Backend base URL. `VITE_API_URL` wins; otherwise the dev server uses same-origin requests
 * (forwarded by the Vite proxy, see vite.config.ts) and production builds use DEFAULT_API_URL.
 */
export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_URL;
  if (configured && configured.trim()) {
    return configured.trim().replace(/\/+$/, '');
  }
  return import.meta.env.DEV ? '' : DEFAULT_API_URL;
}

function describeBaseUrl(baseUrl: string, t: Messages): string {
  return baseUrl || t.proxy;
}

export class ApiClientError extends Error {
  readonly kind: 'network' | 'http' | 'invalid_response';
  readonly status?: number;

  constructor(
    message: string,
    kind: 'network' | 'http' | 'invalid_response',
    status?: number,
  ) {
    super(message);
    this.name = 'ApiClientError';
    this.kind = kind;
    this.status = status;
  }
}

/** Upload limits of POST /api/analyze (docs/API.md); checked client-side before uploading. */
export const MAX_PHOTOS = 10;
export const MAX_PHOTO_BYTES = 15 * 1024 * 1024;
export const MAX_TOTAL_BYTES = 80 * 1024 * 1024;

async function sendRequest(url: string, init: RequestInit, baseUrl: string, t: Messages): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiClientError(
      t.network(describeBaseUrl(baseUrl, t)),
      'network',
    );
  }

  if (!response.ok) {
    let detail = t.status(response.status);
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body?.detail === 'string' && body.detail.trim()) {
        detail = body.detail;
      } else if (Array.isArray(body?.detail)) {
        detail = body.detail
          .map((item) =>
            typeof item === 'object' && item && 'msg' in item
              ? String((item as { msg: unknown }).msg)
              : JSON.stringify(item),
          )
          .join('; ');
      }
    } catch {
      if (response.statusText) {
        detail = `${response.status} ${response.statusText}`;
      }
    }
    throw new ApiClientError(detail, 'http', response.status);
  }

  try {
    return await response.json();
  } catch {
    throw new ApiClientError(t.invalidJson, 'invalid_response');
  }
}

function invalidFormat(t: Messages): ApiClientError {
  return new ApiClientError(
    t.invalidFormat,
    'invalid_response',
  );
}

export type NormalizedAnalyzeResponse = AnalyzeResponse & {
  photos: PhotoResult[];
  meta: Meta & { model_mode: ModelMode };
};

/**
 * Analyze a lot of 1..10 photos. The response always has `photos`: an older backend that only
 * returns top-level `image`/`detections` is mapped to a single photo. `meta.model_mode` is
 * always set (inferred when the backend does not send it).
 */
export async function analyzeLot(
  photos: File[],
  listingText: string,
  signal?: AbortSignal,
  t: Messages = en,
  options: { lang?: TextLanguage; palletSize?: string | null } = {},
): Promise<NormalizedAnalyzeResponse> {
  const baseUrl = getApiBaseUrl();
  const formData = new FormData();
  for (const photo of photos) {
    formData.append('photos', photo);
  }

  const trimmedText = listingText.trim();
  if (trimmedText.length > 0) {
    formData.append('listing_text', trimmedText);
  }
  if (options.palletSize) formData.append('pallet_size', options.palletSize);
  if (options.lang) formData.append('lang', options.lang);

  const data = await sendRequest(
    `${baseUrl}/api/analyze`,
    { method: 'POST', body: formData, signal },
    baseUrl,
    t,
  );
  if (!isAnalyzeResponse(data)) {
    throw invalidFormat(t);
  }
  const normalized = normalizePhotos(data, photos[0]?.name ?? 'photo');
  return {
    ...data,
    photos: normalized,
    meta: { ...data.meta, model_mode: resolveModelMode(data.meta, normalized) },
  };
}

/**
 * `meta.model_mode` when the backend sends a known value. Otherwise (older backend, or a value
 * this client does not know) it is inferred: `stack_block` when any photo has stacks,
 * `count_only` when there is at least one detection and every detection has `type` and `grade`
 * "unknown", else `classified`.
 */
export function resolveModelMode(
  meta: Partial<Meta> | null | undefined,
  photos: (Pick<PhotoResult, 'detections'> & { stacks?: unknown })[],
): ModelMode {
  const mode = meta?.model_mode;
  if (mode === 'count_only' || mode === 'classified' || mode === 'stack_block') return mode;
  if (photos.some((p) => Array.isArray(p.stacks) && p.stacks.length > 0)) return 'stack_block';
  const detections = photos.flatMap((p) => p.detections);
  return detections.length > 0 &&
    detections.every((d) => d.type === 'unknown' && d.grade === 'unknown')
    ? 'count_only'
    : 'classified';
}

/** Recompute summary/pricing/explanation for the given included photos, without re-uploading. */
export async function repriceLot(
  request: RepriceRequest,
  signal?: AbortSignal,
  t: Messages = en,
): Promise<RepriceResponse> {
  const baseUrl = getApiBaseUrl();
  const data = await sendRequest(
    `${baseUrl}/api/reprice`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
      signal,
    },
    baseUrl,
    t,
  );
  if (!isRepriceResponse(data)) {
    throw invalidFormat(t);
  }
  return data;
}

/** `photos` from the response, or one photo built from the deprecated top-level fields. */
export function normalizePhotos(data: AnalyzeResponse, fallbackFilename: string): PhotoResult[] {
  if (Array.isArray(data.photos) && data.photos.length > 0) {
    return [...data.photos].sort((a, b) => a.index - b.index);
  }
  return [
    {
      index: 0,
      filename: fallbackFilename,
      image: data.image,
      detections: data.detections,
      count: data.detections.length,
      included: true,
      duplicate_of: null,
    },
  ];
}

const obj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null;

const isImageInfo = (v: unknown): boolean =>
  obj(v) && typeof v.width === 'number' && typeof v.height === 'number';

function isPhotoResult(v: unknown): boolean {
  return (
    obj(v) &&
    typeof v.index === 'number' &&
    isImageInfo(v.image) &&
    Array.isArray(v.detections) &&
    typeof v.included === 'boolean'
  );
}

function hasSummaryAndPricing(d: Record<string, unknown>): boolean {
  return (
    obj(d.summary) &&
    Array.isArray(d.summary.by_class) &&
    obj(d.pricing) &&
    Array.isArray(d.pricing.notes)
  );
}

/** Minimal structural check so a wrong server (or proxy page) cannot crash the results view. */
function isAnalyzeResponse(data: unknown): data is AnalyzeResponse {
  if (!obj(data)) return false;
  const hasPhotos =
    Array.isArray(data.photos) && data.photos.length > 0 && data.photos.every(isPhotoResult);
  const hasLegacyImage = isImageInfo(data.image) && Array.isArray(data.detections);
  return (hasPhotos || hasLegacyImage) && hasSummaryAndPricing(data) && obj(data.meta);
}

function isRepriceResponse(data: unknown): data is RepriceResponse {
  return obj(data) && hasSummaryAndPricing(data) && typeof data.explanation === 'string';
}
