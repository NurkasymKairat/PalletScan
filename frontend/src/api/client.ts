import type { AnalyzeResponse } from '../types/api';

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

function describeBaseUrl(baseUrl: string): string {
  return baseUrl || 'the Vite dev proxy target (VITE_PROXY_TARGET, default http://localhost:8000)';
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

export async function analyzeLot(
  photo: File,
  listingText: string,
  signal?: AbortSignal,
): Promise<AnalyzeResponse> {
  const baseUrl = getApiBaseUrl();
  const formData = new FormData();
  formData.append('photo', photo);

  const trimmedText = listingText.trim();
  if (trimmedText.length > 0) {
    formData.append('listing_text', trimmedText);
  }

  let response: Response;
  try {
    response = await fetch(`${baseUrl}/api/analyze`, {
      method: 'POST',
      body: formData,
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiClientError(
      `Backend is unavailable at ${describeBaseUrl(baseUrl)}. Make sure the FastAPI server is running.`,
      'network',
    );
  }

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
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

  let data: unknown;
  try {
    data = await response.json();
  } catch {
    throw new ApiClientError('Received an invalid JSON response from backend.', 'invalid_response');
  }
  if (!isAnalyzeResponse(data)) {
    throw new ApiClientError(
      'Backend response does not match the expected format (see docs/API.md).',
      'invalid_response',
    );
  }
  return data;
}

/** Minimal structural check so a wrong server (or proxy page) cannot crash the results view. */
function isAnalyzeResponse(data: unknown): data is AnalyzeResponse {
  if (typeof data !== 'object' || data === null) return false;
  const d = data as Record<string, unknown>;
  const obj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null;
  return (
    obj(d.image) &&
    typeof d.image.width === 'number' &&
    typeof d.image.height === 'number' &&
    Array.isArray(d.detections) &&
    obj(d.summary) &&
    Array.isArray(d.summary.by_class) &&
    obj(d.pricing) &&
    Array.isArray(d.pricing.notes) &&
    obj(d.meta)
  );
}
