import type { AnalyzeResponse } from '../types/api';

const DEFAULT_API_URL = 'http://localhost:8000';

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_URL;
  const base = configured && configured.trim() ? configured.trim() : DEFAULT_API_URL;
  return base.replace(/\/+$/, '');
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
      `Backend is unavailable at ${baseUrl}. Make sure the FastAPI server is running.`,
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

  try {
    return (await response.json()) as AnalyzeResponse;
  } catch {
    throw new ApiClientError('Received an invalid JSON response from backend.', 'invalid_response');
  }
}
