/** Strict TypeScript types matching docs/API.md and backend/app/schemas.py. */

export type PalletType = 'euro' | 'standard';
export type PalletGrade = 'grade_1' | 'grade_2' | 'needs_repair';
export type Verdict = 'good_deal' | 'fair' | 'overpriced' | 'unknown';
export type DetectorKind = 'yolo' | 'mock';
export type LlmProvider = 'openai' | 'anthropic' | 'none';

export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  id: number;
  box: Box;
  type: PalletType;
  grade: PalletGrade;
  confidence: number;
}

export interface ImageInfo {
  width: number;
  height: number;
}

export interface ClassSummary {
  type: PalletType;
  grade: PalletGrade;
  count: number;
  unit_price: number;
  subtotal: number;
}

export interface Summary {
  total: number;
  by_class: ClassSummary[];
}

export interface Listing {
  claimed_quantity: number | null;
  city: string | null;
  seller_price: number | null;
  currency: string | null;
}

export interface PricingResult {
  suggested_price: number;
  currency: string;
  price_per_pallet_avg: number | null;
  seller_price: number | null;
  difference_pct: number | null;
  verdict: Verdict;
  quantity_mismatch: boolean;
  notes: string[];
}

export interface Meta {
  model_version: string;
  detector: DetectorKind;
  llm_provider: LlmProvider;
}

/** One uploaded photo of a multi-photo lot (`photos[]` in POST /api/analyze). */
export interface PhotoResult {
  /** Position of the photo in the upload order (0-based). */
  index: number;
  filename: string;
  image: ImageInfo;
  /** Detection ids are unique across the whole lot. */
  detections: Detection[];
  count: number;
  /** Whether the photo is counted in `summary` and `pricing`. */
  included: boolean;
  /** Index of the photo this one looks like a near-duplicate of (then `included` is false). */
  duplicate_of: number | null;
}

export interface AnalyzeResponse {
  /** Deprecated: same as the first photo. Use `photos`. */
  image: ImageInfo;
  /** Deprecated: same as the first photo. Use `photos`. */
  detections: Detection[];
  /** Missing in responses from an older single-photo backend. */
  photos?: PhotoResult[];
  summary: Summary;
  listing: Listing | null;
  pricing: PricingResult;
  explanation: string;
  meta: Meta;
}

/** POST /api/reprice request: recompute summary/pricing for a new set of included photos. */
export interface RepriceRequest {
  photos: { index: number; included: boolean; detections: Detection[] }[];
  listing: Listing | null;
}

export interface RepriceResponse {
  summary: Summary;
  pricing: PricingResult;
  explanation: string;
}

export interface HealthResponse {
  status: 'ok';
  detector: DetectorKind;
  llm_provider: LlmProvider;
}
