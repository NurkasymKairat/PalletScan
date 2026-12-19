/** Strict TypeScript types matching docs/API.md and backend/app/schemas.py. */

/** `unknown` when the model does not determine it (always so in count-only mode). */
export type PalletType = 'euro' | 'standard' | 'unknown';
/** `unknown` when the model does not determine it (always so in count-only mode). */
export type PalletGrade = 'grade_1' | 'grade_2' | 'needs_repair' | 'unknown';
/**
 * `count_only`: the model only counts pallets (every detection is unknown/unknown and pricing
 * uses one flat per-pallet price); `classified`: type and grade per pallet.
 */
export type ModelMode = 'count_only' | 'classified';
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
  /**
   * Missing in responses from an older backend; `analyzeLot` fills it in
   * (see `resolveModelMode` in api/client.ts).
   */
  model_mode?: ModelMode;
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
