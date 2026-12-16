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

export interface AnalyzeResponse {
  image: ImageInfo;
  detections: Detection[];
  summary: Summary;
  listing: Listing | null;
  pricing: PricingResult;
  explanation: string;
  meta: Meta;
}

export interface HealthResponse {
  status: 'ok';
  detector: DetectorKind;
  llm_provider: LlmProvider;
}
