/** Strict TypeScript types matching docs/API.md and backend/app/schemas.py. */

/** `unknown` when the model does not determine it (always so in count-only mode). */
export type PalletType = 'euro' | 'standard' | 'unknown';
/** `unknown` when the model does not determine it (always so in count-only mode). */
export type PalletGrade = 'grade_1' | 'grade_2' | 'needs_repair' | 'unknown';
/**
 * `count_only`: the model only counts pallets (every detection is unknown/unknown and pricing
 * uses one flat per-pallet price); `classified`: type and grade per pallet; `stack_block`: the
 * model finds stacks and the corner blocks on one vertical edge (one block per pallet; pallets are
 * stacked in nested pairs), each stack is counted from its blocks or estimated, and priced like
 * `count_only`.
 */
export type ModelMode = 'count_only' | 'classified' | 'stack_block';

/**
 * How a stack's count was obtained: `blocks` = counted from the edge blocks (short face or corner:
 * the two blocks of a pair side by side), `pairs` = counted from the long side (one block per pair
 * visible: 2 × layers − 1, can be off by one), `height` = estimated from the stack height,
 * `default` = assumed a full stack, `manual` = set by the user.
 */
export type StackMethod = 'blocks' | 'pairs' | 'height' | 'default' | 'manual';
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

/** One stack of a photo in `stack_block` mode (`photos[i].stacks`). */
export interface Stack {
  /** Unique across the lot. */
  id: number;
  /** `null` for the unassigned group. */
  box: Box | null;
  confidence: number | null;
  count: number;
  method: StackMethod;
  /** The count is an estimate (far stack, too small to count block by block). */
  estimated: boolean;
  /** Ids of this photo's block detections that belong to the stack (the counted edge). */
  block_ids: number[];
  /** Layers of the counted edge (methods `blocks` / `pairs` only). */
  layers?: number;
  /** Groups blocks found outside any stack box; its `box` is null. */
  unassigned?: true;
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
  /**
   * Pallet size (mm, e.g. `1200x800`) whose price is used for unsorted pallets; `null` when the
   * price table has no sizes. Missing in responses from an older backend.
   */
  pallet_size?: string | null;
  notes: string[];
}

/** A pallet size the user can choose for unsorted pallets (`pallet_sizes` in /api/analyze). */
export interface PalletSizeOption {
  /** Size in millimetres, e.g. `1200x800`. */
  size: string;
  /** Price per pallet of this size. */
  price: number;
}

/** Language of the server's explanation and notes. */
export type TextLanguage = 'ru' | 'en';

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
  /**
   * `stack_block` mode only: the stacks of this photo; `detections` are then the edge blocks
   * and `count` is the sum of the stack counts.
   */
  stacks?: Stack[];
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
  /** Sizes from the price table (empty or missing: no size choice). */
  pallet_sizes?: PalletSizeOption[];
}

/** POST /api/reprice request: recompute summary/pricing for a new set of included photos. */
export interface RepriceRequest {
  photos: { index: number; included: boolean; detections: Detection[]; stacks?: Stack[] }[];
  listing: Listing | null;
  /** Size of the unsorted pallets; omitted or null = the server's default size. */
  pallet_size?: string | null;
  /** Language of explanation and notes (server default: `en`). */
  lang?: TextLanguage;
}

export interface RepriceResponse {
  summary: Summary;
  pricing: PricingResult;
  explanation: string;
  /** `stack_block` mode: the recomputed count of every photo. */
  photos?: { index: number; count: number }[];
}

export interface HealthResponse {
  status: 'ok';
  detector: DetectorKind;
  llm_provider: LlmProvider;
}
