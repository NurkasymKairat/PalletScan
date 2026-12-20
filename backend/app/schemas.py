"""Pydantic models for the public API contract."""

from __future__ import annotations

from typing import Literal

from pydantic import (BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_serializer,
                      model_validator)

from . import config

# "unknown" comes from a count-only model: type and grade are then BOTH "unknown".
PalletType = Literal["euro", "standard", "unknown"]
PalletGrade = Literal["grade_1", "grade_2", "needs_repair", "unknown"]
Verdict = Literal["good_deal", "fair", "overpriced", "unknown"]
ModelMode = Literal["count_only", "classified", "stack_block"]
# How a stack's pallet count was obtained (stack_block model). blocks/pairs are counted from the
# stack's own edge blocks (pairs: from the long side, can be off by one); height/default are estimates.
StackMethod = Literal["blocks", "pairs", "height", "default", "manual"]
# Language of explanation and notes.
Language = Literal["en", "ru"]
MAX_STACK_COUNT = 500
MAX_STACKS_PER_PHOTO = 60


def _check_type_grade(ptype: str, grade: str) -> None:
    """Type and grade are either both known or both "unknown" (count-only model)."""
    if (ptype == config.UNKNOWN) != (grade == config.UNKNOWN):
        raise ValueError(
            f"type {ptype!r} with grade {grade!r}: type and grade must both be 'unknown' "
            "(count-only model) or both be known"
        )


class Box(BaseModel):
    """Absolute pixel coordinates in the original (EXIF-corrected) image."""

    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    id: int
    box: Box
    type: PalletType
    grade: PalletGrade
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _type_grade(self) -> Detection:
        _check_type_grade(self.type, self.grade)
        return self


class ImageInfo(BaseModel):
    width: int
    height: int


class ClassSummary(BaseModel):
    type: PalletType
    grade: PalletGrade
    count: int
    unit_price: int
    subtotal: int


class Summary(BaseModel):
    total: int
    by_class: list[ClassSummary]


class Listing(BaseModel):
    claimed_quantity: int | None = None
    city: str | None = None
    seller_price: int | None = None  # whole-lot price
    currency: str | None = None


class PricingResult(BaseModel):
    suggested_price: int
    currency: str
    price_per_pallet_avg: float | None
    seller_price: int | None
    difference_pct: float | None
    verdict: Verdict
    quantity_mismatch: bool
    # Pallet size whose price is used for unsorted pallets ("1200x800"); null when the price
    # table has no sizes.
    pallet_size: str | None = None
    notes: list[str] = Field(default_factory=list)


class Meta(BaseModel):
    model_version: str
    detector: str
    llm_provider: str
    # count_only: the model only counts pallets (all detections unknown/unknown, flat price).
    model_mode: ModelMode


class StackResult(BaseModel):
    """One counted stack (stack_block model), or the pseudo-entry for blocks outside every stack
    (`unassigned: true`, `box`/`confidence` null). `block_ids` are detection ids of the lot."""

    id: int
    box: Box | None
    confidence: float | None
    count: int
    method: StackMethod
    estimated: bool
    block_ids: list[int]
    unassigned: bool = False
    # Layers of the counted edge (methods blocks / pairs); omitted otherwise.
    layers: int | None = None

    @model_serializer(mode="wrap")
    def _drop_false_unassigned(self, handler):
        data = handler(self)
        if not data.get("unassigned"):
            data.pop("unassigned", None)
        if data.get("layers") is None:
            data.pop("layers", None)
        return data


class PhotoResult(BaseModel):
    """One uploaded photo of a lot. Detection ids are unique across the whole lot."""

    index: int
    filename: str
    image: ImageInfo
    detections: list[Detection]
    count: int
    included: bool
    duplicate_of: int | None = None
    # stack_block model only; absent from the JSON in the other modes.
    stacks: list[StackResult] | None = None

    @model_serializer(mode="wrap")
    def _drop_absent_stacks(self, handler):
        data = handler(self)
        if data.get("stacks") is None:
            data.pop("stacks", None)
        return data


class PalletSizeOption(BaseModel):
    """A pallet size the user can choose for unsorted pallets, with its price per pallet."""

    size: str
    price: int


class AnalyzeResponse(BaseModel):
    # Deprecated: the first photo's image and detections (single-photo clients).
    image: ImageInfo
    detections: list[Detection]
    summary: Summary
    listing: Listing | None
    pricing: PricingResult
    explanation: str
    meta: Meta
    photos: list[PhotoResult]
    # Sizes from the price table (empty when it has none); pricing.pallet_size is the one used.
    pallet_sizes: list[PalletSizeOption] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# POST /api/reprice: input is client-controlled, so it is validated strictly.
# Unknown keys on photos/detections are ignored (clients may send the objects they
# received from /api/analyze); unknown top-level or listing keys are rejected.
# ---------------------------------------------------------------------------

MAX_COORD = 100_000.0
MAX_REPRICE_PHOTOS = config.MAX_PHOTOS
MAX_REPRICE_DETECTIONS = config.MAX_LOT_DETECTIONS


class RepriceBox(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    x1: float = Field(ge=0, le=MAX_COORD)
    y1: float = Field(ge=0, le=MAX_COORD)
    x2: float = Field(ge=0, le=MAX_COORD)
    y2: float = Field(ge=0, le=MAX_COORD)

    @model_validator(mode="after")
    def _ordered(self) -> RepriceBox:
        if not (self.x1 < self.x2 and self.y1 < self.y2):
            raise ValueError("box must have x1 < x2 and y1 < y2")
        return self


class RepriceDetection(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    id: StrictInt = Field(ge=0, le=1_000_000)
    box: RepriceBox
    type: PalletType
    grade: PalletGrade
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _type_grade(self) -> RepriceDetection:
        _check_type_grade(self.type, self.grade)
        return self

    def to_detection(self) -> Detection:
        return Detection(id=self.id, box=Box(**self.box.model_dump()), type=self.type,
                         grade=self.grade, confidence=self.confidence)


class RepriceStack(BaseModel):
    """A stack as returned by /api/analyze; only id, count, method and unassigned are used.
    A count changed by the user is sent with method "manual"."""

    model_config = ConfigDict(extra="ignore")

    id: StrictInt = Field(ge=0, le=1_000_000)
    count: StrictInt = Field(ge=0, le=MAX_STACK_COUNT)
    method: StackMethod
    unassigned: StrictBool = False


class RepricePhoto(BaseModel):
    model_config = ConfigDict(extra="ignore")

    index: StrictInt = Field(ge=0, lt=MAX_REPRICE_PHOTOS)
    included: StrictBool
    detections: list[RepriceDetection] = Field(max_length=MAX_REPRICE_DETECTIONS)
    # stack_block: when given, the photo's count is the sum of these stack counts (empty = 0).
    stacks: list[RepriceStack] | None = Field(default=None, max_length=MAX_STACKS_PER_PHOTO)


class RepriceListing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claimed_quantity: StrictInt | None = Field(default=None, ge=0, le=1_000_000_000)
    city: str | None = Field(default=None, max_length=200)
    seller_price: StrictInt | None = Field(default=None, ge=0, le=1_000_000_000_000)
    currency: str | None = Field(default=None, min_length=1, max_length=10)

    def to_listing(self) -> Listing:
        return Listing(**self.model_dump())


class RepriceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    photos: list[RepricePhoto] = Field(min_length=1, max_length=MAX_REPRICE_PHOTOS)
    listing: RepriceListing | None = None
    # Size of the unsorted pallets (a key of size_prices); null/absent = the default size.
    pallet_size: str | None = Field(default=None, min_length=1, max_length=20)
    lang: Language = "en"

    @model_validator(mode="after")
    def _lot_limits(self) -> RepriceRequest:
        indexes = [p.index for p in self.photos]
        if len(set(indexes)) != len(indexes):
            raise ValueError("photo indexes must be unique")
        total = sum(len(p.detections) for p in self.photos)
        if total > MAX_REPRICE_DETECTIONS:
            raise ValueError(f"too many detections ({total}, max {MAX_REPRICE_DETECTIONS})")
        ids = [s.id for p in self.photos for s in (p.stacks or [])]
        if len(set(ids)) != len(ids):
            raise ValueError("stack ids must be unique across the lot")
        return self


class PhotoCount(BaseModel):
    index: int
    count: int


class RepriceResponse(BaseModel):
    summary: Summary
    pricing: PricingResult
    explanation: str
    # Per-photo pallet count (included or not), as the server counted it.
    photos: list[PhotoCount]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    detector: Literal["yolo", "mock"]
    llm_provider: Literal["openai", "anthropic", "none"]
    model_mode: ModelMode
