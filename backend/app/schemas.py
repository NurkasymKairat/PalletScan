"""Pydantic models for the public API contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PalletType = Literal["euro", "standard"]
PalletGrade = Literal["grade_1", "grade_2", "needs_repair"]
Verdict = Literal["good_deal", "fair", "overpriced", "unknown"]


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
    notes: list[str] = Field(default_factory=list)


class Meta(BaseModel):
    model_version: str
    detector: str
    llm_provider: str


class AnalyzeResponse(BaseModel):
    image: ImageInfo
    detections: list[Detection]
    summary: Summary
    listing: Listing | None
    pricing: PricingResult
    explanation: str
    meta: Meta


class HealthResponse(BaseModel):
    status: Literal["ok"]
    detector: Literal["yolo", "mock"]
    llm_provider: Literal["openai", "anthropic", "none"]
