"""FastAPI application: /api/health, /api/prices, /api/analyze."""

from __future__ import annotations

import io
import logging

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

from . import agent, config, detector, pricing
from .schemas import AnalyzeResponse, HealthResponse, ImageInfo, Meta

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("palletscan")

# Guard against decompression bombs (~80 megapixels is plenty for a phone photo).
Image.MAX_IMAGE_PIXELS = 80_000_000
MAX_LISTING_CHARS = 10_000

app = FastAPI(title="PalletScan API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    info = detector.detector_info()
    return HealthResponse(status="ok", detector=info["detector"], llm_provider=config.llm_provider_name())


@app.get("/api/prices")
def prices() -> dict:
    return pricing.load_price_table()


def _decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        img.load()
        return img.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError):
        raise HTTPException(status_code=422, detail="Uploaded file is not a readable image.")


def _analyze_sync(image: Image.Image, listing_text: str | None) -> AnalyzeResponse:
    detections = detector.detect(image)
    info = detector.detector_info()
    listing, result, explanation = agent.analyze_lot(detections, listing_text)
    summary = pricing.summarize(detections)
    return AnalyzeResponse(
        image=ImageInfo(width=image.width, height=image.height),
        detections=detections,
        summary=summary,
        listing=listing,
        pricing=result,
        explanation=explanation,
        meta=Meta(
            model_version=info["model_version"],
            detector=info["detector"],
            llm_provider=config.llm_provider_name(),
        ),
    )


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(
    photo: UploadFile = File(...),
    listing_text: str | None = Form(None),
) -> AnalyzeResponse:
    ctype = (photo.content_type or "").lower()
    if not ctype.startswith("image/"):
        raise HTTPException(status_code=415, detail="photo must be an image (image/* content type).")
    limit = config.max_upload_bytes()
    data = await photo.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status_code=413, detail=f"Image is larger than {limit // (1024 * 1024)} MB."
        )
    if not data:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
    if listing_text is not None and len(listing_text) > MAX_LISTING_CHARS:
        raise HTTPException(status_code=422, detail="listing_text is too long.")

    image = await run_in_threadpool(_decode_image, data)
    response = await run_in_threadpool(_analyze_sync, image, listing_text)
    log.info(
        "analyze: %dx%d, %d detections, detector=%s, listing=%s",
        image.width,
        image.height,
        len(response.detections),
        response.meta.detector,
        "yes" if listing_text else "no",
    )
    return response
