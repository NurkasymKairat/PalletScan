"""FastAPI application: /api/health, /api/prices, /api/analyze."""

from __future__ import annotations

import io
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from . import agent, config, detector, pricing
from .schemas import AnalyzeResponse, HealthResponse, ImageInfo, Meta

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("palletscan")

# Guard against decompression bombs (~80 megapixels is plenty for a phone photo).
Image.MAX_IMAGE_PIXELS = 80_000_000
MAX_LISTING_CHARS = 10_000
# Multipart framing + listing text on top of the photo limit.
_BODY_OVERHEAD = 256 * 1024

# Optional HEIC/HEIF support (iPhone photos): pip install -e '.[heic]'.
try:  # pragma: no cover - depends on the optional extra
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIC_SUPPORTED = True
except Exception:  # ImportError or a broken native library
    HEIC_SUPPORTED = False

# Ultralytics models are not guaranteed to be thread-safe: one inference at a time.
# LLM calls and image decoding of other requests still run concurrently.
_DETECT_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Fail at startup (not at the first request) if the price table is broken.
    try:
        pricing.load_price_table()
    except pricing.PriceTableError as exc:
        log.error("Cannot start: %s", exc)
        raise RuntimeError(f"Invalid price table: {exc}") from None
    log.info(
        "PalletScan ready: llm_provider=%s, heic=%s, max_upload=%d MB",
        config.llm_provider_name(), HEIC_SUPPORTED, config.max_upload_bytes() // (1024 * 1024),
    )
    yield


class _BodyTooLarge(HTTPException):
    def __init__(self, limit: int):
        super().__init__(
            status_code=413,
            detail=f"Upload is too large: the photo must be at most {_mb(limit)} MB.",
        )


def _mb(n: int) -> str:
    return f"{n / (1024 * 1024):g}"


class BodySizeLimitMiddleware:
    """Reject oversized request bodies without reading them into memory or onto disk.

    Content-Length above the limit -> 413 before the body is read. Chunked bodies
    (no Content-Length) are counted while streaming and aborted at the limit.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            await self.app(scope, receive, send)
            return
        photo_limit = config.max_upload_bytes()
        limit = photo_limit + _BODY_OVERHEAD
        for key, value in scope.get("headers", []):
            if key == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    await _send_json(send, 400, "Invalid Content-Length header.")
                    return
                if declared > limit:
                    await _send_json(send, 413, _BodyTooLarge(photo_limit).detail)
                    return
        received = 0
        started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLarge(photo_limit)
            return message

        async def tracking_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge as exc:
            if not started:
                await _send_json(send, 413, exc.detail)


async def _send_json(send, status: int, detail: str) -> None:
    resp = JSONResponse({"detail": detail}, status_code=status, headers={"Connection": "close"})
    body = resp.body
    await send({"type": "http.response.start", "status": status, "headers": resp.raw_headers})
    await send({"type": "http.response.body", "body": body})


app = FastAPI(title="PalletScan API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
# Added last = outermost: runs before anything touches the body.
app.add_middleware(BodySizeLimitMiddleware)


# ---------------------------------------------------------------------------
# Error bodies: always {"detail": "<readable message>"}
# ---------------------------------------------------------------------------


@app.exception_handler(RequestValidationError)
async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    parts = []
    for err in exc.errors():
        loc = [str(x) for x in err.get("loc", ()) if x not in ("body", "query", "path")]
        field = ".".join(loc) or "request"
        msg = err.get("msg", "invalid value")
        if err.get("type") == "missing":
            msg = "is required"
        parts.append(f"{field} {msg}" if msg == "is required" else f"{field}: {msg}")
    return JSONResponse({"detail": "; ".join(parts) or "Invalid request."}, status_code=422)


@app.exception_handler(pricing.PriceTableError)
async def _price_table_error(_request: Request, exc: pricing.PriceTableError) -> JSONResponse:
    log.error("price table error: %s", exc)
    return JSONResponse({"detail": f"Server price table is invalid: {exc}"}, status_code=503)


@app.exception_handler(Exception)
async def _unhandled(_request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled error: %s", type(exc).__name__)
    return JSONResponse({"detail": "Internal server error."}, status_code=500)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    info = detector.detector_info()
    return HealthResponse(status="ok", detector=info["detector"], llm_provider=config.llm_provider_name())


@app.get("/api/prices")
def prices() -> dict:
    return pricing.load_price_table()


_SUPPORTED_FORMATS = {"jpeg", "png", "webp"}
_FORMAT_NAMES = {"jpeg": "JPEG", "png": "PNG", "webp": "WEBP", "heic": "HEIC/HEIF", "avif": "AVIF",
                 "gif": "GIF", "bmp": "BMP", "tiff": "TIFF", "pdf": "PDF"}


def sniff_format(head: bytes) -> str | None:
    """Image container format from the first bytes (content types from phones are unreliable)."""
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"avif", b"avis"):
            return "avif"
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"):
            return "heic"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[:2] == b"BM":
        return "bmp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if head[:5] == b"%PDF-":
        return "pdf"
    return None


def _check_format(data: bytes, content_type: str) -> None:
    fmt = sniff_format(data[:32])
    supported = _SUPPORTED_FORMATS | ({"heic"} if HEIC_SUPPORTED else set())
    if fmt in supported:
        return
    accepted = "JPEG, PNG, WEBP or HEIC" if HEIC_SUPPORTED else "JPEG, PNG or WEBP"
    if fmt == "heic":
        raise HTTPException(
            status_code=415,
            detail=(
                "HEIC/HEIF photos (iPhone default) are not supported by this server. "
                "Send a JPEG: on iPhone set Settings > Camera > Formats > Most Compatible, "
                "or share/export the photo as JPEG. (Server admins: install the backend "
                "'heic' extra to accept HEIC.)"
            ),
        )
    if fmt is not None:
        raise HTTPException(
            status_code=415,
            detail=f"{_FORMAT_NAMES.get(fmt, fmt)} files are not supported; send a {accepted} photo.",
        )
    if content_type.startswith("image/"):
        raise HTTPException(status_code=422, detail="Uploaded file is not a readable image.")
    raise HTTPException(
        status_code=415, detail=f"photo must be an image file ({accepted})."
    )


def _decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as probe:
            w, h = probe.size
            if w * h > Image.MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image resolution {w}x{h} is too large (max {Image.MAX_IMAGE_PIXELS // 1_000_000} MP).",
                )
            probe.verify()
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        img.load()
        return img.convert("RGB")
    except HTTPException:
        raise
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="Image resolution is too large.") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError):
        raise HTTPException(status_code=422, detail="Uploaded file is not a readable image.") from None


def _detect(image: Image.Image):
    with _DETECT_LOCK:
        return detector.detect(image), detector.detector_info()


def _analyze_sync(image: Image.Image, listing_text: str | None) -> AnalyzeResponse:
    detections, info = _detect(image)
    analysis = agent.run_analysis(detections, listing_text)
    summary = pricing.summarize(detections)
    return AnalyzeResponse(
        image=ImageInfo(width=image.width, height=image.height),
        detections=detections,
        summary=summary,
        listing=analysis.listing,
        pricing=analysis.pricing,
        explanation=analysis.explanation,
        meta=Meta(
            model_version=info["model_version"],
            detector=info["detector"],
            llm_provider=analysis.llm_provider,
        ),
    )


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(
    photo: UploadFile = File(...),
    listing_text: str | None = Form(None),
) -> AnalyzeResponse:
    ctype = (photo.content_type or "").lower()
    limit = config.max_upload_bytes()
    data = await photo.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status_code=413, detail=f"Image is larger than {_mb(limit)} MB."
        )
    if not data:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
    _check_format(data, ctype)
    if listing_text is not None and len(listing_text) > MAX_LISTING_CHARS:
        raise HTTPException(
            status_code=422, detail=f"listing_text is too long (max {MAX_LISTING_CHARS} characters)."
        )

    # Decoding, detection and the LLM call are blocking: keep them off the event loop.
    image = await run_in_threadpool(_decode_image, data)
    response = await run_in_threadpool(_analyze_sync, image, listing_text)
    log.info(
        "analyze: %dx%d, %d detections, detector=%s, llm=%s, listing=%s",
        image.width,
        image.height,
        len(response.detections),
        response.meta.detector,
        response.meta.llm_provider,
        "yes" if listing_text else "no",
    )
    return response
