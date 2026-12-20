"""FastAPI application: /api/health, /api/prices, /api/analyze, /api/reprice."""

from __future__ import annotations

import io
import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from . import agent, config, dedup, detector, lot, pricing, stacks, texts
from .schemas import (AnalyzeResponse, Box, HealthResponse, ImageInfo, Meta, PalletSizeOption, PhotoCount,
                      PhotoResult, RepriceRequest, RepriceResponse, StackResult)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("palletscan")

# Guard against decompression bombs (~80 megapixels is plenty for a phone photo).
Image.MAX_IMAGE_PIXELS = 80_000_000
MAX_LISTING_CHARS = 10_000
# Multipart framing + listing text on top of the photo limit.
_BODY_OVERHEAD = 256 * 1024
# Decoded photos kept in memory between validation and detection (larger lots are
# decoded a second time instead, one photo at a time).
_KEEP_DECODED_PIXELS = 40_000_000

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
        table = pricing.load_price_table()
    except pricing.PriceTableError as exc:
        log.error("Cannot start: %s", exc)
        raise RuntimeError(f"Invalid price table: {exc}") from None
    # Loads the weights now (not at the first request). A count-only model needs the flat
    # unsorted price (so does a stack_block model); without it every analysis would fail, so
    # refuse to start.
    info = detector.detector_info()
    if info["model_mode"] in ("count_only", "stack_block") and table.get("unsorted_price") is None:
        log.error("Cannot start: %s", pricing.MISSING_UNSORTED_PRICE)
        raise RuntimeError(f"Invalid price table: {pricing.MISSING_UNSORTED_PRICE}")
    log.info(
        "PalletScan ready: detector=%s (%s, %s), llm_provider=%s, heic=%s, max_upload=%s MB per photo, "
        "%s MB per lot",
        info["detector"], info["model_version"], info["model_mode"],
        config.llm_provider_name(), HEIC_SUPPORTED, _mb(config.max_upload_bytes()),
        _mb(config.max_total_upload_bytes()),
    )
    yield


class _BodyTooLarge(HTTPException):
    def __init__(self, detail: str):
        super().__init__(status_code=413, detail=detail)


def _body_limit(path: str) -> tuple[int, str]:
    """(byte limit, 413 message) for a request path."""
    if path.rstrip("/") == "/api/reprice":
        limit = config.MAX_REPRICE_BODY_BYTES
        return limit, f"Request body is too large (max {_mb(limit)} MB)."
    total = config.max_total_upload_bytes()
    return total + _BODY_OVERHEAD, (
        f"Upload is too large: at most {_mb(total)} MB for all photos together "
        f"and {_mb(config.max_upload_bytes())} MB per photo."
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
        limit, too_large = _body_limit(scope.get("path", ""))
        for key, value in scope.get("headers", []):
            if key == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    await _send_json(send, 400, "Invalid Content-Length header.")
                    return
                if declared > limit:
                    await _send_json(send, 413, too_large)
                    return
        received = 0
        started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLarge(too_large)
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


@app.exception_handler(pricing.UnknownSizeError)
async def _unknown_size(_request: Request, exc: pricing.UnknownSizeError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=422)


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
    return HealthResponse(status="ok", detector=info["detector"], llm_provider=config.llm_provider_name(),
                          model_mode=info["model_mode"])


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
        status_code=415, detail=f"not an image file; send a {accepted} photo."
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
    """(detections, raw stacks or None, detector info) for one photo."""
    with _DETECT_LOCK:
        info = detector.detector_info()
        if info["model_mode"] == "stack_block":
            raw = detector.detect_raw(image)
            return raw.detections, list(raw.stacks or []), info
        return detector.detect(image), None, info


def count_settings(table: dict) -> stacks.CountSettings:
    return stacks.CountSettings(full_stack_size=pricing.full_stack_size(table),
                                min_blocks=config.min_stack_blocks(), min_block_size=config.min_block_size(),
                                min_block_coverage=config.min_block_coverage())


def stack_results(detections, raw_stacks, size: tuple[int, int], settings: stacks.CountSettings
                  ) -> list[StackResult]:
    """Count the stacks of one photo (app/stacks.py). Ids are provisional (renumbered per lot)."""
    counted = stacks.count_photo([(b.x1, b.y1, b.x2, b.y2) for b, _ in raw_stacks],
                                 [(d.box.x1, d.box.y1, d.box.x2, d.box.y2) for d in detections], size, settings,
                                 stack_confidences=[c for _, c in raw_stacks])
    out = []
    for i, sc in enumerate(counted, start=1):
        box = None if sc.box is None else Box(x1=sc.box[0], y1=sc.box[1], x2=sc.box[2], y2=sc.box[3])
        out.append(StackResult(id=i, box=box, confidence=sc.confidence, count=sc.count, method=sc.method,
                               estimated=sc.estimated, block_ids=[detections[j].id for j in sc.block_indices],
                               unassigned=sc.unassigned, layers=sc.layers))
    return out


def _clean_filename(name: str | None, index: int) -> str:
    base = os.path.basename((name or "").replace("\\", "/"))
    base = "".join(ch for ch in base if ch.isprintable()).strip()[:200]
    return base or f"photo{index + 1}"


def _photo_error(index: int, filename: str, exc: HTTPException) -> HTTPException:
    """Prefix an error with the photo it is about: 'Photo 2 (b.jpg): ...'."""
    detail = str(exc.detail)
    detail = detail[:1].lower() + detail[1:] if detail[:2] != detail[:2].upper() else detail
    return HTTPException(status_code=exc.status_code, detail=f"Photo {index + 1} ({filename}): {detail}")


class _Upload:
    def __init__(self, index: int, filename: str, data: bytes):
        self.index = index
        self.filename = filename
        self.data = data
        self.size: tuple[int, int] = (0, 0)
        self.hash: dedup.PhotoHash | None = None
        self.image: Image.Image | None = None


def _validate_photos(uploads: list[_Upload]) -> None:
    """Decode every photo once before any detection runs: one bad file -> error, nothing done."""
    kept = 0
    for u in uploads:
        try:
            image = _decode_image(u.data)
        except HTTPException as exc:
            raise _photo_error(u.index, u.filename, exc) from None
        u.size = image.size
        u.hash = dedup.dhash(image)
        pixels = image.width * image.height
        if kept + pixels <= _KEEP_DECODED_PIXELS or len(uploads) == 1:
            u.image = image
            kept += pixels


def _analyze_sync(uploads: list[_Upload], listing_text: str | None, pallet_size: str | None = None,
                  lang: str | None = None) -> AnalyzeResponse:
    duplicates = dedup.find_duplicates([u.hash for u in uploads])
    photos: list[lot.LotPhoto] = []
    info: dict = {}
    settings = None
    for u, dup in zip(uploads, duplicates):
        image = u.image if u.image is not None else _decode_image(u.data)
        u.image = None  # release memory as soon as the photo is processed
        detections, raw_stacks, info = _detect(image)
        photo = lot.LotPhoto(index=u.index, detections=detections, included=dup is None,
                             duplicate_of=dup, filename=u.filename)
        if raw_stacks is not None:
            settings = settings or count_settings(pricing.load_price_table())
            photo.stacks = stack_results(detections, raw_stacks, image.size, settings)
        photos.append(photo)
    lot.renumber(photos)
    counted = lot.included_items(photos)
    n_included = len(lot.included_photos(photos))
    analysis = agent.run_analysis(counted, listing_text, n_photos=n_included,
                                  lot_notes=lot.lot_notes(photos, lang), pallet_size=pallet_size, lang=lang)
    table = pricing.load_price_table()
    summary = pricing.summarize(counted, table, pallet_size=analysis.pricing.pallet_size)
    results = [
        PhotoResult(index=p.index, filename=p.filename or f"photo{p.index + 1}",
                    image=ImageInfo(width=u.size[0], height=u.size[1]), detections=p.detections,
                    count=p.count, included=p.included, duplicate_of=p.duplicate_of, stacks=p.stacks)
        for p, u in zip(photos, uploads)
    ]
    return AnalyzeResponse(
        image=results[0].image,
        detections=results[0].detections,
        summary=summary,
        listing=analysis.listing,
        pricing=analysis.pricing,
        explanation=analysis.explanation,
        meta=Meta(
            model_version=info["model_version"],
            detector=info["detector"],
            llm_provider=analysis.llm_provider,
            model_mode=info["model_mode"],
        ),
        photos=results,
        pallet_sizes=[PalletSizeOption(**o) for o in pricing.size_options(table)],
    )


def _check_lang(lang: str | None) -> str | None:
    """None/"" -> default language; otherwise "en" or "ru", else 422."""
    if lang is None or not lang.strip():
        return None
    value = lang.strip().lower()
    if value not in texts.LANGS:
        raise HTTPException(status_code=422, detail=f"lang must be one of: {', '.join(texts.LANGS)}.")
    return value


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(
    photos: list[UploadFile] | None = File(
        None, description=f"1..{config.MAX_PHOTOS} photos of the lot (repeat the field)"
    ),
    photo: UploadFile | None = File(None, description="Deprecated single-photo field"),
    listing_text: str | None = Form(None),
    pallet_size: str | None = Form(None, description="Size of the unsorted pallets, e.g. 1200x800"),
    lang: str | None = Form(None, description="Language of explanation and notes: en (default) or ru"),
) -> AnalyzeResponse:
    files = ([photo] if photo is not None else []) + list(photos or [])
    if not files:
        raise HTTPException(
            status_code=422,
            detail=f"photos is required: send 1 to {config.MAX_PHOTOS} image files.",
        )
    if len(files) > config.MAX_PHOTOS:
        raise HTTPException(
            status_code=422,
            detail=f"Too many photos: {len(files)} sent, at most {config.MAX_PHOTOS} per lot.",
        )
    if listing_text is not None and len(listing_text) > MAX_LISTING_CHARS:
        raise HTTPException(
            status_code=422, detail=f"listing_text is too long (max {MAX_LISTING_CHARS} characters)."
        )
    lang = _check_lang(lang)
    if pallet_size is not None and not pallet_size.strip():
        pallet_size = None
    # Checked before any photo is read or detected: an unknown size is a 422.
    pallet_size = pricing.resolve_size(pricing.load_price_table(), pallet_size)
    limit = config.max_upload_bytes()
    total_limit = config.max_total_upload_bytes()
    uploads: list[_Upload] = []
    total = 0
    for i, f in enumerate(files):
        name = _clean_filename(f.filename, i)
        data = await f.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"Photo {i + 1} ({name}) is too large: at most {_mb(limit)} MB per photo.",
            )
        total += len(data)
        if total > total_limit:
            raise HTTPException(
                status_code=413,
                detail=f"Upload is too large: at most {_mb(total_limit)} MB for all photos together.",
            )
        if not data:
            raise HTTPException(status_code=422, detail=f"Photo {i + 1} ({name}): uploaded file is empty.")
        try:
            _check_format(data, (f.content_type or "").lower())
        except HTTPException as exc:
            raise _photo_error(i, name, exc) from None
        uploads.append(_Upload(i, name, data))

    # Decoding, hashing, detection and the LLM call are blocking: keep them off the
    # event loop. Every photo is decoded before the first detection runs.
    await run_in_threadpool(_validate_photos, uploads)
    response = await run_in_threadpool(_analyze_sync, uploads, listing_text, pallet_size, lang)
    log.info(
        "analyze: %d photo(s) (%d included), %d counted detections, detector=%s, llm=%s, listing=%s",
        len(response.photos),
        sum(p.included for p in response.photos),
        response.summary.total,
        response.meta.detector,
        response.meta.llm_provider,
        "yes" if listing_text else "no",
    )
    return response


@app.post("/api/reprice", response_model=RepriceResponse)
def reprice(request: RepriceRequest) -> RepriceResponse:
    """Re-price a lot after the user toggled photos or corrected stack counts. Deterministic; no
    detection, no LLM. A photo with a `stacks` list counts the sum of its stack counts (an empty list is 0)."""
    photos = [
        lot.LotPhoto(index=p.index, detections=[d.to_detection() for d in p.detections],
                     included=p.included,
                     stacks=[StackResult(id=s.id, box=None, confidence=None, count=s.count, method=s.method,
                                         estimated=s.method in stacks.ESTIMATED_METHODS, block_ids=[],
                                         unassigned=s.unassigned)
                             for s in p.stacks] if p.stacks is not None else None)
        for p in sorted(request.photos, key=lambda p: p.index)
    ]
    listing = request.listing.to_listing() if request.listing is not None else None
    size = pricing.resolve_size(pricing.load_price_table(), request.pallet_size)
    summary, result, explanation = agent.reprice(
        lot.included_items(photos), listing,
        n_photos=len(lot.included_photos(photos)), lot_notes=lot.lot_notes(photos, request.lang),
        pallet_size=size, lang=request.lang,
    )
    return RepriceResponse(summary=summary, pricing=result, explanation=explanation,
                           photos=[PhotoCount(index=p.index, count=p.count) for p in photos])
