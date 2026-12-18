import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { Detection, ImageInfo, PalletGrade } from '../types/api';
import { GRADE_STYLES, scaleBox, type RenderedSize } from '../utils/scaling';

interface DetectionOverlayProps {
  imageUrl: string;
  imageInfo: ImageInfo;
  detections: Detection[];
  /** E.g. "Photo 2" in a multi-photo lot; used in the alt text. */
  photoLabel?: string;
}

const GRADES_ORDER: PalletGrade[] = ['grade_1', 'grade_2', 'needs_repair'];

// Labels are hidden on boxes smaller than this (on screen) so dense stacks stay readable;
// the type/grade/confidence is still available as a tooltip and in the breakdown table.
const MIN_LABEL_WIDTH_PX = 64;
// With many detections labels are off by default (the toggle turns them back on).
const MAX_DETECTIONS_WITH_LABELS = 40;
const MIN_LABEL_HEIGHT_PX = 14;

interface RenderedPlacement extends RenderedSize {
  left: number;
  top: number;
}

export function DetectionOverlay({
  imageUrl,
  imageInfo,
  detections,
  photoLabel,
}: DetectionOverlayProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const frameRef = useRef<HTMLDivElement | null>(null);
  const [renderedSize, setRenderedSize] = useState<RenderedPlacement>({
    width: 0,
    height: 0,
    left: 0,
    top: 0,
  });
  const [activeId, setActiveId] = useState<number | null>(null);
  const [showLabels, setShowLabels] = useState(
    detections.length <= MAX_DETECTIONS_WITH_LABELS,
  );

  const measureImage = useCallback(() => {
    const el = imgRef.current;
    if (!el) return;
    // Fractional rect size keeps boxes sub-pixel exact; client* is the fallback (e.g. jsdom).
    const rect = el.getBoundingClientRect();
    const width = rect.width || el.clientWidth;
    const height = rect.height || el.clientHeight;
    // The image is centred inside the frame (letterboxed when height-limited), so the
    // overlay is positioned on the image itself, not on the frame.
    const frame = frameRef.current;
    let left = 0;
    let top = 0;
    if (frame) {
      const frameRect = frame.getBoundingClientRect();
      left = rect.left - frameRect.left - frame.clientLeft;
      top = rect.top - frameRect.top - frame.clientTop;
    }
    setRenderedSize((prev) =>
      prev.width === width && prev.height === height && prev.left === left && prev.top === top
        ? prev
        : { width, height, left, top },
    );
  }, []);

  useLayoutEffect(() => {
    measureImage();
  }, [imageUrl, imageInfo.width, imageInfo.height, measureImage]);

  useEffect(() => {
    const el = imgRef.current;
    if (!el) return;

    let observer: ResizeObserver | undefined;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(() => measureImage());
      observer.observe(el);
      if (frameRef.current) observer.observe(frameRef.current);
    }

    window.addEventListener('resize', measureImage);
    return () => {
      observer?.disconnect();
      window.removeEventListener('resize', measureImage);
    };
  }, [measureImage]);

  const usePixelScaling = renderedSize.width > 0 && renderedSize.height > 0;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-800">
          Detected Pallets ({detections.length})
        </h3>
        <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
          {detections.length > 0 && (
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showLabels}
                onChange={(e) => setShowLabels(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-400"
              />
              Labels
            </label>
          )}
          {GRADES_ORDER.map((grade) => {
            const style = GRADE_STYLES[grade];
            return (
              <span key={grade} className="inline-flex items-center gap-1.5">
                <span className={`h-2.5 w-2.5 rounded-sm ${style.dotColor}`} aria-hidden="true" />
                {style.label}
              </span>
            );
          })}
        </div>
      </div>

      <div
        ref={frameRef}
        className="relative flex w-full justify-center overflow-hidden rounded-lg border border-slate-200 bg-slate-900"
      >
        <img
          ref={imgRef}
          src={imageUrl}
          alt={`${photoLabel ? `${photoLabel}: analyzed` : 'Analyzed'} pallet stack with ${detections.length} detected pallet${detections.length === 1 ? '' : 's'}`}
          onLoad={measureImage}
          className="block h-auto max-h-[70vh] w-auto max-w-full select-none"
        />

        <div
          className="pointer-events-none absolute"
          style={
            usePixelScaling
              ? {
                  left: `${renderedSize.left}px`,
                  top: `${renderedSize.top}px`,
                  width: `${renderedSize.width}px`,
                  height: `${renderedSize.height}px`,
                }
              : { inset: 0 }
          }
        >
          {detections.map((det) => {
            const gradeStyle = GRADE_STYLES[det.grade];
            const confPct = Math.round(det.confidence * 100);
            const isActive = activeId === det.id;

            let boxStyle: React.CSSProperties;
            let labelFits = true;
            if (usePixelScaling) {
              const scaled = scaleBox(det.box, imageInfo, renderedSize);
              labelFits = scaled.width >= MIN_LABEL_WIDTH_PX && scaled.height >= MIN_LABEL_HEIGHT_PX;
              boxStyle = {
                left: `${scaled.left}px`,
                top: `${scaled.top}px`,
                width: `${scaled.width}px`,
                height: `${scaled.height}px`,
              };
            } else {
              const safeW = imageInfo.width > 0 ? imageInfo.width : 1;
              const safeH = imageInfo.height > 0 ? imageInfo.height : 1;
              boxStyle = {
                left: `${(det.box.x1 / safeW) * 100}%`,
                top: `${(det.box.y1 / safeH) * 100}%`,
                width: `${((det.box.x2 - det.box.x1) / safeW) * 100}%`,
                height: `${((det.box.y2 - det.box.y1) / safeH) * 100}%`,
              };
            }

            return (
              <div
                key={det.id}
                data-testid={`detection-box-${det.id}`}
                data-grade={det.grade}
                onMouseEnter={() => setActiveId(det.id)}
                onMouseLeave={() => setActiveId(null)}
                title={`#${det.id} ${det.type} · ${gradeStyle.label} · ${confPct}%`}
                style={{
                  ...boxStyle,
                  borderColor: gradeStyle.borderColor,
                  backgroundColor: gradeStyle.fillColor,
                }}
                className={`pointer-events-auto absolute border-2 transition-shadow ${
                  isActive ? 'z-20 ring-2 ring-white/90' : 'z-10'
                }`}
              >
                {(isActive || (showLabels && labelFits)) && (
                  <span
                    className={`absolute left-0 top-0 inline-flex items-center gap-1 ${labelFits ? 'max-w-full truncate' : 'whitespace-nowrap'} rounded-br px-1 py-0.5 text-[10px] font-semibold leading-none shadow-sm ${gradeStyle.badgeBg} ${gradeStyle.badgeText}`}
                  >
                    <span>{det.type}</span>
                    <span>{confPct}%</span>
                  </span>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <p className="text-xs text-slate-500">
        {detections.length === 0 && 'No pallets were detected in this photo. '}
        Original resolution: {imageInfo.width} × {imageInfo.height} px
        {usePixelScaling &&
          ` · Displayed at ${Math.round(renderedSize.width)} × ${Math.round(renderedSize.height)} px`}
      </p>
    </div>
  );
}
