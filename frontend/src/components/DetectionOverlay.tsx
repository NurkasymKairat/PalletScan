import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { Detection, ImageInfo, PalletGrade } from '../types/api';
import { GRADE_STYLES, scaleBox, type RenderedSize } from '../utils/scaling';

interface DetectionOverlayProps {
  imageUrl: string;
  imageInfo: ImageInfo;
  detections: Detection[];
}

const GRADES_ORDER: PalletGrade[] = ['grade_1', 'grade_2', 'needs_repair'];

export function DetectionOverlay({
  imageUrl,
  imageInfo,
  detections,
}: DetectionOverlayProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [renderedSize, setRenderedSize] = useState<RenderedSize>({ width: 0, height: 0 });
  const [activeId, setActiveId] = useState<number | null>(null);

  const measureImage = useCallback(() => {
    const el = imgRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const width = el.clientWidth || rect.width;
    const height = el.clientHeight || rect.height;
    setRenderedSize((prev) =>
      prev.width === width && prev.height === height ? prev : { width, height },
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
          {GRADES_ORDER.map((grade) => {
            const style = GRADE_STYLES[grade];
            return (
              <span key={grade} className="inline-flex items-center gap-1.5">
                <span className={`h-2.5 w-2.5 rounded-sm ${style.dotColor}`} />
                {style.label}
              </span>
            );
          })}
        </div>
      </div>

      <div className="relative w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-900">
        <img
          ref={imgRef}
          src={imageUrl}
          alt="Analyzed pallet stack with detections"
          onLoad={measureImage}
          className="block h-auto w-full select-none"
        />

        <div className="pointer-events-none absolute inset-0">
          {detections.map((det) => {
            const gradeStyle = GRADE_STYLES[det.grade];
            const confPct = Math.round(det.confidence * 100);
            const isActive = activeId === det.id;

            let boxStyle: React.CSSProperties;
            if (usePixelScaling) {
              const scaled = scaleBox(det.box, imageInfo, renderedSize);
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
                <span
                  className={`absolute left-0 top-0 inline-flex max-w-full items-center gap-1 truncate rounded-br px-1 py-0.5 text-[10px] font-semibold leading-none shadow-sm ${gradeStyle.badgeBg} ${gradeStyle.badgeText}`}
                >
                  <span>{det.type}</span>
                  <span>{confPct}%</span>
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <p className="text-xs text-slate-500">
        Original resolution: {imageInfo.width} × {imageInfo.height} px
        {usePixelScaling &&
          ` · Displayed at ${Math.round(renderedSize.width)} × ${Math.round(renderedSize.height)} px`}
      </p>
    </div>
  );
}
