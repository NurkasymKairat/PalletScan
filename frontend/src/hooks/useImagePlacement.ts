import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { RenderedSize } from '../utils/scaling';

export interface RenderedPlacement extends RenderedSize {
  /** Offset of the image inside the frame (the image is centred when letterboxed). */
  left: number;
  top: number;
}

/**
 * Measures where an <img> is rendered inside its frame, so an absolutely positioned overlay can
 * be placed exactly on the image. Re-measures on load, resize of the image or frame, and
 * window resize. `deps` are values that change the image (URL, natural size).
 */
export function useImagePlacement(deps: readonly unknown[]) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const frameRef = useRef<HTMLDivElement | null>(null);
  const [placement, setPlacement] = useState<RenderedPlacement>({
    width: 0,
    height: 0,
    left: 0,
    top: 0,
  });

  const measure = useCallback(() => {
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
    setPlacement((prev) =>
      prev.width === width && prev.height === height && prev.left === left && prev.top === top
        ? prev
        : { width, height, left, top },
    );
  }, []);

  useLayoutEffect(() => {
    measure();
  }, [measure, ...deps]);

  useEffect(() => {
    const el = imgRef.current;
    if (!el) return;

    let observer: ResizeObserver | undefined;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(() => measure());
      observer.observe(el);
      if (frameRef.current) observer.observe(frameRef.current);
    }

    window.addEventListener('resize', measure);
    return () => {
      observer?.disconnect();
      window.removeEventListener('resize', measure);
    };
  }, [measure]);

  return { imgRef, frameRef, placement, measure };
}
