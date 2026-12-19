import { useMemo, useState, type CSSProperties } from 'react';
import { useImagePlacement, type RenderedPlacement } from '../hooks/useImagePlacement';
import type { Box, Detection, ImageInfo } from '../types/api';
import { scaleBox } from '../utils/scaling';
import { numberStackBlocks, stackCountText, type NumberedStack } from '../utils/stacks';

interface StackOverlayProps {
  imageUrl: string;
  imageInfo: ImageInfo;
  /** Block detections of the photo. */
  detections: Detection[];
  /** The photo's stacks in display order (see orderStacks). */
  stacks: NumberedStack[];
  /** E.g. "Photo 2" in a multi-photo lot; used in the alt text. */
  photoLabel?: string;
  /** Stack highlighted from the list (hover/focus), or null. */
  activeStackId: number | null;
  onActiveStackChange: (id: number | null) => void;
  /** A stack (or one of its blocks) was clicked/tapped. */
  onStackSelect?: (id: number) => void;
}

/** Stack outline colours: counted (and set by the user) vs estimated. */
export const STACK_COLORS = {
  counted: '#22d3ee',
  estimated: '#fbbf24',
  unassigned: '#cbd5e1',
} as const;

// Block numbers are drawn on the block when its smaller side is at least this (on screen).
// Smaller blocks get a dot; every 5th block and the top block still show their number (so a
// stack can be checked in fives), and any number shows on hover/tap.
const MIN_NUMBER_BLOCK_PX = 12;
const MILESTONE_EVERY = 5;
// The stack chip goes above the box when there is this much room, else inside its top edge.
const CHIP_HEIGHT_PX = 20;
// Narrower stacks get the short chip text ("#2 · ≈20").
const MIN_LONG_CHIP_WIDTH_PX = 92;

function blockFontPx(side: number): number {
  return Math.max(9, Math.min(12, Math.round(side * 0.62)));
}

interface Placed {
  style: CSSProperties;
  /** On-screen size; null until the image is measured. */
  width: number | null;
  height: number | null;
  top: number | null;
  left: number | null;
}

function place(box: Box, image: ImageInfo, rendered: RenderedPlacement): Placed {
  if (rendered.width > 0 && rendered.height > 0) {
    const s = scaleBox(box, image, rendered);
    return {
      style: { left: `${s.left}px`, top: `${s.top}px`, width: `${s.width}px`, height: `${s.height}px` },
      width: s.width,
      height: s.height,
      top: s.top,
      left: s.left,
    };
  }
  const w = image.width > 0 ? image.width : 1;
  const h = image.height > 0 ? image.height : 1;
  return {
    style: {
      left: `${(box.x1 / w) * 100}%`,
      top: `${(box.y1 / h) * 100}%`,
      width: `${((box.x2 - box.x1) / w) * 100}%`,
      height: `${((box.y2 - box.y1) / h) * 100}%`,
    },
    width: null,
    height: null,
    top: null,
    left: null,
  };
}

interface BlockInfo {
  stackId: number | null;
  /** Number within the stack (bottom to top); null for blocks outside any stack. */
  number: number | null;
  stackNumber: number;
  /** Every 5th block and the top one: numbered even when the blocks are tiny. */
  milestone: boolean;
}

/**
 * Photo overlay for the `stack_block` model: every stack as an outlined box with an always
 * visible chip ("Stack 2 · 20"; dashed amber and "≈" when estimated), and its edge blocks as
 * small markers numbered bottom to top so the count can be checked by eye (from the long side,
 * one number per layer of two pallets). Blocks outside any stack are grey and unnumbered.
 */
export function StackOverlay({
  imageUrl,
  imageInfo,
  detections,
  stacks,
  photoLabel,
  activeStackId,
  onActiveStackChange,
  onStackSelect,
}: StackOverlayProps) {
  const { imgRef, frameRef, placement, measure } = useImagePlacement([
    imageUrl,
    imageInfo.width,
    imageInfo.height,
  ]);
  const [showLabels, setShowLabels] = useState(true);
  const [activeBlockId, setActiveBlockId] = useState<number | null>(null);
  const measured = placement.width > 0 && placement.height > 0;

  const blockInfo = useMemo(() => {
    const info = new Map<number, BlockInfo>();
    for (const { stack, number } of stacks) {
      if (stack.unassigned) continue;
      const numbers = numberStackBlocks(stack.block_ids, detections);
      for (const [id, n] of numbers) {
        info.set(id, {
          stackId: stack.id,
          number: n,
          stackNumber: number,
          milestone: n % MILESTONE_EVERY === 0 || n === numbers.size,
        });
      }
    }
    return info;
  }, [stacks, detections]);

  const realStacks = stacks.filter((s) => !s.stack.unassigned);
  const unassignedCount = detections.filter((d) => !blockInfo.has(d.id)).length;
  const unassignedIds = useMemo(
    () => new Set(stacks.filter((s) => s.stack.unassigned).flatMap((s) => s.stack.block_ids)),
    [stacks],
  );
  const hasEstimated = realStacks.some((s) => s.stack.estimated);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-800">
          Stacks ({realStacks.length}) · edge blocks ({detections.length})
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
          <span className="inline-flex items-center gap-1.5" data-testid="legend-counted">
            <span
              className="h-2.5 w-3.5 rounded-sm border-2"
              style={{ borderColor: STACK_COLORS.counted }}
              aria-hidden="true"
            />
            Counted
          </span>
          {hasEstimated && (
            <span className="inline-flex items-center gap-1.5" data-testid="legend-estimated">
              <span
                className="h-2.5 w-3.5 rounded-sm border-2 border-dashed"
                style={{ borderColor: '#d97706' }}
                aria-hidden="true"
              />
              Estimated
            </span>
          )}
          {unassignedCount > 0 && (
            <span className="inline-flex items-center gap-1.5" data-testid="legend-unassigned">
              <span className="h-2 w-2 rounded-full bg-slate-400" aria-hidden="true" />
              Not on a counted edge
            </span>
          )}
        </div>
      </div>

      <div
        ref={frameRef}
        className="relative flex w-full justify-center overflow-hidden rounded-lg border border-slate-200 bg-slate-900"
        onMouseLeave={() => {
          onActiveStackChange(null);
          setActiveBlockId(null);
        }}
      >
        <img
          ref={imgRef}
          src={imageUrl}
          alt={`${photoLabel ? `${photoLabel}: analyzed` : 'Analyzed'} pallet stacks: ${realStacks.length} stack${realStacks.length === 1 ? '' : 's'}, ${detections.length} edge block${detections.length === 1 ? '' : 's'}`}
          onLoad={measure}
          className="block h-auto max-h-[70vh] w-auto max-w-full select-none"
        />

        <div
          className="pointer-events-none absolute"
          data-testid="stack-overlay"
          style={
            measured
              ? {
                  left: `${placement.left}px`,
                  top: `${placement.top}px`,
                  width: `${placement.width}px`,
                  height: `${placement.height}px`,
                }
              : { inset: 0 }
          }
        >
          {realStacks.map(({ stack, number }) => {
            if (!stack.box) return null;
            const p = place(stack.box, imageInfo, placement);
            const isActive = activeStackId === stack.id;
            const dimmed = activeStackId !== null && !isActive;
            const estimated = stack.estimated;
            const color = estimated ? STACK_COLORS.estimated : STACK_COLORS.counted;
            const countText = stackCountText(stack);
            const longChip = p.width === null || p.width >= MIN_LONG_CHIP_WIDTH_PX;
            const chipAbove = p.top === null || p.top >= CHIP_HEIGHT_PX;
            const fullLabel = `Stack ${number} · ${countText}${
              stack.method === 'manual'
                ? ' (set by you)'
                : stack.method === 'pairs'
                  ? ' (counted from the long side, ±1)'
                  : estimated
                    ? ' (estimated)'
                    : ''
            }`;
            return (
              <div
                key={stack.id}
                data-testid={`stack-box-${stack.id}`}
                data-estimated={estimated ? 'true' : 'false'}
                data-method={stack.method}
                title={fullLabel}
                onMouseEnter={() => onActiveStackChange(stack.id)}
                onClick={() => onStackSelect?.(stack.id)}
                style={{
                  ...p.style,
                  borderColor: color,
                  borderStyle: estimated ? 'dashed' : 'solid',
                  borderWidth: isActive ? 3 : 2,
                  backgroundColor: estimated
                    ? 'rgba(251, 191, 36, 0.10)'
                    : isActive
                      ? 'rgba(34, 211, 238, 0.10)'
                      : 'transparent',
                  boxShadow: isActive
                    ? '0 0 0 2px rgba(255, 255, 255, 0.95)'
                    : '0 0 0 1px rgba(15, 23, 42, 0.6)',
                  opacity: dimmed ? 0.55 : 1,
                }}
                className="pointer-events-auto absolute cursor-pointer rounded-sm transition-opacity"
              >
                <span
                  data-testid={`stack-chip-${stack.id}`}
                  className={`absolute left-[-2px] z-40 inline-flex items-center gap-1 whitespace-nowrap rounded px-1.5 py-0.5 text-[11px] font-bold leading-none tabular-nums shadow ${
                    chipAbove ? '-top-[3px] -translate-y-full' : 'top-0.5 ml-1'
                  } ${
                    estimated
                      ? 'bg-amber-300 text-amber-950 ring-1 ring-amber-600/60'
                      : 'bg-slate-900/90 text-white ring-1 ring-cyan-300/80'
                  } ${isActive ? 'ring-2 ring-white' : ''}`}
                >
                  {longChip ? `Stack ${number} · ${countText}` : `#${number} · ${countText}`}
                  {stack.method === 'manual' && longChip && (
                    <span aria-label="set by you" className="font-medium opacity-80">
                      ✎
                    </span>
                  )}
                </span>
              </div>
            );
          })}

          {detections.map((det) => {
            const info = blockInfo.get(det.id);
            const inStack = info !== undefined;
            const p = place(det.box, imageInfo, placement);
            const side = p.width !== null && p.height !== null ? Math.min(p.width, p.height) : null;
            const fits = side === null || side >= MIN_NUMBER_BLOCK_PX;
            const isActive = activeBlockId === det.id;
            const stackActive = inStack && activeStackId === info.stackId;
            const dimmed = activeStackId !== null && !stackActive;
            const numberVisible =
              inStack && (isActive || (showLabels && (fits || info.milestone)));
            const floating = isActive && !fits;
            const title = inStack
              ? `Block ${info.number} of stack ${info.stackNumber}`
              : unassignedIds.has(det.id)
                ? 'Block outside any stack'
                : 'Block not counted (another edge of a stack, or a stray block)';
            return (
              <div
                key={det.id}
                data-testid={`block-marker-${det.id}`}
                data-number={info?.number ?? undefined}
                data-stack={info?.stackId ?? 'unassigned'}
                title={title}
                onMouseEnter={() => {
                  setActiveBlockId(det.id);
                  onActiveStackChange(info?.stackId ?? null);
                }}
                onMouseLeave={() => setActiveBlockId(null)}
                onClick={() => {
                  setActiveBlockId((id) => (id === det.id ? null : det.id));
                  if (info?.stackId != null) onStackSelect?.(info.stackId);
                }}
                style={{
                  ...p.style,
                  borderColor: inStack ? STACK_COLORS.counted : STACK_COLORS.unassigned,
                  borderStyle: inStack ? 'solid' : 'dashed',
                  boxShadow: '0 0 0 1px rgba(15, 23, 42, 0.55)',
                  opacity: dimmed ? 0.45 : 1,
                }}
                className={`pointer-events-auto absolute flex items-center justify-center rounded-[3px] border-[1.5px] ${isActive ? 'z-30' : 'z-20'}`}
              >
                {numberVisible ? (
                  <span
                    data-testid={`block-number-${det.id}`}
                    style={{ fontSize: `${side === null || floating ? 11 : blockFontPx(side)}px` }}
                    data-milestone={!fits && !floating ? 'true' : undefined}
                    className={`pointer-events-none whitespace-nowrap rounded-sm font-bold leading-none tabular-nums text-white ${
                      floating
                        ? 'absolute bottom-full mb-1 bg-slate-900/95 px-1 py-0.5 shadow ring-1 ring-cyan-300/80'
                        : fits
                          ? 'bg-slate-900/75 px-[2px]'
                          : 'bg-slate-900/90 px-[2px] ring-1 ring-cyan-300/80'
                    }`}
                  >
                    {info.number}
                  </span>
                ) : (
                  <span
                    aria-hidden="true"
                    className={`pointer-events-none h-1.5 w-1.5 rounded-full ring-1 ring-slate-900/70 ${inStack ? 'bg-cyan-300' : 'bg-slate-300'}`}
                  />
                )}
              </div>
            );
          })}
        </div>
      </div>

      <p className="text-xs text-slate-500">
        {detections.length === 0 && 'No edge blocks were found in this photo. '}
        Blocks are numbered from the bottom of each stack
        {realStacks.some((s) => s.stack.method === 'pairs') &&
          ' (on a stack counted from the long side, each number is a layer of two pallets)'}
        . Original resolution: {imageInfo.width} ×{' '}
        {imageInfo.height} px
        {measured &&
          ` · Displayed at ${Math.round(placement.width)} × ${Math.round(placement.height)} px`}
      </p>
    </div>
  );
}
