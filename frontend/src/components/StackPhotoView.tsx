import { useT } from '../i18n';
import { useMemo, useState } from 'react';
import type { PhotoResult, Stack } from '../types/api';
import { orderStacks } from '../utils/stacks';
import { StackList, stackInputId } from './StackList';
import { StackOverlay } from './StackOverlay';

/** Below this long side (px) counts were off by 1-2 pallets on 3 of 7 test photos; at 1600 and
 * above they matched the full-size result (DECISIONS.md, entry 36). */
export const SMALL_PHOTO_SIDE = 1500;

export interface StackEditProps {
  /** The server's original stacks, by stack id (for "reset"). */
  originalStacks: ReadonlyMap<number, Stack>;
  onStackCountChange: (photoIndex: number, stackId: number, count: number) => void;
  onStackReset: (photoIndex: number, stackId: number) => void;
  /** Add a stack the model did not find; remove one added this way. */
  onStackAdd: (photoIndex: number) => void;
  onStackRemove: (photoIndex: number, stackId: number) => void;
}

interface StackPhotoViewProps extends StackEditProps {
  photo: PhotoResult;
  imageUrl: string;
  photoLabel?: string;
}

/**
 * One photo of a `stack_block` lot: the stack overlay and the per-stack list below it, with
 * hover/focus highlighting linked both ways.
 */
export function StackPhotoView({
  photo,
  imageUrl,
  photoLabel,
  originalStacks,
  onStackCountChange,
  onStackReset,
  onStackAdd,
  onStackRemove,
}: StackPhotoViewProps) {
  const { t } = useT();
  const [activeStackId, setActiveStackId] = useState<number | null>(null);
  const stacks = useMemo(() => orderStacks(photo.stacks), [photo.stacks]);
  // Blocks in no stack's list: the other edge / middle of a stack (only one edge is counted) and
  // stray blocks outside every stack box. A column of blocks outside every stack is the
  // unassigned group instead.
  const uncountedBlocks = useMemo(() => {
    const listed = new Set((photo.stacks ?? []).flatMap((s) => s.block_ids));
    return photo.detections.filter((d) => !listed.has(d.id)).length;
  }, [photo.stacks, photo.detections]);
  const unassignedGroup = stacks.find((s) => s.stack.unassigned)?.stack;
  const unassignedBlocks = unassignedGroup?.block_ids.length ?? 0;

  const focusStack = (id: number) => {
    const input = document.getElementById(stackInputId(id));
    input?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
    input?.focus({ preventScroll: true });
  };

  return (
    <div className="space-y-4">
      <StackOverlay
        imageUrl={imageUrl}
        imageInfo={photo.image}
        detections={photo.detections}
        stacks={stacks}
        photoLabel={photoLabel}
        activeStackId={activeStackId}
        onActiveStackChange={setActiveStackId}
        onStackSelect={focusStack}
      />
      {Math.max(photo.image.width, photo.image.height) < SMALL_PHOTO_SIDE && (
        <p
          className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900"
          data-testid="small-photo-note"
        >
          {t.smallPhoto}
        </p>
      )}
      {unassignedGroup && unassignedBlocks > 0 && (
        <p
          className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600"
          data-testid="unassigned-note"
        >
          {t.outsideHint(unassignedBlocks, unassignedGroup.count)}

        </p>
      )}
      <StackList
        stacks={stacks}
        originalStacks={originalStacks}
        uncountedBlocks={uncountedBlocks}
        imageHeight={photo.image.height}
        activeStackId={activeStackId}
        onActiveStackChange={setActiveStackId}
        onCountChange={(stackId, count) => onStackCountChange(photo.index, stackId, count)}
        onReset={(stackId) => onStackReset(photo.index, stackId)}
        onAdd={() => onStackAdd(photo.index)}
        onRemove={(stackId) => onStackRemove(photo.index, stackId)}
      />
    </div>
  );
}
