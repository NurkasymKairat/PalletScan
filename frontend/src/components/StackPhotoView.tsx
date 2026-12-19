import { useMemo, useState } from 'react';
import type { PhotoResult, Stack } from '../types/api';
import { orderStacks } from '../utils/stacks';
import { StackList, stackInputId } from './StackList';
import { StackOverlay } from './StackOverlay';

export interface StackEditProps {
  /** The server's original stacks, by stack id (for "reset"). */
  originalStacks: ReadonlyMap<number, Stack>;
  onStackCountChange: (photoIndex: number, stackId: number, count: number) => void;
  onStackReset: (photoIndex: number, stackId: number) => void;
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
}: StackPhotoViewProps) {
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
      {unassignedGroup && unassignedBlocks > 0 && (
        <p
          className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600"
          data-testid="unassigned-note"
        >
          {unassignedBlocks} block{unassignedBlocks === 1 ? ' was' : 's were'} found outside any
          stack box (grey, dashed on the photo).{' '}
          {unassignedGroup.count > 0
            ? `${unassignedBlocks === 1 ? 'It adds' : 'They add'} ${unassignedGroup.count} pallet${unassignedGroup.count === 1 ? '' : 's'} to this photo; correct the number under "Outside any stack" if needed.`
            : `${unassignedBlocks === 1 ? 'It is' : 'They are'} not counted; set a number under "Outside any stack" if needed.`}
        </p>
      )}
      <StackList
        stacks={stacks}
        originalStacks={originalStacks}
        uncountedBlocks={uncountedBlocks}
        activeStackId={activeStackId}
        onActiveStackChange={setActiveStackId}
        onCountChange={(stackId, count) => onStackCountChange(photo.index, stackId, count)}
        onReset={(stackId) => onStackReset(photo.index, stackId)}
      />
    </div>
  );
}
