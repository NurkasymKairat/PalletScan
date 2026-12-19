import type { Detection, PhotoResult, Stack, StackMethod } from '../types/api';

/** Limits of a stack count accepted by POST /api/reprice. */
export const STACK_COUNT_MIN = 0;
export const STACK_COUNT_MAX = 500;

export interface NumberedStack {
  stack: Stack;
  /** 1-based position of the stack in its photo, left to right ("Stack N"); 0 for unassigned. */
  number: number;
}

/**
 * The photo's stacks in reading order: stacks with a box left to right, then stacks without a
 * box, then the unassigned group (if any).
 */
export function orderStacks(stacks: readonly Stack[] | undefined): NumberedStack[] {
  const list = stacks ?? [];
  const real = list.filter((s) => !s.unassigned);
  const withBox = real
    .filter((s) => s.box)
    .sort((a, b) => a.box!.x1 - b.box!.x1 || a.box!.y1 - b.box!.y1 || a.id - b.id);
  const noBox = real.filter((s) => !s.box);
  const ordered = [...withBox, ...noBox].map((stack, i) => ({ stack, number: i + 1 }));
  return [
    ...ordered,
    ...list.filter((s) => s.unassigned).map((stack) => ({ stack, number: 0 })),
  ];
}

/**
 * Numbers 1..k for the blocks of one stack, bottom to top and left to right within a layer (the
 * way a stack is counted from the ground up: on a short face / corner with every block found, the
 * top block's number equals the count; from the long side each number is one layer).
 * Block ids that are not among `detections` are skipped. Returns detection id -> number.
 */
export function numberStackBlocks(
  blockIds: readonly number[],
  detections: readonly Detection[],
): Map<number, number> {
  const byId = new Map(detections.map((d) => [d.id, d]));
  const blocks = blockIds
    .map((id) => byId.get(id))
    .filter((d): d is Detection => d !== undefined)
    .sort(
      (a, b) =>
        b.box.y1 + b.box.y2 - (a.box.y1 + a.box.y2) || a.box.x1 - b.box.x1 || a.id - b.id,
    );
  return new Map(blocks.map((d, i) => [d.id, i + 1]));
}

/** "counted by blocks" etc. for a stack's method (`layers`: of the counted edge, if known). */
export function methodText(method: StackMethod | string, layers?: number | null): string {
  switch (method) {
    case 'blocks':
      return 'counted by blocks';
    case 'pairs':
      return layers
        ? `counted from the long side: ${layers} layers × 2 − 1, ±1`
        : 'counted from the long side, ±1';
    case 'height':
      return 'estimated from height';
    case 'default':
      return 'default full stack';
    case 'manual':
      return 'set by you';
    default:
      return 'estimated';
  }
}

/** Count text with the "≈" prefix of an estimated stack. */
export function stackCountText(stack: Pick<Stack, 'count' | 'estimated'>): string {
  return `${stack.estimated ? '≈' : ''}${stack.count}`;
}

export function sumStackCounts(stacks: readonly Stack[] | undefined): number {
  return (stacks ?? []).reduce((sum, s) => sum + s.count, 0);
}

export interface StackTally {
  stacks: number;
  counted: number;
  estimated: number;
  manual: number;
}

/** Stacks (without the unassigned group) of the included photos, by how they were counted. */
export function tallyStacks(photos: readonly PhotoResult[]): StackTally {
  const tally: StackTally = { stacks: 0, counted: 0, estimated: 0, manual: 0 };
  for (const p of photos) {
    if (!p.included) continue;
    for (const s of p.stacks ?? []) {
      if (s.unassigned) continue;
      tally.stacks += 1;
      if (s.method === 'manual') tally.manual += 1;
      else if (s.estimated) tally.estimated += 1;
      else tally.counted += 1;
    }
  }
  return tally;
}

/** Whether a stack differs from the server's original (count or method). */
export function isStackChanged(stack: Stack, original: Stack | undefined): boolean {
  return !!original && (original.count !== stack.count || original.method !== stack.method);
}

/** Parses a typed stack count; null when it is not a whole number in 0..500. */
export function parseStackCount(text: string): number | null {
  const t = text.trim();
  if (!/^\d{1,3}$/.test(t)) return null;
  const n = Number(t);
  return n >= STACK_COUNT_MIN && n <= STACK_COUNT_MAX ? n : null;
}
