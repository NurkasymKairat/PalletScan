import type { Box } from '../types/api';

interface Numberable {
  id: number;
  box: Box;
}

interface Column {
  x1: number;
  x2: number;
  members: Numberable[];
}

// Two boxes are in the same column (stack) when their horizontal ranges overlap by at least
// this share of the narrower one.
const SAME_COLUMN_OVERLAP = 0.5;

/**
 * Running numbers 1..N for the boxes of one photo, in the order a person counts a stack by
 * eye: stack by stack from left to right, and top to bottom within a stack. Stacks are found
 * by horizontal overlap, so boxes of slightly uneven stacks stay together.
 * Returns detection id -> number.
 */
export function numberDetections(detections: readonly Numberable[]): Map<number, number> {
  const byLeft = [...detections].sort(
    (a, b) => a.box.x1 - b.box.x1 || a.box.y1 - b.box.y1 || a.id - b.id,
  );
  const columns: Column[] = [];
  for (const det of byLeft) {
    const width = Math.max(det.box.x2 - det.box.x1, 1);
    let best: Column | null = null;
    let bestOverlap = 0;
    for (const col of columns) {
      const overlap = Math.min(det.box.x2, col.x2) - Math.max(det.box.x1, col.x1);
      const narrower = Math.min(width, Math.max(col.x2 - col.x1, 1));
      const share = overlap / narrower;
      if (share >= SAME_COLUMN_OVERLAP && share > bestOverlap) {
        best = col;
        bestOverlap = share;
      }
    }
    if (best) {
      best.members.push(det);
      best.x1 = Math.min(best.x1, det.box.x1);
      best.x2 = Math.max(best.x2, det.box.x2);
    } else {
      columns.push({ x1: det.box.x1, x2: det.box.x2, members: [det] });
    }
  }

  const numbers = new Map<number, number>();
  let n = 0;
  for (const col of columns.sort((a, b) => a.x1 - b.x1)) {
    col.members.sort((a, b) => a.box.y1 - b.box.y1 || a.box.x1 - b.box.x1 || a.id - b.id);
    for (const det of col.members) numbers.set(det.id, ++n);
  }
  return numbers;
}
