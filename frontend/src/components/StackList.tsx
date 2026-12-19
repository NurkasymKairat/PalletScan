import { useEffect, useState } from 'react';
import type { Stack } from '../types/api';
import {
  isStackChanged,
  methodText,
  parseStackCount,
  STACK_COUNT_MAX,
  STACK_COUNT_MIN,
  stackCountText,
  type NumberedStack,
} from '../utils/stacks';
import { STACK_COLORS } from './StackOverlay';

interface StackListProps {
  stacks: NumberedStack[];
  /** The server's original stacks, by stack id (for "reset"). */
  originalStacks: ReadonlyMap<number, Stack>;
  /** Number of block detections of the photo that are in no stack's `block_ids`. */
  /** Blocks in no stack's list (another edge of a stack, or stray blocks): not counted. */
  uncountedBlocks: number;
  activeStackId: number | null;
  onActiveStackChange: (id: number | null) => void;
  onCountChange: (stackId: number, count: number) => void;
  onReset: (stackId: number) => void;
}

export const stackInputId = (stackId: number) => `stack-count-${stackId}`;

/** Per-stack counts of one photo, each with a stepper to correct it and a reset control. */
export function StackList({
  stacks,
  originalStacks,
  uncountedBlocks,
  activeStackId,
  onActiveStackChange,
  onCountChange,
  onReset,
}: StackListProps) {
  if (stacks.length === 0) {
    return (
      <p className="text-xs text-slate-500" data-testid="stack-list-empty">
        No stacks were found in this photo.
      </p>
    );
  }
  return (
    <div className="space-y-2">
      <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
        Stacks in this photo
      </h4>
      <ul aria-label="Stacks in this photo" data-testid="stack-list" className="space-y-1.5">
        {stacks.map((s) => (
          <StackRow
            key={s.stack.id}
            item={s}
            original={originalStacks.get(s.stack.id)}
            isActive={activeStackId === s.stack.id}
            onActiveChange={onActiveStackChange}
            onCountChange={onCountChange}
            onReset={onReset}
          />
        ))}
      </ul>
      {uncountedBlocks > 0 && (
        <p className="text-xs text-slate-500" data-testid="uncounted-note">
          {uncountedBlocks} block{uncountedBlocks === 1 ? ' is' : 's are'} not counted (grey on the
          photo): only one edge of each stack is counted, and stray blocks outside every stack are
          ignored.
        </p>
      )}
    </div>
  );
}

interface StackRowProps {
  item: NumberedStack;
  original: Stack | undefined;
  isActive: boolean;
  onActiveChange: (id: number | null) => void;
  onCountChange: (stackId: number, count: number) => void;
  onReset: (stackId: number) => void;
}

function StackRow({ item, original, isActive, onActiveChange, onCountChange, onReset }: StackRowProps) {
  const { stack, number } = item;
  const [draft, setDraft] = useState(String(stack.count));
  // The count can change from outside (reset, reverted after a failed update).
  useEffect(() => setDraft(String(stack.count)), [stack.count]);

  const invalid = parseStackCount(draft) === null;
  const name = stack.unassigned ? 'Outside any stack' : `Stack ${number}`;
  const lower = stack.unassigned ? 'blocks outside any stack' : `stack ${number}`;
  const changed = isStackChanged(stack, original);
  const errorId = `${stackInputId(stack.id)}-error`;

  const commit = (n: number) => {
    const clamped = Math.max(STACK_COUNT_MIN, Math.min(STACK_COUNT_MAX, n));
    setDraft(String(clamped));
    if (clamped !== stack.count) onCountChange(stack.id, clamped);
  };

  const detail = stack.unassigned
    ? `${stack.block_ids.length} block${stack.block_ids.length === 1 ? '' : 's'}${stack.method === 'manual' ? ', set by you' : ''}`
    : methodText(stack.method, stack.layers);

  return (
    <li
      data-testid={`stack-row-${stack.id}`}
      data-active={isActive ? 'true' : 'false'}
      onMouseEnter={() => onActiveChange(stack.id)}
      onMouseLeave={() => onActiveChange(null)}
      onFocus={() => onActiveChange(stack.id)}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) onActiveChange(null);
      }}
      className={`flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 rounded-lg border px-2.5 py-2 transition-colors ${
        isActive ? 'border-sky-300 bg-sky-50' : 'border-slate-200 bg-white'
      }`}
    >
      <div className="flex min-w-0 items-center gap-2">
        <span
          aria-hidden="true"
          className={`h-3.5 w-3.5 shrink-0 rounded-sm border-2 ${stack.estimated || stack.unassigned ? 'border-dashed' : ''}`}
          style={{
            borderColor: stack.unassigned
              ? STACK_COLORS.unassigned
              : stack.estimated
                ? '#d97706'
                : STACK_COLORS.counted,
          }}
        />
        <p className="min-w-0 text-sm text-slate-800">
          <span className="font-semibold" data-testid={`stack-label-${stack.id}`}>
            {name} – <span className="tabular-nums">{stackCountText(stack)}</span>
          </span>{' '}
          <span
            className={`text-xs ${stack.estimated ? 'text-amber-800' : 'text-slate-500'}`}
            data-testid={`stack-method-${stack.id}`}
          >
            ({detail})
          </span>
        </p>
      </div>

      <div className="flex items-center gap-1.5">
        <div className="inline-flex items-center rounded-lg border border-slate-300 bg-white">
          <button
            type="button"
            aria-label={`Decrease ${lower}`}
            disabled={stack.count <= STACK_COUNT_MIN}
            onClick={() => commit(stack.count - 1)}
            className="h-9 w-9 rounded-l-lg text-lg font-semibold leading-none text-slate-700 hover:bg-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 disabled:opacity-40"
          >
            −
          </button>
          <input
            id={stackInputId(stack.id)}
            type="number"
            inputMode="numeric"
            min={STACK_COUNT_MIN}
            max={STACK_COUNT_MAX}
            step={1}
            value={draft}
            aria-label={`Pallets in ${lower}`}
            aria-invalid={invalid}
            aria-describedby={invalid ? errorId : undefined}
            data-testid={`stack-input-${stack.id}`}
            onChange={(e) => {
              setDraft(e.target.value);
              const n = parseStackCount(e.target.value);
              if (n !== null && n !== stack.count) onCountChange(stack.id, n);
            }}
            onBlur={() => {
              if (parseStackCount(draft) === null) setDraft(String(stack.count));
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') setDraft(String(stack.count));
            }}
            className={`h-9 w-14 border-x border-slate-300 bg-white text-center text-sm font-semibold tabular-nums text-slate-900 [appearance:textfield] focus:outline-none focus:ring-2 focus:ring-inset focus:ring-blue-500 [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none ${
              invalid ? 'bg-rose-50 text-rose-800' : ''
            }`}
          />
          <button
            type="button"
            aria-label={`Increase ${lower}`}
            disabled={stack.count >= STACK_COUNT_MAX}
            onClick={() => commit(stack.count + 1)}
            className="h-9 w-9 rounded-r-lg text-lg font-semibold leading-none text-slate-700 hover:bg-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 disabled:opacity-40"
          >
            +
          </button>
        </div>
        {changed && original && (
          <button
            type="button"
            data-testid={`stack-reset-${stack.id}`}
            aria-label={`Reset ${lower} to ${stackCountText(original)} (${methodText(original.method)})`}
            onClick={() => onReset(stack.id)}
            className="h-9 rounded-lg px-2 text-xs font-medium text-slate-600 underline-offset-2 hover:bg-slate-100 hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
          >
            Reset
          </button>
        )}
      </div>
      {invalid && (
        <p id={errorId} role="alert" className="w-full text-xs text-rose-700">
          Enter a whole number from {STACK_COUNT_MIN} to {STACK_COUNT_MAX}.
        </p>
      )}
    </li>
  );
}
