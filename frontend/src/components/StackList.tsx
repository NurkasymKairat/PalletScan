import { useT } from '../i18n';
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
  /** Height of the photo in pixels: a stack box reaching its bottom is cut off by the frame. */
  imageHeight?: number;
  activeStackId: number | null;
  onActiveStackChange: (id: number | null) => void;
  onCountChange: (stackId: number, count: number) => void;
  onReset: (stackId: number) => void;
  /** Add a stack the model did not find (hidden behind another one, cut off by the frame). */
  onAdd: () => void;
  /** Remove a stack added with `onAdd`. */
  onRemove: (stackId: number) => void;
}

export const stackInputId = (stackId: number) => `stack-count-${stackId}`;

/** Per-stack counts of one photo, each with a stepper to correct it and a reset control. */
export function StackList({
  stacks,
  originalStacks,
  uncountedBlocks,
  imageHeight,
  activeStackId,
  onActiveStackChange,
  onCountChange,
  onReset,
  onAdd,
  onRemove,
}: StackListProps) {
  const { t } = useT();
  const addButton = (
    <div>
      <button
        type="button"
        data-testid="stack-add"
        onClick={onAdd}
        className="h-9 rounded-lg border border-dashed border-slate-400 px-3 text-sm font-medium text-slate-700 hover:bg-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
      >
        + {t.addStack}
      </button>
      <p className="mt-1 text-xs text-slate-500">{t.addStackHint}</p>
    </div>
  );
  if (stacks.length === 0) {
    return (
      <div className="space-y-2">
        <p className="text-xs text-slate-500" data-testid="stack-list-empty">
          {t.noStacks}
        </p>
        {addButton}
      </div>
    );
  }
  return (
    <div className="space-y-2">
      <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
        {t.stackList}
      </h4>
      <ul aria-label={t.stackList} data-testid="stack-list" className="space-y-1.5">
        {stacks.map((s) => (
          <StackRow
            key={s.stack.id}
            item={s}
            cut={isCutByBottom(s.stack, imageHeight)}
            original={originalStacks.get(s.stack.id)}
            isActive={activeStackId === s.stack.id}
            onActiveChange={onActiveStackChange}
            onCountChange={onCountChange}
            onReset={onReset}
            onRemove={onRemove}
          />
        ))}
      </ul>
      {addButton}
      {uncountedBlocks > 0 && (
        <p className="text-xs text-slate-500" data-testid="uncounted-note">
          {t.ignored(uncountedBlocks)}

        </p>
      )}
    </div>
  );
}

/** True when the stack's box reaches the bottom edge of the photo (within 1 % of its height). */
export function isCutByBottom(stack: Stack, imageHeight: number | undefined): boolean {
  if (!imageHeight || !stack.box || stack.unassigned) return false;
  return stack.box.y2 >= imageHeight - Math.max(2, imageHeight * 0.01);
}

interface StackRowProps {
  item: NumberedStack;
  cut: boolean;
  original: Stack | undefined;
  isActive: boolean;
  onActiveChange: (id: number | null) => void;
  onCountChange: (stackId: number, count: number) => void;
  onReset: (stackId: number) => void;
  onRemove: (stackId: number) => void;
}

function StackRow({ item, cut, original, isActive, onActiveChange, onCountChange, onReset, onRemove }: StackRowProps) {
  const { t } = useT();
  const { stack, number } = item;
  const [draft, setDraft] = useState(String(stack.count));
  // The count can change from outside (reset, reverted after a failed update).
  useEffect(() => setDraft(String(stack.count)), [stack.count]);

  const invalid = parseStackCount(draft) === null;
  const name = stack.unassigned ? t.outside : `${t.stack} ${number}`;
  const lower = stack.unassigned ? t.outsideLower : `${t.stackLower} ${number}`;
  const changed = isStackChanged(stack, original);
  const errorId = `${stackInputId(stack.id)}-error`;

  const commit = (n: number) => {
    const clamped = Math.max(STACK_COUNT_MIN, Math.min(STACK_COUNT_MAX, n));
    setDraft(String(clamped));
    if (clamped !== stack.count) onCountChange(stack.id, clamped);
  };

  const detail = stack.unassigned
    ? `${stack.block_ids.length} ${t.blockWord(stack.block_ids.length)}${stack.method === 'manual' ? ', ' + t.manual : ''}`
    : original
      ? methodText(stack.method, stack.layers, t)
      : t.addedByYou;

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
            aria-label={`${t.decrease} ${lower}`}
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
            aria-label={`${t.inStack} ${lower}`}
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
            aria-label={`${t.increase} ${lower}`}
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
            aria-label={`${t.resetLabel} ${lower} ${t.to} ${stackCountText(original)} (${methodText(original.method, undefined, t)})`}
            onClick={() => onReset(stack.id)}
            className="h-9 rounded-lg px-2 text-xs font-medium text-slate-600 underline-offset-2 hover:bg-slate-100 hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
          >
            {t.reset}
          </button>
        )}
        {!original && (
          <button
            type="button"
            data-testid={`stack-remove-${stack.id}`}
            aria-label={`${t.removeStack} ${lower}`}
            onClick={() => onRemove(stack.id)}
            className="h-9 rounded-lg px-2 text-xs font-medium text-slate-600 underline-offset-2 hover:bg-slate-100 hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
          >
            {t.removeStack}
          </button>
        )}
      </div>
      {cut && (
        <p
          role="note"
          data-testid={`stack-cut-${stack.id}`}
          className="w-full rounded-md bg-amber-50 px-2 py-1 text-xs leading-relaxed text-amber-900"
        >
          {t.cutBottom}
        </p>
      )}
      {invalid && (
        <p id={errorId} role="alert" className="w-full text-xs text-rose-700">
          {t.range(STACK_COUNT_MIN, STACK_COUNT_MAX)}
        </p>
      )}
    </li>
  );
}
