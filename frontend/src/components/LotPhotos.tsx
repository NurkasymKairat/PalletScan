import { useEffect, useState } from 'react';
import type { PhotoResult } from '../types/api';
import { DetectionOverlay } from './DetectionOverlay';
import { StackPhotoView, type StackEditProps } from './StackPhotoView';

interface LotPhotosProps {
  photos: PhotoResult[];
  /** Object URLs of the uploaded files, by upload index. */
  imageUrls: string[];
  /** Index of the photo whose toggle is waiting for /api/reprice, or null. */
  pendingIndex: number | null;
  repriceError: string | null;
  onToggleInclude: (index: number, included: boolean) => void;
  /** Count-only model: the per-photo counts are shown large and boxes are numbered. */
  countOnly?: boolean;
  /** `stack_block` model: stacks with editable counts instead of pallet boxes. */
  stackEdit?: StackEditProps;
}

function pallets(n: number): string {
  return `${n} pallet${n === 1 ? '' : 's'}`;
}

/**
 * Photos of a multi-photo lot: a selectable thumbnail strip (wraps on desktop, scrolls
 * sideways on phones) and one large detection overlay for the selected photo.
 */
export function LotPhotos({
  photos,
  imageUrls,
  pendingIndex,
  repriceError,
  onToggleInclude,
  countOnly = false,
  stackEdit,
}: LotPhotosProps) {
  const [selected, setSelected] = useState(photos[0]?.index ?? 0);
  const current = photos.find((p) => p.index === selected) ?? photos[0];
  const position = photos.indexOf(current);
  const includedCount = photos.filter((p) => p.included).length;
  const isPending = pendingIndex !== null;

  // A new analysis may have fewer photos; fall back to the first one.
  useEffect(() => {
    if (!photos.some((p) => p.index === selected)) {
      setSelected(photos[0]?.index ?? 0);
    }
  }, [photos, selected]);

  if (!current) return null;

  const numberOf = (index: number) => {
    const pos = photos.findIndex((p) => p.index === index);
    return pos >= 0 ? pos + 1 : index + 1;
  };

  return (
    <section
      className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
      data-testid="lot-photos"
    >
      <div className="space-y-1">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-800">
            Photos in this lot ({includedCount} of {photos.length} included)
          </h3>
          {isPending && (
            <span
              role="status"
              data-testid="reprice-pending"
              className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600"
            >
              <span
                className="h-3 w-3 animate-spin rounded-full border-2 border-slate-300 border-t-slate-700"
                aria-hidden="true"
              />
              Updating valuation...
            </span>
          )}
        </div>
        <p id="lot-photos-hint" className="text-xs leading-relaxed text-slate-500">
          Counts are summed assuming each photo shows different pallets. Exclude photos that show
          the same stack from another angle.
        </p>
      </div>

      {repriceError && (
        <div
          role="alert"
          data-testid="reprice-error"
          className="rounded-lg border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-sm text-rose-800"
        >
          Could not update the valuation: {repriceError}
        </div>
      )}

      <ul
        aria-label="Lot photos"
        className="-mx-1 flex gap-2 overflow-x-auto px-1 pb-1 sm:flex-wrap sm:overflow-visible"
      >
        {photos.map((p, pos) => {
          const isSelected = p.index === current.index;
          return (
            <li key={p.index} className="shrink-0">
              <button
                type="button"
                onClick={() => setSelected(p.index)}
                aria-pressed={isSelected}
                aria-label={`Show photo ${pos + 1} (${p.filename}), ${pallets(p.count)}${p.included ? '' : ', excluded'}`}
                data-testid={`photo-thumb-${p.index}`}
                className={`block w-24 overflow-hidden rounded-lg border-2 text-left transition focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
                  isSelected ? 'border-slate-900' : 'border-slate-200 hover:border-slate-400'
                }`}
              >
                <span className="relative block aspect-[4/3] bg-slate-900">
                  <img
                    src={imageUrls[p.index]}
                    alt=""
                    className={`h-full w-full object-cover ${p.included ? '' : 'opacity-40 grayscale'}`}
                  />
                  <span className="absolute left-1 top-1 rounded bg-slate-900/80 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                    {pos + 1}
                  </span>
                  {!p.included && (
                    <span className="absolute bottom-1 left-1 right-1 truncate rounded bg-white/90 px-1 py-0.5 text-center text-[10px] font-semibold text-slate-700">
                      {p.duplicate_of !== null ? 'Duplicate' : 'Excluded'}
                    </span>
                  )}
                </span>
                {countOnly ? (
                  <span className="flex items-baseline gap-1 px-1.5 py-1 tabular-nums text-slate-700">
                    <span className="text-base font-bold leading-none text-slate-900">{p.count}</span>
                    <span className="text-[11px] font-medium">
                      pallet{p.count === 1 ? '' : 's'}
                    </span>
                  </span>
                ) : (
                  <span className="block px-1.5 py-1 text-[11px] font-medium tabular-nums text-slate-700">
                    {pallets(p.count)}
                  </span>
                )}
              </button>
            </li>
          );
        })}
      </ul>

      <div className="space-y-3 border-t border-slate-100 pt-4" data-testid="selected-photo">
        <div className="flex flex-wrap items-start justify-between gap-3">
          {countOnly ? (
            <div className="flex min-w-0 items-center gap-3">
              <p className="shrink-0 tabular-nums leading-none text-slate-900">
                <span className="text-3xl font-bold" data-testid="selected-photo-count">
                  {current.count}
                </span>{' '}
                <span className="text-sm font-medium text-slate-600">
                  pallet{current.count === 1 ? '' : 's'}
                </span>
              </p>
              <div className="min-w-0">
                <p className="text-sm font-semibold text-slate-800">
                  Photo {position + 1} of {photos.length}
                </p>
                <p
                  className="truncate text-xs text-slate-500"
                  title={current.filename}
                  data-testid="selected-photo-filename"
                >
                  {current.filename}
                </p>
              </div>
            </div>
          ) : (
            <div className="min-w-0">
              <p className="text-sm font-semibold text-slate-800">
                Photo {position + 1} of {photos.length}
              </p>
              <p
                className="truncate text-xs text-slate-500"
                title={current.filename}
                data-testid="selected-photo-filename"
              >
                {current.filename} · <span data-testid="selected-photo-count">{pallets(current.count)}</span>
              </p>
            </div>
          )}
          <label className="inline-flex cursor-pointer select-none items-center gap-2 text-sm font-medium text-slate-700">
            <input
              type="checkbox"
              role="switch"
              checked={current.included}
              disabled={isPending}
              aria-describedby="lot-photos-hint"
              data-testid={`include-toggle-${current.index}`}
              onChange={(e) => onToggleInclude(current.index, e.target.checked)}
              className="h-4 w-4 rounded border-slate-400 disabled:opacity-50"
            />
            Include in lot
            {pendingIndex === current.index && (
              <span className="sr-only"> (updating)</span>
            )}
          </label>
        </div>

        {current.duplicate_of !== null &&
          (current.included ? (
            <p
              data-testid={`duplicate-badge-${current.index}`}
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600"
            >
              Flagged as a possible duplicate of photo {numberOf(current.duplicate_of)}; included by
              you.
            </p>
          ) : (
            <p
              data-testid={`duplicate-badge-${current.index}`}
              className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-900"
            >
              Looks like a duplicate of photo {numberOf(current.duplicate_of)} - excluded. Turn on
              &quot;Include in lot&quot; if it shows different pallets.
            </p>
          ))}

        {stackEdit ? (
          <StackPhotoView
            key={current.index}
            photo={current}
            imageUrl={imageUrls[current.index]}
            photoLabel={`Photo ${position + 1}`}
            {...stackEdit}
          />
        ) : (
          <DetectionOverlay
            key={current.index}
            imageUrl={imageUrls[current.index]}
            imageInfo={current.image}
            detections={current.detections}
            photoLabel={`Photo ${position + 1}`}
            countOnly={countOnly}
          />
        )}
      </div>
    </section>
  );
}
