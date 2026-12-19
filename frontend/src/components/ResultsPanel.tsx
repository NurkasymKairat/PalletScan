import { resolveModelMode } from '../api/client';
import type { AnalyzeResponse, PhotoResult } from '../types/api';
import {
  formatDiffPct,
  formatGradeLabel,
  formatMoney,
  formatTypeLabel,
  gradeStyle,
  isUnsortedClass,
  VERDICT_DISPLAY,
} from '../utils/scaling';
import { tallyStacks, type StackTally } from '../utils/stacks';
import { DetectionOverlay } from './DetectionOverlay';
import { LotPhotos } from './LotPhotos';
import { StackPhotoView, type StackEditProps } from './StackPhotoView';

interface ResultsPanelProps {
  /** Analysis result with `photos` already normalized (see analyzeLot). */
  result: AnalyzeResponse & { photos: PhotoResult[] };
  /** Object URLs of the uploaded files, by upload index. */
  imageUrls: string[];
  /** Index of the photo whose include toggle is waiting for /api/reprice, or null. */
  repricePendingIndex?: number | null;
  repriceError?: string | null;
  onToggleInclude?: (index: number, included: boolean) => void;
  /** `stack_block` mode: original stacks and the stack count handlers. */
  stackEdit?: StackEditProps;
}

const NO_STACK_EDIT: StackEditProps = {
  originalStacks: new Map(),
  onStackCountChange: () => {},
  onStackReset: () => {},
};

/** "4 stacks · 2 counted, 1 estimated, 1 set by you". */
function stackBreakdown(t: StackTally): string {
  const parts = [
    t.counted > 0 ? `${t.counted} counted` : '',
    t.estimated > 0 ? `${t.estimated} estimated` : '',
    t.manual > 0 ? `${t.manual} set by you` : '',
  ].filter(Boolean);
  return `${t.stacks} stack${t.stacks === 1 ? '' : 's'}${parts.length ? ` · ${parts.join(', ')}` : ''}`;
}

export function ResultsPanel({
  result,
  imageUrls,
  repricePendingIndex = null,
  repriceError = null,
  onToggleInclude = () => {},
  stackEdit,
}: ResultsPanelProps) {
  const { photos, summary, listing, pricing, explanation, meta } = result;
  const verdictInfo = VERDICT_DISPLAY[pricing.verdict] ?? VERDICT_DISPLAY.unknown;
  const mode = resolveModelMode(meta, photos);
  const stackMode = mode === 'stack_block';
  // Stack mode is priced like count-only: one unsorted row at a flat price.
  const countOnly = mode === 'count_only' || stackMode;
  const stackProps = stackMode ? (stackEdit ?? NO_STACK_EDIT) : undefined;
  const tally = stackMode ? tallyStacks(photos) : null;
  const isMock = meta.detector === 'mock';
  const isMulti = photos.length > 1;
  const includedCount = photos.filter((p) => p.included).length;
  const where = isMulti
    ? `in the ${includedCount} included photo${includedCount === 1 ? '' : 's'}`
    : 'in the photo';
  const isRepricing = repricePendingIndex !== null;
  // Valuation cards are dimmed while /api/reprice is running; values come only from the server.
  const valuationState = isRepricing ? 'opacity-60 transition-opacity' : 'transition-opacity';

  return (
    <div className="space-y-5" data-testid="results-panel">
      {isMock && (
        <div
          role="alert"
          data-testid="mock-detector-banner"
          className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-amber-950"
        >
          <p className="text-sm font-semibold">
            Mock detector is active — model weights are not loaded
          </p>
          <p className="mt-1 text-xs leading-relaxed text-amber-900">
            The backend reported <code className="rounded bg-amber-100 px-1">meta.detector = &quot;mock&quot;</code>.
            Detections and prices shown below are synthetic placeholders, not real predictions.
          </p>
        </div>
      )}

      {pricing.quantity_mismatch && (
        <div
          role="alert"
          data-testid="quantity-mismatch-banner"
          className="rounded-xl border border-orange-300 bg-orange-50 p-4 text-orange-950"
        >
          <p className="text-sm font-semibold">Quantity mismatch detected</p>
          <p className="mt-1 text-xs leading-relaxed text-orange-900">
            {listing?.claimed_quantity !== null && listing?.claimed_quantity !== undefined
              ? `Listing claims ${listing.claimed_quantity} pallets, while ${summary.total} ${summary.total === 1 ? 'was' : 'were'} detected ${where}.`
              : `The claimed pallet quantity differs from the ${summary.total} pallet${summary.total === 1 ? '' : 's'} detected ${where}.`}
          </p>
        </div>
      )}

      {/* Count-only model: the pallet count is the main result */}
      {countOnly && (
        <section
          aria-busy={isRepricing}
          aria-labelledby="pallet-count-heading"
          data-testid="count-hero"
          className={`rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5 ${valuationState}`}
        >
          <h3 id="pallet-count-heading" className="text-sm font-semibold text-slate-800">
            Pallets counted
          </h3>
          <div className="mt-1 flex flex-wrap items-end gap-x-4 gap-y-2">
            <p className="tabular-nums leading-none text-slate-900">
              <span className="text-5xl font-bold tracking-tight" data-testid="hero-total">
                {summary.total}
              </span>{' '}
              <span className="text-base font-medium text-slate-600">
                pallet{summary.total === 1 ? '' : 's'}
              </span>
            </p>
            <p className="pb-1 text-xs text-slate-500">
              {isMulti
                ? `${includedCount} of ${photos.length} photos included`
                : 'in the photo'}
            </p>
          </div>
          {tally && (
            <p className="mt-2 text-sm font-medium text-slate-700" data-testid="stack-breakdown">
              {stackBreakdown(tally)}
            </p>
          )}
          {isMulti && (
            <ul
              aria-label="Pallets per photo"
              data-testid="per-photo-counts"
              className="mt-3 flex flex-wrap gap-2"
            >
              {photos.map((p, pos) => (
                <li
                  key={p.index}
                  className={`rounded-lg border px-2.5 py-1.5 text-xs tabular-nums ${
                    p.included
                      ? 'border-slate-200 bg-slate-50 text-slate-600'
                      : 'border-dashed border-slate-300 bg-white text-slate-400'
                  }`}
                >
                  Photo {pos + 1}:{' '}
                  <span
                    className={`text-sm font-bold ${p.included ? 'text-slate-900' : 'text-slate-400 line-through'}`}
                  >
                    {p.count}
                  </span>
                  {!p.included && <span> (excluded)</span>}
                </li>
              ))}
            </ul>
          )}
          {tally && tally.estimated > 0 && (
            <p
              role="note"
              data-testid="estimated-note"
              className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-900"
            >
              {tally.estimated === 1 ? 'One stack was' : `${tally.estimated} stacks were`} too
              small in the photo to count block by block, so{' '}
              {tally.estimated === 1 ? 'its number is' : 'their numbers are'} estimated (marked ≈).
              Check {tally.estimated === 1 ? 'it' : 'them'} against the photo and correct{' '}
              {tally.estimated === 1 ? 'it' : 'them'} below if needed.
            </p>
          )}
          <p
            role="note"
            data-testid="count-only-note"
            className="mt-4 flex gap-2 rounded-lg border border-sky-200 bg-sky-50 px-3 py-2 text-xs leading-relaxed text-sky-900"
          >
            <svg
              viewBox="0 0 20 20"
              fill="currentColor"
              aria-hidden="true"
              className="mt-0.5 h-3.5 w-3.5 shrink-0 text-sky-600"
            >
              <path
                fillRule="evenodd"
                d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z"
                clipRule="evenodd"
              />
            </svg>
            <span>
              {stackMode
                ? 'Each stack is counted by the corner blocks on its edge, one block per pallet. '
                : ''}
              This model counts pallets only; type and grade are not determined. The price uses a
              flat per-pallet price for unsorted pallets.
            </span>
          </p>
        </section>
      )}

      {/* Annotated Image(s) */}
      {isMulti ? (
        <LotPhotos
          photos={photos}
          imageUrls={imageUrls}
          pendingIndex={repricePendingIndex}
          repriceError={repriceError}
          onToggleInclude={onToggleInclude}
          countOnly={countOnly}
          stackEdit={stackProps}
        />
      ) : (
        <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          {stackProps ? (
            <>
              {repriceError && (
                <div
                  role="alert"
                  data-testid="reprice-error"
                  className="mb-3 rounded-lg border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-sm text-rose-800"
                >
                  Could not update the valuation: {repriceError}
                </div>
              )}
              {isRepricing && (
                <p
                  role="status"
                  data-testid="reprice-pending"
                  className="mb-2 inline-flex items-center gap-1.5 text-xs font-medium text-slate-600"
                >
                  <span
                    className="h-3 w-3 animate-spin rounded-full border-2 border-slate-300 border-t-slate-700"
                    aria-hidden="true"
                  />
                  Updating valuation...
                </p>
              )}
              <StackPhotoView
                photo={photos[0]}
                imageUrl={imageUrls[photos[0].index]}
                {...stackProps}
              />
            </>
          ) : (
            <DetectionOverlay
              imageUrl={imageUrls[photos[0].index]}
              imageInfo={photos[0].image}
              detections={photos[0].detections}
              countOnly={countOnly}
            />
          )}
        </section>
      )}

      {/* Pricing Summary Card */}
      <section
        aria-busy={isRepricing}
        data-testid="valuation-summary"
        className={`rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5 ${valuationState}`}
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-800">Valuation Summary</h3>
            <p className="text-xs text-slate-500">
              {stackMode ? 'Total pallets' : 'Total detected pallets'}:{' '}
              <span className="font-semibold text-slate-900" data-testid="total-count">
                {summary.total}
              </span>
              {isMulti && (
                <span data-testid="included-photos-note">
                  {' '}
                  from {includedCount} of {photos.length} photos
                </span>
              )}
            </p>
          </div>
          <span
            data-testid="verdict-badge"
            className={`inline-flex items-center rounded-full border px-3 py-1 text-xs font-semibold ${verdictInfo.classes}`}
          >
            {verdictInfo.label}
          </span>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-lg bg-slate-50 p-3">
            <p className="text-xs text-slate-500">Suggested Purchase Price</p>
            <p className="mt-1 text-lg font-bold text-slate-900" data-testid="suggested-price">
              {formatMoney(pricing.suggested_price, pricing.currency)}
            </p>
            {pricing.price_per_pallet_avg !== null && (
              <p className="mt-0.5 text-xs text-slate-500">
                {countOnly ? 'Flat' : 'Avg'} {formatMoney(pricing.price_per_pallet_avg, pricing.currency)} / pallet
              </p>
            )}
          </div>

          <div className="rounded-lg bg-slate-50 p-3">
            <p className="text-xs text-slate-500">Seller Price (Whole Lot)</p>
            <p className="mt-1 text-lg font-bold text-slate-900" data-testid="seller-price">
              {pricing.seller_price !== null
                ? formatMoney(pricing.seller_price, listing?.currency || pricing.currency)
                : 'Not stated'}
            </p>
          </div>

          <div className="rounded-lg bg-slate-50 p-3">
            <p className="text-xs text-slate-500">Difference vs Suggested</p>
            <p className="mt-1 text-lg font-bold text-slate-900" data-testid="difference-pct">
              {formatDiffPct(pricing.difference_pct)}
            </p>
          </div>
        </div>
      </section>

      {/* Class Breakdown Table */}
      <section
        aria-busy={isRepricing}
        data-testid="class-breakdown"
        className={`rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5 ${valuationState}`}
      >
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-800">
            {countOnly ? 'Price Breakdown' : 'Breakdown by Class'}
          </h3>
          <span className="text-xs font-medium text-slate-500">
            Total: {summary.total}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs sm:text-sm">
            <thead>
              <tr className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 sm:text-xs">
                {countOnly ? (
                  <th className="py-2 pr-2 sm:pr-3">Pallets</th>
                ) : (
                  <>
                    <th className="py-2 pr-2 sm:pr-3">Type</th>
                    <th className="py-2 pr-2 sm:pr-3">Grade</th>
                  </>
                )}
                <th className="py-2 pr-2 text-right sm:pr-3">Count</th>
                <th className="py-2 pr-2 text-right sm:pr-3">Unit Price</th>
                <th className="py-2 text-right">Subtotal</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {summary.by_class.length === 0 ? (
                <tr>
                  <td colSpan={countOnly ? 4 : 5} className="py-4 text-center text-xs text-slate-500">
                    {countOnly ? 'No pallets counted.' : 'No pallets detected.'}
                  </td>
                </tr>
              ) : (
                summary.by_class.map((row) => {
                  const style = gradeStyle(row.grade);
                  const unsorted = isUnsortedClass(row);
                  return (
                    <tr key={`${row.type}-${row.grade}`} data-testid="breakdown-row">
                      {countOnly ? (
                        <td className="py-2.5 pr-2 font-medium text-slate-800 sm:pr-3">
                          {unsorted
                            ? 'Unsorted pallets'
                            : `${formatTypeLabel(row.type)}, ${formatGradeLabel(row.grade)}`}
                        </td>
                      ) : (
                        <>
                          <td className="py-2.5 pr-2 font-medium text-slate-800 sm:pr-3">
                            {unsorted ? 'Unsorted' : formatTypeLabel(row.type)}
                          </td>
                          <td className="py-2.5 pr-2 sm:pr-3">
                            <span className="inline-flex items-center gap-1.5 text-slate-700">
                              <span className={`h-2 w-2 shrink-0 rounded-full ${style.dotColor}`} />
                              {formatGradeLabel(row.grade)}
                            </span>
                          </td>
                        </>
                      )}
                      <td className="py-2.5 pr-2 text-right tabular-nums text-slate-800 sm:pr-3">
                        {row.count}
                      </td>
                      <td className="whitespace-nowrap py-2.5 pr-2 text-right tabular-nums text-slate-600 sm:pr-3">
                        {formatMoney(row.unit_price, pricing.currency)}
                      </td>
                      <td className="whitespace-nowrap py-2.5 text-right font-semibold tabular-nums text-slate-900">
                        {formatMoney(row.subtotal, pricing.currency)}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Listing Fields & Explanation */}
      <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
        <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5">
          <h3 className="text-sm font-semibold text-slate-800">Listing Details</h3>
          {listing === null ? (
            <p className="mt-2 text-xs text-slate-500">No listing text was provided.</p>
          ) : (
            <dl className="mt-3 space-y-2 text-sm">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Claimed quantity</dt>
                <dd className="font-medium text-slate-900">
                  {listing.claimed_quantity !== null ? listing.claimed_quantity : 'Not found'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">City</dt>
                <dd className="font-medium text-slate-900">
                  {listing.city ?? 'Not found'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Seller price</dt>
                <dd className="font-medium text-slate-900">
                  {listing.seller_price !== null
                    ? formatMoney(listing.seller_price, listing.currency)
                    : 'Not found'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Currency</dt>
                <dd className="font-medium text-slate-900">
                  {listing.currency ?? 'Not found'}
                </dd>
              </div>
            </dl>
          )}
        </section>

        <section
          aria-busy={isRepricing}
          className={`rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5 ${valuationState}`}
        >
          <h3 className="text-sm font-semibold text-slate-800">Explanation &amp; Notes</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-700" data-testid="explanation-text">
            {explanation}
          </p>
          {pricing.notes.length > 0 && (
            <ul className="mt-3 list-disc space-y-1 pl-5 text-xs text-slate-600" data-testid="pricing-notes">
              {pricing.notes.map((note, idx) => (
                <li key={idx}>{note}</li>
              ))}
            </ul>
          )}
        </section>
      </div>

      {/* Meta Footer */}
      <footer className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-100/70 px-3.5 py-2 text-xs text-slate-500">
        <span>
          Detector: <strong className="text-slate-700">{meta.detector}</strong> ({meta.model_version})
        </span>
        <span>
          LLM provider: <strong className="text-slate-700">{meta.llm_provider}</strong>
        </span>
      </footer>
    </div>
  );
}
