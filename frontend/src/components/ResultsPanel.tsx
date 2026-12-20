import { useT, type Messages } from '../i18n';
import { VehicleEstimate } from './VehicleEstimate';
import { PalletSizeChoice } from './PalletSizeChoice';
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
  /** Pallet size chosen for the unsorted pallets (shown at once, before the server re-prices). */
  palletSize?: string | null;
  onPalletSizeChange?: (size: string) => void;
}

const NO_STACK_EDIT: StackEditProps = {
  originalStacks: new Map(),
  onStackCountChange: () => {},
  onStackReset: () => {},
  onStackAdd: () => {},
  onStackRemove: () => {},
};

/** "4 stacks · 2 counted, 1 estimated, 1 set by you". */
function stackBreakdown(s: StackTally, t: Messages): string {
  const parts = [
    s.counted > 0 ? `${s.counted} ${t.countedLabel}` : '',
    s.estimated > 0 ? `${s.estimated} ${t.estimatedLabel}` : '',
    s.manual > 0 ? `${s.manual} ${t.manualLabel}` : '',
  ].filter(Boolean);
  return `${s.stacks} ${t.stackWord(s.stacks)}${parts.length ? ` · ${parts.join(', ')}` : ''}`;
}

export function ResultsPanel({
  result,
  imageUrls,
  repricePendingIndex = null,
  repriceError = null,
  onToggleInclude = () => {},
  stackEdit,
  palletSize = null,
  onPalletSizeChange = () => {},
}: ResultsPanelProps) {
  const { t } = useT();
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
    ? t.where(includedCount)
    : t.onPhoto;
  const isRepricing = repricePendingIndex !== null;
  // Unsorted pallets are priced by a size the user picks (the model cannot see it).
  const sizeOptions = result.pallet_sizes ?? [];
  const showSizes = countOnly && sizeOptions.length > 1;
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
            {t.mock}
          </p>
          <p className="mt-1 text-xs leading-relaxed text-amber-900">
            {t.reported} <code className="rounded bg-amber-100 px-1">meta.detector = &quot;mock&quot;</code>.
            {t.synthetic}
          </p>
        </div>
      )}

      {pricing.quantity_mismatch && (
        <div
          role="alert"
          data-testid="quantity-mismatch-banner"
          className="rounded-xl border border-orange-300 bg-orange-50 p-4 text-orange-950"
        >
          <p className="text-sm font-semibold">{t.mismatch}</p>
          <p className="mt-1 text-xs leading-relaxed text-orange-900">
            {listing?.claimed_quantity !== null && listing?.claimed_quantity !== undefined
                  ? t.claim(listing.claimed_quantity, summary.total, where)
                  : t.different(summary.total, where)}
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
            {t.hero}
          </h3>
          <div className="mt-1 flex flex-wrap items-end gap-x-4 gap-y-2">
            <p className="tabular-nums leading-none text-slate-900">
              <span className="text-5xl font-bold tracking-tight" data-testid="hero-total">
                {summary.total}
              </span>{' '}
              <span className="text-base font-medium text-slate-600">
                {t.palletWord(summary.total)}
              </span>
            </p>
            <p className="pb-1 text-xs text-slate-500">
              {isMulti
                  ? t.included(includedCount, photos.length)
                : t.onPhoto}
            </p>
          </div>
          {tally && (
            <p className="mt-2 text-sm font-medium text-slate-700" data-testid="stack-breakdown">
              {stackBreakdown(tally, t)}
            </p>
          )}
          {isMulti && (
            <ul
              aria-label={t.perPhoto}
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
                  {t.photo} {pos + 1}:{' '}
                  <span
                    className={`text-sm font-bold ${p.included ? 'text-slate-900' : 'text-slate-400 line-through'}`}
                  >
                    {p.count}
                  </span>
                  {!p.included && <span> {t.excludedNote}</span>}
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
              {t.estimateHint(tally.estimated)}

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
                ? t.corner
                : ''}
              {t.countOnly}

            </span>
          </p>
        </section>
      )}

      {showSizes && (
        <PalletSizeChoice
          options={sizeOptions}
          value={palletSize ?? pricing.pallet_size ?? null}
          currency={pricing.currency}
          onChange={onPalletSizeChange}
        />
      )}

      {stackMode && (
        <VehicleEstimate
          photos={photos}
          unitPrice={pricing.price_per_pallet_avg}
          currency={pricing.currency}
        />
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
                  {t.failed}: {repriceError}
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
                  {t.updating}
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
            <h3 className="text-sm font-semibold text-slate-800">{t.summary}</h3>
            <p className="text-xs text-slate-500">
              {stackMode ? t.total : t.detectedTotal}:{' '}
              <span className="font-semibold text-slate-900" data-testid="total-count">
                {summary.total}
              </span>
              {isMulti && (
                <span data-testid="included-photos-note">
                  {' '}
                  {t.fromPhotos(includedCount, photos.length)}
                </span>
              )}
            </p>
          </div>
          <span
            data-testid="verdict-badge"
            className={`inline-flex items-center rounded-full border px-3 py-1 text-xs font-semibold ${verdictInfo.classes}`}
          >
            {t[verdictInfo.label]}
          </span>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-lg bg-slate-50 p-3">
            <p className="text-xs text-slate-500">{t.suggested}</p>
            <p className="mt-1 text-lg font-bold text-slate-900" data-testid="suggested-price">
              {formatMoney(pricing.suggested_price, pricing.currency)}
            </p>
            {pricing.price_per_pallet_avg !== null && (
              <p className="mt-0.5 text-xs text-slate-500">
                {countOnly ? t.flat : t.avg} {formatMoney(pricing.price_per_pallet_avg, pricing.currency)} {t.perPallet}
              </p>
            )}
          </div>

          <div className="rounded-lg bg-slate-50 p-3">
            <p className="text-xs text-slate-500">{t.sellerLot}</p>
            <p className="mt-1 text-lg font-bold text-slate-900" data-testid="seller-price">
              {pricing.seller_price !== null
                ? formatMoney(pricing.seller_price, listing?.currency || pricing.currency)
                : t.notStated}
            </p>
          </div>

          <div className="rounded-lg bg-slate-50 p-3">
            <p className="text-xs text-slate-500">{t.diff}</p>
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
            {countOnly ? t.priceBreakdown : t.byClass}
          </h3>
          <span className="text-xs font-medium text-slate-500">
            {t.sum}: {summary.total}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs sm:text-sm">
            <thead>
              <tr className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 sm:text-xs">
                {countOnly ? (
                  <th className="py-2 pr-2 sm:pr-3">{t.pallets}</th>
                ) : (
                  <>
                    <th className="py-2 pr-2 sm:pr-3">{t.type}</th>
                    <th className="py-2 pr-2 sm:pr-3">{t.grade}</th>
                  </>
                )}
                <th className="py-2 pr-2 text-right sm:pr-3">{t.count}</th>
                <th className="py-2 pr-2 text-right sm:pr-3">{t.unit}</th>
                <th className="py-2 text-right">{t.subtotal}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {summary.by_class.length === 0 ? (
                <tr>
                  <td colSpan={countOnly ? 4 : 5} className="py-4 text-center text-xs text-slate-500">
                    {countOnly ? t.noneCounted : t.noneDetected}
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
                            ? t.unsortedPallets
                            : `${formatTypeLabel(row.type, t)}, ${formatGradeLabel(row.grade, t)}`}
                        </td>
                      ) : (
                        <>
                          <td className="py-2.5 pr-2 font-medium text-slate-800 sm:pr-3">
                            {unsorted ? t.unsorted : formatTypeLabel(row.type, t)}
                          </td>
                          <td className="py-2.5 pr-2 sm:pr-3">
                            <span className="inline-flex items-center gap-1.5 text-slate-700">
                              <span className={`h-2 w-2 shrink-0 rounded-full ${style.dotColor}`} />
                              {formatGradeLabel(row.grade, t)}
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
          <h3 className="text-sm font-semibold text-slate-800">{t.details}</h3>
          {listing === null ? (
            <p className="mt-2 text-xs text-slate-500">{t.noListing}</p>
          ) : (
            <dl className="mt-3 space-y-2 text-sm">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">{t.claimed}</dt>
                <dd className="font-medium text-slate-900">
                  {listing.claimed_quantity !== null ? listing.claimed_quantity : t.notFound}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">{t.city}</dt>
                <dd className="font-medium text-slate-900">
                  {listing.city ? t.cityName(listing.city) : t.notFound}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">{t.seller}</dt>
                <dd className="font-medium text-slate-900">
                  {listing.seller_price !== null
                    ? formatMoney(listing.seller_price, listing.currency)
                    : t.notFound}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">{t.currency}</dt>
                <dd className="font-medium text-slate-900">
                  {listing.currency ?? t.notFound}
                </dd>
              </div>
            </dl>
          )}
        </section>

        <section
          aria-busy={isRepricing}
          className={`rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5 ${valuationState}`}
        >
          <h3 className="text-sm font-semibold text-slate-800">{t.notes}</h3>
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
          {t.detector}: <strong className="text-slate-700">{meta.detector}</strong> ({meta.model_version})
        </span>
        <span>
          {t.provider}: <strong className="text-slate-700">{meta.llm_provider}</strong>
        </span>
      </footer>
    </div>
  );
}
