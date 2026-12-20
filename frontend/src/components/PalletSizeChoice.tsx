import { useT } from '../i18n';
import type { PalletSizeOption } from '../types/api';
import { formatMoney } from '../utils/scaling';

/** `1200x800` (mm) -> `120×80` (cm), as the trader says it; other ids are shown as they are. */
export function sizeLabel(size: string): string {
  const m = /^(\d+)x(\d+)$/i.exec(size);
  if (!m || Number(m[1]) % 10 !== 0 || Number(m[2]) % 10 !== 0) return size;
  return `${Number(m[1]) / 10}×${Number(m[2]) / 10}`;
}

interface Props {
  options: PalletSizeOption[];
  /** The size shown as chosen (the one being priced, or the last one the server priced). */
  value: string | null;
  currency: string;
  onChange: (size: string) => void;
}

/**
 * Size of the unsorted pallets for the whole lot. The model cannot tell 1200x800 from 1200x1000,
 * so the trader picks it; the server re-prices with that size's price (POST /api/reprice).
 */
export function PalletSizeChoice({ options, value, currency, onChange }: Props) {
  const { t } = useT();
  return (
    <section
      aria-labelledby="pallet-size-heading"
      data-testid="pallet-size"
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5"
    >
      <h3 id="pallet-size-heading" className="text-sm font-semibold text-slate-800">
        {t.palletSizeTitle}
      </h3>
      <div
        role="radiogroup"
        aria-labelledby="pallet-size-heading"
        className={`mt-3 grid gap-2 ${options.length === 2 ? 'grid-cols-2' : 'grid-cols-3'}`}
      >
        {options.map((o) => (
          <button
            key={o.size}
            type="button"
            role="radio"
            aria-checked={value === o.size}
            data-testid={`pallet-size-${o.size}`}
            onClick={() => value !== o.size && onChange(o.size)}
            className={`flex flex-col items-center gap-0.5 rounded-lg border px-2 py-2.5 transition-colors ${
              value === o.size
                ? 'border-slate-900 bg-slate-900 text-white'
                : 'border-slate-200 bg-white text-slate-600 hover:border-slate-400'
            }`}
          >
            <span className="text-base font-bold tabular-nums">{sizeLabel(o.size)}</span>
            <span
              className={`text-xs tabular-nums ${value === o.size ? 'text-slate-200' : 'text-slate-500'}`}
              data-testid={`pallet-size-price-${o.size}`}
            >
              {formatMoney(o.price, currency)} {t.perPallet}
            </span>
          </button>
        ))}
      </div>
      <p className="mt-2 text-xs text-slate-500">{t.palletSizeHint}</p>
    </section>
  );
}
