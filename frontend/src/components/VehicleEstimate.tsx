import { useState } from 'react';
import { useT } from '../i18n';
import type { PhotoResult } from '../types/api';
import { formatMoney } from '../utils/scaling';

type Vehicle = 'none' | 'van' | 'truck5' | 'truck7' | 'truck';
const VEHICLES: Vehicle[] = ['none', 'van', 'truck5', 'truck7', 'truck'];

/**
 * Rows of stacks along the body, from its typical inner length (van 3 m, 5-tonne truck 6.2 m,
 * 7-tonne truck 7.5 m, trailer 13.6 m) and the
 * pallet side that lies along it: a stack seen by its short face has the 1.2 m side along the
 * body, a stack seen from the long side has the 0.8 m side along it.
 */
export const VEHICLE_ROWS: Record<Exclude<Vehicle, 'none'>, { face: number; side: number }> = {
  van: { face: 2, side: 3 },
  truck5: { face: 5, side: 7 },
  truck7: { face: 6, side: 9 },
  truck: { face: 11, side: 17 },
};

/** Usual full load named by the trader (stacks about 20 high, not up to the roof). */
export const USUAL_LOAD: Partial<Record<Vehicle, [number, number]>> = {
  truck5: [200, 250],
  truck7: [280, 320],
};

/** Pallets of the visible row: stacks with a box, split by the face turned to the camera. */
export function visibleRow(photos: PhotoResult[]): { face: number; side: number } {
  let face = 0;
  let side = 0;
  for (const p of photos) {
    if (!p.included) continue;
    for (const s of p.stacks ?? []) {
      if (!s.box || s.unassigned) continue;
      if (s.method === 'pairs') side += s.count;
      else face += s.count;
    }
  }
  return { face, side };
}

function Icon({ kind }: { kind: Vehicle }) {
  const common = {
    viewBox: '0 0 32 24',
    className: 'h-7 w-9',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.8,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true,
  };
  if (kind === 'truck') {
    return (
      <svg {...common}>
        <rect x="1.5" y="4" width="19" height="13" rx="1" />
        <path d="M20.5 9h5l4 4v4h-9z" />
        <circle cx="7" cy="19" r="2.2" />
        <circle cx="13" cy="19" r="2.2" />
        <circle cx="25" cy="19" r="2.2" />
      </svg>
    );
  }
  if (kind === 'truck5' || kind === 'truck7') {
    const len = kind === 'truck5' ? 12 : 15;
    return (
      <svg {...common}>
        <rect x={20 - len} y="5" width={len} height="12" rx="1" />
        <path d="M20 9h5l4 4v4h-9z" />
        <circle cx={25 - len} cy="19" r="2.2" />
        <circle cx="25" cy="19" r="2.2" />
      </svg>
    );
  }
  if (kind === 'van') {
    return (
      <svg {...common}>
        <rect x="4" y="6" width="13" height="11" rx="1" />
        <path d="M17 10h5l4 3.5V17h-9z" />
        <circle cx="9" cy="19" r="2.2" />
        <circle cx="22" cy="19" r="2.2" />
      </svg>
    );
  }
  return (
    <svg {...common}>
      <path d="M6 6h20M6 12h20M6 18h20" />
      <path d="M8 6v3M16 6v3M24 6v3M8 12v3M16 12v3M24 12v3M8 18v3M16 18v3M24 18v3" />
    </svg>
  );
}

interface Props {
  photos: PhotoResult[];
  unitPrice: number | null;
  currency: string;
}

export function VehicleEstimate({ photos, unitPrice, currency }: Props) {
  const { t } = useT();
  const [vehicle, setVehicle] = useState<Vehicle>('none');
  const [rows, setRows] = useState({ face: 1, side: 1 });
  const row = visibleRow(photos);
  const total = row.face * rows.face + row.side * rows.side;

  const choose = (v: Vehicle) => {
    setVehicle(v);
    if (v !== 'none') setRows(VEHICLE_ROWS[v]);
  };
  const labels: Record<Vehicle, string> = {
    none: t.vehicleNone, van: t.vehicleVan, truck5: t.vehicleTruck5, truck7: t.vehicleTruck7, truck: t.vehicleTruck,
  };
  const setRow = (key: 'face' | 'side', value: string) => {
    const n = Math.max(1, Math.min(40, Math.round(Number(value) || 1)));
    setRows((r) => ({ ...r, [key]: n }));
  };

  return (
    <section
      aria-labelledby="vehicle-heading"
      data-testid="vehicle-estimate"
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5"
    >
      <h3 id="vehicle-heading" className="text-sm font-semibold text-slate-800">
        {t.vehicleTitle}
      </h3>
      <div role="radiogroup" aria-labelledby="vehicle-heading" className="mt-3 grid grid-cols-3 gap-2 sm:grid-cols-5">
        {VEHICLES.map((v) => (
          <button
            key={v}
            type="button"
            role="radio"
            aria-checked={vehicle === v}
            data-testid={`vehicle-${v}`}
            onClick={() => choose(v)}
            className={`flex flex-col items-center gap-1 rounded-lg border px-2 py-2.5 text-xs font-medium transition-colors ${
              vehicle === v
                ? 'border-slate-900 bg-slate-900 text-white'
                : 'border-slate-200 bg-white text-slate-600 hover:border-slate-400'
            }`}
          >
            <Icon kind={v} />
            {labels[v]}
          </button>
        ))}
      </div>
      {vehicle !== 'none' && (
        <div className="mt-4 space-y-3">
          <div className="grid gap-2 sm:grid-cols-2">
            {(['face', 'side'] as const).map((key) => (
              <label key={key} className="flex items-center justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600">
                <span>
                  {key === 'face' ? t.vehicleRowsFace : t.vehicleRowsSide}
                  <span className="block text-slate-400">{t.vehicleVisible(row[key])}</span>
                </span>
                <input
                  type="number"
                  min={1}
                  max={40}
                  inputMode="numeric"
                  value={rows[key]}
                  data-testid={`vehicle-rows-${key}`}
                  onChange={(e) => setRow(key, e.target.value)}
                  className="w-16 rounded-md border border-slate-300 px-2 py-1 text-right text-sm tabular-nums text-slate-900"
                />
              </label>
            ))}
          </div>
          <p className="tabular-nums text-slate-900">
            <span className="text-3xl font-bold tracking-tight" data-testid="vehicle-total">
              ≈ {total}
            </span>{' '}
            <span className="text-sm font-medium text-slate-600">{t.vehicleWhole}</span>
            {unitPrice !== null && (
              <span className="ml-2 text-sm font-semibold text-slate-700" data-testid="vehicle-price">
                ≈ {formatMoney(total * unitPrice, currency)}
              </span>
            )}
          </p>
          {USUAL_LOAD[vehicle] && (
            <p
              data-testid="vehicle-usual"
              className={`rounded-md px-2 py-1 text-xs ${
                total > USUAL_LOAD[vehicle]![1] * 1.15 ? 'bg-amber-50 text-amber-900' : 'bg-slate-50 text-slate-600'
              }`}
            >
              {t.vehicleUsual(USUAL_LOAD[vehicle]![0], USUAL_LOAD[vehicle]![1])}
              {total > USUAL_LOAD[vehicle]![1] * 1.15 && ` ${t.vehicleOver}`}
            </p>
          )}
          <p className="text-xs text-slate-500">{t.vehicleHint}</p>
        </div>
      )}
    </section>
  );
}
