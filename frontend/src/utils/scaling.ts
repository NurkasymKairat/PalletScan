import { en, type Messages } from '../i18n';
import type { Box, ImageInfo, PalletGrade, PalletType, Verdict } from '../types/api';

export interface RenderedSize {
  width: number;
  height: number;
}

export interface ScaledBox {
  left: number;
  top: number;
  width: number;
  height: number;
}

/**
 * Scale a bounding box from original image pixel coordinates to rendered on-screen pixels.
 */
export function scaleBox(box: Box, image: ImageInfo, rendered: RenderedSize): ScaledBox {
  if (image.width <= 0 || image.height <= 0 || rendered.width <= 0 || rendered.height <= 0) {
    return { left: 0, top: 0, width: 0, height: 0 };
  }

  const scaleX = rendered.width / image.width;
  const scaleY = rendered.height / image.height;

  const x1 = Math.max(0, Math.min(box.x1, image.width)) * scaleX;
  const y1 = Math.max(0, Math.min(box.y1, image.height)) * scaleY;
  const x2 = Math.max(0, Math.min(box.x2, image.width)) * scaleX;
  const y2 = Math.max(0, Math.min(box.y2, image.height)) * scaleY;

  return {
    left: Math.round(x1 * 100) / 100,
    top: Math.round(y1 * 100) / 100,
    width: Math.max(0, Math.round((x2 - x1) * 100) / 100),
    height: Math.max(0, Math.round((y2 - y1) * 100) / 100),
  };
}

export interface GradeStyle {
  label: 'unknown' | 'grade1' | 'grade2' | 'repair';
  borderColor: string;
  fillColor: string;
  badgeBg: string;
  badgeText: string;
  dotColor: string;
}

/**
 * Pallets without a grade (count-only model, or `unknown` in a classified response): one
 * neutral colour that stays visible on wood, concrete and sky, with a dark label badge.
 */
export const NEUTRAL_STYLE: GradeStyle = {
  label: 'unknown',
  borderColor: '#22d3ee',
  fillColor: 'rgba(34, 211, 238, 0.08)',
  badgeBg: 'bg-slate-900',
  badgeText: 'text-white',
  dotColor: 'bg-cyan-400',
};

export const GRADE_STYLES: Record<PalletGrade, GradeStyle> = {
  grade_1: {
    label: 'grade1',
    borderColor: '#16a34a',
    fillColor: 'rgba(22, 163, 74, 0.14)',
    badgeBg: 'bg-emerald-700',
    badgeText: 'text-white',
    dotColor: 'bg-emerald-500',
  },
  grade_2: {
    label: 'grade2',
    borderColor: '#d97706',
    fillColor: 'rgba(217, 119, 6, 0.14)',
    badgeBg: 'bg-amber-700',
    badgeText: 'text-white',
    dotColor: 'bg-amber-500',
  },
  needs_repair: {
    label: 'repair',
    borderColor: '#dc2626',
    fillColor: 'rgba(220, 38, 38, 0.14)',
    badgeBg: 'bg-rose-700',
    badgeText: 'text-white',
    dotColor: 'bg-rose-500',
  },
  unknown: NEUTRAL_STYLE,
};

/** Style of a grade; values this client does not know get the neutral style. */
export function gradeStyle(grade: PalletGrade | string | null | undefined): GradeStyle {
  return (grade && Object.prototype.hasOwnProperty.call(GRADE_STYLES, grade)
    ? GRADE_STYLES[grade as PalletGrade]
    : NEUTRAL_STYLE);
}

export function formatTypeLabel(type: PalletType | string | null | undefined, t: Messages = en): string {
  if (type === t.euro) return 'Euro (EUR/EPAL)';
  if (type === t.standard) return 'Standard';
  return t.unknown;
}

/** Short type text for box labels. */
export function shortTypeLabel(type: PalletType | string | null | undefined, t: Messages = en): string {
  return type === 'euro' ? t.shortEuro : type === 'standard' ? t.shortStandard : t.shortUnknown;
}

export function formatGradeLabel(grade: PalletGrade | string | null | undefined, t: Messages = en): string {
  return t[gradeStyle(grade).label];
}

/** A summary row of pallets with neither type nor grade (the only row in count-only mode). */
export function isUnsortedClass(row: { type: string; grade: string }): boolean {
  return row.type === 'unknown' && row.grade === 'unknown';
}

export function formatMoney(amount: number | null | undefined, currency?: string | null): string {
  if (amount === null || amount === undefined || Number.isNaN(amount)) {
    return '—';
  }
  const formatted = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 0,
  })
    .format(Math.round(amount))
    .replace(/,/g, ' ');
  return currency ? `${formatted} ${currency}` : formatted;
}

export function formatDiffPct(diffPct: number | null | undefined): string {
  if (diffPct === null || diffPct === undefined || Number.isNaN(diffPct)) {
    return '—';
  }
  const sign = diffPct > 0 ? '+' : '';
  return `${sign}${diffPct.toFixed(1)}%`;
}

export interface VerdictDisplay {
  label: 'unknown' | 'deal' | 'fair' | 'over';
  classes: string;
}

export const VERDICT_DISPLAY: Record<Verdict, VerdictDisplay> = {
  good_deal: {
    label: 'deal',
    classes: 'bg-emerald-100 text-emerald-800 border-emerald-300',
  },
  fair: {
    label: 'fair',
    classes: 'bg-amber-100 text-amber-800 border-amber-300',
  },
  overpriced: {
    label: 'over',
    classes: 'bg-rose-100 text-rose-800 border-rose-300',
  },
  unknown: {
    label: 'unknown',
    classes: 'bg-slate-100 text-slate-700 border-slate-300',
  },
};
