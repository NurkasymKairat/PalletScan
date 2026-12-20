import { LanguageProvider } from './i18n';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';
import { resolveModelMode } from './api/client';
import { DetectionOverlay } from './components/DetectionOverlay';
import type {
  AnalyzeResponse,
  Detection,
  ModelMode,
  PhotoResult,
  RepriceRequest,
  RepriceResponse,
} from './types/api';
import { numberDetections } from './utils/numbering';

const NEUTRAL_BORDER = 'rgb(34, 211, 238)';
const FLAT_PRICE = 2300;
const NOTE = 'Price uses a flat per-pallet price for unsorted pallets.';

/** A tall stack: boxes touching and slightly overlapping, listed bottom-up on purpose. */
function stack(firstId: number, n: number, x1 = 400): Detection[] {
  return Array.from({ length: n }, (_, i) => {
    const level = n - 1 - i; // 0 = top pallet
    return {
      id: firstId + i,
      box: { x1, y1: 50 + level * 30, x2: x1 + 300, y2: 50 + level * 30 + 32 },
      type: 'unknown',
      grade: 'unknown',
      confidence: 0.8 + (i % 2) * 0.1,
    };
  });
}

function photo(index: number, detections: Detection[], overrides: Partial<PhotoResult> = {}): PhotoResult {
  return {
    index,
    filename: `stack${index + 1}.jpg`,
    image: { width: 1280, height: 960 },
    detections,
    count: detections.length,
    included: true,
    duplicate_of: null,
    ...overrides,
  };
}

function unsortedSummary(total: number) {
  return {
    total,
    by_class:
      total > 0
        ? [
            {
              type: 'unknown' as const,
              grade: 'unknown' as const,
              count: total,
              unit_price: FLAT_PRICE,
              subtotal: total * FLAT_PRICE,
            },
          ]
        : [],
  };
}

function countOnlyResponse(
  photos: PhotoResult[],
  mode: ModelMode | null = 'count_only',
  overrides: Partial<AnalyzeResponse> = {},
): AnalyzeResponse {
  const total = photos.filter((p) => p.included).reduce((s, p) => s + p.count, 0);
  return {
    image: photos[0].image,
    detections: photos[0].detections,
    photos,
    summary: unsortedSummary(total),
    listing: { claimed_quantity: total, city: 'Almaty', seller_price: total * 2000, currency: 'KZT' },
    pricing: {
      suggested_price: total * FLAT_PRICE,
      currency: 'KZT',
      price_per_pallet_avg: FLAT_PRICE,
      seller_price: total * 2000,
      difference_pct: -13.0,
      verdict: 'good_deal',
      quantity_mismatch: false,
      notes: [NOTE],
    },
    explanation: `Counted ${total} pallets.`,
    meta: {
      model_version: 'count-v1',
      detector: 'yolo',
      llm_provider: 'none',
      ...(mode ? { model_mode: mode } : {}),
    },
    ...overrides,
  };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const jpeg = (name: string) => new File(['img'], name, { type: 'image/jpeg' });

async function analyzeWith(files: File[], response: AnalyzeResponse) {
  const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(json(response));
  const user = userEvent.setup();
  render(<App />);
  await user.upload(screen.getByLabelText(/pallet stack photos/i), files);
  await user.click(screen.getByRole('button', { name: /^analyze$/i }));
  await screen.findByTestId('results-panel');
  return { fetchMock, user };
}

/** jsdom has no layout: give every overlay image a rendered size of 640 x 480 (half size). */
function layoutImages(container: ParentNode = document) {
  container.querySelectorAll('[data-testid="results-panel"] img, img').forEach((img) => {
    Object.defineProperty(img, 'clientWidth', { value: 640, configurable: true });
    Object.defineProperty(img, 'clientHeight', { value: 480, configurable: true });
    fireEvent.load(img);
  });
}

describe('count-only model', () => {
  let urlSeq = 0;
  beforeEach(() => {
    localStorage.setItem('palletscan.language', 'en');
    vi.restoreAllMocks();
    urlSeq = 0;
    vi.spyOn(URL, 'createObjectURL').mockImplementation(() => `blob:photo-${++urlSeq}`);
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  });

  it('shows the count as the main result with neutral numbered boxes, no legend and one breakdown row', async () => {
    await analyzeWith([jpeg('a.jpg')], countOnlyResponse([photo(0, stack(1, 5))]));
    layoutImages();

    expect(screen.getByTestId('hero-total')).toHaveTextContent('5');
    expect(screen.getByTestId('count-hero')).toHaveTextContent(/pallets counted/i);
    expect(screen.getByTestId('total-count')).toHaveTextContent('5');

    const note = screen.getByTestId('count-only-note');
    expect(note).toHaveTextContent(
      'This model counts pallets only; type and grade are not determined. The price uses a flat per-pallet price for unsorted pallets.',
    );
    expect(note).toHaveAttribute('role', 'note');
    expect(screen.queryByTestId('mock-detector-banner')).not.toBeInTheDocument();

    // No grade legend and no type/grade text on the boxes.
    for (const grade of ['grade_1', 'grade_2', 'needs_repair', 'unknown']) {
      expect(screen.queryByTestId(`legend-${grade}`)).not.toBeInTheDocument();
    }
    expect(screen.queryByText('Grade 1')).not.toBeInTheDocument();

    // Detections arrive bottom-up; numbers run top-down: id 5 is the top pallet.
    const expected: Record<number, number> = { 5: 1, 4: 2, 3: 3, 2: 4, 1: 5 };
    for (const [id, n] of Object.entries(expected)) {
      const box = screen.getByTestId(`detection-box-${id}`);
      expect(box).toHaveAttribute('data-number', String(n));
      expect(box.style.borderColor).toBe(NEUTRAL_BORDER);
      expect(box).not.toHaveTextContent(/unknown|euro|standard|undefined/);
      expect(screen.getByTestId(`detection-number-${id}`)).toHaveTextContent(new RegExp(`^${n}\\b`));
    }
    // Boxes are still placed exactly (scaled by 0.5): id 5 is the top one.
    expect(screen.getByTestId('detection-box-5')).toHaveStyle({
      left: '200px',
      top: '25px',
      width: '150px',
      height: '16px',
    });

    const breakdown = screen.getByTestId('class-breakdown');
    expect(within(breakdown).getAllByTestId('breakdown-row')).toHaveLength(1);
    expect(within(breakdown).getByTestId('breakdown-row')).toHaveTextContent(
      /Unsorted pallets\s*5\s*2 300 KZT\s*11 500 KZT/,
    );
    expect(within(breakdown).queryByText(/^type$/i)).not.toBeInTheDocument();
    expect(within(breakdown).queryByText(/^grade$/i)).not.toBeInTheDocument();

    // Verdict and prices work as before.
    expect(screen.getByTestId('verdict-badge')).toHaveTextContent('Good deal');
    expect(screen.getByTestId('suggested-price')).toHaveTextContent('11 500 KZT');
    expect(screen.getByTestId('valuation-summary')).toHaveTextContent('Flat 2 300 KZT / pallet');
    expect(screen.getByTestId('results-panel')).not.toHaveTextContent('undefined');
  });

  it('keeps the mock banner and the quantity mismatch warning in count-only mode', async () => {
    const base = countOnlyResponse([photo(0, stack(1, 3))]);
    await analyzeWith(
      [jpeg('a.jpg')],
      {
        ...base,
        listing: { ...base.listing!, claimed_quantity: 20 },
        pricing: { ...base.pricing, quantity_mismatch: true, verdict: 'unknown', difference_pct: null },
        meta: { ...base.meta, detector: 'mock', model_version: 'mock' },
      },
    );
    expect(screen.getByTestId('mock-detector-banner')).toBeInTheDocument();
    expect(screen.getByTestId('quantity-mismatch-banner')).toHaveTextContent(
      'Listing claims 20 pallets, while 3 were detected in the photo.',
    );
    expect(screen.getByTestId('verdict-badge')).toHaveTextContent('Unknown');
    expect(screen.getByTestId('count-only-note')).toBeInTheDocument();
  });

  it('numbers labels per photo, hides them on tiny boxes and keeps the Labels toggle', async () => {
    const detections: Detection[] = [
      ...stack(1, 3),
      // 20 x 6 px on screen: too small for a number.
      { id: 9, box: { x1: 1000, y1: 900, x2: 1040, y2: 912 }, type: 'unknown', grade: 'unknown', confidence: 0.5 },
    ];
    const user = userEvent.setup();
    const { container } = render(
      <DetectionOverlay imageUrl="blob:test" imageInfo={{ width: 1280, height: 960 }} detections={detections} countOnly />,
      { wrapper: LanguageProvider },
    );
    layoutImages(container);

    expect(screen.getByTestId('detection-box-9')).toHaveAttribute('data-number', '4');
    expect(screen.queryByTestId('detection-number-9')).not.toBeInTheDocument();
    expect(screen.getByTestId('detection-number-3')).toHaveTextContent('1');
    // 150 px wide boxes have room for the confidence next to the number.
    expect(screen.getByTestId('detection-number-3')).toHaveTextContent('1 80%');

    await user.click(screen.getByLabelText(/labels/i));
    expect(screen.queryByTestId('detection-number-3')).not.toBeInTheDocument();

    // Hovering still shows the number of the box under the pointer.
    fireEvent.mouseEnter(screen.getByTestId('detection-box-2'));
    expect(screen.getByTestId('detection-number-2')).toHaveTextContent('2');
  });

  it('multi-photo lot: per-photo and total counts, numbering restarts per photo, reprice keeps count-only', async () => {
    const photos = [
      photo(0, stack(1, 4)),
      photo(1, stack(5, 3)),
      photo(2, stack(8, 4), { included: false, duplicate_of: 0 }),
    ];
    const { fetchMock, user } = await analyzeWith(
      [jpeg('a.jpg'), jpeg('b.jpg'), jpeg('a2.jpg')],
      countOnlyResponse(photos),
    );
    layoutImages();

    expect(screen.getByTestId('hero-total')).toHaveTextContent('7');
    const perPhoto = screen.getByTestId('per-photo-counts');
    expect(perPhoto).toHaveTextContent('Photo 1: 4');
    expect(perPhoto).toHaveTextContent('Photo 2: 3');
    expect(perPhoto).toHaveTextContent('Photo 3: 4 (excluded)');
    expect(screen.getByTestId('selected-photo-count')).toHaveTextContent('4');
    expect(screen.getByTestId('detection-box-4')).toHaveAttribute('data-number', '1');

    await user.click(screen.getByTestId('photo-thumb-1'));
    layoutImages();
    // Photo 2's own numbering: 1..3.
    expect(screen.getByTestId('detection-box-7')).toHaveAttribute('data-number', '1');
    expect(screen.getByTestId('detection-box-5')).toHaveAttribute('data-number', '3');

    await user.click(screen.getByTestId('photo-thumb-2'));
    expect(screen.getByTestId('duplicate-badge-2')).toHaveTextContent(/duplicate of photo 1/i);

    const repriced: RepriceResponse = {
      summary: unsortedSummary(11),
      pricing: {
        suggested_price: 11 * FLAT_PRICE,
        currency: 'KZT',
        price_per_pallet_avg: FLAT_PRICE,
        seller_price: 14000,
        difference_pct: null,
        verdict: 'unknown',
        quantity_mismatch: true,
        notes: ['Counts from 3 photos are summed.', NOTE],
      },
      explanation: 'Repriced: 11 pallets.',
    };
    fetchMock.mockResolvedValueOnce(json(repriced));
    await user.click(screen.getByTestId('include-toggle-2'));
    await waitFor(() => expect(screen.getByTestId('hero-total')).toHaveTextContent('11'));

    const [url, init] = fetchMock.mock.calls[1];
    expect(String(url)).toMatch(/\/api\/reprice$/);
    const body = JSON.parse(String((init as RequestInit).body)) as RepriceRequest;
    expect(body.photos.map((p) => p.included)).toEqual([true, true, true]);
    expect(
      body.photos.flatMap((p) => p.detections).every((d) => d.type === 'unknown' && d.grade === 'unknown'),
    ).toBe(true);

    expect(screen.getByTestId('per-photo-counts')).not.toHaveTextContent('excluded');
    expect(screen.getByTestId('count-only-note')).toBeInTheDocument();
    expect(within(screen.getByTestId('class-breakdown')).getByTestId('breakdown-row')).toHaveTextContent(
      /Unsorted pallets\s*11\s*2 300 KZT\s*25 300 KZT/,
    );
    expect(screen.getByTestId('explanation-text')).toHaveTextContent('Repriced: 11 pallets.');
    expect(screen.getByTestId('quantity-mismatch-banner')).toBeInTheDocument();
  });
});

describe('model mode inference', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:photo');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  });

  const classifiedDet: Detection = {
    id: 1,
    box: { x1: 0, y1: 0, x2: 10, y2: 10 },
    type: 'euro',
    grade: 'grade_1',
    confidence: 0.9,
  };

  it('uses meta.model_mode when known and infers it otherwise', () => {
    const unknownPhotos = [{ detections: stack(1, 2) }];
    expect(resolveModelMode({ model_mode: 'classified' }, unknownPhotos)).toBe('classified');
    expect(resolveModelMode({ model_mode: 'count_only' }, [{ detections: [classifiedDet] }])).toBe('count_only');
    // Absent (older backend) or an unrecognised value: inferred from the detections.
    expect(resolveModelMode({}, unknownPhotos)).toBe('count_only');
    expect(resolveModelMode({ model_mode: 'something_new' as ModelMode }, unknownPhotos)).toBe('count_only');
    expect(resolveModelMode({}, [{ detections: [...stack(1, 2), classifiedDet] }])).toBe('classified');
    expect(resolveModelMode({}, [{ detections: [] }])).toBe('classified');
    expect(resolveModelMode(undefined, [])).toBe('classified');
  });

  it('renders count-only when model_mode is absent and every detection is unknown/unknown', async () => {
    await analyzeWith([jpeg('a.jpg')], countOnlyResponse([photo(0, stack(1, 3))], null));
    expect(screen.getByTestId('hero-total')).toHaveTextContent('3');
    expect(screen.getByTestId('count-only-note')).toBeInTheDocument();
    expect(screen.getByTestId('detection-box-1')).toHaveAttribute('data-number', '3');
  });

  it('renders classified when model_mode is absent in an older single-photo response', async () => {
    const old = countOnlyResponse([photo(0, [classifiedDet])], null);
    delete old.photos;
    await analyzeWith([jpeg('a.jpg')], old);
    expect(screen.queryByTestId('count-hero')).not.toBeInTheDocument();
    expect(screen.getByTestId('legend-grade_1')).toBeInTheDocument();
  });
});

describe('classified mode with unknown values', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:photo');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  });

  it('shows unknown type/grade with the neutral colour and readable labels', async () => {
    const detections: Detection[] = [
      { id: 1, box: { x1: 100, y1: 100, x2: 500, y2: 400 }, type: 'euro', grade: 'grade_1', confidence: 0.9 },
      { id: 2, box: { x1: 600, y1: 100, x2: 1000, y2: 400 }, type: 'unknown', grade: 'grade_2', confidence: 0.7 },
      { id: 3, box: { x1: 100, y1: 500, x2: 500, y2: 800 }, type: 'standard', grade: 'unknown', confidence: 0.6 },
      { id: 4, box: { x1: 600, y1: 500, x2: 1000, y2: 800 }, type: 'unknown', grade: 'unknown', confidence: 0.5 },
    ];
    const response = countOnlyResponse([photo(0, detections)], 'classified', {
      summary: {
        total: 4,
        by_class: [
          { type: 'euro', grade: 'grade_1', count: 1, unit_price: 2500, subtotal: 2500 },
          { type: 'unknown', grade: 'grade_2', count: 1, unit_price: 2000, subtotal: 2000 },
          { type: 'standard', grade: 'unknown', count: 1, unit_price: 1800, subtotal: 1800 },
          { type: 'unknown', grade: 'unknown', count: 1, unit_price: 2300, subtotal: 2300 },
        ],
      },
    });
    await analyzeWith([jpeg('a.jpg')], response);
    layoutImages();

    expect(screen.queryByTestId('count-hero')).not.toBeInTheDocument();
    expect(screen.queryByTestId('count-only-note')).not.toBeInTheDocument();
    expect(screen.getByTestId('legend-grade_1')).toBeInTheDocument();
    expect(screen.getByTestId('legend-unknown')).toHaveTextContent('Unknown');

    expect(screen.getByTestId('detection-box-1').style.borderColor).not.toBe(NEUTRAL_BORDER);
    expect(screen.getByTestId('detection-box-1')).toHaveTextContent('euro');
    expect(screen.getByTestId('detection-box-2')).toHaveTextContent('unknown');
    expect(screen.getByTestId('detection-box-3').style.borderColor).toBe(NEUTRAL_BORDER);
    expect(screen.getByTestId('detection-box-3')).toHaveTextContent('standard');
    expect(screen.getByTestId('detection-box-4').style.borderColor).toBe(NEUTRAL_BORDER);
    expect(screen.getByTestId('detection-box-4')).not.toHaveAttribute('data-number');

    const rows = within(screen.getByTestId('class-breakdown')).getAllByTestId('breakdown-row');
    expect(rows).toHaveLength(4);
    expect(rows[1]).toHaveTextContent(/^Unknown\s*Grade 2/);
    expect(rows[2]).toHaveTextContent(/^Standard\s*Unknown/);
    expect(rows[3]).toHaveTextContent(/^Unsorted\s*Unknown/);
    expect(screen.getByText('Type')).toBeInTheDocument();
    expect(screen.getByTestId('results-panel')).not.toHaveTextContent('undefined');
  });

  it('does not crash on a grade or type value this client does not know', async () => {
    const odd = {
      id: 1,
      box: { x1: 100, y1: 100, x2: 500, y2: 400 },
      type: 'plastic',
      grade: 'grade_9',
      confidence: 0.9,
    } as unknown as Detection;
    const response = countOnlyResponse([photo(0, [odd])], 'classified', {
      summary: {
        total: 1,
        by_class: [{ type: 'plastic', grade: 'grade_9', count: 1, unit_price: 1, subtotal: 1 } as never],
      },
    });
    await analyzeWith([jpeg('a.jpg')], response);
    expect(screen.getByTestId('detection-box-1').style.borderColor).toBe(NEUTRAL_BORDER);
    expect(screen.getByTestId('breakdown-row')).toHaveTextContent(/^Unknown\s*Unknown/);
  });
});

describe('numberDetections', () => {
  it('numbers stack by stack from the left, top to bottom within a stack', () => {
    const box = (x1: number, y1: number) => ({ x1, y1, x2: x1 + 100, y2: y1 + 30 });
    const numbers = numberDetections([
      { id: 1, box: box(400, 60) }, // right stack, 2nd
      { id: 2, box: box(10, 90) }, // left stack, 3rd
      { id: 3, box: box(405, 30) }, // right stack, top (slightly shifted)
      { id: 4, box: box(12, 30) }, // left stack, top
      { id: 5, box: box(8, 60) }, // left stack, 2nd
    ]);
    expect([4, 5, 2, 3, 1].map((id) => numbers.get(id))).toEqual([1, 2, 3, 4, 5]);
    expect(numberDetections([]).size).toBe(0);
  });
});
