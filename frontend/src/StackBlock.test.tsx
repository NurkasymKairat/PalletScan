import { LanguageProvider } from './i18n';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';
import { resolveModelMode } from './api/client';
import { StackOverlay } from './components/StackOverlay';
import type {
  AnalyzeResponse,
  Box,
  Detection,
  PhotoResult,
  RepriceRequest,
  RepriceResponse,
  Stack,
} from './types/api';
import { methodText, numberStackBlocks, orderStacks, parseStackCount } from './utils/stacks';

const FLAT_PRICE = 2300;

const block = (id: number, box: Box): Detection => ({
  id,
  box,
  type: 'unknown',
  grade: 'unknown',
  confidence: 0.8,
});

/**
 * Pallets per layer, bottom up, of a stack of `n` nested pairs seen from the short face / a
 * corner: a single pallet at the bottom when `n` is odd, then pairs (two blocks side by side).
 */
function pairLayers(n: number): number[] {
  return [...(n % 2 ? [1] : []), ...Array<number>(Math.floor(n / 2)).fill(2)];
}

/**
 * One stack at x with `n` edge blocks seen from a corner (see pairLayers), listed TOP-DOWN and
 * right to left on purpose so the bottom-up numbering is really computed. The stack is n x 40 px
 * high, bottom at y = 900; blocks are 30 px wide, centred in their layer, a pair 36 px apart.
 */
function stackWithBlocks(stackId: number, firstBlockId: number, x: number, n: number, count = n) {
  const layers = pairLayers(n);
  const step = (n * 40) / layers.length;
  const boxes: Box[] = [];
  layers.forEach((seen, k) => {
    const cy = 900 - (k + 0.5) * step;
    for (let m = 0; m < seen; m += 1) {
      const bx = x + m * 36;
      boxes.push({ x1: bx, y1: cy - 0.225 * step, x2: bx + 30, y2: cy + 0.225 * step });
    }
  });
  const blocks: Detection[] = boxes.reverse().map((b, i) => block(firstBlockId + i, b));
  const stack: Stack = {
    id: stackId,
    box: { x1: x - 5, y1: 900 - n * 40 - 5, x2: x + 300, y2: 905 },
    confidence: 0.9,
    count,
    method: 'blocks',
    estimated: false,
    block_ids: blocks.map((b) => b.id),
    layers: layers.length,
  };
  return { stack, blocks };
}

function estimatedStack(id: number, x: number, method: 'height' | 'default'): Stack {
  return {
    id,
    box: { x1: x, y1: 600, x2: x + 100, y2: 800 },
    confidence: 0.7,
    count: 20,
    method,
    estimated: true,
    block_ids: [],
  };
}

/** Photo: two counted stacks (3 and 2 blocks), two far estimated stacks, one stray block. */
function rowPhoto(index = 0, base = 0): PhotoResult {
  const a = stackWithBlocks(base + 1, base * 100 + 1, 100, 3);
  const b = stackWithBlocks(base + 2, base * 100 + 10, 500, 2);
  const stray = block(base * 100 + 50, { x1: 1200, y1: 880, x2: 1230, y2: 905 });
  const stacks: Stack[] = [
    // Listed out of order on purpose: "Stack N" follows the position on the photo.
    estimatedStack(base + 4, 1050, 'default'),
    a.stack,
    estimatedStack(base + 3, 850, 'height'),
    b.stack,
    {
      id: base + 5,
      box: null,
      confidence: null,
      count: 0,
      method: 'default',
      estimated: false,
      block_ids: [stray.id],
      unassigned: true,
    },
  ];
  return {
    index,
    filename: `row${index + 1}.jpg`,
    image: { width: 1280, height: 960 },
    detections: [...a.blocks, ...b.blocks, stray],
    stacks,
    count: stacks.reduce((s, x) => s + x.count, 0),
    included: true,
    duplicate_of: null,
  };
}

function summaryFor(total: number) {
  return {
    total,
    by_class: total
      ? [{ type: 'unknown' as const, grade: 'unknown' as const, count: total, unit_price: FLAT_PRICE, subtotal: total * FLAT_PRICE }]
      : [],
  };
}

function pricingFor(total: number, notes: string[] = []) {
  return {
    suggested_price: total * FLAT_PRICE,
    currency: 'KZT',
    price_per_pallet_avg: FLAT_PRICE,
    seller_price: null,
    difference_pct: null,
    verdict: 'unknown' as const,
    quantity_mismatch: false,
    notes,
  };
}

function stackResponse(photos: PhotoResult[], withMode = true): AnalyzeResponse {
  const total = photos.filter((p) => p.included).reduce((s, p) => s + p.count, 0);
  return {
    image: photos[0].image,
    detections: photos[0].detections,
    photos,
    summary: summaryFor(total),
    listing: null,
    pricing: pricingFor(total, ['Stacks 3 and 4 of photo 1 are estimated.']),
    explanation: `Counted ${total} pallets.`,
    meta: {
      model_version: 'stack-v1',
      detector: 'yolo',
      llm_provider: 'none',
      ...(withMode ? { model_mode: 'stack_block' as const } : {}),
    },
  };
}

function repriced(counts: Record<number, number>): RepriceResponse {
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  return {
    summary: summaryFor(total),
    pricing: pricingFor(total),
    explanation: `Repriced: ${total} pallets.`,
    photos: Object.entries(counts).map(([index, count]) => ({ index: Number(index), count })),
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

/** jsdom has no layout: render every image at half size (640 x 480). */
function layoutImages() {
  document.querySelectorAll('img').forEach((img) => {
    Object.defineProperty(img, 'clientWidth', { value: 640, configurable: true });
    Object.defineProperty(img, 'clientHeight', { value: 480, configurable: true });
    fireEvent.load(img);
  });
}

const sentBody = (fetchMock: { mock: { calls: unknown[][] } }, call: number) =>
  JSON.parse(String((fetchMock.mock.calls[call][1] as RequestInit).body)) as RepriceRequest;

describe('stack_block mode', () => {
  let urlSeq = 0;
  beforeEach(() => {
    localStorage.setItem('palletscan.language', 'en');
    vi.restoreAllMocks();
    urlSeq = 0;
    vi.spyOn(URL, 'createObjectURL').mockImplementation(() => `blob:photo-${++urlSeq}`);
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  });

  it('draws stacks with chips, estimated stacks dashed with ≈, blocks numbered bottom-up and unassigned blocks grey', async () => {
    await analyzeWith([jpeg('row.jpg')], stackResponse([rowPhoto()]));
    layoutImages();

    // Hero: total, breakdown and the calm estimated note.
    expect(screen.getByTestId('hero-total')).toHaveTextContent('45');
    expect(screen.getByTestId('stack-breakdown')).toHaveTextContent('4 stacks · 2 counted, 2 estimated');
    expect(screen.getByTestId('estimated-note')).toHaveTextContent(
      /2 stacks were too small in the photo to count block by block.*estimated.*correct them/,
    );
    expect(screen.getByTestId('count-only-note')).toHaveTextContent(/corner blocks on its edge/);
    // 1280 px on the long side: below 1500, so the small-photo warning is shown
    expect(screen.getByTestId('small-photo-note')).toHaveTextContent(/original/);
    expect(screen.getByTestId('total-count')).toHaveTextContent('45');
    expect(within(screen.getByTestId('class-breakdown')).getByTestId('breakdown-row')).toHaveTextContent(
      /Unsorted pallets\s*45/,
    );

    // Stacks numbered left to right; chips always shown.
    expect(screen.getByTestId('stack-chip-1')).toHaveTextContent('Stack 1 · 3');
    expect(screen.getByTestId('stack-chip-2')).toHaveTextContent('Stack 2 · 2');
    expect(screen.getByTestId('stack-chip-3')).toHaveTextContent('· ≈20');
    expect(screen.getByTestId('stack-chip-4')).toHaveTextContent('· ≈20');
    const counted = screen.getByTestId('stack-box-1');
    const estimated = screen.getByTestId('stack-box-3');
    expect(counted).toHaveAttribute('data-estimated', 'false');
    expect(counted.style.borderStyle).toBe('solid');
    expect(estimated).toHaveAttribute('data-estimated', 'true');
    expect(estimated.style.borderStyle).toBe('dashed');
    expect(estimated.style.borderColor).toBe('rgb(251, 191, 36)');
    expect(screen.getByTestId('legend-estimated')).toBeInTheDocument();
    // Placed exactly at half scale.
    expect(counted).toHaveStyle({ left: '47.5px', top: '387.5px', width: '152.5px', height: '65px' });

    // Blocks arrive top-down; numbers run bottom-up within each stack (bottom = 1).
    expect(screen.getByTestId('block-marker-3')).toHaveAttribute('data-number', '1');
    expect(screen.getByTestId('block-marker-2')).toHaveAttribute('data-number', '2');
    expect(screen.getByTestId('block-marker-1')).toHaveAttribute('data-number', '3');
    expect(screen.getByTestId('block-number-1')).toHaveTextContent('3');
    expect(screen.getByTestId('block-marker-11')).toHaveAttribute('data-number', '1');
    expect(screen.getByTestId('block-marker-1')).toHaveAttribute('data-stack', '1');

    // The stray block: grey, unnumbered, with a note and its own row.
    const stray = screen.getByTestId('block-marker-50');
    expect(stray).toHaveAttribute('data-stack', 'unassigned');
    expect(stray).not.toHaveAttribute('data-number');
    expect(stray.style.borderStyle).toBe('dashed');
    expect(screen.queryByTestId('block-number-50')).not.toBeInTheDocument();
    expect(screen.getByTestId('unassigned-note')).toHaveTextContent(
      '1 block was found outside any stack box (grey, dashed on the photo). It is not counted',
    );

    // Per-stack list with the method of each count.
    const rows = within(screen.getByTestId('stack-list')).getAllByRole('listitem');
    expect(rows.map((r) => r.getAttribute('data-testid'))).toEqual([
      'stack-row-1',
      'stack-row-2',
      'stack-row-3',
      'stack-row-4',
      'stack-row-5',
    ]);
    expect(rows[0]).toHaveTextContent('Stack 1 – 3 (counted by blocks)');
    expect(rows[2]).toHaveTextContent('Stack 3 – ≈20 (estimated from height)');
    expect(rows[3]).toHaveTextContent('Stack 4 – ≈20 (default full stack)');
    expect(rows[4]).toHaveTextContent('Outside any stack – 0 (1 block)');
    expect(screen.queryByTestId(/^stack-reset-/)).not.toBeInTheDocument();
    expect(screen.queryByTestId(/^detection-box-/)).not.toBeInTheDocument();
    expect(screen.getByTestId('results-panel')).not.toHaveTextContent('undefined');
  });

  it('a manual correction re-prices with method "manual", updates totals and can be reset', async () => {
    const response = stackResponse([rowPhoto()]);
    const { fetchMock, user } = await analyzeWith([jpeg('row.jpg')], response);

    let resolve!: (r: Response) => void;
    fetchMock.mockImplementationOnce(() => new Promise<Response>((r) => (resolve = r)));

    const input = screen.getByLabelText('Pallets in stack 3');
    await user.clear(input);
    await user.type(input, '18');

    // Optimistic: the row shows the new number at once; totals wait for the server.
    expect(screen.getByTestId('stack-row-3')).toHaveTextContent('Stack 3 – 18 (set by you)');
    expect(screen.getByTestId('stack-chip-3')).toHaveTextContent('18');
    expect(screen.getByTestId('stack-chip-3')).not.toHaveTextContent('≈');
    expect(screen.getByTestId('stack-box-3')).toHaveAttribute('data-estimated', 'false');
    expect(screen.getByTestId('reprice-pending')).toBeInTheDocument();
    expect(screen.getByTestId('valuation-summary')).toHaveAttribute('aria-busy', 'true');
    expect(screen.getByTestId('hero-total')).toHaveTextContent('45');

    // Debounced: one request for the whole edit.
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    const [url] = fetchMock.mock.calls[1];
    expect(String(url)).toMatch(/\/api\/reprice$/);
    const body = sentBody(fetchMock, 1);
    const sent = body.photos[0].stacks!;
    expect(sent.find((s) => s.id === 3)).toMatchObject({ count: 18, method: 'manual', estimated: false });
    // Everything else is sent back as received.
    for (const s of response.photos![0].stacks!.filter((s) => s.id !== 3)) {
      expect(sent.find((x) => x.id === s.id)).toEqual(s);
    }
    expect(body.photos[0].detections).toEqual(response.photos![0].detections);

    resolve(json(repriced({ 0: 43 })));
    await waitFor(() => expect(screen.queryByTestId('reprice-pending')).not.toBeInTheDocument());
    expect(screen.getByTestId('hero-total')).toHaveTextContent('43');
    expect(screen.getByTestId('suggested-price')).toHaveTextContent('98 900 KZT');
    expect(screen.getByTestId('stack-breakdown')).toHaveTextContent('4 stacks · 2 counted, 1 estimated, 1 set by you');
    expect(screen.getByTestId('explanation-text')).toHaveTextContent('Repriced: 43 pallets.');

    // Reset restores the server's count and method and re-prices.
    fetchMock.mockResolvedValueOnce(json(repriced({ 0: 45 })));
    await user.click(screen.getByRole('button', { name: 'Reset stack 3 to ≈20 (estimated from height)' }));
    expect(screen.getByLabelText('Pallets in stack 3')).toHaveValue(20);
    expect(screen.getByTestId('stack-row-3')).toHaveTextContent('Stack 3 – ≈20 (estimated from height)');
    await waitFor(() => expect(screen.getByTestId('hero-total')).toHaveTextContent('45'));
    expect(sentBody(fetchMock, 2).photos[0].stacks!.find((s) => s.id === 3)).toEqual(
      response.photos![0].stacks!.find((s) => s.id === 3),
    );
    expect(screen.queryByTestId('stack-reset-3')).not.toBeInTheDocument();
    expect(screen.getByTestId('estimated-note')).toBeInTheDocument();
  });

  it('a stack the model did not find can be added by hand, re-priced and removed again', async () => {
    const response = stackResponse([rowPhoto()]);
    const before = response.photos![0].stacks!;
    const newId = Math.max(...before.map((s) => s.id)) + 1;
    const biggest = Math.max(...before.filter((s) => !s.unassigned).map((s) => s.count));
    const { fetchMock, user } = await analyzeWith([jpeg('row.jpg')], response);
    fetchMock.mockResolvedValue(json(repriced({ 0: 45 + biggest })));

    await user.click(screen.getByTestId('stack-add'));
    const row = screen.getByTestId(`stack-row-${newId}`);
    expect(row).toHaveTextContent(`– ${biggest} (added by you)`);
    expect(screen.queryByTestId(`stack-box-${newId}`)).not.toBeInTheDocument();

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    const sent = sentBody(fetchMock, 1).photos[0].stacks!;
    expect(sent).toHaveLength(before.length + 1);
    expect(sent.find((s) => s.id === newId)).toMatchObject({ count: biggest, method: 'manual', block_ids: [] });
    await waitFor(() => expect(screen.getByTestId('hero-total')).toHaveTextContent(String(45 + biggest)));

    // Only added stacks can be removed.
    expect(screen.queryByTestId('stack-remove-3')).not.toBeInTheDocument();
    fetchMock.mockResolvedValue(json(repriced({ 0: 45 })));
    await user.click(screen.getByTestId(`stack-remove-${newId}`));
    expect(screen.queryByTestId(`stack-row-${newId}`)).not.toBeInTheDocument();
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));
    expect(sentBody(fetchMock, 2).photos[0].stacks).toHaveLength(before.length);
  });

  it('stepper clicks are combined into one request; the stepper and input are keyboard accessible', async () => {
    const { fetchMock, user } = await analyzeWith([jpeg('row.jpg')], stackResponse([rowPhoto()]));
    fetchMock.mockResolvedValue(json(repriced({ 0: 48 })));

    const inc = screen.getByRole('button', { name: 'Increase stack 1' });
    await user.click(inc);
    await user.click(inc);
    inc.focus();
    await user.keyboard('{Enter}');
    expect(screen.getByLabelText('Pallets in stack 1')).toHaveValue(6);

    await waitFor(() => expect(screen.getByTestId('hero-total')).toHaveTextContent('48'));
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(sentBody(fetchMock, 1).photos[0].stacks!.find((s) => s.id === 1)).toMatchObject({
      count: 6,
      method: 'manual',
    });

    // Out-of-range typing is not sent and is reverted on blur.
    const input = screen.getByLabelText('Pallets in stack 2');
    await user.clear(input);
    await user.type(input, '501');
    expect(input).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByText('Enter a whole number from 0 to 500.')).toBeInTheDocument();
    await user.tab();
    // "50" was a valid intermediate value and was applied; "501" was not.
    expect(input).toHaveValue(50);
    expect(parseStackCount('501')).toBeNull();
    expect(parseStackCount('0')).toBe(0);
    expect(parseStackCount('2.5')).toBeNull();
  });

  it('reverts the stack and shows the error when /api/reprice fails', async () => {
    const { fetchMock, user } = await analyzeWith([jpeg('row.jpg')], stackResponse([rowPhoto()]));
    fetchMock.mockResolvedValueOnce(json({ detail: 'Pricing is unavailable' }, 503));

    await user.click(screen.getByRole('button', { name: 'Decrease stack 2' }));
    expect(screen.getByLabelText('Pallets in stack 2')).toHaveValue(1);

    expect(await screen.findByTestId('reprice-error')).toHaveTextContent(
      'Could not update the valuation: Pricing is unavailable',
    );
    expect(screen.getByLabelText('Pallets in stack 2')).toHaveValue(2);
    expect(screen.getByTestId('stack-row-2')).toHaveTextContent('Stack 2 – 2 (counted by blocks)');
    expect(screen.getByTestId('hero-total')).toHaveTextContent('45');
    expect(screen.queryByTestId('reprice-pending')).not.toBeInTheDocument();
  });

  it('multi-photo: corrections survive switching a photo off and on, and photo counts follow the server', async () => {
    const photos = [rowPhoto(0, 0), rowPhoto(1, 10)];
    const { fetchMock, user } = await analyzeWith([jpeg('a.jpg'), jpeg('b.jpg')], stackResponse(photos));
    expect(screen.getByTestId('hero-total')).toHaveTextContent('90');
    expect(screen.getByTestId('stack-breakdown')).toHaveTextContent('8 stacks · 4 counted, 4 estimated');

    fetchMock.mockResolvedValueOnce(json(repriced({ 0: 35, 1: 45 })));
    const input = screen.getByLabelText('Pallets in stack 4');
    await user.clear(input);
    await user.type(input, '10');
    await waitFor(() => expect(screen.getByTestId('hero-total')).toHaveTextContent('80'));
    expect(screen.getByTestId('per-photo-counts')).toHaveTextContent('Photo 1: 35');
    expect(screen.getByTestId('photo-thumb-0')).toHaveTextContent('35');

    // Switch photo 1 off: its correction is kept and sent along.
    fetchMock.mockResolvedValueOnce(json(repriced({ 1: 45 })));
    await user.click(screen.getByTestId('include-toggle-0'));
    await waitFor(() => expect(screen.getByTestId('hero-total')).toHaveTextContent('45'));
    let body = sentBody(fetchMock, 2);
    expect(body.photos[0]).toMatchObject({ index: 0, included: false });
    expect(body.photos[0].stacks!.find((s) => s.id === 4)).toMatchObject({ count: 10, method: 'manual' });
    expect(body.photos[1].stacks).toEqual(photos[1].stacks);
    expect(screen.getByTestId('stack-breakdown')).toHaveTextContent('4 stacks · 2 counted, 2 estimated');
    expect(screen.getByLabelText('Pallets in stack 4')).toHaveValue(10);

    fetchMock.mockResolvedValueOnce(json(repriced({ 0: 35, 1: 45 })));
    await user.click(screen.getByTestId('include-toggle-0'));
    await waitFor(() => expect(screen.getByTestId('hero-total')).toHaveTextContent('80'));
    body = sentBody(fetchMock, 3);
    expect(body.photos[0].stacks!.find((s) => s.id === 4)).toMatchObject({ count: 10, method: 'manual' });
    expect(screen.getByTestId('stack-row-4')).toHaveTextContent('Stack 4 – 10 (set by you)');

    // Photo 2 has its own stacks and numbering.
    await user.click(screen.getByTestId('photo-thumb-1'));
    expect(screen.getByTestId('stack-chip-11')).toHaveTextContent('Stack 1 · 3');
    expect(screen.getByLabelText('Pallets in stack 4')).toHaveValue(20);
  });

  it('hovering a list row highlights its stack, and hovering a stack highlights its row', async () => {
    const { user } = await analyzeWith([jpeg('row.jpg')], stackResponse([rowPhoto()]));
    layoutImages();
    await user.hover(screen.getByTestId('stack-row-2'));
    expect(screen.getByTestId('stack-box-2').style.borderWidth).toBe('3px');
    expect(screen.getByTestId('stack-box-1').style.opacity).toBe('0.55');
    expect(screen.getByTestId('stack-row-2')).toHaveAttribute('data-active', 'true');
    await user.unhover(screen.getByTestId('stack-row-2'));
    expect(screen.getByTestId('stack-box-2').style.borderWidth).toBe('2px');

    fireEvent.mouseEnter(screen.getByTestId('stack-box-3'));
    expect(screen.getByTestId('stack-row-3')).toHaveAttribute('data-active', 'true');
    // Keyboard focus in a row highlights too.
    act(() => screen.getByLabelText('Pallets in stack 1').focus());
    expect(screen.getByTestId('stack-box-1').style.borderWidth).toBe('3px');
  });

  it('Labels toggles block numbers but not stack chips; tiny blocks show every 5th number', async () => {
    // A stack of 20 seen from a corner: single + 9 pairs + single (11 layers), blocks bottom up
    // and left to right; 20 x 20 image px -> 5 px on screen at 0.25 scale.
    const step = 1780 / 11;
    const blocks = [1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1]
      .flatMap((seen, k) => Array.from({ length: seen }, (_, m) => ({ k, m })))
      .map(({ k, m }, i) => {
        const cy = 1930 - (k + 0.5) * step;
        return block(i + 1, { x1: 100 + m * 24, y1: cy - 10, x2: 120 + m * 24, y2: cy + 10 });
      });
    const stacks: Stack[] = [
      {
        id: 1,
        box: { x1: 90, y1: 150, x2: 600, y2: 1930 },
        confidence: 0.9,
        count: 20,
        method: 'blocks',
        estimated: false,
        block_ids: blocks.map((b) => b.id),
      },
    ];
    const user = userEvent.setup();
    render(
      <StackOverlay
        imageUrl="blob:test"
        imageInfo={{ width: 2560, height: 1920 }}
        detections={blocks}
        stacks={orderStacks(stacks)}
        activeStackId={null}
        onActiveStackChange={() => {}}
      />,
      { wrapper: LanguageProvider },
    );
    layoutImages();
    const shown = () => screen.queryAllByTestId(/^block-number-/).map((el) => el.textContent);
    expect(shown().sort()).toEqual(['10', '15', '20', '5']);
    expect(screen.getByTestId('block-marker-1')).toHaveAttribute('data-number', '1');

    await user.click(screen.getByLabelText(/labels/i));
    expect(shown()).toEqual([]);
    expect(screen.getByTestId('stack-chip-1')).toHaveTextContent('Stack 1 · 20');

    // Hover still shows the number of the block under the pointer.
    fireEvent.mouseEnter(screen.getByTestId('block-marker-3'));
    expect(screen.getByTestId('block-number-3')).toHaveTextContent('3');
  });

  it('a stack counted from the long side (method pairs): counted, not estimated, layers shown', async () => {
    // Long face of a truck stack of 25: one block per layer, 13 layers -> 2 x 13 - 1.
    const blocks = Array.from({ length: 13 }, (_, k) =>
      block(k + 1, { x1: 100, y1: 860 - k * 60, x2: 130, y2: 887 - k * 60 }),
    );
    const longSide: Stack = {
      id: 1,
      box: { x1: 95, y1: 115, x2: 600, y2: 905 },
      confidence: 0.9,
      count: 25,
      method: 'pairs',
      estimated: false,
      block_ids: blocks.map((b) => b.id),
      layers: 13,
    };
    const photo: PhotoResult = {
      index: 0,
      filename: 'truck.jpg',
      image: { width: 1280, height: 960 },
      // Two blocks of the other edge of the stack: found, but only one edge is counted.
      detections: [...blocks, block(20, { x1: 560, y1: 860, x2: 590, y2: 887 }), block(21, { x1: 560, y1: 800, x2: 590, y2: 827 })],
      stacks: [longSide],
      count: 25,
      included: true,
      duplicate_of: null,
    };
    await analyzeWith([jpeg('truck.jpg')], stackResponse([photo]));
    layoutImages();
    const box = screen.getByTestId('stack-box-1');
    expect(box).toHaveAttribute('data-method', 'pairs');
    expect(box).toHaveAttribute('data-estimated', 'false');
    expect(box.style.borderStyle).toBe('solid');
    expect(box).toHaveAttribute('title', 'Stack 1 · 25 (counted from the long side, ±1)');
    expect(screen.getByTestId('stack-chip-1')).toHaveTextContent('Stack 1 · 25');
    expect(screen.getByTestId('stack-chip-1')).not.toHaveTextContent('≈');
    expect(screen.getByTestId('stack-row-1')).toHaveTextContent(
      'Stack 1 – 25 (counted from the long side: 13 layers × 2 − 1, ±1)',
    );
    expect(screen.getByTestId('stack-breakdown')).toHaveTextContent('1 stack · 1 counted');
    expect(screen.getByTestId('block-marker-13')).toHaveAttribute('data-number', '13');
    expect(screen.getByText(/each number is a layer of two pallets/)).toBeInTheDocument();
    expect(screen.getByTestId('block-marker-20')).toHaveAttribute(
      'title',
      'Block not counted (another edge of a stack, or a stray block)',
    );
    expect(screen.getByTestId('uncounted-note')).toHaveTextContent(
      '2 blocks are not counted (grey on the photo): only one edge of each stack is counted',
    );
    expect(screen.queryByTestId('unassigned-note')).not.toBeInTheDocument();
  });

  it('utility: method texts', () => {
    expect(methodText('blocks')).toBe('counted by blocks');
    expect(methodText('pairs')).toBe('counted from the long side, ±1');
    expect(methodText('pairs', 11)).toBe('counted from the long side: 11 layers × 2 − 1, ±1');
    expect(methodText('height')).toBe('estimated from height');
  });

  it('infers stack_block when model_mode is absent and a photo has stacks', async () => {
    expect(resolveModelMode({}, [{ detections: [], stacks: rowPhoto().stacks }])).toBe('stack_block');
    expect(resolveModelMode({}, [{ detections: [], stacks: [] }])).toBe('classified');
    expect(resolveModelMode({ model_mode: 'stack_block' }, [{ detections: [] }])).toBe('stack_block');
    expect(resolveModelMode({ model_mode: 'count_only' }, [{ detections: [], stacks: rowPhoto().stacks }])).toBe(
      'count_only',
    );

    await analyzeWith([jpeg('row.jpg')], stackResponse([rowPhoto()], false));
    expect(screen.getByTestId('stack-list')).toBeInTheDocument();
    expect(screen.getByTestId('stack-breakdown')).toBeInTheDocument();
  });

  it('utility: bottom-up numbering skips unknown ids and orders stacks left to right', () => {
    const { stack, blocks } = stackWithBlocks(7, 1, 100, 4);
    const numbers = numberStackBlocks([...stack.block_ids, 999], blocks);
    expect([...numbers.entries()]).toEqual([
      [4, 1],
      [3, 2],
      [2, 3],
      [1, 4],
    ]);
    expect(orderStacks(rowPhoto().stacks).map((s) => [s.stack.id, s.number])).toEqual([
      [1, 1],
      [2, 2],
      [3, 3],
      [4, 4],
      [5, 0],
    ]);
  });
});

describe('vehicle estimate', () => {
  it('multiplies the visible row by the rows in depth', async () => {
    const { VehicleEstimate, visibleRow } = await import('./components/VehicleEstimate');
    const stack = (id: number, count: number, method: string, box = true) => ({
      id, count, method, estimated: false, block_ids: [], confidence: 0.9,
      box: box ? { x1: 0, y1: 0, x2: 10, y2: 10 } : null,
    });
    const photos = [{
      index: 0, filename: 'a.jpg', image: { width: 10, height: 10 }, detections: [], count: 75, included: true,
      duplicate_of: null, stacks: [stack(1, 25, 'blocks'), stack(2, 25, 'pairs'), stack(3, 25, 'manual', false)],
    }] as never;
    expect(visibleRow(photos)).toEqual({ face: 25, side: 25 });
    render(<LanguageProvider><VehicleEstimate photos={photos} unitPrice={2000} currency="KZT" /></LanguageProvider>);
    expect(screen.queryByTestId('vehicle-total')).toBeNull();
    fireEvent.click(screen.getByTestId('vehicle-truck'));
    expect(screen.getByTestId('vehicle-total').textContent).toContain('700');   // 25 x 11 + 25 x 17
    fireEvent.change(screen.getByTestId('vehicle-rows-side'), { target: { value: '10' } });
    expect(screen.getByTestId('vehicle-total').textContent).toContain('525');
    fireEvent.click(screen.getByTestId('vehicle-truck5'));
    expect(screen.getByTestId('vehicle-total').textContent).toContain('300');   // 25 x 5 + 25 x 7
    fireEvent.click(screen.getByTestId('vehicle-truck7'));
    expect(screen.getByTestId('vehicle-total').textContent).toContain('375');   // 25 x 6 + 25 x 9
    expect(screen.getByTestId('vehicle-usual').textContent).toContain('300');
    expect(screen.getByTestId('vehicle-usual').className).toContain('amber');   // 375 is over 320 + 10 %
    fireEvent.click(screen.getByTestId('vehicle-van'));
    expect(screen.getByTestId('vehicle-total').textContent).toContain('125');   // 25 x 2 + 25 x 3
  });
});

describe('stack cut off by the photo', () => {
  it('is flagged only when its box reaches the bottom edge', async () => {
    const { isCutByBottom } = await import('./components/StackList');
    const stack = (y2: number, extra = {}) => ({
      id: 1, count: 11, method: 'blocks', estimated: false, block_ids: [], confidence: 0.9,
      box: { x1: 0, y1: 0, x2: 10, y2 }, ...extra,
    }) as never;
    expect(isCutByBottom(stack(5712), 5712)).toBe(true);
    expect(isCutByBottom(stack(5670), 5712)).toBe(true);    // within 1 % of the height
    expect(isCutByBottom(stack(5200), 5712)).toBe(false);
    expect(isCutByBottom(stack(5712), undefined)).toBe(false);
    expect(isCutByBottom({ id: 2, count: 3, method: 'manual', estimated: false, block_ids: [], confidence: null, box: null } as never, 5712)).toBe(false);
  });
});
