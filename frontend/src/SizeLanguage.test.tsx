import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';
import type { AnalyzeResponse, PhotoResult, RepriceRequest, RepriceResponse, TextLanguage } from './types/api';

const SIZES = [
  { size: '1200x800', price: 2000 },
  { size: '1200x1000', price: 2300 },
];

const photo: PhotoResult = {
  index: 0,
  filename: 'row.jpg',
  image: { width: 1280, height: 960 },
  detections: [],
  stacks: [
    { id: 1, box: { x1: 100, y1: 100, x2: 400, y2: 900 }, confidence: 0.9, count: 20, method: 'default',
      estimated: true, block_ids: [] },
    { id: 2, box: { x1: 500, y1: 100, x2: 800, y2: 900 }, confidence: 0.9, count: 20, method: 'default',
      estimated: true, block_ids: [] },
  ],
  count: 40,
  included: true,
  duplicate_of: null,
};

function priced(size: string, lang: TextLanguage): RepriceResponse {
  const unit = SIZES.find((s) => s.size === size)!.price;
  const ru = lang === 'ru';
  return {
    summary: { total: 40, by_class: [{ type: 'unknown', grade: 'unknown', count: 40, unit_price: unit, subtotal: 40 * unit }] },
    pricing: {
      suggested_price: 40 * unit,
      currency: 'KZT',
      price_per_pallet_avg: unit,
      seller_price: 90000,
      difference_pct: Math.round(((90000 - 40 * unit) / (40 * unit)) * 1000) / 10,
      verdict: unit === 2000 ? 'fair' : 'good_deal',
      quantity_mismatch: false,
      pallet_size: size,
      notes: [ru ? `Цена рассчитана для паллет ${size}.` : `The price assumes ${size} pallets.`],
    },
    explanation: ru ? `Объяснение ${size}` : `Explanation ${size}`,
    photos: [{ index: 0, count: 40 }],
  };
}

function analyzed(lang: TextLanguage, size = '1200x800'): AnalyzeResponse {
  const p = priced(size, lang);
  return {
    image: photo.image,
    detections: [],
    photos: [photo],
    summary: p.summary,
    listing: { claimed_quantity: 40, city: 'Almaty', seller_price: 90000, currency: 'KZT' },
    pricing: p.pricing,
    explanation: p.explanation,
    meta: { model_version: 'stack-v1', detector: 'yolo', llm_provider: 'none', model_mode: 'stack_block' },
    pallet_sizes: SIZES,
  };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const sent = (fetchMock: { mock: { calls: unknown[][] } }, call: number) =>
  JSON.parse(String((fetchMock.mock.calls[call][1] as RequestInit).body)) as RepriceRequest;

async function analyze(lang: TextLanguage) {
  localStorage.setItem('palletscan.language', lang);
  const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(json(analyzed(lang)));
  const user = userEvent.setup();
  render(<App />);
  await user.upload(screen.getByLabelText(lang === 'ru' ? /фото стопок паллет/i : /pallet stack photos/i),
    new File(['img'], 'row.jpg', { type: 'image/jpeg' }));
  await user.click(screen.getByRole('button', { name: lang === 'ru' ? /^анализ$/i : /^analyze$/i }));
  await screen.findByTestId('results-panel');
  return { fetchMock, user };
}

describe('pallet size and text language', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:photo');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  });

  it('sends the interface language with the analysis and shows the sizes with 120×80 chosen', async () => {
    const { fetchMock } = await analyze('ru');
    const form = (fetchMock.mock.calls[0][1] as RequestInit).body as FormData;
    expect(form.get('lang')).toBe('ru');
    expect(form.get('pallet_size')).toBeNull();

    const sizes = screen.getByTestId('pallet-size');
    expect(within(sizes).getByText('Размер паллет, см')).toBeInTheDocument();
    expect(screen.getByTestId('pallet-size-1200x800')).toHaveAttribute('aria-checked', 'true');
    expect(screen.getByTestId('pallet-size-1200x800')).toHaveTextContent('120×80');
    expect(screen.getByTestId('pallet-size-1200x1000')).toHaveAttribute('aria-checked', 'false');
    expect(screen.getByTestId('pallet-size-price-1200x1000')).toHaveTextContent('2 300 KZT за паллету');
    expect(screen.getByTestId('suggested-price')).toHaveTextContent('80 000 KZT');
    expect(screen.getByText('Алматы')).toBeInTheDocument();
  });

  it('choosing 120×100 re-prices the lot: price, table, verdict, notes and the vehicle estimate', async () => {
    const { fetchMock, user } = await analyze('ru');
    await user.click(screen.getByTestId('vehicle-truck'));
    expect(screen.getByTestId('vehicle-price')).toHaveTextContent(`${(40 * 11 * 2000).toLocaleString('en-US').replace(/,/g, ' ')} KZT`);

    let resolve!: (r: Response) => void;
    fetchMock.mockImplementationOnce(() => new Promise<Response>((r) => (resolve = r)));
    await user.click(screen.getByTestId('pallet-size-1200x1000'));
    // The choice shows at once; the values wait for the server.
    expect(screen.getByTestId('pallet-size-1200x1000')).toHaveAttribute('aria-checked', 'true');
    expect(screen.getByTestId('valuation-summary')).toHaveAttribute('aria-busy', 'true');
    expect(String(fetchMock.mock.calls[1][0])).toMatch(/\/api\/reprice$/);
    expect(sent(fetchMock, 1)).toMatchObject({ pallet_size: '1200x1000', lang: 'ru' });
    expect(sent(fetchMock, 1).photos[0].stacks).toHaveLength(2);

    resolve(json(priced('1200x1000', 'ru')));
    await waitFor(() => expect(screen.getByTestId('suggested-price')).toHaveTextContent('92 000 KZT'));
    expect(screen.getByTestId('breakdown-row')).toHaveTextContent(/40\s*2 300 KZT\s*92 000 KZT/);
    expect(screen.getByTestId('verdict-badge')).toHaveTextContent('Выгодно');
    expect(screen.getByTestId('explanation-text')).toHaveTextContent('Объяснение 1200x1000');
    expect(screen.getByTestId('pricing-notes')).toHaveTextContent('Цена рассчитана для паллет 1200x1000.');
    expect(screen.getByTestId('vehicle-price')).toHaveTextContent(`${(40 * 11 * 2300).toLocaleString('en-US').replace(/,/g, ' ')} KZT`);

    // Back to 120×80.
    fetchMock.mockResolvedValueOnce(json(priced('1200x800', 'ru')));
    await user.click(screen.getByTestId('pallet-size-1200x800'));
    await waitFor(() => expect(screen.getByTestId('suggested-price')).toHaveTextContent('80 000 KZT'));
    expect(sent(fetchMock, 2).pallet_size).toBe('1200x800');
  });

  it('a failed size update keeps the previous size and shows the error', async () => {
    const { fetchMock, user } = await analyze('en');
    fetchMock.mockResolvedValueOnce(json({ detail: "unknown pallet_size '1200x1000'" }, 422));
    await user.click(screen.getByTestId('pallet-size-1200x1000'));
    expect(await screen.findByTestId('reprice-error')).toHaveTextContent("unknown pallet_size '1200x1000'");
    expect(screen.getByTestId('pallet-size-1200x800')).toHaveAttribute('aria-checked', 'true');
    expect(screen.getByTestId('suggested-price')).toHaveTextContent('80 000 KZT');
  });

  it('switching the language fetches the explanation and notes again in that language', async () => {
    const { fetchMock, user } = await analyze('ru');
    expect(screen.getByTestId('explanation-text')).toHaveTextContent('Объяснение 1200x800');

    fetchMock.mockResolvedValueOnce(json(priced('1200x800', 'en')));
    await user.click(screen.getByRole('button', { name: 'EN' }));
    await waitFor(() => expect(screen.getByTestId('explanation-text')).toHaveTextContent('Explanation 1200x800'));
    expect(screen.getByTestId('pricing-notes')).toHaveTextContent('The price assumes 1200x800 pallets.');
    expect(sent(fetchMock, 1)).toMatchObject({ lang: 'en', pallet_size: '1200x800' });
    expect(screen.getByText('Almaty')).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2);

    // The chosen size is kept when the language changes.
    fetchMock.mockResolvedValueOnce(json(priced('1200x1000', 'en')));
    await user.click(screen.getByTestId('pallet-size-1200x1000'));
    await waitFor(() => expect(screen.getByTestId('suggested-price')).toHaveTextContent('92 000 KZT'));
    fetchMock.mockResolvedValueOnce(json(priced('1200x1000', 'ru')));
    await user.click(screen.getByRole('button', { name: 'RU' }));
    await waitFor(() => expect(screen.getByTestId('explanation-text')).toHaveTextContent('Объяснение 1200x1000'));
    expect(sent(fetchMock, 3)).toMatchObject({ lang: 'ru', pallet_size: '1200x1000' });
  });

  it('a classified lot has no size choice', async () => {
    localStorage.setItem('palletscan.language', 'en');
    const response = analyzed('en');
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(json({
      ...response,
      photos: [{ ...photo, stacks: undefined, detections: [], count: 0 }],
      summary: { total: 0, by_class: [] },
      meta: { ...response.meta, model_mode: 'classified' },
    }));
    const user = userEvent.setup();
    render(<App />);
    await user.upload(screen.getByLabelText(/pallet stack photos/i), new File(['img'], 'a.jpg', { type: 'image/jpeg' }));
    await user.click(screen.getByRole('button', { name: /^analyze$/i }));
    await screen.findByTestId('results-panel');
    expect(screen.queryByTestId('pallet-size')).not.toBeInTheDocument();
  });
});
