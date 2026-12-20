import { LanguageProvider } from './i18n';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';
import { DetectionOverlay } from './components/DetectionOverlay';
import type { AnalyzeResponse } from './types/api';

function makeMockResponse(overrides: Partial<AnalyzeResponse> = {}): AnalyzeResponse {
  return {
    image: { width: 1280, height: 960 },
    detections: [
      {
        id: 1,
        box: { x1: 100, y1: 200, x2: 500, y2: 500 },
        type: 'euro',
        grade: 'grade_1',
        confidence: 0.91,
      },
      {
        id: 2,
        box: { x1: 520, y1: 240, x2: 920, y2: 540 },
        type: 'standard',
        grade: 'needs_repair',
        confidence: 0.68,
      },
    ],
    summary: {
      total: 12,
      by_class: [
        { type: 'euro', grade: 'grade_1', count: 8, unit_price: 2500, subtotal: 20000 },
        { type: 'standard', grade: 'needs_repair', count: 4, unit_price: 1000, subtotal: 4000 },
      ],
    },
    listing: {
      claimed_quantity: 15,
      city: 'Almaty',
      seller_price: 30000,
      currency: 'KZT',
    },
    pricing: {
      suggested_price: 24000,
      currency: 'KZT',
      price_per_pallet_avg: 2000,
      seller_price: 30000,
      difference_pct: 25.0,
      verdict: 'overpriced',
      quantity_mismatch: true,
      notes: ['Listing claims 15 pallets but 12 were detected in the photo.'],
    },
    explanation: 'Detected 12 pallets worth 24 000 KZT. Seller price is 25% above suggested.',
    meta: {
      model_version: 'yolo11n-v1',
      detector: 'yolo',
      llm_provider: 'openai',
    },
    ...overrides,
  };
}

describe('PalletScan App', () => {
  beforeEach(() => {
    localStorage.setItem('palletscan.language', 'en');
    vi.restoreAllMocks();
  });

  it('renders analysis results from a mocked backend response', async () => {
    const mockPayload = makeMockResponse();
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify(mockPayload), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );

    const user = userEvent.setup();
    render(<App />);

    const fileInput = screen.getByLabelText(/pallet stack photo/i) as HTMLInputElement;
    const imageFile = new File(['fake-jpeg-bytes'], 'stack01.jpg', { type: 'image/jpeg' });
    await user.upload(fileInput, imageFile);

    const textarea = screen.getByLabelText(/olx listing text/i);
    await user.type(textarea, '15 поддонов в Алматы 30000 тг');

    await user.click(screen.getByRole('button', { name: /^analyze$/i }));

    await waitFor(() => {
      expect(screen.getByTestId('results-panel')).toBeInTheDocument();
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/api\/analyze$/);
    expect((init as RequestInit).method).toBe('POST');

    expect(screen.getByTestId('total-count')).toHaveTextContent('12');
    expect(screen.getByTestId('suggested-price')).toHaveTextContent('24 000 KZT');
    expect(screen.getByTestId('seller-price')).toHaveTextContent('30 000 KZT');
    expect(screen.getByTestId('difference-pct')).toHaveTextContent('+25.0%');
    expect(screen.getByTestId('verdict-badge')).toHaveTextContent('Overpriced');
    expect(screen.getByTestId('quantity-mismatch-banner')).toBeInTheDocument();
    expect(screen.getByTestId('explanation-text')).toHaveTextContent(mockPayload.explanation);
    expect(screen.getByTestId('pricing-notes')).toHaveTextContent('Listing claims 15 pallets');
    expect(screen.getByText('Almaty')).toBeInTheDocument();
    expect(screen.queryByTestId('mock-detector-banner')).not.toBeInTheDocument();
  });

  it('displays a prominent warning banner when meta.detector is "mock"', async () => {
    const mockPayload = makeMockResponse({
      meta: { model_version: 'mock', detector: 'mock', llm_provider: 'none' },
      pricing: {
        ...makeMockResponse().pricing,
        quantity_mismatch: false,
      },
    });
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify(mockPayload), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );

    const user = userEvent.setup();
    render(<App />);

    const fileInput = screen.getByLabelText(/pallet stack photo/i) as HTMLInputElement;
    await user.upload(fileInput, new File(['img'], 'test.png', { type: 'image/png' }));
    await user.click(screen.getByRole('button', { name: /^analyze$/i }));

    const banner = await screen.findByTestId('mock-detector-banner');
    expect(banner).toHaveTextContent(/mock detector is active/i);
    expect(banner).toHaveTextContent(/not real predictions/i);
    expect(screen.queryByTestId('quantity-mismatch-banner')).not.toBeInTheDocument();
  });

  it('handles validation, non-image file, HTTP errors, and unreachable backend', async () => {
    const user = userEvent.setup();
    render(<App />);

    // 1. Submit without photo
    await user.click(screen.getByRole('button', { name: /^analyze$/i }));
    expect(screen.getByTestId('error-alert')).toHaveTextContent(/please upload a pallet stack photo/i);

    // 2. Drop a non-image file
    const dropzone = screen.getByTestId('photo-dropzone');
    const txtFile = new File(['hello'], 'notes.txt', { type: 'text/plain' });
    fireEvent.drop(dropzone, { dataTransfer: { files: [txtFile] } });
    expect(screen.getByTestId('error-alert')).toHaveTextContent(/not an image/i);

    // Upload valid image for API error checks
    const fileInput = screen.getByLabelText(/pallet stack photo/i) as HTMLInputElement;
    await user.upload(fileInput, new File(['img'], 'lot.jpg', { type: 'image/jpeg' }));

    // 3. Backend returns 422 JSON error
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: 'Uploaded file is not a readable image.' }), {
        status: 422,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
    await user.click(screen.getByRole('button', { name: /^analyze$/i }));
    expect(await screen.findByTestId('error-alert')).toHaveTextContent(
      'Uploaded file is not a readable image.',
    );

    // 4. Backend unreachable (network failure)
    vi.spyOn(globalThis, 'fetch').mockRejectedValueOnce(new TypeError('Failed to fetch'));
    await user.click(screen.getByRole('button', { name: /^analyze$/i }));
    expect(await screen.findByTestId('error-alert')).toHaveTextContent(
      /backend is unavailable/i,
    );
  });

  it('scales detection bounding boxes to the rendered image dimensions', () => {
    const detections = makeMockResponse().detections;
    const { container } = render(
      <DetectionOverlay
        imageUrl="blob:test"
        imageInfo={{ width: 1280, height: 960 }}
        detections={detections}
      />,
      { wrapper: LanguageProvider },
    );

    const img = container.querySelector('img')!;
    Object.defineProperty(img, 'clientWidth', { value: 640, configurable: true });
    Object.defineProperty(img, 'clientHeight', { value: 480, configurable: true });

    fireEvent.load(img);

    const box1 = screen.getByTestId('detection-box-1');
    expect(box1).toHaveAttribute('data-grade', 'grade_1');
    expect(box1).toHaveStyle({
      left: '50px',
      top: '100px',
      width: '200px',
      height: '150px',
    });
    expect(box1).toHaveTextContent('euro');
    expect(box1).toHaveTextContent('91%');

    const box2 = screen.getByTestId('detection-box-2');
    expect(box2).toHaveAttribute('data-grade', 'needs_repair');
    expect(box2).toHaveStyle({
      left: '260px',
      top: '120px',
      width: '200px',
      height: '150px',
    });
    expect(box2).toHaveTextContent('standard');
    expect(box2).toHaveTextContent('68%');
  });

  it('hides labels on tiny boxes and lets the user toggle labels', async () => {
    const detections = [
      { id: 1, box: { x1: 0, y1: 0, x2: 640, y2: 480 }, type: 'euro' as const, grade: 'grade_1' as const, confidence: 0.9 },
      { id: 2, box: { x1: 700, y1: 500, x2: 720, y2: 510 }, type: 'standard' as const, grade: 'grade_2' as const, confidence: 0.5 },
    ];
    const user = userEvent.setup();
    const { container } = render(
      <DetectionOverlay imageUrl="blob:test" imageInfo={{ width: 1280, height: 960 }} detections={detections} />,
      { wrapper: LanguageProvider },
    );
    const img = container.querySelector('img')!;
    Object.defineProperty(img, 'clientWidth', { value: 640, configurable: true });
    Object.defineProperty(img, 'clientHeight', { value: 480, configurable: true });
    fireEvent.load(img);

    expect(screen.getByTestId('detection-box-1')).toHaveTextContent('euro');
    expect(screen.getByTestId('detection-box-2')).not.toHaveTextContent('standard');

    await user.click(screen.getByLabelText(/labels/i));
    expect(screen.getByTestId('detection-box-1')).not.toHaveTextContent('euro');
  });

  it('clears the previous result when a new analysis fails and ignores double submits', async () => {
    const fetchMock = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(
        new Response(JSON.stringify(makeMockResponse()), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: 'Internal failure' }), {
          status: 500,
          headers: { 'Content-Type': 'application/json' },
        }),
      );
    const user = userEvent.setup();
    render(<App />);
    await user.upload(
      screen.getByLabelText(/pallet stack photo/i),
      new File(['img'], 'lot.jpg', { type: 'image/jpeg' }),
    );
    await user.click(screen.getByRole('button', { name: /^analyze$/i }));
    expect(await screen.findByTestId('results-panel')).toBeInTheDocument();

    const form = screen.getByRole('button', { name: /^analyze$/i }).closest('form')!;
    fireEvent.submit(form);
    fireEvent.submit(form);
    expect(await screen.findByTestId('error-alert')).toHaveTextContent('Internal failure');
    expect(screen.queryByTestId('results-panel')).not.toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('rejects a response that does not match the API contract', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ hello: 'world' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
    const user = userEvent.setup();
    render(<App />);
    await user.upload(
      screen.getByLabelText(/pallet stack photo/i),
      new File(['img'], 'lot.jpg', { type: 'image/jpeg' }),
    );
    await user.click(screen.getByRole('button', { name: /^analyze$/i }));
    expect(await screen.findByTestId('error-alert')).toHaveTextContent(/expected format/i);
  });
});

it('defaults to Russian and preserves the listing and language across switches', () => {
  localStorage.removeItem('palletscan.language');
  const { unmount } = render(<App />);
  expect(screen.getByRole('button', { name: 'Анализ' })).toBeInTheDocument();
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Алматы' } });
  fireEvent.click(screen.getByRole('button', { name: 'EN' }));
  expect(screen.getByRole('textbox')).toHaveValue('Алматы');
  expect(document.documentElement.lang).toBe('en');
  unmount();
  render(<App />);
  expect(screen.getByRole('button', { name: 'Analyze' })).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'RU' }));
  expect(localStorage.getItem('palletscan.language')).toBe('ru');
});
