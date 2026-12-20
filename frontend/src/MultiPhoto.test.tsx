import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';
import { normalizePhotos } from './api/client';
import { checkNewPhotos } from './components/PhotoUpload';
import type { AnalyzeResponse, Detection, PhotoResult, RepriceResponse } from './types/api';

function det(id: number, grade: Detection['grade'] = 'grade_1'): Detection {
  return {
    id,
    box: { x1: 10 * id, y1: 10, x2: 10 * id + 100, y2: 110 },
    type: 'euro',
    grade,
    confidence: 0.9,
  };
}

function photo(index: number, overrides: Partial<PhotoResult> = {}): PhotoResult {
  const detections = [det(index * 10 + 1), det(index * 10 + 2)];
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

function lotResponse(photos: PhotoResult[], overrides: Partial<AnalyzeResponse> = {}): AnalyzeResponse {
  const total = photos.filter((p) => p.included).reduce((s, p) => s + p.count, 0);
  return {
    image: photos[0].image,
    detections: photos[0].detections,
    photos,
    summary: {
      total,
      by_class: [{ type: 'euro', grade: 'grade_1', count: total, unit_price: 2500, subtotal: total * 2500 }],
    },
    listing: { claimed_quantity: 6, city: 'Almaty', seller_price: 15000, currency: 'KZT' },
    pricing: {
      suggested_price: total * 2500,
      currency: 'KZT',
      price_per_pallet_avg: 2500,
      seller_price: 15000,
      difference_pct: 0,
      verdict: 'fair',
      quantity_mismatch: false,
      notes: [],
    },
    explanation: `Detected ${total} pallets.`,
    meta: { model_version: 'yolo11n-v1', detector: 'yolo', llm_provider: 'none' },
    ...overrides,
  };
}

function repriced(total: number): RepriceResponse {
  return {
    summary: {
      total,
      by_class: [{ type: 'euro', grade: 'grade_1', count: total, unit_price: 2500, subtotal: total * 2500 }],
    },
    pricing: {
      suggested_price: total * 2500,
      currency: 'KZT',
      price_per_pallet_avg: 2500,
      seller_price: 15000,
      difference_pct: null,
      verdict: 'unknown',
      quantity_mismatch: true,
      notes: [],
    },
    explanation: `Repriced: ${total} pallets.`,
  };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const jpeg = (name: string, size?: number) => {
  const f = new File(['img'], name, { type: 'image/jpeg' });
  if (size !== undefined) Object.defineProperty(f, 'size', { value: size });
  return f;
};

const MB = 1024 * 1024;

async function analyzeWith(files: File[], response: AnalyzeResponse) {
  const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(json(response));
  const user = userEvent.setup();
  render(<App />);
  await user.upload(screen.getByLabelText(/pallet stack photos/i), files);
  await user.click(screen.getByRole('button', { name: /^analyze$/i }));
  await screen.findByTestId('results-panel');
  return { fetchMock, user };
}

describe('multi-photo lots', () => {
  let urlSeq = 0;
  beforeEach(() => {
    localStorage.setItem('palletscan.language', 'en');
    vi.restoreAllMocks();
    urlSeq = 0;
    vi.spyOn(URL, 'createObjectURL').mockImplementation(() => `blob:photo-${++urlSeq}`);
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  });

  it('selects several photos at once, adds more later, removes one, and uploads all as `photos`', async () => {
    const fetchMock = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(json(lotResponse([photo(0), photo(1), photo(2)])));
    const user = userEvent.setup();
    render(<App />);
    const input = screen.getByLabelText(/pallet stack photos/i) as HTMLInputElement;
    expect(input).toHaveAttribute('multiple');

    await user.upload(input, [jpeg('a.jpg'), jpeg('b.jpg')]);
    expect(within(screen.getByTestId('photo-thumbnails')).getAllByRole('img')).toHaveLength(2);

    // Phone camera flow: photos arrive one at a time and are appended.
    await user.upload(input, jpeg('c.jpg'));
    await user.upload(input, jpeg('d.jpg'));
    expect(screen.getByTestId('photo-count')).toHaveTextContent('4 of 10 photos');

    await user.click(screen.getByRole('button', { name: /remove photo 2 \(b\.jpg\)/i }));
    expect(screen.getByTestId('photo-count')).toHaveTextContent('3 of 10 photos');
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:photo-2');

    await user.click(screen.getByRole('button', { name: /^analyze$/i }));
    await screen.findByTestId('results-panel');

    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/api\/analyze$/);
    const body = (init as RequestInit).body as FormData;
    expect(body.getAll('photos').map((f) => (f as File).name)).toEqual(['a.jpg', 'c.jpg', 'd.jpg']);
    expect(body.get('photo')).toBeNull();
  });

  it('enforces the 10-photo, 15 MB, 80 MB, image-type and HEIC limits', async () => {
    const user = userEvent.setup();
    render(<App />);
    const input = screen.getByLabelText(/pallet stack photos/i);

    const eleven = Array.from({ length: 11 }, (_, i) => jpeg(`p${i}.jpg`));
    await user.upload(input, eleven);
    expect(screen.getByTestId('photo-count')).toHaveTextContent('10 of 10 photos');
    expect(screen.getByTestId('error-alert')).toHaveTextContent(/at most 10 photos; 1 photo was not added/i);
    // Full: no "Add photos" tile and the picker is disabled.
    expect(screen.queryByRole('button', { name: /add photos/i })).not.toBeInTheDocument();
    expect(input).toBeDisabled();

    await user.click(screen.getByRole('button', { name: /remove all/i }));

    const dropzone = screen.getByTestId('photo-dropzone');
    fireEvent.drop(dropzone, {
      dataTransfer: {
        files: [
          jpeg('ok.jpg'),
          jpeg('huge.jpg', 16 * MB),
          new File(['x'], 'IMG_1.HEIC', { type: 'image/heic' }),
          new File(['x'], 'notes.txt', { type: 'text/plain' }),
        ],
      },
    });
    expect(screen.getByAltText('Selected pallet stack preview')).toBeInTheDocument();
    const alert = screen.getByTestId('error-alert');
    expect(alert).toHaveTextContent(/huge\.jpg: image is larger than 15 MB/);
    expect(alert).toHaveTextContent(/IMG_1\.HEIC: HEIC\/HEIF photos are not supported/);
    expect(alert).toHaveTextContent(/notes\.txt: not an image/);

    const check = checkNewPhotos(
      Array.from({ length: 6 }, (_, i) => jpeg(`big${i}.jpg`, 14 * MB)),
      [],
    );
    expect(check.accepted).toHaveLength(5);
    expect(check.errors.join(' ')).toMatch(/big5\.jpg: the photos together would exceed 80 MB/);
  });

  it('renders one overlay per photo with its filename and count, switched from the thumbnail strip', async () => {
    const photos = [photo(0), photo(1, { count: 1, detections: [det(11, 'needs_repair')] }), photo(2)];
    const { user } = await analyzeWith(
      [jpeg('stack1.jpg'), jpeg('stack2.jpg'), jpeg('stack3.jpg')],
      lotResponse(photos),
    );

    expect(screen.getByTestId('total-count')).toHaveTextContent('5');
    expect(screen.getByTestId('included-photos-note')).toHaveTextContent('from 3 of 3 photos');
    expect(screen.getByText(/counts are summed assuming each photo shows different pallets/i)).toBeInTheDocument();
    expect(screen.getAllByRole('button', { name: /^show photo/i })).toHaveLength(3);

    const selected = screen.getByTestId('selected-photo');
    expect(selected).toHaveTextContent('Photo 1 of 3');
    expect(screen.getByTestId('selected-photo-filename')).toHaveTextContent('stack1.jpg');
    expect(screen.getByTestId('selected-photo-count')).toHaveTextContent('2 pallets');
    expect(screen.getByTestId('detection-box-1')).toBeInTheDocument();
    expect(within(selected).getByRole('img')).toHaveAttribute('src', 'blob:photo-1');

    await user.click(screen.getByTestId('photo-thumb-1'));
    expect(screen.getByTestId('photo-thumb-1')).toHaveAttribute('aria-pressed', 'true');
    expect(selected).toHaveTextContent('Photo 2 of 3');
    expect(screen.getByTestId('selected-photo-filename')).toHaveTextContent('stack2.jpg');
    expect(screen.getByTestId('selected-photo-count')).toHaveTextContent('1 pallet');
    expect(screen.getByTestId('detection-box-11')).toHaveAttribute('data-grade', 'needs_repair');
    expect(screen.queryByTestId('detection-box-1')).not.toBeInTheDocument();
    expect(within(selected).getByRole('img')).toHaveAttribute('src', 'blob:photo-2');
    expect(within(selected).getByRole('img')).toHaveAccessibleName(/photo 2: analyzed pallet stack/i);
  });

  it('toggling a photo calls /api/reprice with all photos and updates summary, pricing and explanation', async () => {
    const photos = [photo(0), photo(1), photo(2)];
    const response = lotResponse(photos);
    const { fetchMock, user } = await analyzeWith(
      [jpeg('stack1.jpg'), jpeg('stack2.jpg'), jpeg('stack3.jpg')],
      response,
    );
    expect(screen.getByTestId('total-count')).toHaveTextContent('6');

    let resolve!: (r: Response) => void;
    fetchMock.mockImplementationOnce(() => new Promise<Response>((r) => (resolve = r)));

    await user.click(screen.getByTestId('photo-thumb-1'));
    await user.click(screen.getByRole('switch', { name: /include in lot/i }));

    // Pending: toggle shows the new state but is disabled, valuation is marked busy.
    expect(screen.getByTestId('reprice-pending')).toHaveTextContent(/updating valuation/i);
    expect(screen.getByRole('switch', { name: /include in lot/i })).not.toBeChecked();
    expect(screen.getByRole('switch', { name: /include in lot/i })).toBeDisabled();
    expect(screen.getByTestId('valuation-summary')).toHaveAttribute('aria-busy', 'true');
    // Not computed client-side: still the server's old total until the server answers.
    expect(screen.getByTestId('total-count')).toHaveTextContent('6');

    expect(fetchMock).toHaveBeenCalledTimes(2);
    const [url, init] = fetchMock.mock.calls[1];
    expect(String(url)).toMatch(/\/api\/reprice$/);
    expect((init as RequestInit).method).toBe('POST');
    expect(new Headers((init as RequestInit).headers).get('Content-Type')).toBe('application/json');
    expect(JSON.parse(String((init as RequestInit).body))).toEqual({
      photos: [
        { index: 0, included: true, detections: photos[0].detections },
        { index: 1, included: false, detections: photos[1].detections },
        { index: 2, included: true, detections: photos[2].detections },
      ],
      listing: response.listing,
      lang: 'en',
    });

    resolve(json(repriced(4)));
    await waitFor(() => expect(screen.queryByTestId('reprice-pending')).not.toBeInTheDocument());
    expect(screen.getByTestId('total-count')).toHaveTextContent('4');
    expect(screen.getByTestId('included-photos-note')).toHaveTextContent('from 2 of 3 photos');
    expect(screen.getByTestId('suggested-price')).toHaveTextContent('10 000 KZT');
    expect(screen.getByTestId('verdict-badge')).toHaveTextContent('Unknown');
    expect(screen.getByTestId('explanation-text')).toHaveTextContent('Repriced: 4 pallets.');
    expect(screen.getByTestId('quantity-mismatch-banner')).toHaveTextContent(/in the 2 included photos/);
    expect(screen.getByRole('switch', { name: /include in lot/i })).toBeEnabled();
    expect(screen.getByTestId('photo-thumb-1')).toHaveAccessibleName(/excluded/);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('reverts the toggle and shows the error when /api/reprice fails', async () => {
    const { fetchMock, user } = await analyzeWith(
      [jpeg('stack1.jpg'), jpeg('stack2.jpg')],
      lotResponse([photo(0), photo(1)]),
    );
    fetchMock.mockResolvedValueOnce(json({ detail: 'Reprice is unavailable' }, 503));

    await user.click(screen.getByRole('switch', { name: /include in lot/i }));
    expect(await screen.findByTestId('reprice-error')).toHaveTextContent(
      'Could not update the valuation: Reprice is unavailable',
    );
    expect(screen.getByRole('switch', { name: /include in lot/i })).toBeChecked();
    expect(screen.getByTestId('total-count')).toHaveTextContent('4');
    expect(screen.getByTestId('included-photos-note')).toHaveTextContent('from 2 of 2 photos');
    expect(screen.queryByTestId('reprice-pending')).not.toBeInTheDocument();

    // Network failure is reported the same way; a later success clears the error.
    fetchMock.mockRejectedValueOnce(new TypeError('Failed to fetch'));
    await user.click(screen.getByRole('switch', { name: /include in lot/i }));
    await waitFor(() =>
      expect(screen.getByTestId('reprice-error')).toHaveTextContent(/backend is unavailable/i),
    );
    expect(screen.getByRole('switch', { name: /include in lot/i })).toBeChecked();

    fetchMock.mockResolvedValueOnce(json(repriced(2)));
    await user.click(screen.getByRole('switch', { name: /include in lot/i }));
    await waitFor(() => expect(screen.getByTestId('total-count')).toHaveTextContent('2'));
    expect(screen.queryByTestId('reprice-error')).not.toBeInTheDocument();
    expect(screen.getByRole('switch', { name: /include in lot/i })).not.toBeChecked();
  });

  it('shows a duplicate badge for a photo flagged duplicate_of and lets the user re-include it', async () => {
    const photos = [photo(0), photo(1, { included: false, duplicate_of: 0 }), photo(2)];
    const { fetchMock, user } = await analyzeWith(
      [jpeg('stack1.jpg'), jpeg('stack2.jpg'), jpeg('stack3.jpg')],
      lotResponse(photos),
    );
    expect(screen.getByTestId('total-count')).toHaveTextContent('4');
    expect(screen.getByTestId('photo-thumb-1')).toHaveTextContent('Duplicate');
    expect(screen.getByTestId('included-photos-note')).toHaveTextContent('from 2 of 3 photos');

    await user.click(screen.getByTestId('photo-thumb-1'));
    expect(screen.getByTestId('duplicate-badge-1')).toHaveTextContent(
      'Looks like a duplicate of photo 1 - excluded',
    );
    const toggle = screen.getByRole('switch', { name: /include in lot/i });
    expect(toggle).not.toBeChecked();

    fetchMock.mockResolvedValueOnce(json(repriced(6)));
    await user.click(toggle);
    await waitFor(() => expect(screen.getByTestId('total-count')).toHaveTextContent('6'));
    const sent = JSON.parse(String((fetchMock.mock.calls[1][1] as RequestInit).body));
    expect(sent.photos.map((p: { included: boolean }) => p.included)).toEqual([true, true, true]);
    expect(screen.getByTestId('duplicate-badge-1')).toHaveTextContent(/possible duplicate of photo 1; included by you/);
    expect(screen.getByTestId('photo-thumb-1')).not.toHaveTextContent('Duplicate');
  });

  it('falls back to one photo built from top-level image/detections for an older backend', async () => {
    const legacy = lotResponse([photo(0)]);
    delete legacy.photos;
    await analyzeWith([jpeg('old.jpg')], legacy);

    expect(screen.queryByTestId('lot-photos')).not.toBeInTheDocument();
    expect(screen.queryByRole('switch')).not.toBeInTheDocument();
    expect(screen.getByTestId('detection-box-1')).toBeInTheDocument();
    expect(screen.getByTestId('detection-box-2')).toBeInTheDocument();
    expect(screen.getByText(/detected pallets \(2\)/i)).toBeInTheDocument();
    expect(screen.queryByTestId('included-photos-note')).not.toBeInTheDocument();

    expect(normalizePhotos(legacy, 'old.jpg')).toEqual([
      {
        index: 0,
        filename: 'old.jpg',
        image: legacy.image,
        detections: legacy.detections,
        count: 2,
        included: true,
        duplicate_of: null,
      },
    ]);
  });

  it('a new analysis replaces the lot and changing the photo set clears results', async () => {
    const { user } = await analyzeWith(
      [jpeg('stack1.jpg'), jpeg('stack2.jpg')],
      lotResponse([photo(0), photo(1)]),
    );
    await user.upload(screen.getByLabelText(/pallet stack photos/i), jpeg('stack3.jpg'));
    expect(screen.queryByTestId('results-panel')).not.toBeInTheDocument();
  });
});
