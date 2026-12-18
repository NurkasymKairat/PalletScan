import { useEffect, useRef, useState, type FormEvent } from 'react';
import { analyzeLot, ApiClientError, repriceLot } from './api/client';
import { PhotoUpload, type SelectedPhoto } from './components/PhotoUpload';
import { ResultsPanel } from './components/ResultsPanel';

type AnalysisResult = Awaited<ReturnType<typeof analyzeLot>>;

interface Analysis {
  result: AnalysisResult;
  /** Object URLs of the analyzed files, by upload index. */
  imageUrls: string[];
}

function errorMessage(err: unknown, fallback: string): string {
  if (err instanceof ApiClientError || err instanceof Error) return err.message;
  return fallback;
}

let photoKeySeq = 0;

export function App() {
  const [photos, setPhotos] = useState<SelectedPhoto[]>([]);
  const [listingText, setListingText] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [repricePendingIndex, setRepricePendingIndex] = useState<number | null>(null);
  const [repriceError, setRepriceError] = useState<string | null>(null);
  // Synchronous guard: a second submit before React re-renders the disabled button is ignored.
  const inFlightRef = useRef(false);
  const repriceAbortRef = useRef<AbortController | null>(null);
  const resultsRef = useRef<HTMLElement | null>(null);
  const photosRef = useRef<SelectedPhoto[]>(photos);
  photosRef.current = photos;
  const result = analysis?.result ?? null;

  // On narrow screens the results are below the form; bring them into view once ready.
  useEffect(() => {
    if (result && window.innerWidth < 1024) {
      resultsRef.current?.scrollIntoView?.({ behavior: 'smooth', block: 'start' });
    }
    // Keyed on imageUrls: scroll when a new analysis arrives, not on every reprice.
  }, [analysis?.imageUrls]);

  // Revoke all preview URLs on unmount (removed photos are revoked when removed).
  useEffect(() => {
    return () => {
      photosRef.current.forEach((p) => URL.revokeObjectURL(p.previewUrl));
      repriceAbortRef.current?.abort();
    };
  }, []);

  /** Any change of the photo set invalidates the shown analysis. */
  const resetAnalysis = () => {
    repriceAbortRef.current?.abort();
    repriceAbortRef.current = null;
    setAnalysis(null);
    setRepricePendingIndex(null);
    setRepriceError(null);
  };

  const handleAddFiles = (files: File[]) => {
    const added = files.map((file) => ({
      key: `photo-${++photoKeySeq}`,
      file,
      previewUrl: URL.createObjectURL(file),
    }));
    setPhotos((prev) => [...prev, ...added]);
    setError(null);
    resetAnalysis();
  };

  const handleRemovePhoto = (key: string) => {
    const removed = photos.find((p) => p.key === key);
    if (removed) URL.revokeObjectURL(removed.previewUrl);
    setPhotos((prev) => prev.filter((p) => p.key !== key));
    setError(null);
    resetAnalysis();
  };

  const handleClearPhotos = () => {
    photos.forEach((p) => URL.revokeObjectURL(p.previewUrl));
    setPhotos([]);
    setError(null);
    resetAnalysis();
  };

  const handleFileError = (message: string) => {
    setError(message);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (inFlightRef.current) return;
    if (photos.length === 0) {
      setError('Please upload a pallet stack photo before analyzing.');
      return;
    }

    inFlightRef.current = true;
    setError(null);
    // A new analysis replaces the previous one; never show stale results next to a new error.
    resetAnalysis();
    setIsLoading(true);
    const submitted = photos;
    try {
      const data = await analyzeLot(
        submitted.map((p) => p.file),
        listingText,
      );
      setAnalysis({ result: data, imageUrls: submitted.map((p) => p.previewUrl) });
    } catch (err) {
      setError(errorMessage(err, 'An unexpected error occurred while analyzing the lot.'));
    } finally {
      inFlightRef.current = false;
      setIsLoading(false);
    }
  };

  const handleToggleInclude = async (index: number, included: boolean) => {
    if (!analysis || repriceAbortRef.current) return;
    const setIncluded = (a: Analysis | null, value: boolean): Analysis | null =>
      a && {
        ...a,
        result: {
          ...a.result,
          photos: a.result.photos.map((p) => (p.index === index ? { ...p, included: value } : p)),
        },
      };

    const next = setIncluded(analysis, included)!;
    setAnalysis(next);
    setRepricePendingIndex(index);
    setRepriceError(null);
    const controller = new AbortController();
    repriceAbortRef.current = controller;
    try {
      const priced = await repriceLot(
        {
          photos: next.result.photos.map((p) => ({
            index: p.index,
            included: p.included,
            detections: p.detections,
          })),
          listing: next.result.listing,
        },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setAnalysis((a) =>
        a && {
          ...a,
          result: {
            ...a.result,
            summary: priced.summary,
            pricing: priced.pricing,
            explanation: priced.explanation,
          },
        },
      );
    } catch (err) {
      if (controller.signal.aborted) return;
      // Revert the toggle: summary/pricing still describe the previous set of photos.
      setAnalysis((a) => setIncluded(a, !included));
      setRepriceError(errorMessage(err, 'An unexpected error occurred.'));
    } finally {
      if (repriceAbortRef.current === controller) {
        repriceAbortRef.current = null;
        setRepricePendingIndex(null);
      }
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4 sm:px-6">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl">
              PalletScan
            </h1>
            <p className="text-xs text-slate-500 sm:text-sm">
              Used pallet lot inspection and purchase price estimator
            </p>
          </div>
          <span className="hidden rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600 sm:inline-block">
            Euro &amp; Standard Pallets
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6 lg:py-8">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Input Form */}
          <section className="lg:col-span-5">
            <form
              onSubmit={handleSubmit}
              className="space-y-5 rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-6"
              noValidate
            >
              <PhotoUpload
                photos={photos}
                disabled={isLoading}
                onAddFiles={handleAddFiles}
                onFileError={handleFileError}
                onRemove={handleRemovePhoto}
                onClear={handleClearPhotos}
              />

              <div className="space-y-2">
                <label
                  htmlFor="listing-text-input"
                  className="block text-sm font-medium text-slate-700"
                >
                  OLX listing text (optional)
                </label>
                <textarea
                  id="listing-text-input"
                  rows={5}
                  disabled={isLoading}
                  value={listingText}
                  onChange={(e) => setListingText(e.target.value)}
                  placeholder="Paste the seller's listing text here (e.g., Продам 20 поддонов евро в Алматы, 55 000 тг за всё)..."
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20 disabled:bg-slate-100"
                />
              </div>

              {error && (
                <div
                  role="alert"
                  data-testid="error-alert"
                  className="rounded-lg border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-sm text-rose-800"
                >
                  {error}
                </div>
              )}

              <button
                type="submit"
                disabled={isLoading}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-slate-800 focus:outline-none focus:ring-2 focus:ring-slate-900 focus:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {isLoading ? (
                  <>
                    <svg
                      className="h-4 w-4 animate-spin text-white"
                      viewBox="0 0 24 24"
                      fill="none"
                      aria-hidden="true"
                    >
                      <circle
                        className="opacity-25"
                        cx="12"
                        cy="12"
                        r="10"
                        stroke="currentColor"
                        strokeWidth="4"
                      />
                      <path
                        className="opacity-75"
                        fill="currentColor"
                        d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"
                      />
                    </svg>
                    Analyzing lot...
                  </>
                ) : (
                  'Analyze'
                )}
              </button>
            </form>
          </section>

          {/* Results Column */}
          <section
            ref={resultsRef}
            aria-label="Analysis results"
            aria-busy={isLoading}
            className="scroll-mt-4 lg:col-span-7"
          >
            {isLoading && (
              <div
                data-testid="loading-state"
                role="status"
                className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white p-10 text-center shadow-sm"
              >
                <div
                  className="h-8 w-8 animate-spin rounded-full border-4 border-slate-200 border-t-slate-900"
                  aria-hidden="true"
                />
                <p className="mt-3 text-sm font-medium text-slate-700">
                  Detecting pallets and estimating lot price...
                </p>
              </div>
            )}

            {!isLoading && analysis && (
              <ResultsPanel
                result={analysis.result}
                imageUrls={analysis.imageUrls}
                repricePendingIndex={repricePendingIndex}
                repriceError={repriceError}
                onToggleInclude={handleToggleInclude}
              />
            )}

            {!isLoading && !result && (
              <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white/70 p-10 text-center">
                <p className="text-sm font-medium text-slate-700">
                  No analysis yet
                </p>
                <p className="mt-1 max-w-sm text-xs text-slate-500">
                  Upload side-view photos of a pallet stack (one or several per lot), optionally
                  paste the OLX listing text, and click Analyze to see detections and the suggested purchase price.
                </p>
              </div>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}

export default App;
