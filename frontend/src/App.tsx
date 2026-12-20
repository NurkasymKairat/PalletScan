import { Logo } from './components/Logo';
import { AboutDialog } from './components/AboutDialog';
import { LanguageProvider, useT } from './i18n';
import { useEffect, useRef, useState, type FormEvent } from 'react';
import { analyzeLot, ApiClientError, repriceLot } from './api/client';
import { PhotoUpload, type SelectedPhoto } from './components/PhotoUpload';
import { ResultsPanel } from './components/ResultsPanel';
import type { PhotoResult, RepriceRequest, Stack, TextLanguage } from './types/api';
import { sumStackCounts } from './utils/stacks';

type AnalysisResult = Awaited<ReturnType<typeof analyzeLot>>;

interface Analysis {
  result: AnalysisResult;
  /** Object URLs of the analyzed files, by upload index. */
  imageUrls: string[];
  /** `stack_block` mode: the stacks as the server returned them, by stack id (for "reset"). */
  originalStacks: Map<number, Stack>;
  /** Pallet size chosen for the unsorted pallets (null: the server's default). */
  palletSize: string | null;
}

/** `repricePendingIndex` value for a re-price of the whole lot (size or language change). */
const WHOLE_LOT = -1;

/** Stack count edits are sent to /api/reprice once the user pauses for this long. */
export const STACK_REPRICE_DEBOUNCE_MS = 400;

function repriceRequest(
  result: AnalysisResult,
  palletSize: string | null,
  lang: TextLanguage,
): RepriceRequest {
  const withStacks = result.meta.model_mode === 'stack_block';
  return {
    ...(palletSize ? { pallet_size: palletSize } : {}),
    lang,
    photos: result.photos.map((p) => ({
      index: p.index,
      included: p.included,
      detections: p.detections,
      ...(withStacks && p.stacks ? { stacks: p.stacks } : {}),
    })),
    listing: result.listing,
  };
}

function errorMessage(err: unknown, fallback: string): string {
  if (err instanceof ApiClientError || err instanceof Error) return err.message;
  return fallback;
}

let photoKeySeq = 0;

export function App() {
  return <LanguageProvider><PalletApp /></LanguageProvider>;
}

function PalletApp() {
  const { t, language, changeLanguage } = useT();
  const [aboutOpen, setAboutOpen] = useState(false);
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
  // Pending debounced stack edit, and the photos as the server last priced them (a failed
  // update reverts to these).
  const repriceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const confirmedPhotosRef = useRef<PhotoResult[]>([]);
  const latestResultRef = useRef<AnalysisResult | null>(null);
  const resultsRef = useRef<HTMLElement | null>(null);
  const photosRef = useRef<SelectedPhoto[]>(photos);
  photosRef.current = photos;
  // Read when a request is built, so a debounced or re-sent request uses the current choice.
  const languageRef = useRef<TextLanguage>(language);
  languageRef.current = language;
  const analysisRef = useRef<Analysis | null>(analysis);
  analysisRef.current = analysis;
  // Pallet size to send, and the size the server last priced (a failed update reverts to it).
  const palletSizeRef = useRef<string | null>(null);
  const confirmedSizeRef = useRef<string | null>(null);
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
      if (repriceTimerRef.current) clearTimeout(repriceTimerRef.current);
    };
  }, []);

  /** Any change of the photo set invalidates the shown analysis. */
  const resetAnalysis = () => {
    repriceAbortRef.current?.abort();
    repriceAbortRef.current = null;
    if (repriceTimerRef.current) clearTimeout(repriceTimerRef.current);
    repriceTimerRef.current = null;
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
      setError(t.uploadFirst);
      return;
    }

    inFlightRef.current = true;
    setError(null);
    // A new analysis replaces the previous one; never show stale results next to a new error.
    resetAnalysis();
    setIsLoading(true);
    const submitted = photos;
    const lang = languageRef.current;
    try {
      // A new lot starts with the server's default pallet size.
      const data = await analyzeLot(
        submitted.map((p) => p.file),
        listingText,
        undefined, t, { lang },
      );
      confirmedPhotosRef.current = data.photos;
      const size = data.pricing.pallet_size ?? null;
      palletSizeRef.current = size;
      confirmedSizeRef.current = size;
      const next: Analysis = {
        result: data,
        imageUrls: submitted.map((p) => p.previewUrl),
        originalStacks: new Map(data.photos.flatMap((p) => p.stacks ?? []).map((st) => [st.id, st])),
        palletSize: size,
      };
      setAnalysis(next);
      // The language was switched while the lot was being analyzed: fetch the texts again.
      if (languageRef.current !== lang) {
        setRepricePendingIndex(WHOLE_LOT);
        void sendReprice(next.result);
      }
    } catch (err) {
      setError(errorMessage(err, t.analysisError));
    } finally {
      inFlightRef.current = false;
      setIsLoading(false);
    }
  };

  /**
   * Re-price `next` (the lot as shown) on the server. The newest request wins: a newer edit
   * aborts this one. On failure the photos revert to the last state the server priced.
   */
  const sendReprice = async (next: AnalysisResult) => {
    repriceAbortRef.current?.abort();
    const controller = new AbortController();
    repriceAbortRef.current = controller;
    const size = palletSizeRef.current;
    try {
      const priced = await repriceLot(repriceRequest(next, size, languageRef.current), controller.signal, t);
      if (controller.signal.aborted) return;
      confirmedSizeRef.current = priced.pricing.pallet_size ?? size;
      const counts = new Map((priced.photos ?? []).map((p) => [p.index, p.count]));
      const withCounts = (photos: PhotoResult[]) =>
        photos.map((p) => (counts.has(p.index) ? { ...p, count: counts.get(p.index)! } : p));
      confirmedPhotosRef.current = withCounts(next.photos);
      setAnalysis(
        (a) =>
          a && {
            ...a,
            result: {
              ...a.result,
              photos: withCounts(a.result.photos),
              summary: priced.summary,
              pricing: priced.pricing,
              explanation: priced.explanation,
            },
          },
      );
    } catch (err) {
      if (controller.signal.aborted) return;
      // Revert: summary/pricing still describe the last state the server priced.
      const confirmed = confirmedPhotosRef.current;
      palletSizeRef.current = confirmedSizeRef.current;
      const confirmedSize = confirmedSizeRef.current;
      setAnalysis((a) => a && { ...a, palletSize: confirmedSize, result: { ...a.result, photos: confirmed } });
      setRepriceError(errorMessage(err, t.unexpected));
    } finally {
      if (repriceAbortRef.current === controller) {
        repriceAbortRef.current = null;
        setRepricePendingIndex(null);
      }
    }
  };

  const handleToggleInclude = async (index: number, included: boolean) => {
    if (!analysis || repriceAbortRef.current || repriceTimerRef.current) return;
    const next: Analysis = {
      ...analysis,
      result: {
        ...analysis.result,
        photos: analysis.result.photos.map((p) => (p.index === index ? { ...p, included } : p)),
      },
    };
    setAnalysis(next);
    setRepricePendingIndex(index);
    setRepriceError(null);
    await sendReprice(next.result);
  };

  /**
   * Change one stack (optimistically: the stack and its photo's count update at once), then
   * re-price after a short pause so a run of stepper clicks or typed digits is one request.
   */
  const updateStack = (photoIndex: number, stackId: number, change: (s: Stack) => Stack) =>
    updateStacks(photoIndex, (stacks) => stacks.map((s) => (s.id === stackId ? change(s) : s)));

  const updateStacks = (
    photoIndex: number,
    change: (stacks: Stack[], all: PhotoResult[]) => Stack[],
  ) => {
    setAnalysis((a) => {
      if (!a) return a;
      const photos = a.result.photos.map((p) => {
        if (p.index !== photoIndex) return p;
        const stacks = change(p.stacks ?? [], a.result.photos);
        return { ...p, stacks, count: sumStackCounts(stacks) };
      });
      const next = { ...a, result: { ...a.result, photos } };
      latestResultRef.current = next.result;
      return next;
    });
    setRepricePendingIndex(photoIndex);
    setRepriceError(null);
    // A request already on its way describes an older state.
    repriceAbortRef.current?.abort();
    repriceAbortRef.current = null;
    if (repriceTimerRef.current) clearTimeout(repriceTimerRef.current);
    repriceTimerRef.current = setTimeout(() => {
      repriceTimerRef.current = null;
      if (latestResultRef.current) void sendReprice(latestResultRef.current);
    }, STACK_REPRICE_DEBOUNCE_MS);
  };

  /** Re-price the whole lot as shown (size or language changed). A pending stack edit will send it. */
  const repriceWholeLot = () => {
    const current = analysisRef.current;
    if (!current) return;
    setRepriceError(null);
    if (repriceTimerRef.current) return;
    setRepricePendingIndex((i) => i ?? WHOLE_LOT);
    void sendReprice(current.result);
  };

  const handlePalletSizeChange = (size: string) => {
    if (!analysisRef.current) return;
    palletSizeRef.current = size;
    setAnalysis((a) => a && { ...a, palletSize: size });
    repriceWholeLot();
  };

  // Explanation and notes come from the server in the interface language: switching the language
  // re-fetches them (deterministic re-pricing, no new detection).
  useEffect(() => {
    if (analysisRef.current && !inFlightRef.current) repriceWholeLot();
    // Only a language change triggers this; the analysis itself is read from a ref.
  }, [language]);

  const handleStackCountChange = (photoIndex: number, stackId: number, count: number) =>
    updateStack(photoIndex, stackId, (s) => ({ ...s, count, method: 'manual', estimated: false }));

  /**
   * Add a stack the model cannot see (e.g. hidden behind another one). It starts at the
   * biggest count among the photo's stacks (stacks of one load are usually equal), else 20.
   */
  const handleStackAdd = (photoIndex: number) =>
    updateStacks(photoIndex, (stacks, all) => {
      const id = Math.max(-1, ...all.flatMap((p) => (p.stacks ?? []).map((s) => s.id))) + 1;
      const count = Math.max(0, ...stacks.filter((s) => !s.unassigned).map((s) => s.count)) || 20;
      return [
        ...stacks,
        { id, box: null, confidence: null, count, method: 'manual', estimated: false, block_ids: [] },
      ];
    });

  /** Remove a stack added by the user (stacks found by the model stay; set them to 0 instead). */
  const handleStackRemove = (photoIndex: number, stackId: number) => {
    if (analysis?.originalStacks.has(stackId)) return;
    updateStacks(photoIndex, (stacks) => stacks.filter((s) => s.id !== stackId));
  };

  const handleStackReset = (photoIndex: number, stackId: number) => {
    const original = analysis?.originalStacks.get(stackId);
    if (!original) return;
    updateStack(photoIndex, stackId, (s) => ({
      ...s,
      count: original.count,
      method: original.method,
      estimated: original.estimated,
    }));
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <Logo className="h-10 w-10 shrink-0" />
            <div>
              <h1 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl">
                PalletScan
              </h1>
              <p className="text-xs text-slate-500 sm:text-sm">
                {t.subtitle}
              </p>
            </div>
          </div>
          <span className="hidden rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600 sm:inline-block">
            {t.types}
          </span>
          <button type="button" data-testid="about-open" onClick={() => setAboutOpen(true)}
            className="ml-auto shrink-0 whitespace-nowrap rounded-lg px-2 py-2 text-xs font-semibold text-slate-700 underline underline-offset-4 sm:ml-3 sm:text-sm">
            {t.about}
          </button>
          <div role="group" aria-label={t.language} className="ml-3 flex rounded-lg bg-slate-100 p-1">
            {(['ru', 'en'] as const).map((lang) => (
              <button key={lang} type="button" lang={lang} aria-pressed={language === lang}
                onClick={() => changeLanguage(lang)}
                className="rounded-md px-3 py-2 text-sm font-semibold aria-pressed:bg-slate-900 aria-pressed:text-white">
                {lang.toUpperCase()}
              </button>
            ))}
          </div>
        </div>
      </header>
      {aboutOpen && <AboutDialog onClose={() => setAboutOpen(false)} />}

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
                  {t.listing}
                </label>
                <textarea
                  id="listing-text-input"
                  rows={5}
                  disabled={isLoading}
                  value={listingText}
                  onChange={(e) => setListingText(e.target.value)}
                  placeholder={t.placeholder}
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
                    {t.analyzing}
                  </>
                ) : (
                  t.analyze
                )}
              </button>
            </form>
          </section>

          {/* Results Column */}
          <section
            ref={resultsRef}
            aria-label={t.results}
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
                  {t.loading}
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
                palletSize={analysis.palletSize}
                onPalletSizeChange={handlePalletSizeChange}
                stackEdit={{
                  originalStacks: analysis.originalStacks,
                  onStackCountChange: handleStackCountChange,
                  onStackReset: handleStackReset,
                  onStackAdd: handleStackAdd,
                  onStackRemove: handleStackRemove,
                }}
              />
            )}

            {!isLoading && !result && (
              <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white/70 p-10 text-center">
                <p className="text-sm font-medium text-slate-700">
                  {t.empty}
                </p>
                <p className="mt-1 max-w-sm text-xs text-slate-500">
                  {t.instructions}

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
