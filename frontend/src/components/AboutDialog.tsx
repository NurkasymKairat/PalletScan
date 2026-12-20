import { useEffect } from 'react';
import { useT } from '../i18n';

/** "About" window opened from the header: the promo video and a short description. */
export function AboutDialog({ onClose }: { onClose: () => void }) {
  const { t } = useT();
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/70 p-3 sm:p-6"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={t.aboutTitle}
        data-testid="about-dialog"
        className="max-h-full w-full max-w-3xl overflow-y-auto rounded-xl bg-white p-4 shadow-xl sm:p-6"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-start justify-between gap-3">
          <h2 className="text-lg font-bold text-slate-900">{t.aboutTitle}</h2>
          <button
            type="button"
            onClick={onClose}
            data-testid="about-close"
            className="rounded-md px-3 py-1 text-sm font-semibold text-slate-600 hover:bg-slate-100"
          >
            {t.aboutClose}
          </button>
        </div>
        <video
          data-testid="about-video"
          className="aspect-video w-full rounded-lg bg-slate-900"
          src="/promo.mp4"
          poster="/promo-poster.jpg"
          controls
          playsInline
          preload="none"
        />
        <p className="mt-3 text-sm text-slate-700">{t.aboutText}</p>
        <p className="mt-2 text-xs text-slate-500">{t.aboutVideoNote}</p>
      </div>
    </div>
  );
}
