/** PalletScan mark: a scan frame around a pallet seen from the side (two boards, three blocks). */
export function Logo({ className = 'h-9 w-9' }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <rect width="32" height="32" rx="7" fill="#0f1b2d" />
      <g fill="none" stroke="#6ee7b7" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
        <path d="M6 11V8a2 2 0 0 1 2-2h3M21 6h3a2 2 0 0 1 2 2v3M26 21v3a2 2 0 0 1-2 2h-3M11 26H8a2 2 0 0 1-2-2v-3" />
        <path d="M9.2 10.8h13.6M9.2 21.2h13.6" strokeWidth="2" />
        <g fill="#6ee7b7" stroke="none">
          <rect x="8.7" y="12.6" width="3" height="6.8" rx="0.5" />
          <rect x="14.5" y="12.6" width="3" height="6.8" rx="0.5" />
          <rect x="20.3" y="12.6" width="3" height="6.8" rx="0.5" />
        </g>
      </g>
    </svg>
  );
}
