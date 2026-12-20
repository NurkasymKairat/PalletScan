/** PalletScan mark: a scan frame around three pallet boards. */
export function Logo({ className = 'h-9 w-9' }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <rect width="32" height="32" rx="7" fill="#0f1b2d" />
      <g fill="none" stroke="#6ee7b7" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
        <path d="M6 11V8a2 2 0 0 1 2-2h3M21 6h3a2 2 0 0 1 2 2v3M26 21v3a2 2 0 0 1-2 2h-3M11 26H8a2 2 0 0 1-2-2v-3" />
        <path d="M10.5 11.5h11M10.5 16h11M10.5 20.5h11" strokeWidth="2.8" />
      </g>
    </svg>
  );
}
