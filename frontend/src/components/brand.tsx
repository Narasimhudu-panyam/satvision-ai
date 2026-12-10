import Link from "next/link";

export function BrandMark({ compact = false }: { compact?: boolean }) {
  return (
    <Link className={`brand${compact ? " brand--compact" : ""}`} href="/" aria-label="SatVision AI home">
      <svg viewBox="0 0 64 64" className="brand__symbol" role="img" aria-label="Satellite orbit mark">
        <defs>
          <linearGradient id="brandBlue" x1="12" y1="6" x2="50" y2="58" gradientUnits="userSpaceOnUse">
            <stop stopColor="#39c9ff" />
            <stop offset="1" stopColor="#0757cf" />
          </linearGradient>
        </defs>
        <circle cx="32" cy="32" r="21" fill="url(#brandBlue)" />
        <ellipse cx="32" cy="32" rx="30" ry="10.5" transform="rotate(-28 32 32)" fill="none" stroke="#08245a" strokeWidth="3.5" />
        <ellipse cx="32" cy="32" rx="26" ry="7.5" transform="rotate(-28 32 32)" fill="none" stroke="#fff" strokeWidth="1.5" opacity=".9" />
        <path d="M22 27c5-7 13-10 20-8-3 9-10 15-20 17-3-2-3-6 0-9Z" fill="#eaf9ff" opacity=".96" />
        <path d="m16 47 8-4" stroke="#ffd66b" strokeWidth="4" strokeLinecap="round" />
      </svg>
      <span className="brand__text">
        <strong>SatVision AI</strong>
        {!compact && <small>AI-powered satellite image enhancement</small>}
      </span>
    </Link>
  );
}
