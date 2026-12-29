// Top navigation bar switching between the 4 primary views.
export default function TopNav({ views, active, onChange }) {
  return (
    <header className="sticky top-0 z-30 border-b border-vg-line bg-vg-bg/90 backdrop-blur">
      <div className="mx-auto flex w-full max-w-7xl items-center gap-2 px-4 py-2.5">
        {/* Brand */}
        <div className="mr-3 flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-md border border-vg-accent/50 bg-vg-accent/10">
            <span className="text-base">🛡️</span>
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-wide text-vg-text">
              VoiceGuard
            </div>
            <div className="text-[10px] uppercase tracking-[0.2em] text-vg-muted">
              Live Call Security Console
            </div>
          </div>
        </div>

        {/* View tabs */}
        <nav className="flex flex-wrap items-center gap-1">
          {views.map((v) => {
            const isActive = v.id === active;
            return (
              <button
                key={v.id}
                onClick={() => onChange(v.id)}
                className={`flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-sm font-medium transition-colors ${
                  isActive
                    ? "border-vg-accent/60 bg-vg-accent/15 text-vg-accent"
                    : "border-vg-line bg-transparent text-vg-muted hover:border-vg-accent/40 hover:text-vg-text"
                }`}
              >
                <span className="text-xs">{v.icon}</span>
                {v.label}
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
