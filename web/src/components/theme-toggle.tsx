"use client";
export function ThemeToggle() {
  function toggle() {
    const root = document.documentElement;
    const dark = root.dataset.theme
      ? root.dataset.theme === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try {
      localStorage.setItem("oracle.theme", root.dataset.theme);
    } catch {
      /* Keep the in-page choice if storage is unavailable. */
    }
  }
  return (
    <button
      type="button"
      className="themeToggle"
      aria-label="Toggle light and dark themes"
      title="Toggle light and dark themes"
      onClick={toggle}
    >
      <svg
        width="18"
        height="18"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <g className="sun">
          <circle cx="12" cy="12" r="4.3" />
          <path d="M12 1v2.5m0 17V23M1 12h2.5m17 0H23M4.2 4.2 6 6m12 12 1.8 1.8M4.2 19.8 6 18M18 6l1.8-1.8" />
        </g>
        <path className="moon" d="M20.9 14.2A9.2 9.2 0 0 1 9.8 3.1a9.1 9.1 0 1 0 11.1 11.1Z" />
      </svg>
    </button>
  );
}
