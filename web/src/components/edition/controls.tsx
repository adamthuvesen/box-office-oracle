import { useState, useEffect, useRef, type ReactNode, type ButtonHTMLAttributes } from "react";
import Link from "next/link";
import type { Film } from "@/lib/slate";
import { num } from "@/lib/slate";

const icons = {
  check: "M4 13l5 5L20 6",
  plus: "M12 4v16M4 12h16",
  compare: "M4 9v11h5V9H4zm11-5v16h5V4h-5z",
  prev: "M20 12H4m7-7-7 7 7 7",
  next: "M4 12h16m-7-7 7 7-7 7",
  up: "M5 19 19 5M6 5h13v13",
  close: "m5 5 14 14m0-14L5 19",
  save: "M5 3h14v18l-7-5-7 5z",
  menu: "M3 6h18M3 12h18M3 18h18",
  search: "M17 17l5 5M19 11a8 8 0 1 1-16 0 8 8 0 0 1 16 0",
  info: "M12 11v5m0-9v.4M12 22a10 10 0 1 1 0-20 10 10 0 0 1 0 20",
};
type IconProps = { name: keyof typeof icons; size?: number; fill?: boolean };
export function Icon({ name, size = 18, fill = false }: IconProps) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill={fill ? "currentColor" : "none"}
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={icons[name]} />
    </svg>
  );
}
export function Btn({
  name,
  label,
  fill,
  ...rest
}: IconProps & { label: string } & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button className="icon" title={label} aria-label={label} {...rest}>
      <Icon name={name} fill={fill} />
    </button>
  );
}
export function Brand() {
  return (
    <Link className="brand" href="/" aria-label="Box Office Oracle">
      <svg viewBox="0 0 40 40" width="36" height="36" aria-hidden="true">
        {Array.from({ length: 24 }, (_, i) => (
          <path
            key={i}
            d="M20 1v12"
            stroke="currentColor"
            strokeWidth="2.4"
            transform={`rotate(${i * 15} 20 20)`}
          />
        ))}
      </svg>
      <span>Box Office Oracle</span>
    </Link>
  );
}
export function Step({
  film,
  films,
  choose,
}: {
  film: Film;
  films: Film[];
  choose: (v: Film) => void;
}) {
  return (
    <div className="steps">
      <Btn
        name="prev"
        label="Previous film"
        onClick={() => choose(films[(film.rank + films.length - 2) % films.length])}
      />
      <span className="mono">
        {num(film.rank)} / {films.length}
      </span>
      <Btn name="next" label="Next film" onClick={() => choose(films[film.rank % films.length])} />
    </div>
  );
}
export function Modal({
  title,
  children,
  close,
  className,
}: {
  title: string;
  children: ReactNode;
  close: () => void;
  className?: string;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    const overflow = document.body.style.overflow;
    d.showModal();
    d.querySelector("input")?.focus();
    document.body.style.overflow = "hidden";
    return () => {
      d.close();
      document.body.style.overflow = overflow;
    };
  }, []);
  return (
    <dialog
      className={className}
      aria-label={title}
      ref={ref}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div>
        <div className="line modalHead">
          <span className="micro">{title}</span>
          <Btn name="close" label="Close" onClick={close} />
        </div>
        {children}
      </div>
    </dialog>
  );
}

export function Menu({ method, close }: { method: boolean; close: () => void }) {
  const [query, search] = useState("");
  const [batch, setBatch] = useState<{
    term: string;
    items: { title: string; kind: string; href: string }[];
    failed?: boolean;
  }>();
  const term = query.trim();
  const searching = term.length >= 2;
  useEffect(() => {
    if (!searching) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const response = await fetch("/api/find?q=" + encodeURIComponent(term), {
          signal: controller.signal,
        });
        if (!response.ok) throw Error();
        const items = await response.json();
        if (!controller.signal.aborted) setBatch({ term, items });
      } catch {
        if (!controller.signal.aborted) setBatch({ term, items: [], failed: true });
      }
    }, 150);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [term, searching]);
  const title = method ? "Reading the forecast" : "Explore Box Office Oracle";
  return (
    <Modal title={title} close={close}>
      {method ? (
        <article>
          <h2>Before opening night</h2>
          <p>
            Ten US release dates, with estimated worldwide theatrical receipts in nominal USD.
            Historical comparisons use the same worldwide measure. Missing grosses are omitted.
          </p>
          <h3>Franchise model</h3>
          <p>
            Estimates how much of the last eligible film’s worldwide gross a follow-up could retain.
            Starfighter, Gollum and the live-action Dragon sequel use related films as proxies. The
            budget scenarios keep the reference team fixed.
          </p>
          <h3>Early challenger</h3>
          <p>
            The early model ignores runtime during training and scoring. It adds a calendar entry
            for Doomsday and the approximate worldwide gross reported by Variety for Across the
            Spider-Verse. The team profile stays fixed as assumed production cost changes.
          </p>
          <h3>Frozen slate</h3>
          <p>
            The original research snapshot uses a default for missing runtime. Its scenarios also
            vary the creative team and studio profile where there are two eligible films.
          </p>
          <h3>How to read the span</h3>
          <p>
            The central estimate uses the median recorded budget of up to three recent installments
            and the original reference team. Each span covers saved runs at 70%, 100% and 135% of
            that cost. It has no probability attached. Actual spending and final gross remain
            unknown.
          </p>
          <p>
            These early estimates exclude the campaign or readership adjustments of a four-week
            forecast. Evidence for recent releases is limited, especially for animated franchises.
          </p>
          <small>
            Private research · Worldwide records from the local research archive. The separate TMDB
            release charts can differ in coverage, reporting date and gross. Original illustrations.
          </small>
        </article>
      ) : (
        <nav className="archiveMenu">
          <form action="/box-office" role="search">
            <Icon name="search" />
            <input
              name="q"
              aria-label="Search all sections"
              type="search"
              maxLength={100}
              value={query}
              onChange={(e) => search(e.target.value)}
              placeholder="Films, forecasts and franchises"
              required
            />
            <Btn type="submit" name="next" label="Find films" />
          </form>
          {searching ? (
            <div className="matches">
              <small role="status">
                {batch?.term !== term
                  ? "Searching…"
                  : batch.failed
                    ? "Search unavailable"
                    : batch.items.length
                      ? batch.items.length + " suggestions"
                      : "No results"}
              </small>
              {batch?.term === term &&
                batch.items.map((r) => (
                  <Link key={r.href} prefetch={false} href={r.href} onClick={close}>
                    <span>{r.title}</span>
                    <small>{r.kind}</small>
                  </Link>
                ))}
              <Link href={"/box-office?q=" + encodeURIComponent(term)} onClick={close}>
                Search all release charts <Icon name="next" />
              </Link>
            </div>
          ) : (
            <>
              {[
                ["", "Overview"],
                ["box-office", "Box office"],
                ["?view=years", "Year by year"],
                ["?view=genres", "Genre charts"],
                ["franchises", "Franchise strength"],
                ["box-office?view=franchises", "TMDB collections"],
                ["anticipation", "Anticipation"],
                ["accuracy", "Forecast accuracy"],
                ["worldwide", "Worldwide archive"],
                ["forecasts", "2027 forecasts"],
                ["box-office?compare=", "Compare films"],
                ["forecasts/compare", "Compare forecasts"],
              ].map(([href, label]) => (
                <Link key={href} href={"/" + href} prefetch={false} onClick={close}>
                  {label}
                  <Icon name="next" />
                </Link>
              ))}
              <details>
                <summary>Research tools</summary>
                <small>
                  These tools use separate local exports or a model connection. The Oracle includes
                  a demo.
                </small>
                {[
                  ["predict", "Ask the oracle"],
                  ["screening-room", "Screening room"],
                  ["movies", "Legacy catalog"],
                  ["stats", "Catalog statistics"],
                  ["model", "Model report"],
                ].map(([href, label]) => (
                  <Link key={href} href={"/" + href} prefetch={false} onClick={close}>
                    {label}
                    <Icon name="next" />
                  </Link>
                ))}
              </details>
            </>
          )}
        </nav>
      )}
    </Modal>
  );
}
export function Explore({ open }: { open: () => void }) {
  const ref = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    function shortcut(e: KeyboardEvent) {
      if (
        (e.metaKey || e.ctrlKey) &&
        e.key.toLowerCase() === "k" &&
        !document.querySelector("dialog[open]") &&
        ref.current?.getClientRects().length
      ) {
        e.preventDefault();
        ref.current.click();
      }
    }
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  }, []);
  return (
    <button
      className="icon"
      aria-label="Explore"
      title="Search and explore (⌘ K)"
      onClick={open}
      ref={ref}
    >
      <Icon name="search" />
    </button>
  );
}
export function Sections({
  active,
}: {
  active?: "Overview" | "Anticipation" | "Box office" | "Franchises" | "Worldwide" | "Forecasts";
}) {
  return (
    <nav className="sections" aria-label="Sections">
      {[
        ["Overview", "/"],
        ["Box office", "/box-office"],
        ["Forecasts", "/forecasts"],
        ["Franchises", "/franchises"],
        ["Anticipation", "/anticipation"],
      ].map(([label, href]) => (
        <Link
          key={href}
          href={href}
          aria-current={
            label === (active === "Worldwide" ? "Box office" : active) ? "page" : undefined
          }
          prefetch={false}
        >
          {label}
        </Link>
      ))}
    </nav>
  );
}
