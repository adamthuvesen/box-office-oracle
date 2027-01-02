"use client";
import { useEffect, useRef, useState, useSyncExternalStore, type CSSProperties } from "react";
import { useSearchParams } from "next/navigation";
import type { Watch, CloseRecord } from "@/lib/watch";
import { type Signal } from "@/lib/intelligence";
import { ThemeToggle } from "@/components/theme-toggle";
import {
  snapshotSource,
  rankFilms,
  displayFilms,
  type Film,
  type Order,
  type Slate,
} from "@/lib/slate";
import { Icon, Explore, Menu, Brand, Sections } from "./controls";
import { EditionFeature, EditionIndex } from "./slate";
import {
  additions,
  rankReleases,
  initialFilter,
  type Calendar,
  type Release,
} from "@/lib/calendar";
import { ReleaseDossier, ReleaseIndex } from "./calendar";
import { EditionDossier } from "./dossier";

const accents = [
  "#ffab83",
  "#b4d8ff",
  "#cbe59a",
  "#f4bfaa",
  "#aee6e8",
  "#efc484",
  "#f2ac75",
  "#9cdfff",
  "#ff9bc6",
  "#c7bcff",
];
const key = "oracle.shortlist.2027";
function subscribe(notify: () => void) {
  window.addEventListener("storage", notify);
  window.addEventListener(key, notify);
  return () => {
    window.removeEventListener("storage", notify);
    window.removeEventListener(key, notify);
  };
}
function bookmarks() {
  try {
    return localStorage.getItem(key) ?? "";
  } catch {
    return "";
  }
}
function useShortlist() {
  const [fallback, setFallback] = useState<string>();
  const ids = useSyncExternalStore(subscribe, bookmarks, () => "");
  const saved = (fallback ?? ids)
    .split(",")
    .filter((v) => /^\d$/.test(v))
    .map(Number);
  function mark(id: number) {
    const value = (saved.includes(id) ? saved.filter((v) => v !== id) : [...saved, id]).join(",");
    try {
      localStorage.setItem(key, value);
      window.dispatchEvent(new Event(key));
      setFallback(undefined);
    } catch {
      setFallback(value);
    }
  }
  return { saved, mark };
}
function updatePageTitle(title: string) {
  document.title = title + " · Box Office Oracle";
}
function focusSlate() {
  document.querySelector(".forecastPage .ledger")?.scrollIntoView();
  document.querySelector<HTMLElement>(".forecastPage .ledger h2")?.focus({ preventScroll: true });
}
export function Edition({
  slate,
  calendar,
  signals,
  watches,
  record,
  now,
}: {
  slate: Slate;
  calendar: Calendar | null | undefined;
  signals: Signal[];
  watches: Watch[];
  record?: CloseRecord;
  now: number;
}) {
  const params = useSearchParams();
  const source = snapshotSource(slate, params.get("source"));
  const films = rankFilms(slate, source);
  const { saved, mark } = useShortlist();
  const [only, filter] = useState(false);
  const [sort, order] = useState<Order>("rank");
  const [feature, highlight] = useState<number>();
  const [modal, open] = useState<"method" | "menu" | null>(null);
  const selected = films.find((v) => String(v.id) === params.get("film"));
  const extra = additions(calendar, films);
  const current = source === snapshotSource(slate, null);
  const merged = rankReleases(
    current ? films : rankFilms(slate, snapshotSource(slate, null)),
    extra,
  );
  const listing = selected
    ? undefined
    : merged.find((r) => r.release?.id === params.get("release"));
  const release = listing?.release;
  const detail = selected ?? release;
  const [filters, setFilters] = useState(initialFilter);
  const featured = !extra.length || only || !current || params.get("view") === "featured";
  const film = selected ?? films.find((v) => v.id === feature) ?? films[0];
  const rows = displayFilms(films, sort, only ? saved : null);
  const origin = useRef<{ y: number; focus: string; source: string } | null>(null);
  const previous = useRef(detail?.id);
  function read(v: Film | Release) {
    const url = new URL(location.href);
    url.searchParams.delete("release");
    url.searchParams.delete("film");
    url.searchParams.set(typeof v.id === "number" ? "film" : "release", String(v.id));
    if (detail) {
      history.replaceState(null, "", url);
      return;
    }
    origin.current = {
      y: window.scrollY,
      source,
      focus: document.activeElement?.matches("[data-release]")
        ? '[data-release="' +
          CSS.escape(document.activeElement.getAttribute("data-release") ?? "") +
          '"]'
        : document.activeElement?.matches(".nextCheckpoint")
          ? ".nextCheckpoint"
          : document.activeElement?.matches(".entry")
            ? '[data-film="' + v.id + '"]'
            : ".readFilm",
    };
    history.pushState(null, "", url);
  }
  function back() {
    if (origin.current?.source === source) {
      history.back();
      return;
    }
    const url = new URL(location.href);
    url.searchParams.delete("film");
    url.searchParams.delete("release");
    history.replaceState(null, "", url);
  }
  function browse(flag: boolean) {
    filter(flag);
    if (detail) {
      origin.current = null;
      back();
    } else requestAnimationFrame(focusSlate);
  }
  function showFeatured(show: boolean) {
    const url = new URL(location.href);
    if (show) url.searchParams.set("view", "featured");
    else {
      url.searchParams.delete("view");
      url.searchParams.delete("source");
    }
    filter(false);
    history.replaceState(null, "", url);
  }
  function changeSource(value: string) {
    const url = new URL(location.href);
    url.searchParams.set("view", "featured");
    if (value === "frozen" || value === "early") url.searchParams.set("source", value);
    else url.searchParams.delete("source");
    history.replaceState(null, "", url);
    highlight(undefined);
  }
  useEffect(() => {
    const prior = history.scrollRestoration;
    history.scrollRestoration = "manual";
    return () => {
      history.scrollRestoration = prior;
    };
  }, []);
  useEffect(() => {
    updatePageTitle(detail?.title ?? "The 2027 slate");
    if (previous.current === detail?.id) return;
    previous.current = detail?.id;
    if (detail?.id !== undefined) {
      window.scrollTo(0, 0);
      document
        .querySelector<HTMLElement>(".forecastPage .marquee h1")
        ?.focus({ preventScroll: true });
      return;
    }
    const position = origin.current;
    if (!position) {
      focusSlate();
      return;
    }
    const target = document.querySelector<HTMLElement>(position.focus);
    if (!target) {
      focusSlate();
      return;
    }
    window.scrollTo(0, position.y);
    target.focus({ preventScroll: true });
  }, [detail?.id, detail?.title]);
  return (
    <div className="edition">
      <div
        className="annual forecastPage"
        style={{ "--night-tone": accents[film.id] } as CSSProperties}
      >
        <div className="wrap editorialHeader">
          <header className="line">
            <Brand />
            <Sections active="Forecasts" />
            <button
              className="bookmarks icon"
              aria-label="Shortlist"
              title="Shortlist"
              onClick={() => browse(!only)}
              aria-pressed={only}
            >
              <Icon name="save" fill={only} size={18} />
            </button>
            {!release && (
              <div className="sourceBar">
                <select
                  aria-label="Forecast snapshot"
                  value={source}
                  onChange={(e) => changeSource(e.target.value)}
                >
                  {slate.films[0]?.retention && (
                    <option value="retention">
                      {slate.paths ? "Research preview" : "Franchise forecast"}
                    </option>
                  )}
                  <option value="early">Early challenger</option>
                  <option value="frozen">Original research</option>
                </select>
              </div>
            )}
            <ThemeToggle />
            <Explore open={() => open("menu")} />
          </header>
        </div>
        <main>
          {release && listing && calendar ? (
            <ReleaseDossier
              release={release}
              key={release.id}
              overall={listing.overall}
              asOf={calendar.asOf}
              back={back}
            />
          ) : (
            <>
              <EditionFeature
                {...{ film, films, read, mark, back, source }}
                count={!featured ? merged.length : undefined}
                detail={!!selected}
                step={selected ? read : (v) => highlight(v.id)}
                saved={saved.includes(film.id)}
              />
              {slate.stageError && source === "retention" && (
                <p className="wrap" role="status">
                  Featured updates could not be verified. Showing the original estimates.
                </p>
              )}
              {!detail &&
                (extra.length ? (
                  <div className="wrap releaseTabs" role="group" aria-label="Slate view">
                    <button aria-pressed={!featured} onClick={() => showFeatured(false)}>
                      All releases <span>{merged.length}</span>
                    </button>
                    <button aria-pressed={featured && !only} onClick={() => showFeatured(true)}>
                      Featured <span>{films.length}</span>
                    </button>
                    <button aria-pressed={only} onClick={() => browse(true)}>
                      Shortlist <span>{saved.length}</span>
                    </button>
                  </div>
                ) : calendar === undefined ? (
                  <small className="wrap" role="status">
                    The release calendar could not be validated. Showing featured films.
                  </small>
                ) : null)}
              {!detail && params.has("release") && (
                <p className="wrap" role="status">
                  This release is unavailable in the current calendar.
                </p>
              )}
              {selected ? (
                <EditionDossier
                  asOf={slate.asOf}
                  now={now}
                  watch={watches.find(
                    (w) =>
                      w.id === film.id &&
                      w.title === film.title &&
                      w.base === film.cases[0].value &&
                      w.proxy === film.borrowed,
                  )}
                  signal={signals.find((s) => s.id === film.id && s.title === film.title)}
                  key={source + film.id}
                  f={film}
                  back={back}
                  source={source}
                />
              ) : !featured && calendar ? (
                <ReleaseIndex
                  rows={merged}
                  filter={filters}
                  change={setFilters}
                  asOf={calendar.asOf}
                  open={read}
                />
              ) : (
                <EditionIndex
                  now={now}
                  record={record}
                  {...{ rows, saved, mark, read, only, filter, order, sort, source }}
                  scale={Math.max(...films.map((v) => Math.max(v.hi, v.base))) * 1.04}
                />
              )}
            </>
          )}
        </main>
        <footer className="line wrap">
          <span>Worldwide USD · Featured estimates began {slate.asOf}</span>
          <button onClick={() => open("method")}>
            Method <Icon name="info" size={16} />
          </button>
        </footer>
        {modal && <Menu method={modal === "method"} close={() => open(null)} />}
      </div>
    </div>
  );
}
