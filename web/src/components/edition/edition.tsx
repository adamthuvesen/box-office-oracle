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
  signals,
  watches,
  record,
  now,
}: {
  slate: Slate;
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
  const film = selected ?? films.find((v) => v.id === feature) ?? films[0];
  const rows = displayFilms(films, sort, only ? saved : null);
  const origin = useRef<{ y: number; focus: string; source: string } | null>(null);
  const previous = useRef(selected?.id);
  function read(v: Film) {
    const url = new URL(location.href);
    url.searchParams.set("film", String(v.id));
    if (selected) {
      history.replaceState(null, "", url);
      return;
    }
    origin.current = {
      y: window.scrollY,
      source,
      focus: document.activeElement?.matches(".entry") ? '[data-film="' + v.id + '"]' : ".readFilm",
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
    history.replaceState(null, "", url);
  }
  function browse(flag: boolean) {
    filter(flag);
    if (selected) {
      origin.current = null;
      back();
    } else requestAnimationFrame(focusSlate);
  }
  function changeSource(value: string) {
    const url = new URL(location.href);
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
    updatePageTitle(selected?.title ?? "The 2027 slate");
    if (previous.current === selected?.id) return;
    previous.current = selected?.id;
    if (selected?.id !== undefined) {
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
  }, [selected?.id, selected?.title]);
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
            <div className="sourceBar">
              <select
                aria-label="Forecast snapshot"
                value={source}
                onChange={(e) => changeSource(e.target.value)}
              >
                {slate.films[0]?.retention && <option value="retention">Franchise model</option>}
                <option value="early">Early challenger</option>
                <option value="frozen">Frozen slate</option>
              </select>
            </div>
            <ThemeToggle />
            <Explore open={() => open("menu")} />
          </header>
        </div>
        <main>
          <EditionFeature
            {...{ film, films, read, mark, back, source }}
            detail={!!selected}
            step={selected ? read : (v) => highlight(v.id)}
            saved={saved.includes(film.id)}
          />
          {selected ? (
            <EditionDossier
              now={now}
              watch={watches.find(
                (w) =>
                  w.id === film.id &&
                  w.title === film.title &&
                  w.base === film.base &&
                  w.proxy === film.borrowed,
              )}
              signal={signals.find((s) => s.id === film.id && s.title === film.title)}
              key={source + film.id}
              f={film}
              back={back}
              source={source}
            />
          ) : (
            <EditionIndex
              record={record}
              {...{ rows, saved, mark, read, only, filter, order, sort, source }}
              scale={Math.max(...films.map((v) => v.hi)) * 1.04}
            />
          )}
        </main>
        <footer className="line wrap">
          <span>Worldwide USD · Early estimates · {slate.asOf}</span>
          <button onClick={() => open("method")}>
            Method <Icon name="info" size={16} />
          </button>
        </footer>
        {modal && <Menu method={modal === "method"} close={() => open(null)} />}
      </div>
    </div>
  );
}
