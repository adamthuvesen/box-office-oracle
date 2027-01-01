import { createContext, useContext, useState, type ReactNode } from "react";
import { useSearchParams } from "next/navigation";
import {
  amountText as usd,
  comparisonFilms,
  lookup,
  type MovieRecord as Movie,
} from "@/lib/box-office";
import { Btn, Icon, Modal } from "../edition/controls";

const Selection = createContext<{
  picked: Movie[];
  toggle: (m: Movie) => void;
  review: (movies: Movie[]) => void;
} | null>(null);

export function Pick({ movie, label = false }: { movie: Movie; label?: boolean }) {
  const selection = useContext(Selection);
  if (!selection) return null;
  const on = selection.picked.includes(movie);
  const full = !on && selection.picked.length === 4;
  const title = full
    ? "Review comparison"
    : (on ? "Remove from comparison · " : "Compare · ") + movie.title;
  return (
    <button
      className={label ? "compareLabel" : "comparePick"}
      title={title}
      aria-label={title}
      aria-pressed={on}
      onClick={() => (full ? selection.review(selection.picked) : selection.toggle(movie))}
    >
      <Icon name={full ? "compare" : on ? "check" : "plus"} size={16} />
      {label && (on ? "Selected" : full ? "Review" : "Compare")}
    </button>
  );
}

export function ComparePair({ first, second }: { first: Movie; second: Movie }) {
  const selection = useContext(Selection);
  return (
    <button className="returnLink" onClick={() => selection?.review([first, second])}>
      <Icon name="compare" /> Compare these films
    </button>
  );
}

export function Comparisons({
  children,
  films,
  world,
}: {
  children: ReactNode;
  films: Movie[];
  world: boolean;
}) {
  const params = useSearchParams();
  const value = params.get("compare");
  const [ids, set] = useState<string[]>([]);
  const picked = comparisonFilms(films, value === null ? ids : value.split(","));
  function review(movies: Movie[] | null) {
    const url = new URL(location.href);
    if (movies) url.searchParams.set("compare", movies.map((m) => m.id).join(","));
    else {
      // Escape can follow a selection before the router has painted the new URL.
      set((url.searchParams.get("compare") ?? "").split(","));
      url.searchParams.delete("compare");
    }
    history.replaceState(null, "", url);
  }
  function toggle(movie: Movie) {
    const current =
      value === null
        ? picked
        : comparisonFilms(
            films,
            (new URL(location.href).searchParams.get("compare") ?? "").split(","),
          );
    const list = current.includes(movie)
      ? current.filter((m) => m !== movie)
      : [...current, movie].slice(0, 4);
    if (value !== null) review(list);
    else set(list.map((m) => m.id));
  }
  return (
    <Selection.Provider value={{ picked, toggle, review }}>
      {children}
      {value !== null ? (
        <Modal
          className="comparison"
          title={world ? "Compare worldwide grosses" : "Compare films"}
          close={() => review(null)}
        >
          <ComparisonBody {...{ picked, films, world, toggle }} />
        </Modal>
      ) : (
        picked.length > 0 && (
          <div className="traySpace">
            <aside className="compareTray" aria-label="Selected films">
              <Btn name="close" label="Clear comparison" onClick={() => set([])} />
              <span aria-live="polite">
                {picked.length === 1 ? picked[0].title : picked.length + " films"}
              </span>
              <button onClick={() => review(picked)}>
                <Icon name="compare" />
                {picked.length === 1 ? "Add a film" : "Compare"}
              </button>
            </aside>
          </div>
        )
      )}
    </Selection.Provider>
  );
}

function ComparisonBody({
  picked,
  films,
  world,
  toggle,
}: {
  picked: Movie[];
  films: Movie[];
  world: boolean;
  toggle: (m: Movie) => void;
}) {
  const [query, search] = useState("");
  const key = lookup(query);
  const suggestions = films
    .filter((m) => !picked.includes(m) && (!key || lookup(m.title).includes(key)))
    .slice(0, key ? 8 : 4);
  const maximum = Math.max(...picked.flatMap((m) => [m.gross, m.budget ?? 0]));
  const sorted = [...picked].sort((a, b) => b.gross - a.gross);
  const gap = sorted.length >= 2 ? sorted[0].gross - sorted[1].gross : 0;
  return (
    <div className="compareBody">
      <h2>
        {sorted.length < 2
          ? "Choose up to four films"
          : gap
            ? sorted[0].title + " leads by " + usd(gap)
            : "Tied for first"}
      </h2>
      <small>
        {world ? "Worldwide archive" : "TMDB revenue · Territories vary · 2026 provisional"} ·
        Nominal USD
      </small>
      {picked.map((m) => {
        const year = films.filter((f) => f.year === m.year);
        return (
          <div className="versus" key={m.id}>
            <div className="line">
              <strong>{m.title}</strong>
              <Btn name="close" label={"Remove " + m.title} onClick={() => toggle(m)} />
            </div>
            <small>
              #{year.indexOf(m) + 1} of {year.length} in {m.year}
              {m.budget ? " · " + Number((m.gross / m.budget).toFixed(2)) + "× budget" : ""}
            </small>
            <div className="metricPair">
              {world ? "Gross" : "Revenue"}
              <span>
                <i style={{ width: (100 * m.gross) / maximum + "%" }} />
              </span>
              <b>{usd(m.gross)}</b>
            </div>
            <div className="metricPair cost">
              Budget
              <span>{m.budget && <i style={{ width: (100 * m.budget) / maximum + "%" }} />}</span>
              <b>{m.budget ? usd(m.budget) : "—"}</b>
            </div>
          </div>
        );
      })}
      {picked.length < 4 && (
        <>
          <label className="compareSearch">
            <Icon name="search" />
            <input
              type="search"
              aria-label="Add a film"
              value={query}
              placeholder="Find another film across all years"
              onChange={(e) => search(e.target.value)}
            />
          </label>
          {suggestions.map((m) => (
            <button
              className="suggestion"
              key={m.id}
              onClick={() => {
                toggle(m);
                search("");
              }}
            >
              <Icon name="plus" size={15} />
              <span>{m.title}</span>
              <small>{m.year}</small>
            </button>
          ))}
          {!suggestions.length && <p>No other matches in this archive.</p>}
        </>
      )}
      <small>
        Ranks cover listed releases only. The budget multiple excludes marketing and theater shares,
        so it cannot tell you profit. A dash means the budget is unavailable.
      </small>
    </div>
  );
}
