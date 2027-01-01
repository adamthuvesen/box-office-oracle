"use client";
import { useEffect, useRef, useState, type CSSProperties } from "react";
import { useSearchParams } from "next/navigation";
import { Plate, Years, Genres } from "./overview";
import Link from "next/link";
import { Brand, Sections, Btn, Explore, Menu, Icon } from "../edition/controls";
import { nextFilms } from "@/lib/slate";
import { Benchmarks, Trajectory } from "./context";
import { Comparisons, Pick } from "./compare";
import { ThemeToggle } from "../theme-toggle";
import {
  amountText as usd,
  unpack,
  orderFilms,
  yearlyLeaders,
  seriesList,
  lookup,
  type Records,
  type MovieRecord as Movie,
  type Series,
} from "@/lib/box-office";

const count = (n: number) => n.toLocaleString("en-US");
const palette = [
  "#ffab83",
  "#bcddff",
  "#cbe59a",
  "#f4bfaa",
  "#aee6e8",
  "#efc484",
  "#f2ac75",
  "#9cdfff",
  "#ff9bc6",
  "#c7bcff",
  "#ffab78",
];
const artIndex = (key: string) => Array.from(key).reduce((a, c) => a + c.charCodeAt(0), 0) % 10;
const numberText = (n: number) => n.toString().padStart(2, "0");
type Update = (values: Record<string, string>) => void;
type Open = (movie: Movie) => void;

function Timeline({
  leaders,
  year,
  choose,
}: {
  leaders: Movie[];
  year: string;
  choose: (year: string) => void;
}) {
  const [hover, preview] = useState<Movie>();
  const highest = leaders.reduce((a, b) => (a.gross > b.gross ? a : b));
  const active = hover ?? leaders.find((f) => String(f.year) === year) ?? highest;
  return (
    <div className="timeline" onMouseLeave={() => preview(undefined)}>
      <div className="line">
        <button className="micro yearlyLink" onClick={() => choose("years")}>
          Yearly leaders <Icon name="up" size={12} />
        </button>
        <span className="readout">
          <b>{active.year}</b>
          <span title={active.title}>{active.title}</span> · {usd(active.gross)}
        </span>
      </div>
      <div className="columns" role="group" aria-label="Leading film by release year">
        {leaders.map((v, i) => (
          <button
            key={v.year}
            aria-label={v.year + " · " + v.title + " · " + usd(v.gross)}
            aria-pressed={year === String(v.year)}
            className={v === active ? "highlighted" : ""}
            onMouseEnter={() => preview(v)}
            onBlur={() => preview(undefined)}
            onFocus={() => preview(v)}
            onClick={() => choose(String(v.year))}
            tabIndex={v === (leaders.find((f) => String(f.year) === year) ?? highest) ? 0 : -1}
            onKeyDown={(e) => {
              if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
                e.preventDefault();
                const step = e.key === "ArrowRight" ? 1 : -1;
                e.currentTarget.parentElement
                  ?.querySelectorAll("button")
                  [(i + step + leaders.length) % leaders.length].focus();
              }
            }}
          >
            <span style={{ height: (100 * v.gross) / highest.gross + "%" }} />
          </button>
        ))}
      </div>
      <div className="ticks mono">
        {leaders.map((v, i) =>
          !i || i === leaders.length - 1 || (v.year % 10 === 0 && i < leaders.length - 4) ? (
            <span key={v.year} style={{ left: (i / (leaders.length - 1)) * 100 + "%" }}>
              {v.year}
            </span>
          ) : null,
        )}
      </div>
    </div>
  );
}

function MovieTable({
  rows,
  open,
  offset = 0,
  world = false,
  ranking,
  scale,
}: {
  rows: Movie[];
  open: Open;
  offset?: number;
  world?: boolean;
  ranking?: Movie[];
  scale?: number;
}) {
  const max = scale ?? Math.max(...rows.map((r) => r.gross));
  return (
    <div className="chartTable movieList">
      <div className="chartGrid micro">
        <span>#</span>
        <span>Film</span>
        <span>Year</span>
        <span>Budget</span>
        <span>{world ? "Worldwide" : "Revenue"}</span>
        <span title="Select films to compare">
          <Icon name="compare" size={14} />
        </span>
      </div>
      {rows.map((r, i) => {
        const rank = ranking ? ranking.indexOf(r) + 1 : i + offset + 1;
        return (
          <div className="movieLine" key={r.id}>
            <button className="chartGrid resultRow" data-movie={r.id} onClick={() => open(r)}>
              <span className={rank <= 3 ? "mono topRank" : "mono"}>{numberText(rank)}</span>
              <span className="chartName">
                {r.title}
                <small>
                  <span className="phoneYear">
                    {r.year}
                    {r.genres.length ? " · " : ""}
                  </span>
                  {r.genres.slice(0, 3).join(" · ")}
                  {r.replay && <span className="replayMark"> · Replay</span>}
                </small>
              </span>
              <span>{r.year}</span>
              <span>{r.budget ? usd(r.budget) : "—"}</span>
              <span className="chartGross">
                <span aria-hidden="true">
                  <i style={{ width: (100 * r.gross) / max + "%" }} />
                </span>
                <b title={"$" + count(r.gross)}>{usd(r.gross)}</b>
              </span>
              <span />
            </button>
            <Pick movie={r} />
          </div>
        );
      })}
    </div>
  );
}

function SeriesTable({
  groups,
  select,
  offset,
}: {
  groups: Series[];
  select: (s: Series) => void;
  offset: number;
}) {
  return (
    <div className="chartTable">
      <div className="seriesGrid micro">
        <span>#</span>
        <span>Franchise</span>
        <span>Films</span>
        <span>By release</span>
        <span>Revenue</span>
        <span />
      </div>
      {groups.map((s, i) => (
        <button
          key={s.id}
          data-group={s.id}
          className="seriesGrid resultRow"
          onClick={() => select(s)}
        >
          <span className="mono">{numberText(i + 1 + offset)}</span>
          <span className="chartName">
            {s.title}
            <small>
              {s.rows[0].year}–{s.rows.at(-1)?.year} · {s.rows.length} films
            </small>
          </span>
          <span>{s.rows.length}</span>
          <span className="miniSeries" aria-hidden="true">
            {s.rows.map((f) => (
              <i
                key={f.id}
                style={{
                  height: Math.max(3, (100 * f.gross) / s.peak.gross) + "%",
                  opacity: f === s.peak ? 1 : 0.45,
                }}
              />
            ))}
          </span>
          <span className="chartGross">
            <b>{usd(s.gross)}</b>
          </span>
          <Icon name="up" size={15} />
        </button>
      ))}
    </div>
  );
}

function RecordPage({
  film,
  series,
  films,
  world,
  open,
  back,
  showSeries,
  art,
}: {
  film?: Movie;
  series?: Series;
  films: Movie[];
  world: boolean;
  open: Open;
  back: () => void;
  showSeries: (s: Series) => void;
  art: number;
}) {
  if (!film && !series)
    return (
      <div className="wrap empty">
        <h1>Record unavailable</h1>
        <button className="cta" onClick={back}>
          Return to charts
        </button>
      </div>
    );
  const inYear = film ? films.filter((f) => f.year === film.year) : [];
  const other = film ? inYear.filter((f) => f.id !== film.id).slice(0, 5) : [];
  const gross = film?.gross ?? series?.gross ?? 0;
  const projected = series ? nextFilms[series.id] : undefined;
  const title = film?.title ?? series?.title ?? "";
  return (
    <>
      <Plate art={art}>
        <div className="bill">
          <div className="billDate micro">
            <button onClick={back}>
              <Icon name="prev" size={16} />
              Back
            </button>
            <i />
            {film ? film.year + " release" : "Franchise"}
          </div>
          <h1 tabIndex={-1} className={title.length > 20 ? "twoLines" : ""}>
            {title}
          </h1>
          <p>
            {film
              ? film.genres.join(" · ")
              : series?.rows.length +
                " films in the catalog · " +
                series?.rows[0].year +
                "–" +
                series?.rows.at(-1)?.year}
          </p>
          <div className="facts">
            <div>
              <small className="micro">{world ? "Worldwide gross" : "Reported revenue"}</small>
              <b title={"$" + count(gross)}>{usd(gross)}</b>
            </div>
            {film ? (
              <div className="bounds">
                <small className="micro">Budget</small>
                <b>{film.budget ? usd(film.budget) : "—"}</b>
              </div>
            ) : null}
            {film && <Pick movie={film} label />}
          </div>
        </div>
      </Plate>
      <div className="wrap profileBody">
        {film && (
          <section className="profileStory chapter">
            <div>
              <div className="micro">
                {world ? "Worldwide archive" : "TMDB snapshot"} · {film.year}
              </div>
              <h2>
                #{inYear.indexOf(film) + 1} of {count(inYear.length)} films
              </h2>
              <p>
                {film.title} ranks #{count(films.indexOf(film) + 1)} among {count(films.length)}{" "}
                films in this {world ? "worldwide sample" : "catalog"}.{" "}
                {film.budget
                  ? "Reported receipts were " +
                    Number((film.gross / film.budget).toFixed(2)) +
                    "× its production budget. That ratio does not measure profit. Marketing costs and theater shares also matter."
                  : "No reliable production budget is listed."}
              </p>
              {film.year === 2026 && <p>December 29 snapshot. Receipts may still change.</p>}
              {film.replay && (
                <p>
                  The historical four-week replay estimated <strong>{usd(film.replay)}</strong>.
                  This is a retrospective estimate using earlier releases, separate from the 2027
                  budget scenarios.
                </p>
              )}
            </div>
            <Benchmarks film={film} year={inYear} open={open} />
          </section>
        )}
        {series && (
          <section className="profileStory">
            <div className="chapter">
              <div>
                <div className="line">
                  <div className="micro">Franchise history</div>
                  {film && (
                    <button className="returnLink" onClick={() => showSeries(series)}>
                      View series <Icon name="up" size={14} />
                    </button>
                  )}
                </div>
                <h2>{film ? series.title : "The high point"}</h2>
                <p>
                  {series.peak.title} leads this collection at {usd(series.peak.gross)}.
                </p>
                <small>
                  TMDB · Listed releases only. Revenue may differ from the worldwide figures used in
                  forecasts.{" "}
                  {series.rows.some((r) => r.year === 2026) ? "2026 figures are provisional." : ""}
                </small>
              </div>
              <Trajectory series={series} open={open} />
            </div>
            <div className="seriesPlot">
              {series.rows.map((m) => (
                <div className="seriesLine" key={m.id}>
                  <button onClick={() => open(m)} disabled={m === film}>
                    <span>{m.year}</span>
                    <span>{m.title}</span>
                    <i style={{ width: (100 * m.gross) / series.peak.gross + "%" }} />
                    <b>{usd(m.gross)}</b>
                  </button>
                  <Pick movie={m} />
                </div>
              ))}
            </div>
            {projected !== undefined && (
              <Link className="returnLink" href={"/forecasts?film=" + projected}>
                Explore the 2027 forecast <Icon name="up" size={16} />
              </Link>
            )}
          </section>
        )}
        {film && other.length > 0 && (
          <section className="profileStory">
            <h2>Also in {film.year}</h2>
            <MovieTable ranking={inYear} rows={other} open={open} world={world} />
          </section>
        )}
        <button className="returnLink" onClick={back}>
          <Icon name="prev" />
          Back
        </button>
      </div>
    </>
  );
}

function Listings({
  films,
  world,
  series,
  open,
  select,
  update,
  art,
}: {
  films: Movie[];
  world: boolean;
  series: Series[] | null;
  open: Open;
  select: (s: Series) => void;
  update: Update;
  art: number;
}) {
  const params = useSearchParams();
  const leaders = yearlyLeaders(films);
  const recent = leaders.slice(-3).reverse();
  const [query, search] = useState(params.get("q") ?? "");
  const sort = params.get("sort") ?? "gross";
  const replays = world && params.get("replay") === "1";
  const finder = useRef<HTMLInputElement>(null);
  useEffect(() => {
    function shortcut(e: KeyboardEvent) {
      if (
        e.key !== "/" ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        document.querySelector("dialog[open]") ||
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLSelectElement
      )
        return;
      e.preventDefault();
      finder.current?.focus();
      finder.current?.select();
    }
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  }, []);
  const year = lookup(query)
    ? "all"
    : (params.get("year") ?? (world ? "all" : String(recent[0].year)));
  const genre = params.get("genre") ?? "";
  const genres = [...new Set(films.flatMap((f) => f.genres))].sort();
  const normalized = lookup(query);
  const allYears = year === "all" || !!normalized;
  const cohort = allYears ? films : films.filter((f) => String(f.year) === year);
  const filtered = cohort.filter(
    (f) =>
      (!replays || f.replay) &&
      (!genre || f.genres.includes(genre)) &&
      (!normalized || lookup(f.title).includes(normalized)),
  );
  const groups = series?.filter(
    (s) =>
      !normalized ||
      lookup(s.title).includes(normalized) ||
      s.rows.some((f) => lookup(f.title).includes(normalized)),
  );
  const ordered = orderFilms(filtered, sort);
  const size = groups?.length ?? filtered.length;
  const limit = 20;
  const page = Math.min(
    Math.max(1, Math.trunc(Number(params.get("page"))) || 1),
    Math.max(Math.ceil(size / limit), 1),
  );
  const offset = (page - 1) * limit;
  const billion = cohort.filter((f) => f.gross >= 1e9).length;
  function choose(value: string) {
    if (value === "years") {
      window.scrollTo(0, 0);
      update({ view: "years", q: "", page: "", genre: "", replay: "", sort: "" });
      return;
    }
    search("");
    update({ year: value, q: "", page: "" });
  }
  function jump(n: number) {
    update({ page: String(n) });
    document.getElementById(world ? "world-charts" : "charts")?.scrollIntoView();
  }
  const title = series ? "Franchises" : world ? "Worldwide" : "Box office";
  return (
    <>
      <Plate art={art}>
        <div className="bill">
          <div className="billDate micro">
            {series ? "Film collections" : world ? "Worldwide archive" : "Release charts"}
            <i />
            {leaders[0].year}–{recent[0].year}
          </div>
          <h1>
            {title} <em>{series ? "" : year === "all" ? "" : year}</em>
          </h1>
          <p>
            {series ? (
              count(series.length) +
              " collections with at least two releases. See how each installment contributed to the series."
            ) : world ? (
              "Explore " +
              count(films.length) +
              " films with explicitly worldwide grosses, including " +
              count(films.filter((f) => f.replay).length) +
              " historical forecast comparisons."
            ) : cohort[0] ? (
              <>
                <button className="leadName" onClick={() => open(cohort[0])}>
                  {cohort[0].title}
                </button>{" "}
                leads with <strong>{usd(cohort[0].gross)}</strong>.{" "}
                {billion
                  ? count(billion) + " of " + count(cohort.length) + " releases reached $1B."
                  : count(cohort.length) +
                    (cohort.length === 1 ? " release" : " releases") +
                    " in this snapshot."}
              </>
            ) : (
              "No releases available for this year."
            )}
          </p>
          <Link
            className="returnLink"
            href={series ? "/franchises" : world ? "/box-office" : "/worldwide"}
          >
            {series
              ? "Franchise strength"
              : world
                ? "Release charts through 2026"
                : "Worldwide archive · 1980–2023"}{" "}
            <Icon name="up" size={14} />
          </Link>
          {series && groups?.[0] && (
            <button className="returnLink" onClick={() => select(groups[0])}>
              Explore {groups[0].title} <Icon name="up" />
            </button>
          )}
          {!series && (
            <div className="yearStrip">
              {recent.map((v) => (
                <button
                  key={v.year}
                  aria-pressed={year === String(v.year) && !normalized}
                  onClick={() => choose(String(v.year))}
                >
                  {v.year}
                </button>
              ))}
              <button aria-pressed={year === "all"} onClick={() => choose("all")}>
                All years
              </button>
              <select
                aria-label="Choose year"
                value={recent.some((r) => String(r.year) === year) || year === "all" ? "" : year}
                onChange={(e) => choose(e.target.value)}
              >
                <option disabled value="">
                  Earlier
                </option>
                {leaders
                  .slice(0, -3)
                  .reverse()
                  .map((f) => (
                    <option key={f.id} value={f.year}>
                      {f.year}
                    </option>
                  ))}
              </select>
            </div>
          )}
        </div>
        {!series && <Timeline leaders={leaders} year={year} choose={choose} />}
      </Plate>
      <section className="wrap ledger" id={world ? "world-charts" : "charts"}>
        <div className={series ? "ledgerHead line" : "ledgerHead line filmFilters"}>
          <h2>
            {normalized
              ? "Results"
              : series
                ? "Leading series"
                : sort === "gross"
                  ? "Top films"
                  : "Films"}{" "}
            <sup>{count(size)}</sup>
          </h2>
          <div className="finder">
            <label>
              <Icon name="search" size={16} />
              <input
                ref={finder}
                aria-label={series ? "Search franchises" : "Search films across all years"}
                type="search"
                placeholder={series ? "Find a franchise" : "Search all years"}
                value={query}
                onChange={(e) => {
                  search(e.target.value);
                  update({ q: e.target.value, page: "" });
                }}
              />
              {!query && <kbd>/</kbd>}
            </label>
            {!series && (
              <select
                aria-label="Genre"
                value={genre}
                onChange={(e) => update({ genre: e.target.value, page: "" })}
              >
                <option value="">All genres</option>
                {genres.map((g) => (
                  <option key={g}>{g}</option>
                ))}
              </select>
            )}
            {!series && (
              <select
                aria-label="Order films"
                value={sort}
                onChange={(e) => update({ sort: e.target.value, page: "" })}
              >
                <option value="gross">{world ? "By gross" : "By revenue"}</option>
                <option value="budget">By budget</option>
                <option value="recent">Newest</option>
                <option value="title">Title A–Z</option>
              </select>
            )}
            {world && (
              <button
                className="replayFilter"
                aria-pressed={replays}
                onClick={() => update({ replay: replays ? "" : "1", page: "" })}
              >
                {replays && <Icon name="check" size={14} />}Replays only
              </button>
            )}
          </div>
        </div>
        <small className="historyNote">
          {world
            ? "Nominal USD · Selected worldwide results only. Coverage varies by year."
            : series
              ? "TMDB collections · Revenue for listed films only, in nominal USD."
              : "TMDB · USD · Worldwide coverage unconfirmed."}
          {!series && sort !== "gross" ? " # shows revenue rank." : ""}
          {!world && (year === "2026" || allYears || series)
            ? " 2026 provisional through Dec 29."
            : ""}{" "}
          {!series && (
            <button
              className="genreLink"
              onClick={() => {
                update({ view: "genres", year, q: "", genre: "", page: "", replay: "", sort: "" });
                window.scrollTo(0, 0);
              }}
            >
              Genre charts <Icon name="up" size={12} />
            </button>
          )}
        </small>
        {size ? (
          groups ? (
            <SeriesTable
              groups={groups.slice(offset, offset + limit)}
              select={select}
              offset={offset}
            />
          ) : (
            <MovieTable
              rows={ordered.slice(offset, offset + limit)}
              scale={filtered[0]?.gross}
              ranking={sort !== "gross" ? filtered : undefined}
              open={open}
              offset={offset}
              world={world}
            />
          )
        ) : (
          <div className="empty">
            <h3>No matching {series ? "franchises" : "films"}</h3>
            <button
              className="cta"
              onClick={() => {
                search("");
                update({ year: "all", genre: "", replay: "", q: "", page: "", sort: "" });
              }}
            >
              Clear filters
            </button>
          </div>
        )}
        {size > limit && (
          <div className="line pageTurns">
            <span>
              Showing {count(offset + 1)}–{count(Math.min(offset + limit, size))} of {count(size)}
            </span>
            <div className="steps">
              <Btn
                label="Previous page"
                name="prev"
                disabled={page === 1}
                onClick={() => jump(page - 1)}
              />
              <Btn
                name="next"
                label="Next page"
                disabled={offset + limit >= size}
                onClick={() => jump(page + 1)}
              />
            </div>
          </div>
        )}
      </section>
    </>
  );
}

export function History({
  data,
  world,
  invalid,
}: {
  data: Records | null;
  world: boolean;
  invalid: boolean;
}) {
  const container = useRef<HTMLDivElement>(null);
  const params = useSearchParams();
  const films = data ? unpack(data) : [];
  const series = world ? [] : seriesList(films);
  const collections = !world && params.get("view") === "franchises";
  const years = params.get("view") === "years";
  const genres = params.get("view") === "genres";
  function pickGenre(genre: string, year: string) {
    update({ genre, year, view: "", page: "", replay: "", sort: "", q: "" }, true);
    window.scrollTo(0, 0);
  }
  const movie = films.find((f) => f.id === params.get("movie"));
  const group = series.find((s) =>
    movie ? movie.group === s.id : String(s.id) === params.get("group"),
  );
  const detail = params.get("movie") ?? params.get("group");
  const [menu, show] = useState(false);
  const origin = useRef<{ y: number; focus: string; detail: string | null }[]>([]);
  const prior = useRef(detail);
  function update(values: Record<string, string>, push = false) {
    const url = new URL(location.href);
    for (const [key, value] of Object.entries(values)) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    if (push) {
      const active = document.activeElement;
      origin.current.push({
        detail,
        y: window.scrollY,
        focus:
          active instanceof HTMLElement
            ? active.dataset.movie
              ? '[data-movie="' + active.dataset.movie + '"]'
              : active.dataset.group
                ? '[data-group="' + active.dataset.group + '"]'
                : ""
            : "",
      });
      history.pushState(null, "", url);
    } else history.replaceState(null, "", url);
  }
  function pickYear(year: string) {
    update({
      view: year === "years" ? "years" : "",
      year: year === "years" ? "" : year,
      genre: "",
      page: "",
      q: "",
    });
    window.scrollTo(0, 0);
  }
  function open(m: Movie) {
    if (m === movie) return;
    update({ movie: m.id, group: "" }, true);
  }
  function select(s: Series) {
    update({ group: String(s.id), movie: "" }, true);
  }
  function back() {
    if (origin.current.length) history.back();
    else update({ group: "", movie: "" });
  }
  useEffect(() => {
    if (prior.current === detail) return;
    prior.current = detail;
    const last = origin.current.at(-1);
    if (detail && last?.detail === detail) {
      origin.current.pop();
      window.scrollTo(0, last.y);
      return;
    }
    if (detail) {
      window.scrollTo(0, 0);
      container.current?.querySelector<HTMLElement>("h1")?.focus({ preventScroll: true });
      return;
    }
    const position = origin.current[0];
    origin.current = [];
    window.scrollTo(0, position?.y ?? 0);
    if (position?.focus?.trim())
      container.current?.querySelector<HTMLElement>(position.focus)?.focus({ preventScroll: true });
  }, [detail]);
  useEffect(() => {
    const headline = container.current?.querySelector("h1")?.textContent?.trim();
    if (headline) document.title = headline + " · Box Office Oracle";
  }, [params]);
  const art = detail ? artIndex(detail) : genres ? 2 : world ? 3 : collections ? 0 : years ? 1 : 10;
  return (
    <div ref={container} className="edition">
      <div className="annual historyPage" style={{ "--night-tone": palette[art] } as CSSProperties}>
        <div className="wrap editorialHeader">
          <header className="line">
            <Brand />
            <Sections
              active={
                world ? "Worldwide" : collections || (!movie && group) ? "Franchises" : "Box office"
              }
            />
            <ThemeToggle />
            <Explore open={() => show(true)} />
          </header>
        </div>
        <Comparisons films={films} world={world}>
          <main>
            {!data ? (
              <div className="wrap missing">
                <h1>
                  {invalid ? "Unable to validate this snapshot" : "This snapshot isn’t available"}
                </h1>
                <p>
                  Open the other archive or explore the 2027 slate while this source is unavailable.
                </p>
                <Link className="returnLink" href={world ? "/box-office" : "/worldwide"}>
                  Open {world ? "box office" : "worldwide archive"} <Icon name="next" />
                </Link>
              </div>
            ) : detail ? (
              <RecordPage
                {...{
                  films,
                  film: movie,
                  series: group,
                  world,
                  open,
                  back,
                  showSeries: select,
                  art,
                }}
              />
            ) : genres ? (
              <Genres films={films} world={world} choose={pickGenre} />
            ) : years ? (
              <Years {...{ films, world, choose: pickYear, art }} />
            ) : (
              <Listings
                key={String(collections)}
                {...{
                  films,
                  world,
                  series: collections ? series : null,
                  open,
                  select,
                  update,
                  art,
                }}
              />
            )}
          </main>
          <footer className="wrap">
            <div className="line">
              <span>
                {world ? "Worldwide archive" : "TMDB release snapshot"} · {data?.date}
              </span>
              <Link href="/forecasts">
                2027 forecasts <Icon name="up" size={14} />
              </Link>
            </div>
            <details>
              <summary>Sources and coverage</summary>
              {world ? (
                <p>
                  Local research archive from Wikidata and DBpedia. Rankings use only titles with
                  explicitly worldwide USD grosses from 1980–2023. Reports can include revisions or
                  reissues. Where available, retrospective four-week estimates use the same gross
                  definition. The 2024–2026 release charts use a different source.
                </p>
              ) : (
                <p>
                  Local TMDB snapshot of theatrical releases from 1980–2026 with a runtime of at
                  least 60 minutes and reported revenue of at least $5M. Revenue is grouped by
                  release year, in nominal USD. Reporting dates and territories may vary. Totals
                  cover only listed films. Budgets below $10K are omitted. These records are for
                  browsing only and never enter the forecast model. This product uses the TMDB API
                  but is not endorsed or certified by TMDB.
                </p>
              )}
            </details>
          </footer>
        </Comparisons>
        {menu && <Menu method={false} close={() => show(false)} />}
      </div>
    </div>
  );
}
