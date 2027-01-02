import { UpcomingCheck } from "./forecast-path";
import type { CloseRecord } from "@/lib/watch";
import Link from "next/link";
import Image from "next/image";
import {
  cash,
  span,
  date,
  num,
  closePairs,
  gapText,
  differenceText,
  type Film,
  type Order,
  type Source,
} from "@/lib/slate";
import { Icon, Step, Btn } from "./controls";
import { introduction } from "./notes";
import type { KeyboardEvent } from "react";
type Actions = { read: (v: Film) => void; mark: (id: number) => void };
type FeatureProps = Actions & {
  film: Film;
  films: Film[];
  detail: boolean;
  count?: number;
  step: (v: Film) => void;
  saved: boolean;
  back: () => void;
  source: Source;
};
const art = (f: Film) => "/slate/" + f.id + ".webp";
export function EditionFeature({
  film,
  detail,
  count,
  step,
  read,
  saved,
  mark,
  back,
  films,
  source,
}: FeatureProps) {
  const [name, subtitle] = film.title.split(": ");
  return (
    <section className="marquee">
      <div className="screenArt" key={film.id}>
        <Image
          unoptimized
          width={1800}
          height={1020}
          loading="eager"
          alt=""
          src={art(film)}
          fetchPriority="high"
        />
      </div>
      <div className="wrap">
        <div className="bill" aria-live="polite">
          <div className="billDate micro">
            {detail ? (
              <button onClick={back}>
                <Icon name="prev" size={16} />
                Back to slate
              </button>
            ) : count ? (
              <a href="#slate" className="releaseJump">
                {count} releases ↓
              </a>
            ) : (
              <span>In focus</span>
            )}
            <i />
            {date(film)} 2027 · US opening
          </div>
          <h1 className={film.title.length > 24 ? "twoLines" : ""} tabIndex={-1}>
            {name}
            {subtitle && (
              <>
                :<br /> <em>{subtitle}</em>
              </>
            )}
          </h1>
          <p>
            {film.latest
              ? (film.latest.reason ??
                (film.latest.confirmed
                  ? "Sustained readership and rising opening projections support a stronger worldwide forecast."
                  : "The latest estimate reflects evidence collected before opening. The forecast timeline shows each revision."))
              : introduction(film.id, source)}
          </p>
        </div>
        <div className="billBase line">
          <div className="facts">
            <div>
              <small className="micro">{film.latest?.stage ?? "Early"} worldwide est.</small>
              <b>{cash(film.base)}</b>
            </div>
            {detail ? (
              <div className="bounds">
                <small className="micro">Budget scenarios</small>
                <b>{span(film)}</b>
              </div>
            ) : (
              <button className="readFilm" onClick={() => read(film)}>
                Open dossier <Icon name="up" size={16} />
              </button>
            )}
          </div>
          <div className="turns">
            {detail && (
              <Btn
                name="save"
                label={saved ? "Remove from shortlist" : "Save film"}
                aria-pressed={saved}
                fill={saved}
                onClick={() => mark(film.id)}
              />
            )}
            <Step film={film} films={films} choose={step} />
          </div>
        </div>
      </div>
    </section>
  );
}

export function EditionIndex({
  rows,
  saved,
  mark,
  read,
  only,
  filter,
  sort,
  order,
  scale,
  record,
  now,
  source,
}: Actions & {
  source: Source;
  rows: Film[];
  now: number;
  record?: CloseRecord;
  saved: number[];
  only: boolean;
  filter: (only: boolean) => void;
  sort: Order;
  order: (sort: Order) => void;
  scale: number;
}) {
  const races = closePairs(rows);
  function nearest(film: Film) {
    const pair = races.find((p) => p.first.id === film.id || p.second.id === film.id);
    if (!pair) return null;
    const other = pair.first.id === film.id ? pair.second : pair.first;
    return (
      <small className="raceTag" title={"Close race with " + other.title}>
        {gapText(pair.gap)} vs #{other.rank}
      </small>
    );
  }
  function move(e: KeyboardEvent, i: number) {
    if (!["ArrowDown", "ArrowUp"].includes(e.key)) return;
    e.preventDefault();
    document
      .querySelectorAll<HTMLElement>(".entry")
      [(i + (e.key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length]?.focus();
  }
  return (
    <section className="wrap ledger" id="slate">
      <div className="line ledgerHead">
        <h2 tabIndex={-1}>
          {only ? "Shortlist" : "Featured films"} <sup>{num(rows.length)}</sup>
        </h2>
        <div className="sort">
          {!only && (
            <Link className="matchLink" aria-label="Compare forecasts" href="/forecasts/compare">
              <Icon name="compare" size={16} /> <span>Compare</span>
            </Link>
          )}
          {only && <button onClick={() => filter(false)}>Featured films</button>}
          <select
            value={sort}
            aria-label="Order films"
            onChange={(e) => order(e.target.value as Order)}
          >
            <option value="rank">By estimate</option>
            <option value="opening">By opening</option>
            <option value="spread">Widest span</option>
          </select>
        </div>
      </div>
      {rows.length > 0 ? (
        <div className="register">
          <UpcomingCheck films={rows} now={now} read={read} />
          {races.length > 0 && (
            <details className="raceNotes" key={source}>
              <summary>
                <span className="micro">Close races</span>
                <span>
                  #{races[0].first.rank} and #{races[0].second.rank} are{" "}
                  {races[0].gap === 0 ? (
                    "level"
                  ) : (
                    <>
                      <b>{differenceText(races[0].difference)}</b> apart
                    </>
                  )}
                  .
                </span>
                <span className="raceCount">
                  {races.length} {races.length === 1 ? "pair" : "pairs"}{" "}
                  <Icon name="plus" size={14} />
                </span>
              </summary>
              <p>
                These estimates are less than 25% apart, measured from the smaller estimate.{" "}
                {source === "retention" && record && (
                  <>
                    In a historical replay, the franchise model got {record.correct} of{" "}
                    {record.pairs} close matchups right.
                  </>
                )}{" "}
                Treat the order as tentative.
              </p>
              {races.map(({ first, second, gap, difference }) => {
                const line = (
                  <>
                    <span>
                      {first.title} <em>vs</em> {second.title}
                    </span>
                    <b>{differenceText(difference)}</b>
                    <span>{gapText(gap)}</span>
                  </>
                );
                return source === "retention" ? (
                  <Link
                    className="raceRow"
                    key={first.id + "-" + second.id}
                    href={"/forecasts/compare?a=" + first.id + "&b=" + second.id}
                  >
                    {line}
                    <Icon name="up" size={15} />
                  </Link>
                ) : (
                  <div className="raceRow" key={first.id + "-" + second.id}>
                    {line}
                  </div>
                );
              })}
            </details>
          )}
          <div className="filmGrid labels micro">
            <span>Rank</span>
            <span>Film</span>
            <span>US opening</span>
            <span>Budget scenarios</span>
            <span>Worldwide est.</span>
          </div>
          {rows.map((v, i) => (
            <div className="filmGrid rowFilm" key={v.id}>
              <button
                className="entry"
                data-film={v.id}
                onClick={() => read(v)}
                onKeyDown={(e) => move(e, i)}
              >
                <span className="mono">{num(v.rank)}</span>
                <span className="ledgerTitle">
                  <Image width={96} height={54} src={art(v)} alt="" />
                  <span>
                    {v.title}
                    <small>
                      <span className="compactRank">#{v.rank} · </span>
                      {date(v)} · US
                    </small>
                  </span>
                </span>
                <span className="releaseDay">{date(v)}</span>
                <span className="spread">
                  <span className="envelope" aria-hidden="true">
                    <i
                      style={{
                        left: (100 * v.lo) / scale + "%",
                        width: (100 * (v.hi - v.lo)) / scale + "%",
                      }}
                    />
                    <b style={{ left: (100 * v.base) / scale + "%" }} />
                  </span>
                  {span(v)}
                </span>
                <strong>
                  {cash(v.base)}
                  {v.latest ? (
                    <small className="raceTag">
                      {v.latest.stage} ·{" "}
                      {new Date(v.latest.issued).toLocaleDateString("en-US", {
                        month: "short",
                        day: "numeric",
                        timeZone: "UTC",
                      })}
                    </small>
                  ) : (
                    nearest(v)
                  )}
                </strong>
              </button>
              <Btn
                label={
                  (saved.includes(v.id) ? "Remove from shortlist · " : "Shortlist · ") + v.title
                }
                aria-pressed={saved.includes(v.id)}
                fill={saved.includes(v.id)}
                name="save"
                onClick={() => mark(v.id)}
              />
            </div>
          ))}
          <small className="scopeNote">
            Ranks here compare featured films only. Actual grosses can fall outside the scenarios in
            each dossier.
          </small>
        </div>
      ) : (
        <div className="empty">
          <h3>Your shortlist is empty</h3>
          <p>Use the bookmark beside a featured film to save it here.</p>
          <button className="cta" onClick={() => filter(false)}>
            Browse featured films
          </button>
        </div>
      )}
    </section>
  );
}
