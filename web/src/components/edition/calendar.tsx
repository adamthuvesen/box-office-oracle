import Link from "next/link";
import { useState } from "react";
import { amountText as usd } from "@/lib/box-office";
import {
  releaseUrl,
  filterReleases,
  initialFilter,
  type ReleaseFilter,
  type RankedRelease,
  type Release,
} from "@/lib/calendar";
import { num, type Film } from "@/lib/slate";
import { dossier } from "@/lib/intelligence";
import { dayLabel } from "@/lib/watch";
import { Icon } from "./controls";

const date = new Intl.DateTimeFormat("en-US", { timeZone: "UTC", month: "short", day: "numeric" });
const month = new Intl.DateTimeFormat("en-US", { timeZone: "UTC", month: "long" });
function Meter({ value, max }: { value: number; max: number }) {
  return (
    <span aria-hidden="true" className="grossMeter">
      <i style={{ width: (100 * value) / max + "%" }} />
    </span>
  );
}

export function ReleaseIndex({
  rows,
  asOf,
  filter,
  change,
  open,
}: {
  rows: RankedRelease[];
  asOf: string;
  filter: ReleaseFilter;
  change: (filter: ReleaseFilter) => void;
  open: (item: Film | Release) => void;
}) {
  const visible = filterReleases(rows, filter);
  const months = [...new Set(rows.map((r) => r.date.slice(5, 7)))].sort();
  const methods = [...new Set(rows.map((r) => r.method))].sort();
  const genres = [...new Set(rows.flatMap((r) => r.release?.genres ?? []))].sort();
  const types = [...new Set(rows.flatMap((r) => (r.release?.kind ? [r.release.kind] : [])))].sort();
  const max = rows[0].value ?? 1;
  return (
    <section className="wrap ledger releaseIndex" id="slate">
      <div className="line ledgerHead">
        <h2 tabIndex={-1}>
          The 2027 slate <sup>{rows.length}</sup>
        </h2>
        <Link href="/forecasts/compare" className="matchLink" aria-label="Compare forecasts">
          <Icon name="compare" size={16} /> Compare featured
        </Link>
      </div>
      <div className="releaseTools">
        <label>
          <Icon name="search" size={17} />
          <input
            aria-label="Search 2027 releases"
            type="search"
            placeholder="Search the slate"
            value={filter.query}
            onChange={(e) => change({ ...filter, query: e.target.value })}
          />
        </label>
        <select
          aria-label="Release month"
          value={filter.month}
          onChange={(e) => change({ ...filter, month: e.target.value })}
        >
          <option value="">All months</option>
          {months.map((m) => (
            <option key={m} value={m}>
              {month.format(Date.parse("2027-" + m + "-01"))}
            </option>
          ))}
        </select>
        <select
          aria-label="Type, genre or estimate method"
          value={filter.category}
          onChange={(e) => change({ ...filter, category: e.target.value })}
        >
          <option value="">All films</option>
          <option value="ranked">Ranked only</option>
          <option value="unranked">Unranked only</option>
          {!!types.length && (
            <optgroup label="Known type">
              {types.map((t) => (
                <option key={t} value={"type:" + t}>
                  {t}
                </option>
              ))}
            </optgroup>
          )}
          {!!genres.length && (
            <optgroup label="Known genre">
              {genres.map((g) => (
                <option key={g} value={"genre:" + g}>
                  {g}
                </option>
              ))}
            </optgroup>
          )}
          <optgroup label="Estimate method">
            {methods.map((m) => (
              <option key={m} value={"method:" + m}>
                {m}
              </option>
            ))}
          </optgroup>
        </select>
        <select
          aria-label="Order films"
          value={filter.order}
          onChange={(e) => change({ ...filter, order: e.target.value })}
        >
          <option value="rank">By estimate</option>
          <option value="opening">By opening</option>
        </select>
      </div>
      <div className="line releaseSummary">
        <small role="status">
          {visible.length === rows.length
            ? rows.filter((r) => r.value !== null).length + " ranked"
            : visible.length + " of " + rows.length + " titles"}{" "}
          · Calendar updated {dayLabel(asOf)}
        </small>
        {visible.length !== rows.length && (
          <button className="reset" onClick={() => change(initialFilter)}>
            Clear filters
          </button>
        )}
      </div>
      {visible.some((row) => row.value !== null && row.release?.model.endsWith("· peers")) && (
        <p className="peerNote">
          Peer estimates are highly uncertain. They use historical patterns without a confirmed
          budget. Treat close ranks as tentative.
        </p>
      )}
      {visible.length ? (
        <>
          <div className="releaseRow micro">
            <span>Rank</span>
            <span>Film</span>
            <span>Opening</span>
            <span>Estimate basis</span>
            <span>Worldwide est.</span>
          </div>
          {visible.map((r) => {
            const item = r.film ?? r.release;
            const href = r.film ? dossier(r.film.id) : releaseUrl(r.release.id);
            const opening = date.format(Date.parse(r.date)) + " · " + r.market;
            return (
              <a
                className="releaseRow"
                key={href}
                href={href}
                data-release={href}
                onClick={(e) => {
                  if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey && e.button === 0) {
                    e.preventDefault();
                    open(item);
                  }
                }}
              >
                <span className="mono">{r.overall ? num(r.overall) : "—"}</span>
                <span className="ledgerTitle">
                  <span>
                    {r.title}
                    <small>
                      {opening} · {r.label}
                    </small>
                  </span>
                </span>
                <span>{opening}</span>
                <span>{r.label}</span>
                <span>
                  {r.value !== null ? (
                    <>
                      <Meter value={r.value} max={max} />
                      <strong>{usd(r.value)}</strong>
                    </>
                  ) : (
                    <small>{r.release?.status === "released" ? "No estimate" : "Pending"}</small>
                  )}
                </span>
                <Icon name="up" size={15} />
              </a>
            );
          })}
          <small className="scopeNote">
            Overall ranks use central estimates for worldwide theatrical gross in nominal USD. Dates
            refer to the market shown. Unranked releases have no current estimate.
          </small>
        </>
      ) : (
        <div className="empty">
          <h3>No matching releases</h3>
          <p>Try another title or clear the filters.</p>
        </div>
      )}
    </section>
  );
}

export function ReleaseDossier({
  release: r,
  asOf,
  overall,
  back,
}: {
  release: Release;
  asOf: string;
  overall: number | null;
  back: () => void;
}) {
  const [selected, select] = useState(0);
  const comp = r.comps[selected];
  const value = r.status === "review" ? null : r.value;
  const max = Math.max(value ?? 0, ...r.comps.map((c) => c.value));
  const metadata = [
    ...new Set([r.kind, ...r.genres, r.country, r.distributor].filter(Boolean)),
  ].join(" · ");
  return (
    <article className="releaseReport">
      <div className="marquee">
        <div className="wrap">
          <div className="billDate micro">
            <button onClick={back}>
              <Icon name="prev" size={16} /> Back to slate
            </button>
            <i />
            {overall ? "Overall #" + overall : "Unranked"}
          </div>
          <div className="releaseBill">
            <div>
              <h1 tabIndex={-1}>{r.title}</h1>
              {metadata && <p>{metadata}</p>}
            </div>
            <div>
              <small className="micro">
                {r.status === "released" ? "Pre-release" : "Early"} worldwide est.
              </small>
              <b>{value === null ? (r.status === "released" ? "None" : "Pending") : usd(value)}</b>
            </div>
          </div>
          <div className="line releaseDate">
            <span>
              {r.status === "review"
                ? "Under review"
                : r.status === "released"
                  ? "Released"
                  : "Opening"}{" "}
              · {dayLabel(r.date)} · {r.market}
              {r.previousDate && <small>Previously {dayLabel(r.previousDate)}</small>}
            </span>
            <a href={r.source} target="_blank" rel="noopener noreferrer">
              Date source · {new URL(r.source).hostname.replace(/^www\./, "")}{" "}
              <Icon name="up" size={15} />
            </a>
          </div>
        </div>
      </div>
      <div className="wrap report">
        <section className="reportBody">
          <div>
            <small className="micro">Worldwide theatrical gross · USD</small>
            <h2>Comparable releases</h2>
            {value !== null && (
              <div className="compRow focal">
                <span>
                  {r.title}
                  <small>2027 · Estimate</small>
                </span>
                <Meter value={value} max={max} />
                <strong>{usd(value)}</strong>
              </div>
            )}
            {r.comps.map((c, i) => (
              <button
                className="compRow"
                aria-pressed={i === selected}
                key={c.title + c.year}
                onClick={() => select(i)}
              >
                <span>
                  {c.title}
                  <small>{c.year} · Actual</small>
                </span>
                <Meter value={c.value} max={max} />
                <strong>{usd(c.value)}</strong>
              </button>
            ))}
            {comp ? (
              <>
                <p className="compRead" aria-live="polite">
                  {value === null ? (
                    comp.title + " earned " + usd(comp.value) + " worldwide."
                  ) : value === comp.value ? (
                    "The estimate matches " + comp.title + "."
                  ) : (
                    <>
                      The estimate is{" "}
                      <strong>
                        {usd(Math.abs(value - comp.value))} {value > comp.value ? "above" : "below"}
                      </strong>{" "}
                      the worldwide gross of <em>{comp.title}</em>.
                    </>
                  )}
                </p>
                {comp.source ? (
                  <small>
                    <a target="_blank" rel="noopener noreferrer" href={comp.source}>
                      Reported worldwide gross · Nominal USD ↗
                    </a>
                  </small>
                ) : (
                  <small>Local worldwide archive · Nominal USD through 2023</small>
                )}
              </>
            ) : (
              <p>No verified worldwide comparisons available.</p>
            )}
          </div>
          <div>
            <small className="micro">Estimate basis</small>
            <h2>{r.model}</h2>
            <p>{r.detail}</p>
            {value !== null && r.model.endsWith("· peers") && (
              <p className="peerNote">
                High uncertainty. The model learns from historical releases. Without a confirmed
                budget, films with very different production scales can look similar. The
                comparisons illustrate that variation.
              </p>
            )}
            <small className="scopeNote">
              {r.peers
                ? r.peers.toLocaleString("en-US") +
                  " historical " +
                  (r.peers === 1 ? "film" : "films") +
                  " from the same production country" +
                  " · "
                : ""}
              Calendar as of {dayLabel(asOf)}
            </small>
            <h3>Estimate history</h3>
            {r.history.length ? (
              r.history.toReversed().map((h) => (
                <div className="line issueRow" key={h.issued}>
                  <span>
                    {dayLabel(h.issued)}
                    <small>{h.model}</small>
                  </span>
                  <strong>{usd(h.value)}</strong>
                </div>
              ))
            ) : (
              <small>No estimate recorded.</small>
            )}
          </div>
        </section>
        <button className="returnRelease" onClick={back}>
          <Icon name="prev" />
          Back to slate
        </button>
      </div>
    </article>
  );
}
