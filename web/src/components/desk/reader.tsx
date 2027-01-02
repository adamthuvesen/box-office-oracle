"use client";
import { Matchup } from "./matchup";
import { useState, type ReactNode } from "react";
import Link from "next/link";
import { Brand, Sections, Btn, Explore, Menu, Icon } from "../edition/controls";
import { ThemeToggle } from "../theme-toggle";
import { type Film, date, cash, num, closePairs } from "@/lib/slate";
import {
  type Intelligence,
  campaign,
  profile,
  dossier,
  multiple,
  relative,
} from "@/lib/intelligence";
import { amountText as usd } from "@/lib/box-office";
import { Campaigns } from "./campaigns";
import { Brands } from "./brands";
import { Plate } from "../box-office/overview";

export type Section = "Overview" | "Franchises" | "Anticipation" | "Accuracy" | "Compare";
type Chart = { year: number; count: number; films: { id: string; title: string; gross: number }[] };
type Props = {
  section: Section;
  data?: Intelligence | null;
  invalid: boolean;
  films: Film[];
  extraCount: number;
  charts: Chart[];
  archiveDate?: string;
  forecastDate?: string;
  stageError?: boolean;
};

export function Reader(props: Props) {
  const { section, data, films, invalid } = props;
  const [menu, setMenu] = useState(false);
  return (
    <div className="edition">
      <div className="annual desk">
        <div className="wrap editorialHeader">
          <header className="line">
            <Brand />
            <Sections
              active={
                section === "Accuracy" ? undefined : section === "Compare" ? "Forecasts" : section
              }
            />
            <ThemeToggle />
            <Explore open={() => setMenu(true)} />
          </header>
        </div>
        <main>
          {props.stageError && (
            <p className="wrap" role="status">
              Forecast updates could not be verified. Showing the original estimates.
            </p>
          )}
          {!data ? (
            <div className="wrap plain">
              <h1>{invalid ? "Unable to verify this edition" : "No research snapshot"}</h1>
              <p>The local charts and forecasts load independently.</p>
              <Jump href="/box-office">Open release charts</Jump>
              <Jump href="/forecasts">See forecasts</Jump>
            </div>
          ) : section === "Compare" ? (
            <Matchup data={data} films={films} asOf={props.forecastDate} />
          ) : section === "Overview" ? (
            <Overview {...props} data={data} />
          ) : section === "Franchises" ? (
            <Brands data={data} />
          ) : section === "Anticipation" ? (
            <Campaigns data={data} films={films} />
          ) : (
            <Accuracy data={data} />
          )}
        </main>
        <footer className="line wrap">
          <span>Private research · {data?.asOf} · USD</span>
          <Link href="/accuracy">
            Forecast accuracy <Icon name="up" size={14} />
          </Link>
          <Link href="/worldwide">
            Worldwide archive <Icon name="up" size={14} />
          </Link>
        </footer>
        {menu && <Menu method={false} close={() => setMenu(false)} />}
      </div>
    </div>
  );
}

function Jump({ href, children }: { href: string; children: ReactNode }) {
  return (
    <Link className="jump" prefetch={false} href={href}>
      {children}
      <Icon name="next" size={16} />
    </Link>
  );
}

function Overview({
  data,
  films,
  charts,
  archiveDate,
  extraCount,
  forecastDate,
}: Props & { data: Intelligence }) {
  const [year, setYear] = useState(0);
  const chart = charts[year];
  const [story, setStory] = useState(0);
  const stories = data.signals
    .filter((s) => relative(s) !== null && !s.related)
    .sort((a, b) => (relative(b) ?? 0) - (relative(a) ?? 0));
  const focus = stories[story];
  const tight = closePairs(films.slice(0, 5));
  const issue = films.find((f) => f.id === focus?.id);
  const [title, subtitle] = focus?.title.split(": ") ?? [];
  return (
    <>
      {focus ? (
        <Plate art={focus.id}>
          <div className="bill" aria-live="polite">
            <div className="billDate micro">
              The briefing <i /> {data.asOf}
            </div>
            <h1 className={focus.title.length > 20 ? "twoLines" : ""}>
              {title}
              {subtitle && (
                <>
                  :<br />
                  <em>{subtitle}</em>
                </>
              )}
            </h1>
            <p>
              {focus.web !== null && focus.web >= 2 ? (
                <>{focus.web.toFixed(1)}× the recent Google search interest. </>
              ) : null}
              With {focus.lead} days to opening at the last reading, median daily Wikipedia views
              were <strong>{multiple(relative(focus))}</strong> those of <em>{focus.reference}</em>{" "}
              at the same stage.{focus.web === 1 ? " Google search interest held steady." : ""}
            </p>
            <div className="actions">
              <Link href={campaign(focus.id)} className="cta">
                Explore the data <Icon name="up" />
              </Link>
              {issue && (
                <Link href={dossier(issue.id)}>
                  {cash(issue.base)} estimate <Icon name="next" size={16} />
                </Link>
              )}
            </div>
          </div>
          <div className="turns reportSteps">
            <Btn
              name="prev"
              label="Previous story"
              onClick={() => setStory((story + stories.length - 1) % stories.length)}
            />
            <span className="mono">
              {num(story + 1)} / {num(stories.length)}
            </span>
            <Btn
              name="next"
              label="Next story"
              onClick={() => setStory((story + 1) % stories.length)}
            />
          </div>
        </Plate>
      ) : (
        <div className="wrap plain">
          <h1>Box office briefing</h1>
        </div>
      )}
      <div className="wrap">
        <div className="deskColumns">
          <section>
            <div className="line">
              <h2>Box office</h2>
              <div className="seg">
                {charts.map((c, i) => (
                  <button key={c.year} aria-pressed={year === i} onClick={() => setYear(i)}>
                    {c.year}
                  </button>
                ))}
              </div>
            </div>
            {chart ? (
              <>
                <small className="caption">
                  TMDB revenue · {chart.count} titles · Territories vary
                  {chart.year === 2026 ? " · Provisional" : ""}
                </small>
                {chart.films.map((f, i) => (
                  <Link
                    className="strip"
                    prefetch={false}
                    key={f.id}
                    href={"/box-office?year=" + chart.year + "&movie=" + f.id}
                  >
                    <span className="mono">{num(i + 1)}</span>
                    <span>{f.title}</span>
                    <b>{usd(f.gross)}</b>
                    <Icon name="up" size={14} />
                  </Link>
                ))}
                <Jump href={"/box-office?year=" + chart.year}>All {chart.year} releases</Jump>
              </>
            ) : (
              <p>Release chart unavailable.</p>
            )}
          </section>
          <section>
            <div className="line">
              <h2>The 2027 slate</h2>
              <Link href="/forecasts/compare" aria-label="Compare forecasts" className="matchLink">
                Compare <Icon name="compare" size={16} />
              </Link>
            </div>
            <small className="caption">Featured ranks · Worldwide estimates · US openings</small>
            {films.length ? (
              films.slice(0, 5).map((f) => (
                <Link className="strip" prefetch={false} key={f.id} href={dossier(f.id)}>
                  <span className="mono">{num(f.rank)}</span>
                  <span>{f.title}</span>
                  <small>{date(f)}</small>
                  <b>{cash(f.base)}</b>
                  <Icon name="up" size={14} />
                </Link>
              ))
            ) : (
              <p>Forecast snapshot unavailable.</p>
            )}
            {tight.length > 0 && (
              <Link
                className="jump"
                href={"/forecasts/compare?a=" + tight[0].first.id + "&b=" + tight[0].second.id}
              >
                Closest in the featured top five · #{tight[0].first.rank} vs #{tight[0].second.rank}{" "}
                <Icon name="up" size={14} />
              </Link>
            )}
            <Jump href="/forecasts">
              {extraCount && films.length
                ? "Explore all " + (extraCount + films.length) + " releases"
                : "Full forecast slate"}
            </Jump>
          </section>
        </div>
        <div className="deskColumns secondary">
          <section>
            <h2>Franchise strength</h2>
            <small className="caption">Commercial index · Worldwide sample through 2023</small>
            {data.brands.slice(0, 5).map((b, i) => (
              <Link className="strip" prefetch={false} key={b.name} href={profile(b.name)}>
                <span className="mono">{num(i + 1)}</span>
                <span>{b.name}</span>
                <span className="meter">
                  <i style={{ width: b.score + "%" }} />
                </span>
                <b>{b.score.toFixed(1)}</b>
              </Link>
            ))}
            <Jump href="/franchises">Explore {data.brands.length} brands</Jump>
          </section>
          <section>
            <h2>Opening calendar</h2>
            <small className="caption">
              Earliest tracked release · Confirmed market dates only
            </small>
            {data.signals
              .toSorted((a, b) => a.opening.localeCompare(b.opening))
              .slice(0, 5)
              .map((s) => (
                <Link className="strip calendar" key={s.id} prefetch={false} href={campaign(s.id)}>
                  <span className="mono">{s.opening.slice(5).replace("-", " / ")}</span>
                  <span>{s.title}</span>
                  <Icon name="next" size={16} />
                </Link>
              ))}
            <Jump href="/anticipation">Campaigns and release dates</Jump>
          </section>
        </div>
        <section className="endnote">
          <h2>Behind the numbers</h2>
          <p>
            Release charts use reported TMDB revenue as of {archiveDate ?? "an unavailable date"}.
            The worldwide archive covers selected films through 2023. Early forecasts
            {forecastDate ? " from " + forecastDate : ""} use franchise history. Later estimates can
            reflect sustained readership and revisions to domestic opening projections.
          </p>
          <Jump href="/accuracy">How accurate are the forecasts?</Jump>
        </section>
      </div>
    </>
  );
}
function Accuracy({ data }: { data: Intelligence }) {
  return (
    <div className="wrap plain">
      <div className="micro">Research · Historical replay</div>
      <h1>
        Forecast <em>accuracy</em>
      </h1>
      <p className="lede">
        How far did we miss the worldwide gross? These tests reconstruct forecasts for films
        released in 2015–19 and 2022–23. The same years informed model development.
      </p>
      <h2>Early estimates</h2>
      <p>
        On the same {data.early[0]} follow-ups, repeating the last measured gross had a smaller
        typical error. The model estimates how much of that gross the next film could retain.
      </p>
      <Study label="Franchise model" stats={data.early} />
      <Study label="Repeat last gross" stats={data.repeat} />
      <h2>Four weeks before opening</h2>
      <p>
        This separate research test includes originals and smaller films. Its broader sample makes
        direct comparisons with the early test misleading.
      </p>
      <Study label="Four-week model" stats={data.four} />
      <h2>How to read this</h2>
      <p>
        Typical error is the median absolute percentage difference from actual worldwide gross. Mean
        dollar error gives large misses more weight. A forecast’s scenario span shows sensitivity to
        assumptions. It has no assigned probability.
      </p>
      <h2>Live track record</h2>
      <p>
        There are no settled 2027 forecasts in this edition. Only estimates recorded before their
        deadline can enter a prospective record.
      </p>
      <Jump href="/forecasts">Review the forecast slate</Jump>
    </div>
  );
}
function Study({ label, stats: [n, med, mae] }: { label: string; stats: number[] }) {
  return (
    <div className="study">
      <b>{label}</b>
      <span>{n} films</span>
      <span>
        {med.toFixed(1)}%<small>Typical error</small>
      </span>
      <span>
        ${mae.toFixed(1)}M<small>Mean dollar error</small>
      </span>
    </div>
  );
}
