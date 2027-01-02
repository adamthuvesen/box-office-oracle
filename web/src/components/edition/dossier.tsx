import { ForecastPath } from "./forecast-path";
import { ForecastWatch } from "./watch";
import type { Watch } from "@/lib/watch";
import { type Signal, relative, multiple, campaign, profile } from "@/lib/intelligence";
import { useState, useRef, useEffect } from "react";
import Link from "next/link";
import { searchChange, nextFilms, cash, cost, span, type Film, type Source } from "@/lib/slate";
import { Icon } from "./controls";
import { limitation } from "./notes";
type Scenario = {
  index: number | null;
  pick: (i: number | null) => void;
  run: Film["cases"][number];
};
type Props = { f: Film; state: Scenario };
function Trajectory({ f, state }: Props) {
  const scroll = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (scroll.current) scroll.current.scrollLeft = scroll.current.scrollWidth;
  }, []);
  const label = state.index === null ? "2027 estimate" : "2027 scenario";
  const rows = [
      ...f.eligible.slice().reverse(),
      { year: 2027, title: f.title, value: state.index === null ? f.base : state.run.value },
    ],
    max = Math.max(f.hi, f.base, ...f.eligible.map((h) => h.value)),
    [target, focus] = useState(rows.length - 1);
  const step = 100 / (rows.length - 1),
    y = (v: number) => 100 - (78 * v) / max;
  return (
    <div className="trajectory">
      <div className="plotScroll" ref={scroll}>
        <div className="plotInner" style={{ minWidth: rows.length * 83 }}>
          <div className="plot">
            <svg preserveAspectRatio="none" viewBox="0 0 100 100" aria-hidden="true">
              <defs>
                <linearGradient id="wash" x1="0" x2="0" y1="0" y2="1">
                  <stop stopColor="currentColor" stopOpacity=".22" />
                  <stop offset="1" stopColor="currentColor" stopOpacity="0" />
                </linearGradient>
              </defs>
              {rows.map((h, i) => {
                const prev = rows[i - 1];
                if (!prev?.value || !h.value) return null;
                const p =
                  "M" + (i - 1) * step + " " + y(prev.value) + " L" + step * i + " " + y(h.value);
                return (
                  <g key={i}>
                    <path d={p + " V100 H" + (i - 1) * step + "Z"} fill="url(#wash)" />
                    <path
                      d={p}
                      stroke="currentColor"
                      fill="none"
                      vectorEffect="non-scaling-stroke"
                      strokeWidth="1.8"
                      strokeDasharray={h.year === 2027 ? "5 5" : "none"}
                    />
                  </g>
                );
              })}
            </svg>
            {rows.map((h, i) => (
              <div className="stop" key={i} style={{ left: i * step + "%" }}>
                {h.year === 2027 && state.index !== null && (
                  <i
                    className="scenarioBar"
                    style={{ top: y(f.hi) + "%", height: y(f.lo) - y(f.hi) + "%" }}
                  />
                )}
                <button
                  style={{ top: y(h.value || 0) + "%" }}
                  onClick={() => focus(i)}
                  aria-pressed={target === i}
                  aria-label={
                    h.title +
                    " " +
                    (h.year === 2027 ? label : h.year) +
                    " " +
                    (h.value ? cash(h.value) : "Unavailable")
                  }
                >
                  <b>{h.value ? cash(h.value) : "N/A"}</b>
                </button>
                <span className="mono">{h.year}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="line caption">
        <span>{rows[target].title}</span>
        <small>
          {target === rows.length - 1
            ? label
            : rows[target].value
              ? "Historical gross"
              : "Gross unavailable"}
        </small>
      </div>
    </div>
  );
}
function Matrix({ f, state }: Props) {
  const { run, pick, index } = state;
  return (
    <div className="matrix">
      <div className="line">
        <small>
          {f.teams.length > 1 ? "Assumed budget by team and studio" : "Assumed production budget"}
        </small>
        <button className="reset" disabled={index === null} onClick={() => pick(null)}>
          Reset
        </button>
      </div>
      <div className="scales">
        {[70, 100, 135].map((pct) => (
          <div key={pct}>
            <span>{cost(f.cases.find((c) => c.pct === pct)?.budget ?? f.cases[0].budget)}</span>
            <small>
              {pct}% {pct === 100 ? "· Base" : ""}
            </small>
          </div>
        ))}
      </div>
      {f.teams.map((team) => (
        <div className="profile" key={team}>
          <div>{team}</div>
          <div className="choices">
            {[70, 100, 135].map((pct) => {
              const i = f.cases.findIndex((c) => c.pct === pct && c.team === team);
              const c = f.cases[i];
              return (
                <button
                  key={pct}
                  aria-label={
                    team + " team at " + cost(c.budget) + " cost, " + cash(c.value) + " worldwide"
                  }
                  data-run={i}
                  onClick={() => pick(i)}
                  aria-pressed={i === index}
                >
                  {cash(c.value)}
                </button>
              );
            })}
          </div>
        </div>
      ))}

      <div className="line result" aria-live="polite">
        <div>
          <div className="micro">Scenario worldwide</div>
          <b>{cash(run.value)}</b>
        </div>
        <span>
          {!index
            ? "Original budget case"
            : (run.value > f.cases[0].value ? "+" : "−") +
              cash(Math.abs(run.value - f.cases[0].value)) +
              " vs central"}
        </span>
      </div>
      {f.hi > f.lo && (
        <div className="scenarioTrack" aria-hidden="true">
          <span>{cash(f.lo)}</span>
          <span>{cash(f.hi)}</span>
          {f.cases.map((c, i) => (
            <i key={i} style={{ left: (100 * (c.value - f.lo)) / (f.hi - f.lo) + "%" }} />
          ))}
          <i
            className="active"
            style={{ left: (100 * (run.value - f.lo)) / (f.hi - f.lo) + "%" }}
          />
        </div>
      )}
      <small>
        {span(f)} across {f.cases.length} saved runs. Actual grosses can fall outside this span. It
        reflects the assumptions tested here, with no probability attached.
      </small>
    </div>
  );
}
export function EditionDossier({
  f,
  back,
  source,
  signal,
  watch,
  asOf,
  now,
}: {
  asOf: string;
  now: number;
  watch?: Watch;
  signal?: Signal;
  f: Film;
  back: () => void;
  source: Source;
}) {
  const [index, pick] = useState<number | null>(null);
  const state = { index, pick, run: f.cases[index ?? 0] };
  const prior = f.eligible[0];
  const collection = Object.entries(nextFilms).find(([, id]) => id === f.id)?.[0];
  const shown = index === null ? f.base : state.run.value;
  const shift = Math.round((shown / prior.value - 1) * 100);
  return (
    <article className="report wrap" aria-label="Film dossier">
      {source === "retention" && f.path && (
        <ForecastPath film={f} asOf={asOf} opening={f.path.opening} now={now} />
      )}
      <div className="reportBody">
        <section>
          <div className="micro">Franchise history</div>
          <h2>Against the {prior.year} release</h2>
          <p className="readingDelta" aria-live="polite">
            At {cash(shown)}, this {index !== null ? "budget scenario" : "estimate"} is{" "}
            <strong>
              {shift === 0
                ? "within 1% of"
                : Math.abs(shift) + "% " + (shift > 0 ? "above" : "below")}
            </strong>{" "}
            {prior.title}.
          </p>
          <Trajectory key={index} f={f} state={state} />
          <small>
            Worldwide theatrical gross · Nominal USD · Dashed line to 2027{" "}
            {index === null ? "estimate" : "scenario"}
          </small>
          {prior.reported && (
            <small>
              Variety reported approximately {cash(prior.value)} worldwide for {prior.title}.
            </small>
          )}
          {f.history
            .filter((h) => !h.value)
            .map((h) => (
              <small key={h.title}>
                No eligible gross for {h.title} ({h.year}).
              </small>
            ))}
        </section>
        <section id="assumptions">
          <div className="micro">Scenarios</div>
          <h2>Test a budget</h2>
          <p className="modelNote">
            {source === "retention"
              ? f.borrowed
                ? "Franchise model · Related series used as a proxy"
                : "Franchise model · Direct series history"
              : source === "early"
                ? "Early challenger · Fixed reference team"
                : "Original research · Original profiles"}
            . These original budget cases exclude campaign updates. Testing a budget leaves the
            current forecast and rank unchanged.
          </p>
          <Matrix f={f} state={state} />
        </section>
      </div>
      {source === "retention" && <ForecastWatch film={f} {...{ watch, now, signal }} />}
      {signal && (
        <section className="crossroads">
          <div className="micro">Audience &amp; franchise · Separate from the estimate</div>
          <div className="forecastLinks">
            <Link href={campaign(f.id)}>
              {relative(signal) !== null
                ? multiple(relative(signal)) + " readership vs " + signal.reference
                : "Campaign & release calendar"}{" "}
              <Icon name="up" size={15} />
            </Link>
            <Link href={profile(signal.brand)}>
              {signal.brand} · Strength profile <Icon name="up" size={15} />
            </Link>
            <Link href={"/forecasts/compare?a=" + f.id}>
              Compare estimates <Icon name="compare" size={15} />
            </Link>
            <Link href="/accuracy">
              Forecast accuracy <Icon name="up" size={15} />
            </Link>
          </div>
        </section>
      )}
      {f.interest && <SearchInterest data={f.interest} />}
      <section className="limits">
        <div className="micro">What the numbers miss</div>
        <p>{limitation(f.id, source !== "frozen")}</p>
        <div className="forecastLinks">
          <button className="returnLink" onClick={back}>
            <Icon name="prev" />
            Back to slate
          </button>
          {collection && (
            <Link prefetch={false} href={"/?view=franchises&group=" + collection}>
              TMDB series · Coverage differs <Icon name="up" size={15} />
            </Link>
          )}
        </div>
      </section>
    </article>
  );
}

function SearchInterest({ data }: { data: NonNullable<Film["interest"]> }) {
  const format = (offset: number) =>
    new Date(Date.parse(data.start) + offset * 86400000).toLocaleDateString("en-US", {
      month: "short",
      day: "numeric",
      timeZone: "UTC",
    });
  return (
    <section className="interestPanel" aria-label="Search interest">
      <div>
        <div className="micro">Google Trends · Worldwide · {data.end.slice(0, 4)}</div>
        <h2>Search interest</h2>
        <p>
          Daily median for “{data.query}”. Each chart has its own 0–100 scale. These searches don’t
          affect the forecast.
        </p>
      </div>
      <div>
        <table>
          <thead>
            <tr>
              <th scope="col">Search</th>
              <th scope="col">
                {format(0)} – {format(27)}
              </th>
              <th scope="col">
                {format(28)} – {format(41)}
              </th>
              <th scope="col">Change</th>
            </tr>
          </thead>
          <tbody>
            {(["web", "youtube"] as const).map((key) => {
              const channel = data[key];
              return (
                <tr key={key}>
                  <th scope="row">
                    <a href={channel.href} target="_blank" rel="noreferrer">
                      {key === "web" ? "Google" : "YouTube"} <Icon name="up" size={13} />
                    </a>
                  </th>
                  <td>{channel.before}</td>
                  <td>{channel.after}</td>
                  <td>{searchChange(channel)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <small>
          Changes use the last 14 days against the previous 28. A median below 2 is too sparse to
          interpret.
        </small>
      </div>
    </section>
  );
}
