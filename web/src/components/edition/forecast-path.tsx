import { useState } from "react";
import { cash, type Film } from "@/lib/slate";
import { stages, nextCheck, type Issue } from "@/lib/stages";
import { dayLabel } from "@/lib/watch";

const evidence = [
  "Budget, comparable releases and franchise history set the starting estimate. New financial evidence can revise it until opening.",
  "At 28 and 14 days out, we compare three weeks of sustained English Wikipedia readership with similar releases. Other languages add context only.",
  "With two projections from one outlet at least a week apart, we apply the change in expected domestic opening to the original estimate. Strong readership and rising projections together support a larger increase.",
];

function Evidence({ issue }: { issue: Issue }) {
  const change = issue.ratio === null ? null : Math.round((issue.ratio - 1) * 100);
  const attention = Object.entries(issue.ranks)
    .map(([k, v]) => k.toUpperCase() + " " + Math.round(v * 100))
    .join(" · ");
  return (
    <li>
      <div>
        <b>{dayLabel(issue.issued)}</b>
        {issue.reason && <span>{issue.reason}</span>}
        {attention && (
          <span>
            Readership percentile · {issue.readLead} days out · {attention}
          </span>
        )}
        {change !== null && (
          <span>
            Domestic opening {issue.midpoints?.map(cash).join(" → ")} · {change > 0 ? "+" : ""}
            {change}%{issue.confirmed ? " · Strong readership supports the rise" : ""}
          </span>
        )}
        {issue.value !== issue.anchor && <small>Financial estimate {cash(issue.anchor)}</small>}
      </div>
      <strong>{cash(issue.value)}</strong>
    </li>
  );
}

export function ForecastPath({
  film,
  opening,
  now,
  asOf,
}: {
  film: Film;
  opening: string;
  now: number;
  asOf: string;
}) {
  const current = film.latest?.stage ?? "Early";
  const [selected, select] = useState<(typeof stages)[number]>(current);
  const history = film.path?.history ?? [];
  const check = nextCheck(opening, now, film.latest?.readLead);
  const closed = now >= Date.parse(opening);
  const records = history.filter((e) => e.stage === selected).reverse();
  const index = stages.indexOf(selected);
  return (
    <section className="forecastPath" aria-label="Forecast timeline">
      <div className="line">
        <h2>Forecast timeline</h2>
        <small>
          {closed
            ? "Closed at opening"
            : check
              ? "Review by " + dayLabel(check.deadline) + " · 00:00 UTC"
              : "Open for review"}
          <br />
          First tracked opening · {dayLabel(opening)}
        </small>
      </div>
      <div className="stageRail">
        {stages.map((s, i) => {
          const last = history.findLast((e) => e.stage === s);
          const date = Date.parse(opening) - [0, 14, 2][i] * 86400000;
          return (
            <button key={s} onClick={() => select(s)} aria-pressed={selected === s}>
              <span>{s}</span>
              <small>
                {last
                  ? cash(last.value)
                  : i === 0
                    ? cash(film.cases[0].value)
                    : date <= now
                      ? closed
                        ? "No update"
                        : "Pending"
                      : i === 1
                        ? "28 & 14 days"
                        : "7 & 2 days"}
                {current === s ? " · Latest" : ""}
              </small>
            </button>
          );
        })}
      </div>
      <div className="stageDetails" aria-live="polite">
        <p>
          {evidence[index]}
          {index > 0 && (
            <small>
              Checkpoints ·{" "}
              {(index === 1 ? [28, 14] : [7, 2])
                .map((k) => dayLabel(Date.parse(opening) - k * 86400000))
                .join(" / ")}
            </small>
          )}
        </p>
        <ul>
          {records.map((e) => (
            <Evidence key={e.issued} issue={e} />
          ))}
          {index === 0 ? (
            <li>
              <div>
                Original estimate
                <small>
                  {dayLabel(asOf)} · {film.borrowed ? "Related franchise" : "Direct series"}
                </small>
              </div>
              <strong>{cash(film.cases[0].value)}</strong>
            </li>
          ) : (
            !records.length && (
              <li>
                <div>
                  No {selected.toLowerCase()} update issued.
                  <small>The last supported estimate carries forward.</small>
                </div>
              </li>
            )
          )}
        </ul>
      </div>
    </section>
  );
}

export function UpcomingCheck({
  films,
  now,
  read,
}: {
  films: Film[];
  now: number;
  read: (f: Film) => void;
}) {
  const next = films
    .flatMap((f) => {
      const check = f.path && nextCheck(f.path.opening, now, f.latest?.readLead);
      return check ? [{ film: f, ...check }] : [];
    })
    .sort((a, b) => a.deadline - b.deadline)[0];
  if (!next) return null;
  return (
    <button className="nextCheckpoint" onClick={() => read(next.film)}>
      <span className="micro">Next {next.lead <= 7 ? "final" : "campaign"} check</span>
      <span>
        {dayLabel(next.deadline)} · {next.film.title} ↗
      </span>
    </button>
  );
}
