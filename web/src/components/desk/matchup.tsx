import { useSearchParams } from "next/navigation";
import Image from "next/image";
import Link from "next/link";
import { type Film, date, cash, cost, race, gapText, differenceText } from "@/lib/slate";
import {
  type Intelligence,
  multiple,
  relative,
  campaign,
  dossier,
  profile,
} from "@/lib/intelligence";
import { Icon } from "../edition/controls";
export function Matchup({
  films,
  data,
  asOf,
}: {
  films: Film[];
  data: Intelligence;
  asOf?: string;
}) {
  const params = useSearchParams();
  const a = films.find((f) => String(f.id) === params.get("a")) ?? films[0];
  const b =
    films.find((f) => f.id !== a?.id && String(f.id) === params.get("b")) ??
    films.find((f) => f.id !== a?.id);
  if (!a || !b)
    return (
      <div className="wrap plain">
        <h1>Comparison unavailable</h1>
        <Link href="/forecasts">Return to slate</Link>
      </div>
    );
  const pair = [a, b];
  const chosen = pair.map(
    (f, i) => f.cases.find((c) => String(c.pct) === params.get("cost" + i)) ?? f.cases[0],
  );
  const testing = params.has("cost0") || params.has("cost1");
  const values = pair.map((f, i) => (testing ? chosen[i].value : f.base));
  const delta = values[0] - values[1];
  const central = race(a.base, b.base);
  const high = Math.max(1e9, a.hi, b.hi, ...values);
  const shift = (i: number, id: number, pct: number) => {
    const next = new URLSearchParams({
      a: String(a.id),
      b: String(b.id),
      cost0: String(chosen[0].pct),
      cost1: String(chosen[1].pct),
    });
    next.set(i ? "b" : "a", String(id));
    next.set("cost" + i, String(pct));
    if (!testing && id !== pair[i].id) {
      next.delete("cost0");
      next.delete("cost1");
    }
    history.replaceState(null, "", "/forecasts/compare?" + next);
  };
  return (
    <div className="wrap plain">
      <div className="line">
        <Link className="jump" href="/forecasts">
          <Icon name="prev" size={15} />
          2027 slate
        </Link>
        <Link className="jump" href={"/forecasts/compare?a=" + a.id + "&b=" + b.id}>
          Reset budgets
        </Link>
      </div>
      <h1>
        Head to <em>head</em>
      </h1>
      <p className="lede">
        {testing ? "Original budget cases · " + asOf : "Current forecasts"} · Worldwide USD. Select
        a budget to compare the original scenarios.
      </p>
      {central.close && (
        <p className="raceCaption">
          <strong>Close race</strong> ·{" "}
          {central.gap === 0 ? (
            "The estimates are level."
          ) : (
            <>
              The central estimates are {differenceText(central.difference)} apart (
              {gapText(central.gap)}).
            </>
          )}{" "}
          Under 25%, the order is uncertain.
        </p>
      )}
      <div className="duel">
        {pair.map((f, i) => {
          const s = data.signals.find((row) => row.id === f.id);
          const brand = data.brands.find((row) => row.name === s?.brand);
          const run = { ...chosen[i], value: values[i] };
          return (
            <section key={i}>
              <Image src={"/slate/" + f.id + ".webp"} alt="" unoptimized width={840} height={260} />
              <select
                aria-label={i ? "Second forecast" : "First forecast"}
                value={f.id}
                onChange={(e) => shift(i, +e.target.value, 100)}
              >
                {films
                  .filter((g) => g.id !== pair[1 - i].id)
                  .map((g) => (
                    <option value={g.id} key={g.id}>
                      {g.title}
                    </option>
                  ))}
              </select>
              <Link href={dossier(f.id)} className="jump">
                {f.title}
                <Icon name="up" size={14} />
              </Link>
              <small>
                Featured #{f.rank} · {cash(f.base)} estimate · {date(f)} US
              </small>
              <div className="seg" role="group" aria-label={f.title + " budget"}>
                {[70, 100, 135].map((n) => (
                  <button
                    key={n}
                    onClick={() => shift(i, f.id, n)}
                    aria-pressed={testing && run.pct === n}
                  >
                    {n}%
                  </button>
                ))}
              </div>
              <small>
                {testing
                  ? "Assumed cost · " + cost(run.budget)
                  : (f.latest?.stage ?? "Early") + " forecast"}
              </small>
              <span className="bigNumber">{cash(run.value)}</span>
              <div className="micro">{testing ? "Scenario gross" : "Worldwide estimate"}</div>
              <div className="ruler">
                <i style={{ width: (run.value / high) * 100 + "%" }} />
                <b style={{ left: (1e9 / high) * 100 + "%" }} />
              </div>
              <small>
                {cash(Math.abs(run.value - 1e9))} {run.value >= 1e9 ? "above" : "below"} $1B
              </small>
              <div className="matchFact">
                <small>Against {f.borrowed ? "related film" : "reference"}</small>
                <strong>{Math.round((run.value / f.eligible[0].value) * 100)}%</strong>
                <small>
                  {f.eligible[0].title} · {f.eligible[0].year}
                </small>
              </div>
              {brand && (
                <Link className="matchFact" href={profile(brand.name)}>
                  <small>Brand strength</small>
                  <strong>{brand.score.toFixed(1)}</strong>
                  <small>{brand.name} ↗</small>
                </Link>
              )}
              {s && (
                <Link className="matchFact" href={campaign(f.id)}>
                  <small>Relative readership</small>
                  <strong>{multiple(relative(s))}</strong>
                  <small>vs {s.reference} ↗</small>
                </Link>
              )}
            </section>
          );
        })}
      </div>
      <div className="verdict" aria-live="polite">
        {delta === 0 ? (
          testing ? (
            "These scenarios are level."
          ) : (
            "The forecasts are level."
          )
        ) : (
          <>
            {pair[delta > 0 ? 0 : 1].title} leads by <em>{differenceText(Math.abs(delta))}</em>
            {testing ? " in this scenario." : "."}
          </>
        )}
      </div>
      <p>
        These are saved budget scenarios, with no probability attached. They leave the default
        estimates and ranks unchanged. The ruler marks $1B. Current forecasts may include later
        updates.
      </p>
    </div>
  );
}
