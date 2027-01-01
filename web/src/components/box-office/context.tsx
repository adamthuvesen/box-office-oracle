import {
  amountText as usd,
  breakdown,
  type MovieRecord as Movie,
  type Series,
} from "@/lib/box-office";
import { useState } from "react";
import { ComparePair } from "./compare";

export function Benchmarks({
  film,
  year,
  open,
}: {
  film: Movie;
  year: Movie[];
  open: (m: Movie) => void;
}) {
  const [{ leader, median }] = breakdown(year);
  const rank = year.indexOf(film);
  const rival = year[rank === 0 ? 1 : rank - 1];
  const gap = rival ? Math.abs(film.gross - rival.gross) : 0;
  return (
    <div className="benchmarks">
      <div className="micro">The field · {film.year}</div>
      {rival && (
        <button className="benchmark" onClick={() => open(rival)}>
          <span>
            #{year.indexOf(rival) + 1} · {rival.title}
          </span>
          <b>{usd(rival.gross)}</b>
          <i style={{ width: (100 * rival.gross) / leader.gross + "%" }} />
        </button>
      )}
      <div className="benchmark current">
        <span>
          #{rank + 1} · {film.title}
        </span>
        <b>{usd(film.gross)}</b>
        <i style={{ width: (100 * film.gross) / leader.gross + "%" }} />
      </div>
      <div className="benchmark">
        <span>Median release</span>
        <b>{usd(median)}</b>
        <i style={{ width: (100 * median) / leader.gross + "%" }} />
      </div>
      {rival && (
        <div className="line">
          <small>
            {gap ? usd(gap) + (rank ? " behind #" + rank : " ahead of #2") : "Level on revenue"}
          </small>
          <ComparePair first={film} second={rival} />
        </div>
      )}
    </div>
  );
}

export function Trajectory({ series, open }: { series: Series; open: (m: Movie) => void }) {
  const rows = series.rows;
  const [hover, setHover] = useState<Movie>();
  const active = hover ?? series.peak;
  const x = (i: number) => (100 * i) / (rows.length - 1);
  const y = (m: Movie) => 96 - (88 * m.gross) / series.peak.gross;
  const path = rows.map((m, i) => (i ? "L" : "M") + x(i) + " " + y(m)).join(" ");
  return (
    <div className="releaseGraph">
      <div className="line">
        <div className="micro">By release</div>
        <small>
          {active.year} · {usd(active.gross)}
        </small>
      </div>
      <div className="curve">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id="tint" x2="0" y2="1">
              <stop stopColor="currentColor" stopOpacity=".32" />
              <stop offset="1" stopColor="currentColor" stopOpacity=".02" />
            </linearGradient>
          </defs>
          <path d={path + " L100 100H0Z"} fill="url(#tint)" />
          <path
            d={path}
            fill="none"
            stroke="currentColor"
            vectorEffect="non-scaling-stroke"
            strokeWidth="2"
          />
        </svg>
        {rows.map((m, i) => (
          <button
            key={m.id}
            style={{ left: "calc(16px + (100% - 32px) * " + x(i) / 100 + ")", top: y(m) + "%" }}
            onMouseEnter={() => setHover(m)}
            onMouseLeave={() => setHover(undefined)}
            onFocus={() => setHover(m)}
            onBlur={() => setHover(undefined)}
            aria-label={m.title + " · " + m.year + " · " + usd(m.gross)}
            title={m.title + " · " + m.year + " · " + usd(m.gross)}
            onClick={() => open(m)}
            data-active={m === active}
          />
        ))}
      </div>
      <div className="line mono">
        <span>{rows[0].year}</span>
        <span className="releaseCaption">{active.title}</span>
        <span>{rows.at(-1)?.year}</span>
      </div>
    </div>
  );
}
