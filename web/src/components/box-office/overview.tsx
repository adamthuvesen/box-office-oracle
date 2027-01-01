import { type ReactNode } from "react";
import { useSearchParams } from "next/navigation";
import Image from "next/image";
import { Icon } from "../edition/controls";
import {
  breakdown,
  genreBreakdown,
  yearlyLeaders,
  amountText as usd,
  type MovieRecord as Movie,
} from "@/lib/box-office";
const count = (n: number) => n.toLocaleString("en-US");
const numberText = (n: number) => n.toString().padStart(2, "0");
export function Plate({ art, children }: { art: number; children: ReactNode }) {
  return (
    <section className="marquee historyHero">
      <div className={art === 10 ? "screenArt premiere" : "screenArt"}>
        <Image
          alt=""
          width={art === 10 ? 2200 : 1800}
          height={art === 10 ? 880 : 1020}
          unoptimized
          src={"/slate/" + (art === 10 ? "premiere" : art) + ".webp"}
          loading="eager"
          fetchPriority="high"
        />
      </div>
      <div className="wrap">{children}</div>
    </section>
  );
}

export function Years({
  films,
  world,
  choose,
  art,
}: {
  films: Movie[];
  world: boolean;
  choose: (year: string) => void;
  art: number;
}) {
  const years = breakdown(films);
  return (
    <>
      <Plate art={art}>
        <div className="bill">
          <div className="billDate micro">
            {world ? "Worldwide archive" : "TMDB release charts"}
          </div>
          <h1>
            Year by <em>year</em>
          </h1>
          <p>
            Explore {count(films.length)} releases across {years.length} years. Select a year to see
            its rankings.
          </p>
          <button className="returnLink" onClick={() => choose("all")}>
            <Icon name="prev" size={16} />
            All films
          </button>
        </div>
      </Plate>
      <section className="wrap ledger">
        <div className="ledgerHead">
          <h2>Yearly leaders</h2>
        </div>
        <small className="historyNote">
          {world
            ? "Selected worldwide grosses · Nominal USD."
            : "Reported TMDB revenue · Nominal USD. Territories vary. 2026 is provisional."}{" "}
          Counts and medians cover listed films only.
        </small>
        <div className="chartGrid yearRow micro">
          <span>Year</span>
          <span>Leading film</span>
          <span>Films</span>
          <span>Median</span>
          <span>Leader</span>
          <span />
        </div>
        {years.map((r) => (
          <button
            key={r.year}
            className="chartGrid resultRow yearRow"
            onClick={() => choose(String(r.year))}
          >
            <span className="mono">{r.year}</span>
            <span className="chartName">
              {r.leader.title}
              <small>{r.billion ? r.billion + " at $1B or more" : "No films at $1B"}</small>
            </span>
            <span>{r.films}</span>
            <span>{usd(r.median)}</span>
            <span className="chartGross">
              <b>{usd(r.leader.gross)}</b>
            </span>
            <Icon name="up" size={15} />
          </button>
        ))}
      </section>
    </>
  );
}
export function Genres({
  films,
  world,
  choose,
}: {
  films: Movie[];
  world: boolean;
  choose: (genre: string, year: string) => void;
}) {
  const params = useSearchParams();
  const year = params.get("year") ?? "all";
  const groups = genreBreakdown(
    year === "all" ? films : films.filter((f) => String(f.year) === year),
  );
  const leaders = yearlyLeaders(films);
  return (
    <>
      <Plate art={2}>
        <div className="bill">
          <div className="billDate micro">
            {world ? "Worldwide archive" : "TMDB release charts"}
            <i />
            {leaders[0].year}–{leaders.at(-1)?.year}
          </div>
          <h1>
            Genre <em>charts</em>
          </h1>
          <p>
            Compare the median release in each genre, then open a ranking to see the individual
            films.
          </p>
          <button className="returnLink" onClick={() => choose("", year)}>
            <Icon name="prev" size={16} /> All films
          </button>
        </div>
      </Plate>
      <section className="wrap ledger">
        <div className="ledgerHead line">
          <h2>By median {world ? "gross" : "revenue"}</h2>
          <div className="finder">
            <select
              aria-label="Genre chart year"
              value={year}
              onChange={(e) => {
                const url = new URL(location.href);
                url.searchParams.set("year", e.target.value);
                history.replaceState(null, "", url);
              }}
            >
              <option value="all">All years</option>
              {leaders
                .slice()
                .reverse()
                .map((f) => (
                  <option key={f.id}>{f.year}</option>
                ))}
            </select>
          </div>
        </div>
        <small className="historyNote">
          Each film counts once per listed genre. Small samples can skew rankings.{" "}
          {world
            ? "Selected worldwide grosses."
            : "TMDB revenue · Territories vary · 2026 provisional."}{" "}
          Nominal USD.
        </small>
        <div className="seriesGrid micro">
          <span>#</span>
          <span>Genre</span>
          <span>Films</span>
          <span />
          <span>Median</span>
          <span />
        </div>
        {groups.map((g, i) => (
          <button
            className="seriesGrid resultRow genreRow"
            key={g.name}
            onClick={() => choose(g.name, year)}
          >
            <span className="mono">{numberText(i + 1)}</span>
            <span className="chartName">
              {g.name}
              <small>
                <span className="phoneYear">{count(g.count)} films · </span>Led by {g.leader.title}{" "}
                ({g.leader.year})
              </small>
            </span>
            <span>{count(g.count)}</span>
            <span className="chartGross">
              <span>
                <i style={{ width: (100 * g.median) / groups[0].median + "%" }} />
              </span>
            </span>
            <span className="chartGross">
              <b>{usd(g.median)}</b>
            </span>
            <Icon name="up" size={15} />
          </button>
        ))}
        {!groups.length && <div className="empty">No genre records for this selection.</div>}
      </section>
    </>
  );
}
