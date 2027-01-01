import { useState } from "react";
import { useSearchParams } from "next/navigation";
import Link from "next/link";
import {
  type Intelligence,
  type Franchise,
  profile,
  findBrands,
  total,
  campaign,
  dossier,
} from "@/lib/intelligence";
import { amountText as usd } from "@/lib/box-office";
import { num } from "@/lib/slate";
import { Icon } from "../edition/controls";

const factors = [
  "Drawing power",
  "Consistency",
  "Momentum",
  "Prior attention",
  "Longevity",
  "Reach proxy",
  "Resilience",
];
const weights = [30, 15, 15, 15, 10, 10, 5];
function Scale({ n }: { n: number | null }) {
  return (
    <span className="graded">
      <span className="meter">{n !== null && <i style={{ width: n + "%" }} />}</span>
      <b>{n?.toFixed(1) ?? "—"}</b>
    </span>
  );
}
export function Brands({ data }: { data: Intelligence }) {
  const params = useSearchParams();
  const [query, search] = useState("");
  const [order, sort] = useState("score");
  const [minimum, limit] = useState(1);
  const [size, more] = useState(30);
  const active = data.brands.find((b) => b.name === params.get("brand"));
  if (active) return <Profile key={active.name} b={active} data={data} />;
  const matches = findBrands(data.brands, query, order, minimum);
  return (
    <div className="wrap plain">
      <div className="micro">Historical strength · Worldwide through 2023</div>
      <h1>Franchises</h1>
      <p className="lede">
        Explore {data.brands.length} brands across{" "}
        {new Set(data.brands.flatMap((b) => b.films.map((f) => f[4]))).size} series. Trace a score
        to the films behind it, or compare two franchises side by side.
      </p>
      <div className="line tools">
        <label>
          <Icon name="search" />
          <input
            type="search"
            aria-label="Search franchises and films"
            placeholder="Find a brand, series or film"
            value={query}
            onChange={(e) => {
              search(e.target.value);
              more(30);
            }}
          />
        </label>
        <select
          aria-label="Minimum films"
          value={minimum}
          onChange={(e) => {
            limit(+e.target.value);
            more(30);
          }}
        >
          <option value="1">All samples</option>
          <option value="2">2+ films</option>
          <option value="3">3+ films</option>
          <option value="5">5+ films</option>
        </select>
        <select
          aria-label="Rank franchises by"
          value={order}
          onChange={(e) => sort(e.target.value)}
        >
          <option value="score">By strength</option>
          <option value="momentum">By momentum</option>
          <option value="total">By gross</option>
          <option value="films">By film count</option>
        </select>
      </div>
      <div className="brandRow micro headings">
        <span>#</span>
        <span>{matches.length} brands</span>
        <span>Films</span>
        <span>Gross</span>
        <span>Momentum</span>
        <span>
          <span className="wideValue">Strength / 100</span>
          <span className="thinValue">
            {order === "momentum" ? "Momentum" : order === "films" ? "Films" : "Strength"}
          </span>
        </span>
        <span />
      </div>
      {matches.slice(0, size).map((b, i) => (
        <Link prefetch={false} key={b.name} className="brandRow" href={profile(b.name)}>
          <span className="mono">{num(i + 1)}</span>
          <span>
            {b.name}
            <small>
              {b.parent && b.parent + " · "}
              {b.films.length === 1
                ? "One film · limited evidence"
                : b.films[0][2] + "–" + b.films.at(-1)?.[2]}
            </small>
          </span>
          <span>{b.films.length}</span>
          <span>{usd(total(b))}</span>
          <span>{b.factors[2]?.toFixed(1) ?? "—"}</span>
          <span className="wideValue">
            <Scale n={b.score} />
          </span>
          <b className="thinValue">
            {order === "momentum"
              ? (b.factors[2]?.toFixed(1) ?? "—")
              : order === "films"
                ? b.films.length
                : b.score.toFixed(1)}
          </b>
          <Icon name="up" size={15} />
        </Link>
      ))}
      {matches.length > size && (
        <button className="jump" onClick={() => more(size + 30)}>
          Show {Math.min(30, matches.length - size)} more <Icon name="plus" size={14} />
        </button>
      )}
      {!matches.length && (
        <button
          className="jump"
          onClick={() => {
            search("");
            limit(1);
          }}
        >
          No matches · Reset filters
        </button>
      )}
      <section className="endnote">
        <h2>How strength works</h2>
        <p>
          The index combines seven measures on a 100-point scale. Thin evidence pulls the score
          toward 50. Gross includes only listed films in nominal worldwide USD. Newer releases
          appear separately in the charts.
        </p>
        <Link className="jump" href="/box-office?view=franchises">
          Explore TMDB collections through 2026 <Icon name="next" />
        </Link>
      </section>
    </div>
  );
}
function Profile({ b, data }: { b: Franchise; data: Intelligence }) {
  const params = useSearchParams();
  const other = data.brands.find((r) => r.name === params.get("against") && r.name !== b.name);
  const related = data.brands.filter((r) => b.parent && r.parent === b.parent && r.name !== b.name);
  const options = data.brands
    .filter((r) => r.name !== b.name)
    .sort((a, c) => a.name.localeCompare(c.name, "en"));
  const [branch, choose] = useState("");
  const branches = [...new Set(b.films.map((f) => f[4]))];
  const films = b.films.filter((f) => !branch || branch === f[4]);
  const peak = Math.max(...films.map((f) => f[3]));
  const upcoming = data.signals.filter((s) => s.brand === b.name);
  return (
    <div className="wrap plain">
      <div className="line">
        <Link href="/franchises" className="jump">
          <Icon name="prev" size={15} /> Franchises
        </Link>
        <select
          value={other?.name ?? ""}
          aria-label="Compare franchise"
          onChange={(e) =>
            history.pushState(
              null,
              "",
              profile(b.name) +
                (e.target.value ? "&against=" + encodeURIComponent(e.target.value) : ""),
            )
          }
        >
          <option value="">Compare with…</option>
          {options.map((o) => (
            <option key={o.name}>{o.name}</option>
          ))}
        </select>
      </div>
      <h1>{b.name}</h1>
      <div className="micro">
        {b.parent ? b.parent + " / " : ""}Brand #{data.brands.indexOf(b) + 1} · Worldwide sample
        through 2023
      </div>
      {upcoming.map((s) => (
        <div className="actions" key={s.id}>
          <Link href={dossier(s.id)}>
            {s.title} · 2027 forecast <Icon name="up" size={15} />
          </Link>
          <Link href={campaign(s.id)}>
            Audience interest <Icon name="next" size={15} />
          </Link>
        </div>
      ))}
      <div className="versus">
        {[b, ...(other ? [other] : [])].map((item) => (
          <div key={item.name}>
            <div className="micro">{item.name}</div>
            <span className="bigNumber">
              {item.score.toFixed(1)}
              <small> / 100</small>
            </span>
            <p>
              {usd(total(item))} across {item.films.length}{" "}
              {item.films.length === 1 ? "film · limited evidence" : "films"} ·{" "}
              {usd(total(item) / item.films.length)} average
            </p>
          </div>
        ))}
        {!other && (
          <div>
            <div className="micro">Highest observed gross</div>
            <span className="bigNumber">{usd(Math.max(...b.films.map((f) => f[3])))}</span>
            <p>{b.films.toSorted((a, c) => c[3] - a[3])[0][1]}</p>
          </div>
        )}
      </div>
      <div className="deskColumns secondary">
        <section>
          <h2>Strength profile</h2>
          <div className="dimension micro">
            <span>Factor · Weight</span>
            <span>{b.name}</span>
            {other && <span>{other.name}</span>}
          </div>
          {factors.map((name, i) => (
            <div className="dimension" key={name}>
              <span>
                {name}
                <small>{weights[i]}%</small>
              </span>
              <Scale n={b.factors[i]} />
              {other && <Scale n={other.factors[i]} />}
            </div>
          ))}
          <small className="explain">
            The weighted index shrinks sparse evidence toward 50. A dash means no measurement.
            Momentum tracks changes in drawing power over the last two transitions. Reach uses
            reported US amounts as a geographic proxy. The index is descriptive and carries no
            probability.
          </small>
          {other && (
            <Link
              className="jump"
              href={profile(other.name) + "&against=" + encodeURIComponent(b.name)}
            >
              Explore {other.name} <Icon name="next" />
            </Link>
          )}
        </section>
        <section>
          <h2>Release history</h2>
          {branches.length > 1 && (
            <select
              aria-label="Filter series"
              value={branch}
              onChange={(e) => choose(e.target.value)}
            >
              <option value="">All series</option>
              {branches.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          )}
          <small className="caption">
            {films.length} listed · {usd(films.reduce((n, f) => n + f[3], 0))} worldwide
          </small>
          {films.map(([id, title, year, gross, series]) => (
            <Link
              className="strip archiveFilm"
              prefetch={false}
              href={id === "Q76448600" ? dossier(8) : "/worldwide?movie=" + id}
              key={id}
            >
              <span className="mono">{year}</span>
              <span>
                {title}
                <small>
                  {series}
                  {id === "Q76448600" ? " · Variety estimate" : ""}
                </small>
              </span>
              <b>{usd(gross)}</b>
              <i style={{ width: (100 * gross) / peak + "%" }} />
            </Link>
          ))}
          <small className="explain">
            Includes eligible releases only. Filtering a series leaves the brand score unchanged.
          </small>
          {related.length > 0 && (
            <>
              <h3>Also in {b.parent}</h3>
              <div className="related">
                {related.map((r) => (
                  <Link prefetch={false} key={r.name} href={profile(r.name)}>
                    {r.name} <Icon name="up" size={13} />
                  </Link>
                ))}
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
