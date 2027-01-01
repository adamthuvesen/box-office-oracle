import { useState } from "react";
import { useSearchParams } from "next/navigation";
import Link from "next/link";
import Image from "next/image";
import {
  type Signal,
  type Intelligence,
  campaign,
  profile,
  dossier,
  multiple,
  relative,
  median,
} from "@/lib/intelligence";
import { type Film, cash } from "@/lib/slate";
import { Icon } from "../edition/controls";

const count = (n: number) => n.toLocaleString("en-US");
const field = (s: Signal, by: string) =>
  by === "web" ? s.web : by === "youtube" ? s.yt : relative(s);
export function Campaigns({ data, films }: { data: Intelligence; films: Film[] }) {
  const params = useSearchParams();
  const [sort, setSort] = useState("readers");
  const list = data.signals.toSorted((a, b) =>
    sort === "date"
      ? a.opening.localeCompare(b.opening)
      : (field(b, sort) ?? -1) - (field(a, sort) ?? -1),
  );
  const s = list.find((s) => String(s.id) === params.get("title"));
  if (s) return <Detail s={s} key={s.id} list={list} f={films.find((f) => f.id === s.id)} />;
  return (
    <div className="wrap plain">
      <div className="micro">2027 campaigns · {data.asOf}</div>
      <h1>Anticipation</h1>
      <p className="lede">
        Compare each campaign with an earlier film at the same distance from release. Search shows
        how quickly interest in each title is changing.
      </p>
      <div className="line tools">
        <strong>{list.length} films</strong>
        <select aria-label="Order campaigns" value={sort} onChange={(e) => setSort(e.target.value)}>
          <option value="readers">Relative readership</option>
          <option value="date">First opening</option>
          <option value="web">Web search</option>
          <option value="youtube">YouTube search</option>
        </select>
      </div>
      <div className="pulseRow micro headings">
        <span>Film · first opening</span>
        <span>42 days</span>
        <span>Web</span>
        <span>YouTube</span>
        <span>
          <span className="wideValue">Readership</span>
          <span className="thinValue">
            {sort === "web" ? "Web" : sort === "youtube" ? "YouTube" : "Readership"}
          </span>
        </span>
        <span />
      </div>
      {list.map((r) => (
        <Link className="pulseRow" prefetch={false} key={r.id} href={campaign(r.id)}>
          <span className="picture">
            <Image alt="" width={72} height={46} src={"/slate/" + r.id + ".webp"} unoptimized />
            <span>
              {r.title}
              <small>
                {r.opening} · {r.markets.length} markets
              </small>
            </span>
          </span>
          <span>{r.current.length > 0 && <Spark values={r.current} />}</span>
          <span>{multiple(r.web)}</span>
          <span>{multiple(r.yt)}</span>
          <strong>
            <span className="wideValue">{multiple(relative(r))}</span>
            <span className="thinValue">{multiple(field(r, sort))}</span>
          </strong>
          <Icon name="up" size={15} />
        </Link>
      ))}
      <div className="endnote">
        <h2>Reading the signals</h2>
        <p>
          Readership compares 42-day medians of English Wikipedia user views. Each small chart has
          its own scale. Search compares a term’s latest 14-day median with the preceding 28 days on
          Google Web or YouTube Search. A dash means insufficient evidence. Campaign stages differ.
          None of these ratios change the forecasts.
        </p>
      </div>
    </div>
  );
}
function Spark({ values }: { values: number[] }) {
  const max = Math.max(...values, 1);
  return (
    <svg viewBox="0 0 124 36" aria-hidden="true" className="spark">
      <polyline
        points={values.map((v, i) => [i * 3, 34 - (32 * v) / max].join(",")).join(" ")}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
      />
    </svg>
  );
}
function day(end: string, i: number) {
  return new Date(Date.parse(end) - (41 - i) * 86400000).toISOString().slice(0, 10);
}
function Plot({ s }: { s: Signal }) {
  const [days, range] = useState(42);
  const [offset, setOffset] = useState(41);
  const max = Math.max(1, ...s.current.slice(-days), ...s.previous.slice(-days));
  const x = (i: number) => (1000 * i) / (days - 1),
    y = (v: number) => 211 - (200 * v) / max;
  function path(arr: number[]) {
    return arr
      .slice(-days)
      .map((v, i) => (i ? "L" : "M") + x(i) + " " + y(v))
      .join(" ");
  }
  const left = 42 - days;
  const index = Math.max(left, offset);
  const point = x(index - left);
  const alt = s.previous.length > 0;
  if (!s.current.length) return <p>No complete daily series is available yet.</p>;
  return (
    <section className="plotPanel">
      <div className="line">
        <h2>Daily readership</h2>
        <div className="seg">
          {[14, 42].map((n) => (
            <button key={n} aria-pressed={days === n} onClick={() => range(n)}>
              {n} days
            </button>
          ))}
        </div>
      </div>
      <p className="plotRatio">
        {relative(s, days) !== null ? (
          <>
            <strong>{multiple(relative(s, days))}</strong> the median readership of {s.reference}
            {s.related ? " · Related film" : ""}
          </>
        ) : (
          <>No matched window for {s.reference}. The daily archive begins in July 2015.</>
        )}
      </p>
      <div className="readLegend">
        <span>
          <i /> {s.title}
          <b>{count(s.current[index])}</b>
          <small>{day(s.end, index)}</small>
        </span>
        {alt && (
          <span>
            <i /> {s.reference}
            <b>{count(s.previous[index])}</b>
            <small>{day(s.priorEnd, index)}</small>
          </span>
        )}
      </div>
      <div
        className="curve"
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          setOffset(
            Math.min(
              41,
              Math.max(left, left + Math.round(((e.clientX - box.left) / box.width) * (days - 1))),
            ),
          );
        }}
      >
        <svg viewBox="0 0 1000 220" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <linearGradient id="tint" x1="0" x2="0" y1="0" y2="1">
              <stop stopColor="currentColor" stopOpacity=".22" />
              <stop offset="100%" stopColor="currentColor" stopOpacity=".01" />
            </linearGradient>
          </defs>
          {[11, 61, 111, 161, 211].map((h) => (
            <path key={h} d={"M0 " + h + "H1000"} stroke="var(--rule)" />
          ))}
          <path d={path(s.current) + "L1000 211H0Z"} fill="url(#tint)" />
          {alt && (
            <path
              d={path(s.previous)}
              fill="none"
              stroke="var(--muted)"
              strokeDasharray="6 4"
              strokeWidth="2"
              vectorEffect="non-scaling-stroke"
            />
          )}
          <path
            d={path(s.current)}
            fill="none"
            stroke="currentColor"
            strokeWidth="2.4"
            vectorEffect="non-scaling-stroke"
          />
          <path d={"M" + point + " 0V220"} stroke="var(--muted)" strokeWidth="1.2" />
        </svg>
        <i style={{ left: point / 10 + "%", top: y(s.current[index]) / 2.2 + "%" }} />
        <input
          type="range"
          min={left}
          max={41}
          value={index}
          aria-label="Days before release"
          aria-valuetext={`${s.lead + 41 - index} days before opening, ${s.current[index]} views${alt ? ", prior film " + s.previous[index] : ""}`}
          onChange={(e) => setOffset(+e.target.value)}
        />
      </div>
      <div className="line micro">
        <span>−{s.lead + days - 1}d</span>
        <span>{s.lead + 41 - index} days to opening</span>
        <span>−{s.lead}d</span>
      </div>
      <small className="explain">
        English Wikipedia · 0 to {count(max)} user views per day. Median{" "}
        {count(median(s.current.slice(-days)) ?? 0)}
        {alt ? " vs " + count(median(s.previous.slice(-days)) ?? 0) : ""}. Drag or use arrow keys to
        inspect. Page moves can affect the count.
      </small>
    </section>
  );
}
function Detail({ s, list, f }: { s: Signal; list: Signal[]; f?: Film }) {
  const v = s.video,
    l = s.launch,
    t = s.venues;
  return (
    <div className="wrap plain">
      <div className="line">
        <Link className="jump" href="/anticipation">
          <Icon name="prev" size={16} />
          Anticipation
        </Link>
        <select
          aria-label="Choose a campaign"
          value={s.id}
          onChange={(e) => {
            history.pushState(null, "", campaign(+e.target.value));
            window.scrollTo(0, 0);
          }}
        >
          {list.map((a) => (
            <option key={a.id} value={a.id}>
              {a.title}
            </option>
          ))}
        </select>
      </div>
      <div className="detailHeading">
        <Image unoptimized width={138} height={96} src={"/slate/" + s.id + ".webp"} alt="" />
        <div>
          <h1>{s.title}</h1>
          <div className="actions">
            {f && (
              <Link href={dossier(f.id)}>
                Forecast · {cash(f.base)} <Icon name="up" size={15} />
              </Link>
            )}
            <Link href={profile(s.brand)}>
              {s.brand} · Franchise <Icon name="up" size={15} />
            </Link>
          </div>
        </div>
      </div>
      <Plot s={s} />
      <div className="deskColumns secondary">
        <section>
          <h2>Search momentum</h2>
          <small className="caption">Worldwide · 14 days vs prior 28 · Through {s.through}</small>
          {[
            [s.webSource, "Google Web", multiple(s.web)],
            [s.ytSource, "YouTube Search", multiple(s.yt)],
          ].map(([href, name, result]) => (
            <a key={href} href={href} target="_blank" rel="noreferrer" className="strip">
              <span>{name}</span>
              <b>{result}</b>
              <Icon name="up" size={15} />
            </a>
          ))}
          <small className="explain">
            Query “{s.term}”. Both median indices must reach 2. Searches do not measure video views.
          </small>
          <h3>Trailer activity</h3>
          {v ? (
            <>
              <a className="jump" href={v[5]} target="_blank" rel="noreferrer">
                One YouTube upload · {v[0]} <Icon name="up" size={15} />
              </a>
              <p>
                {count(v[1])} views in 24 hours and {count(v[2])} over seven days. {count(v[3])}{" "}
                likes and {count(v[4])} comments to date.
              </p>
            </>
          ) : (
            <p>No verified video reading for this title.</p>
          )}
          {l && (
            <a className="jump" href={l[2]} target="_blank" rel="noreferrer">
              Reported launch · {count(l[0])} views in 24h · {l[1]}, {l[3]}{" "}
              <Icon name="up" size={15} />
            </a>
          )}
          {l && <small>Launch reporting may cover multiple platforms. Counts can overlap.</small>}
        </section>
        <section>
          <h2>Release calendar</h2>
          <small className="caption">Selected markets · Checked {s.planAsOf}</small>
          {s.markets.map(([code, d, href, basis]) => (
            <a key={code} href={href} target="_blank" rel="noreferrer" className="strip">
              <span>{new Intl.DisplayNames("en", { type: "region" }).of(code)}</span>
              <small>{basis}</small>
              <b>{d}</b>
              <Icon name="up" size={15} />
            </a>
          ))}
          <small className="explain">
            The earliest tracked date sets the comparison clock. The exclusive theatrical window is
            unknown.
          </small>
          <h3>Shows &amp; advance sales</h3>
          {t ? (
            <a href={t[3]} target="_blank" rel="noreferrer" className="jump">
              {t[1]} scheduled shows at {t[2]} independent cinemas in France · {t[0]}{" "}
              <Icon name="up" size={15} />
            </a>
          ) : (
            <p>No verified screening match in the French independent sample.</p>
          )}
          {s.sales.length ? (
            s.sales.map(([code, d, n, c, href]) => (
              <a className="jump" key={code + d + href} href={href}>
                {code} · {d} · {count(n)} tickets{c ? " / " + count(c) + " seats" : ""}
              </a>
            ))
          ) : (
            <p>Ticket counts and seat capacity are unavailable.</p>
          )}
        </section>
      </div>
    </div>
  );
}
