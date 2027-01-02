import {
  calendarSchema,
  rankReleases,
  additions,
  initialFilter,
  filterReleases,
  type Release,
} from "@/lib/calendar";
import { nextCheck, stageFilm } from "@/lib/stages";
import { describe, expect, it } from "vitest";
import {
  race,
  closePairs,
  gapText,
  differenceText,
  searchChange,
  snapshotSource,
  displayFilms,
  rankFilms,
  slateSchema,
  type Slate,
} from "@/lib/slate";

function fixture(): Slate {
  const history = [
    { title: "First", year: 2016, value: 80, reported: false },
    { title: "Second", year: 2019, value: 100, reported: false },
  ];
  function grid(team: string, base: number) {
    return ([100, 70, 135] as const).map((pct) => ({
      team,
      budget: pct,
      pct,
      value: base + pct - 70,
    }));
  }
  return {
    asOf: "2026-12-30",
    films: Array.from({ length: 10 }, (_, id) => ({
      id,
      title: "Example " + id,
      date: "2027-01-" + (id + 10),
      early: { history, cases: grid("First", 100 + id) },
      frozen: {
        history,
        cases: [...grid("First", 200 - id), ...(id === 8 ? [] : grid("Second", 180 - id))],
      },
    })),
  };
}
describe("Edition snapshots", () => {
  it("keeps ranks tied to central runs across ordering, shortlisting and different sources", () => {
    const slate = slateSchema.parse(fixture());
    const films = rankFilms(slate, "early");
    expect(displayFilms(films, "opening", [8, 3]).map((v) => v.rank)).toEqual([7, 2]);
    expect(films[1]).toMatchObject({ id: 8, base: 138, rank: 2, lo: 108, hi: 173 });
    expect(rankFilms(slate, "frozen")[8]).toMatchObject({ id: 8, base: 222, rank: 9 });
    expect(rankFilms(slate, "early")).toEqual(films);
  });
  it("omits missing worldwide grosses without treating them as zero", () => {
    const slate = fixture();
    slate.films[0].early.history = [
      ...slate.films[0].early.history,
      { year: 2026, title: "Calendar entry", value: null, reported: false },
    ];
    const film = rankFilms(slateSchema.parse(slate), "early").find((v) => v.id === 0);
    expect(film?.history).toHaveLength(3);
    expect(film?.eligible.map((v) => v.year)).toEqual([2019, 2016]);
  });
  it("rejects incomplete or mislabeled budget grids", () => {
    const slate = fixture();
    const runs = slate.films[0].early.cases;
    runs[1].pct = 135;
    expect(slateSchema.safeParse(slate).success).toBe(false);
    runs.length = 0;
    expect(slateSchema.safeParse(slate).success).toBe(false);
  });
});

it("prefers a complete retention panel and preserves earlier snapshots", () => {
  const old = fixture();
  expect(snapshotSource(old, null)).toBe("early");
  const slate = slateSchema.parse({
    ...old,
    films: old.films.map((f) => ({
      ...f,
      retention: {
        basis: f.id === 2 ? "proxy" : "series",
        cases: f.early.cases.map((c) => ({ ...c, value: 500 - f.id + c.pct })),
      },
    })),
  });
  expect(snapshotSource(slate, null)).toBe("retention");
  for (const source of ["early", "frozen"] as const) {
    expect(snapshotSource(slate, source)).toBe(source);
    expect(rankFilms(slate, source)).toEqual(rankFilms(old, source));
  }
  const results = rankFilms(slate, "retention");
  expect(results[0]).toMatchObject({ base: 600, lo: 570, hi: 635, rank: 1 });
  expect(results[2].borrowed).toBe(true);
  const issue = {
    issued: "2027-01-11T23:59:59Z",
    stage: "Final",
    anchor: 750,
    value: 750,
    reason: "Reviewed budget change",
    ranks: {},
    ratio: null,
    midpoints: null,
    confirmed: false,
    readLead: null,
  };
  const revised = stageFilm.parse({
    title: results[2].title,
    opening: "2027-01-12",
    original: 598,
    history: [issue],
  });
  const updated = { ...slate, paths: [revised] };
  expect(rankFilms(updated, "retention")[0]).toMatchObject({
    rank: 1,
    id: 2,
    base: 750,
    cases: results[2].cases,
    lo: 568,
    hi: 633,
  });
  expect(rankFilms(updated, "early")).toEqual(rankFilms(slate, "early"));
  expect(rankFilms(updated, "frozen")).toEqual(rankFilms(slate, "frozen"));
  expect(
    stageFilm.safeParse({ ...revised, history: [{ ...issue, issued: "2027-01-12T00:00:00Z" }] })
      .success,
  ).toBe(false);
  expect(stageFilm.safeParse({ ...revised, history: [issue, issue] }).success).toBe(false);
  expect(
    stageFilm.safeParse({ ...revised, history: [{ ...issue, confirmed: true }] }).success,
  ).toBe(false);
  expect(nextCheck("2027-01-28", Date.parse("2026-12-31"))?.lead).toBe(14);
  expect(nextCheck("2027-01-28", Date.parse("2027-01-27"))).toBeUndefined();
  const partial = structuredClone(slate);
  delete partial.films[0].retention;
  expect(slateSchema.safeParse(partial).success).toBe(false);
  const run = slate.films[0].retention?.cases[0];
  if (run) run.budget += 100;
  expect(slateSchema.safeParse(slate).success).toBe(false);
});

it("keeps relative search interest separate from forecasts and rejects unsafe charts", () => {
  const slate = fixture();
  const channel = {
    before: 2,
    after: 4,
    href: "https://trends.google.com/trends/explore?q=Example",
  };
  const interest = {
    start: "2026-11-15",
    end: "2026-12-26",
    web: channel,
    youtube: channel,
    query: "Example",
  };
  const original = rankFilms(slate, "early");
  slate.films[0].interest = interest;
  const ranked = rankFilms(slateSchema.parse(slate), "early");
  expect(ranked.map((f) => f.base)).toEqual(original.map((f) => f.base));
  expect(ranked.at(-1)?.interest).toEqual(interest);
  expect(searchChange(channel)).toBe("+100%");
  expect(searchChange({ ...channel, before: 1.5 })).toBe("Too sparse");
  expect(searchChange({ ...channel, after: 1 })).toBe("Too sparse");
  expect(searchChange({ ...channel, after: 2 })).toBe("Flat");
  slate.asOf = "2026-12-25";
  expect(slateSchema.safeParse(slate).success).toBe(false);
  slate.asOf = "2026-12-30";
  channel.href = "https://trends.google.com.example.com/";
  expect(slateSchema.safeParse(slate).success).toBe(false);
});

describe("Close races", () => {
  it("uses unrounded central amounts and a strict smaller-denominator boundary", () => {
    expect(race(100, 125).close).toBe(false);
    expect(race(124, 100).close).toBe(true);
    expect(gapText(race(577446893, 576584023).gap)).toBe("0.15%");
    expect(differenceText(862870)).toBe("$863K");
    expect(gapText(0.24997)).toBe("<25%");
  });
  it("keeps ranks across sorts, never chains or includes a hidden rival", () => {
    const rows = rankFilms(fixture(), "early")
      .slice(0, 3)
      .map((f, i) => ({ ...f, base: [144, 120, 100][i] }));
    const pairs = closePairs(rows);
    expect(pairs.map((p) => [p.first.rank, p.second.rank])).toEqual([
      [1, 2],
      [2, 3],
    ]);
    expect(closePairs(rows.toReversed())).toEqual(pairs);
    expect(closePairs([rows[0], rows[2]])).toEqual([]);
  });
});

describe("Expanded 2027 calendar", () => {
  const asOf = "2026-12-30T00:00:00Z";
  const film: Release = {
    id: "new-1",
    title: "Café",
    date: "2027-03-08",
    market: "FR",
    source: "https://example.org/calendar",
    genres: ["Drama"],
    country: null,
    distributor: null,
    kind: null,
    value: 200,
    model: "Comparable films",
    detail: "Historical comparison.",
    peers: 3,
    comps: [{ year: 2021, title: "Example", value: 210 }],
    status: "active",
    previousDate: null,
    history: [{ issued: asOf, value: 200, model: "Comparable films" }],
  };
  it("merges only additions and keeps current featured ranks intact when browsing by date", () => {
    const movies = rankFilms(slateSchema.parse(fixture()), "early");
    const calendar = calendarSchema.parse({
      asOf,
      films: [
        film,
        { ...film, id: "old", title: movies[0].title },
        {
          ...film,
          id: "new-2",
          title: "Tentative",
          status: "review",
          value: null,
          date: "2027-01-01",
        },
      ],
    });
    const rows = rankReleases(movies, additions(calendar, movies));
    expect(rows).toHaveLength(12);
    expect(rows[1]).toMatchObject({ overall: 2, film: { rank: 1, base: 139 } });
    expect(filterReleases(rows, { ...initialFilter, order: "opening" })[0]).toMatchObject({
      title: "Tentative",
      overall: null,
      value: null,
    });
    expect(
      filterReleases(rows, {
        ...initialFilter,
        month: "03",
        query: "cafe",
        category: "method:" + film.model,
      }),
    ).toEqual([rows[0]]);
    expect(filterReleases(rows, { ...initialFilter, category: "ranked" })).toHaveLength(11);
    expect(filterReleases(rows, { ...initialFilter, category: "unranked" })).toHaveLength(1);
    expect(filterReleases(rows, { ...initialFilter, category: "genre:Drama" })).toHaveLength(2);
    expect(filterReleases(rows, { ...initialFilter, month: "09" })).toHaveLength(0);
    expect(rows[0]).toMatchObject({ overall: 1, title: film.title });
  });
  it("rejects unverified amounts, future issues and unsafe date links", () => {
    for (const change of [
      { value: 190 },
      { status: "review" },
      { history: [] },
      { source: "http://example.org" },
      { source: "https://secret@example.org" },
      { history: [{ ...film.history[0], issued: "2027-01-02T00:00:00Z" }] },
    ]) {
      expect(calendarSchema.safeParse({ asOf, films: [{ ...film, ...change }] }).success).toBe(
        false,
      );
    }
    expect(calendarSchema.safeParse({ asOf, films: [film, film] }).success).toBe(false);
  });
});
