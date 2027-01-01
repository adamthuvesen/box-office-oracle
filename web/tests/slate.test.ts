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
