import { describe, it, expect } from "vitest";
import {
  sourceSchema,
  comparisonFilms,
  genreBreakdown,
  orderFilms,
  unpack,
  seriesList,
  yearlyLeaders,
  breakdown,
  lookup,
  type Records,
} from "@/lib/box-office";

const catalog: Records = {
  date: "2026-12-29",
  films: [
    ["1", "Origin", 2024, 20000000, 1200000, ["Drama"], 20, "New Dawn", null],
    ["2", "Second", 2025, 40000000, null, [], 20, "New Dawn", null],
    ["3", "Third", 2026, 35000000, 50, [], 20, "New Dawn", null],
    ["4", "Other", 2026, 15000000, 2000000, [], null, null, null],
  ],
};
describe("Box office", () => {
  it("keeps source scope and historical replays separate", () => {
    expect(sourceSchema(true).safeParse(catalog).success).toBe(false);
    const invalid = structuredClone(catalog);
    invalid.films[0][8] = 1234;
    expect(sourceSchema(false).safeParse(invalid).success).toBe(false);
    const world = {
      date: catalog.date,
      films: [["Q1", "Example", 2022, 16000000, null, [], null, null, 12000000]],
    };
    expect(sourceSchema(true).parse(world)).toEqual(world);
    expect(sourceSchema(false).safeParse(world).success).toBe(false);
  });
  it("reports each year's leader and median and masks implausibly low budgets", () => {
    const films = unpack(sourceSchema(false).parse(catalog));
    expect(yearlyLeaders(films).map((m) => m.title)).toEqual(["Origin", "Second", "Third"]);
    expect(breakdown(films)[0]).toMatchObject({ year: 2026, films: 2, median: 25000000 });
    expect(films.find((m) => m.id === "3")?.budget).toBeNull();
  });
  it("groups only identified releases and keeps chronology independent of revenue order", () => {
    const groups = seriesList(unpack(catalog));
    expect(groups).toHaveLength(1);
    expect(groups[0].gross).toBe(95000000);
    expect(groups[0].rows.map((m) => m.id)).toEqual(["1", "2", "3"]);
    expect(groups[0].peak.title).toBe("Second");
    expect(lookup("DÉJÀ-VU")).toBe("dejavu");
  });
});

describe("Comparisons and chart order", () => {
  it("preserves selection order and ignores duplicates and foreign IDs", () => {
    const films = unpack(catalog);
    expect(comparisonFilms(films, ["4", "4", "Q2", "1"]).map((f) => f.id)).toEqual(["4", "1"]);
    expect(
      comparisonFilms([...films, { ...films[0], id: "5" }], ["1", "2", "3", "4", "5"]),
    ).toHaveLength(4);
  });
  it("sorts without disturbing revenue ranks and puts missing budgets last", () => {
    const films = unpack(catalog);
    expect(orderFilms(films, "budget").map((f) => f.id)).toEqual(["4", "1", "2", "3"]);
    expect(orderFilms(films, "recent").map((f) => f.id)).toEqual(["3", "4", "2", "1"]);
    expect(orderFilms(films, "title").map((f) => f.id)).toEqual(["1", "4", "2", "3"]);
    expect(orderFilms(films, "gross").map((f) => f.id)).toEqual(["2", "3", "1", "4"]);
  });
});

it("counts a film once in each listed genre, retaining the median and leader", () => {
  const films = unpack(catalog);
  expect(
    genreBreakdown([{ ...films[0], genres: ["Drama", "Action", "Drama"] }, ...films.slice(1)]),
  ).toEqual([
    expect.objectContaining({ name: "Action", count: 1, median: 40000000 }),
    expect.objectContaining({
      name: "Drama",
      count: 2,
      median: 30000000,
      leader: expect.objectContaining({ id: "2" }),
    }),
  ]);
});
