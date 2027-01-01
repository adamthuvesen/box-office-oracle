import { describe, it, expect } from "vitest";
import {
  findBrands,
  relative,
  median,
  total,
  intelligenceSchema,
  type Franchise,
} from "@/lib/intelligence";
const brand: Franchise = {
  name: "North",
  parent: "Atlas",
  score: 69,
  factors: [60, 80, 54, null, 40, null, 75],
  films: [
    ["Q101", "The First", 2018, 301, "Northern Lights"],
    ["Q102", "The Return", 2022, 501, "Northern Lights"],
  ],
};
const other: Franchise = {
  ...brand,
  name: "South",
  score: 61,
  films: [["Q103", "One Day", 1998, 900, "Southern Sky"]],
};
const src = "https://example.org";
const s = {
  id: 1,
  title: "The Next",
  brand: "North",
  series: "Northern Lights",
  opening: "2027-01-28",
  reference: "The Return",
  related: false,
  end: "2026-12-27",
  priorEnd: "2022-05-01",
  lead: 32,
  current: Array.from({ length: 42 }, (_, i) => i),
  previous: [],
  web: null,
  yt: 1,
  through: "2026-12-26",
  term: "Next",
  webSource: src,
  ytSource: src,
  launch: null,
  video: null,
  markets: [["US", "2027-02-05", src, "studio"]],
  planAsOf: "2026-12-31",
  venues: null,
  sales: [],
};
const snapshot = {
  asOf: "2026-12-31",
  signals: [s],
  brands: [brand],
  early: [2, 11, 101],
  repeat: [2, 13, 102],
  four: [5, 21, 30],
};
describe("Analytical edition", () => {
  it("keeps unavailable traffic distinct from zero and uses matched trailing days", () => {
    expect(median([3, 5, 10, 9])).toBe(7);
    expect(relative(s)).toBeNull();
    expect(relative({ ...s, previous: [0, 0] })).toBeNull();
    const previous = s.current.map(() => 10);
    expect(relative({ ...s, previous })).toBe(2.05);
    expect(relative({ ...s, previous }, 14)).toBe(3.45);
    expect(relative({ current: [0], previous })).toBe(0);
  });
  it("ranks only matching samples and finds a series, movie or parent", () => {
    const all = [other, brand];
    expect(findBrands(all, "", "total", 1)).toEqual(all);
    expect(findBrands(all, "Atlas", "score", 1)).toEqual([brand, other]);
    expect(findBrands(all, "", "total", 2)).toEqual([brand]);
    expect(findBrands(all, "northern lights", "score", 1)).toEqual([brand]);
    expect(findBrands(all, "the return", "score", 1)).toEqual([brand]);
    expect(total(brand)).toBe(802);
  });
  it("rejects duplicate film assignments and incompatible comparisons", () => {
    expect(intelligenceSchema.safeParse(snapshot).success).toBe(true);
    expect(
      intelligenceSchema.safeParse({
        ...snapshot,
        brands: [brand, { ...brand, name: "Duplicate" }],
      }).success,
    ).toBe(false);
    expect(intelligenceSchema.safeParse({ ...snapshot, repeat: [3, 20, 45] }).success).toBe(false);
    for (const patch of [
      { lead: 21 },
      { end: "2027-01-01" },
      { brand: "Missing" },
      { through: "2027-01-01" },
      { current: [1, 2] },
      { markets: [["FR", "2027-01-27", src, "studio"]] },
      { sales: [["FR", "2026-12-21", 10, 8, src]] },
      { webSource: "javascript:void(0)" },
    ]) {
      expect(
        intelligenceSchema.safeParse({ ...snapshot, signals: [{ ...s, ...patch }] }).success,
      ).toBe(false);
    }
  });
});
