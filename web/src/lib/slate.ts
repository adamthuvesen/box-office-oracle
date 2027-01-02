import type { StageFilm } from "./stages";
import { z } from "zod";

export type Source = "retention" | "early" | "frozen";
const usd = z.number().int().positive();
const run = z.object({
  team: z.string().min(1),
  budget: usd,
  value: usd,
  pct: z.literal([70, 100, 135]),
});
const previous = z.object({
  title: z.string().min(1),
  year: z.number().int().max(2026),
  value: usd.nullable(),
  reported: z.boolean(),
});
const series = z
  .object({ history: z.array(previous).min(1), cases: z.array(run).min(3) })
  .refine(({ history, cases }) => {
    const teams = new Set(cases.map((c) => c.team));
    return (
      history.some((h) => h.value !== null) &&
      history.every((h, i) => !i || h.year >= history[i - 1].year) &&
      cases[0]?.pct === 100 &&
      cases.length === teams.size * 3 &&
      [...teams].every(
        (team) =>
          history.some((h) => h.title === team && h.value !== null) &&
          new Set(cases.filter((c) => c.team === team).map((c) => c.pct)).size === 3,
      ) &&
      cases.every((c) => Math.abs(c.budget - (cases[0].budget * c.pct) / 100) <= 1)
    );
  }, "Invalid scenario grid or missing history");
const channel = z.object({
  before: z.number().min(0).max(100),
  after: z.number().min(0).max(100),
  href: z
    .url({ protocol: /^https$/, hostname: /^trends[.]google[.]com$/ })
    .startsWith("https://trends.google.com/trends/explore?"),
});
const search = z
  .object({
    query: z.string().trim().min(1),
    start: z.iso.date(),
    end: z.iso.date(),
    web: channel,
    youtube: channel,
  })
  .refine(({ start, end }) => Date.parse(end) - Date.parse(start) === 41 * 86400000);
export function searchChange({ before, after }: z.infer<typeof channel>) {
  if (Math.min(before, after) < 2) return "Too sparse";
  const delta = Math.round((after / before - 1) * 100);
  return delta === 0
    ? "Flat"
    : (delta > 0 ? "+" : "−") + Math.abs(delta).toLocaleString("en-US") + "%";
}
const row = z.object({
  interest: search.optional(),
  id: z.number().int().min(0).max(9),
  title: z.string().min(1),
  date: z.iso.date().startsWith("2027-"),
  retention: z
    .object({ basis: z.enum(["series", "proxy"]), cases: z.array(run).length(3) })
    .optional(),
  early: series,
  frozen: series,
});
export const slateSchema = z.object({ asOf: z.iso.date(), films: z.array(row).length(10) }).refine(
  ({ films, asOf }) =>
    films.every((f) => !f.interest || f.interest.end <= asOf) &&
    new Set(films.map((f) => f.id)).size === 10 &&
    new Set(films.map((f) => f.title)).size === 10 &&
    (films.every((f) => !f.retention) ||
      films.every((f) =>
        f.retention?.cases.every((r, i) => {
          const original = f.early.cases[i];
          return (
            original &&
            r.pct === original.pct &&
            r.budget === original.budget &&
            r.team === original.team
          );
        }),
      )) &&
    films.every((f) => f.early.cases.length === 3 && f.frozen.cases.length <= 6) &&
    films.reduce((n, f) => n + f.frozen.cases.length, 0) === 57,
  "Incomplete 2027 snapshot",
);
export type Slate = z.infer<typeof slateSchema> & { paths?: StageFilm[]; stageError?: boolean };
export function snapshotSource(slate: Slate, requested: string | null): Source {
  if (requested === "frozen" || requested === "early") return requested;
  return slate.films[0]?.retention ? "retention" : "early";
}
export function rankFilms(slate: Slate, source: Source) {
  return slate.films
    .map(({ title, date, id, interest, ...models }) => {
      const { history } = source === "frozen" ? models.frozen : models.early;
      const model = models[source];
      if (!model) throw new Error("Missing franchise snapshot");
      const { cases } = model;
      const values = cases.map((c) => c.value);
      const path =
        source === "retention"
          ? slate.paths?.find((f) => f.title === title && f.original === values[0])
          : undefined;
      const latest = path?.history.at(-1);
      const eligible = history
        .filter((h) => h.value !== null)
        .map((h) => ({ ...h, value: Number(h.value) }))
        .reverse();
      return {
        interest,
        borrowed: source === "retention" && models.retention?.basis === "proxy",
        title,
        date,
        id,
        cases,
        history,
        eligible,
        path,
        latest,
        base: latest?.value ?? values[0],
        lo: Math.min(...values),
        hi: Math.max(...values),
        teams: [...new Set(cases.map((c) => c.team))],
      };
    })
    .sort((a, b) => b.base - a.base || a.id - b.id)
    .map((f, i) => ({ ...f, rank: i + 1 }));
}
export type Film = ReturnType<typeof rankFilms>[number];
export type Order = "rank" | "opening" | "spread";
export function displayFilms(films: Film[], order: Order, shortlist: number[] | null) {
  return films
    .filter((f) => !shortlist || shortlist.includes(f.id))
    .sort((a, b) =>
      order === "rank"
        ? a.rank - b.rank
        : order === "opening"
          ? a.date.localeCompare(b.date)
          : b.hi - b.lo - (a.hi - a.lo),
    );
}
export const num = (n: number) => String(n).padStart(2, "0");
export const cash = (n: number) =>
  n >= 1e9 ? "$" + (n / 1e9).toFixed(2) + "B" : "$" + Math.round(n / 1e6) + "M";
export const cost = (n: number) => "$" + +(n / 1e6).toFixed(3) + "M";
export const span = (f: Film) => cash(f.lo) + " – " + cash(f.hi);
export const date = (f: Film) =>
  new Date(f.date).toLocaleDateString("en-US", { timeZone: "UTC", month: "short", day: "numeric" });

// Catalog collection ID to 2027 slate ID. Navigation only, never a gross lookup.
export const nextFilms: Record<number, number> = {
  86311: 0,
  386382: 1,
  2150: 2,
  10: 3,
  8354: 4,
  119: 5,
  89137: 6,
  720879: 7,
  573436: 8,
};

// Compare unrounded dollar estimates pairwise. Closeness is not transitive.
export function race(a: number, b: number) {
  const difference = Math.abs(a - b);
  const smaller = Math.min(a, b);
  return { difference, gap: difference / smaller, close: difference * 4 < smaller };
}
export function closePairs(rows: Film[]) {
  return rows
    .flatMap((a, i) =>
      rows.slice(i + 1).map((b) => ({
        first: a.rank < b.rank ? a : b,
        second: a.rank < b.rank ? b : a,
        ...race(a.base, b.base),
      })),
    )
    .filter((p) => p.close)
    .sort((a, b) => a.gap - b.gap || a.first.rank - b.first.rank || a.second.rank - b.second.rank);
}
export function gapText(gap: number) {
  if (gap === 0) return "Level";
  if (gap < 0.0001) return "<0.01%";
  if (gap < 0.25 && gap >= 0.2495) return "<25%";
  return Number((gap * 100).toFixed(gap < 0.01 ? 2 : 1)) + "%";
}
export function differenceText(amount: number) {
  if (!amount) return "$0";
  if (amount < 1000) return "$" + amount;
  if (amount < 1e6) return "$" + Math.round(amount / 1000) + "K";
  if (amount < 1e7) return "$" + Number((amount / 1e6).toFixed(2)) + "M";
  return cash(amount);
}
