import { z } from "zod";
import { lookup } from "./box-office";
import type { Film } from "./slate";

const text = z.string().trim().min(1);
const usd = z.int().positive();
const stamp = z.iso.datetime({ offset: true });
const release = z.object({
  id: z.string().regex(/^[A-Za-z0-9_-]{1,100}$/),
  title: text,
  date: z.iso.date().startsWith("2027-"),
  market: text,
  source: z.url({ protocol: /^https$/ }).refine((href) => {
    const url = URL.parse(href);
    return url && !url.username && !url.password;
  }),
  genres: z.array(text),
  distributor: text.nullable(),
  country: text.nullable(),
  kind: text.nullable(),
  value: usd.nullable(),
  model: text,
  detail: text,
  peers: z.int().nonnegative(),
  comps: z.array(
    z.object({
      title: text,
      year: z.int().min(1900).max(2026),
      value: usd,
      source: z.url({ protocol: /^https$/ }).nullish(),
    }),
  ),
  status: z.enum(["active", "review", "released"]),
  previousDate: z.iso.date().nullable(),
  history: z.array(z.object({ issued: stamp, value: usd, model: text })),
});
export const calendarSchema = z
  .object({ asOf: stamp, films: z.array(release).nonempty() })
  .refine(
    ({ asOf, films }) =>
      new Set(films.map((f) => f.id)).size === films.length &&
      new Set(films.map((f) => lookup(f.title))).size === films.length &&
      films.every(
        (f) =>
          (f.value === null || (f.status !== "review" && f.history.at(-1)?.value === f.value)) &&
          f.history.every(
            (e, i) =>
              Date.parse(e.issued) <= Date.parse(asOf) &&
              (!i || Date.parse(e.issued) > Date.parse(f.history[i - 1].issued)),
          ),
      ),
  );
export type Calendar = z.infer<typeof calendarSchema>;
export type Release = z.infer<typeof release>;
export const releaseUrl = (id: string) => "/forecasts?release=" + encodeURIComponent(id);

export function additions(calendar: Calendar | null | undefined, featured: { title: string }[]) {
  const known = new Set(featured.map((f) => lookup(f.title)));
  return calendar?.films.filter((f) => !known.has(lookup(f.title))) ?? [];
}

// Keep the research rank and scenario runs on Film intact. Only central estimates enter this order.
export function rankReleases(films: Film[], extra: Release[]) {
  const entries = [
    ...films.map((f) => ({
      film: f,
      release: null,
      title: f.title,
      date: f.date,
      market: "US",
      value: f.base,
      method: "Featured",
      label: (f.latest?.stage ?? "Early") + " · Featured",
    })),
    ...extra.map((r) => ({
      film: null,
      release: r,
      title: r.title,
      date: r.date,
      market: r.market,
      value: r.status === "review" ? null : r.value,
      method: r.model,
      label:
        r.status === "review" ? "Under review" : r.status === "released" ? "Released" : r.model,
    })),
  ];
  return entries
    .sort(
      (a, b) =>
        (b.value ?? 0) - (a.value ?? 0) ||
        a.date.localeCompare(b.date) ||
        a.title.localeCompare(b.title, "en"),
    )
    .map((row, i) => ({ ...row, overall: row.value === null ? null : i + 1 }));
}
export type RankedRelease = ReturnType<typeof rankReleases>[number];
export const initialFilter = { query: "", month: "", category: "", order: "rank" };
export type ReleaseFilter = typeof initialFilter;
export function filterReleases(
  rows: RankedRelease[],
  { query, month, category, order }: ReleaseFilter,
) {
  const term = lookup(query);
  const filtered = rows.filter(
    (row) =>
      (!month || row.date.slice(5, 7) === month) &&
      (!category ||
        (category === "ranked" && row.value !== null) ||
        (category === "unranked" && row.value === null) ||
        "method:" + row.method === category ||
        row.release?.genres.some((g) => "genre:" + g === category) ||
        (row.release?.kind && "type:" + row.release.kind === category)) &&
      (!term ||
        [
          row.title,
          row.release?.kind,
          row.release?.distributor,
          ...(row.release?.genres ?? []),
        ].some((v) => v && lookup(v).includes(term))),
  );
  if (order === "opening") filtered.sort((a, b) => a.date.localeCompare(b.date));
  return filtered;
}
