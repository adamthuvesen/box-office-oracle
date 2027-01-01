import { z } from "zod";
import { lookup } from "./box-office";
const count = z.int().nonnegative(),
  scale = z.number().min(0).max(100),
  text = z.string().min(1),
  day = z.iso.date(),
  url = z.url({ protocol: /^https$/ });
const points = z.union([z.array(count).length(42), z.array(count).length(0)]);
const brand = z.object({
  name: text,
  parent: z.string(),
  score: scale,
  factors: z.array(scale.nullable()).length(7),
  films: z
    .array(
      z.tuple([
        z.string().regex(/^Q\d+$/),
        text,
        z.int().min(1980).max(2023),
        z.int().positive(),
        text,
      ]),
    )
    .nonempty(),
});
const signal = z.object({
  id: count.max(9),
  title: text,
  brand: text,
  series: text,
  opening: day,
  reference: text,
  related: z.boolean(),
  end: day,
  priorEnd: day,
  lead: z.int().positive(),
  current: points,
  previous: points,
  web: z.number().nonnegative().nullable(),
  yt: z.number().nonnegative().nullable(),
  through: day,
  term: text,
  webSource: url,
  ytSource: url,
  launch: z.tuple([count, text, url, day]).nullable(),
  video: z.tuple([day, count, count, count, count, url]).nullable(),
  markets: z.array(z.tuple([text, day, url, text])),
  planAsOf: day,
  venues: z.tuple([day, count, count, url]).nullable(),
  sales: z.array(z.tuple([text, day, count, count.nullable(), url])),
});
const study = z.tuple([z.int().positive(), z.number().nonnegative(), z.number().nonnegative()]);
export const intelligenceSchema = z
  .object({
    asOf: day,
    brands: z.array(brand).nonempty(),
    signals: z.array(signal).max(10),
    early: study,
    repeat: study,
    four: study,
  })
  .refine(({ brands, signals, asOf, early, repeat }) => {
    const all = brands.flatMap((b) => b.films.map((f) => f[0]));
    return (
      early[0] === repeat[0] &&
      new Set(all).size === all.length &&
      new Set(brands.map((b) => b.name)).size === brands.length &&
      new Set(signals.map((s) => s.id)).size === signals.length &&
      signals.every(
        (s) =>
          brands.some((b) => b.name === s.brand) &&
          s.opening > asOf &&
          Date.parse(s.opening) - Date.parse(s.end) === 86400000 * s.lead &&
          s.markets.every((m) => m[1] >= s.opening) &&
          s.sales.every(([, d, n, c]) => d <= asOf && (c === null || n <= c)) &&
          [
            s.end,
            s.priorEnd,
            s.planAsOf,
            s.through,
            s.video?.[0],
            s.launch?.[3],
            s.venues?.[0],
          ].every((d) => !d || d <= asOf),
      )
    );
  });
export type Intelligence = z.infer<typeof intelligenceSchema>;
export type Franchise = z.infer<typeof brand>;
export type Signal = z.infer<typeof signal>;
export function median(values: number[]) {
  if (!values.length) return null;
  const ordered = values.toSorted((a, b) => a - b);
  return (
    (ordered[Math.floor(values.length / 2)] + ordered[Math.floor((values.length - 1) / 2)]) / 2
  );
}
export function relative(s: Pick<Signal, "current" | "previous">, days = 42) {
  const a = median(s.current.slice(-days)),
    b = median(s.previous.slice(-days));
  return a !== null && b ? a / b : null;
}
export const multiple = (x: number | null) => (x === null ? "—" : x.toFixed(2) + "×");
export const campaign = (id: number) => "/anticipation?title=" + id;
export const profile = (name: string) => "/franchises?brand=" + encodeURIComponent(name);
export const dossier = (id: number) => "/forecasts?film=" + id;
export const total = (b: Franchise) => b.films.reduce((n, f) => n + f[3], 0);
export function findBrands(brands: Franchise[], query: string, order: string, minimum: number) {
  const q = lookup(query);
  const value = (b: Franchise) =>
    order === "total"
      ? total(b)
      : order === "films"
        ? b.films.length
        : order === "momentum"
          ? (b.factors[2] ?? -1)
          : b.score;
  return brands
    .filter(
      (b) =>
        b.films.length >= minimum &&
        (!q ||
          [b.name, b.parent, ...b.films.flatMap((f) => [f[1], f[4]])].some((v) =>
            lookup(v).includes(q),
          )),
    )
    .sort((a, b) => value(b) - value(a));
}
