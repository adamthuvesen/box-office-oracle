import { z } from "zod";
const amount = z.number().int().positive();
// Ordered columns keep the private browser payload compact.
const record = z.tuple([
  z.string().regex(/^Q?\d+$/),
  z.string().min(1),
  z.number().int().min(1980).max(2026),
  amount,
  amount.nullable(),
  z.array(z.string()),
  amount.nullable(),
  z.string().nullable(),
  amount.nullable(),
]);
export const historySchema = z
  .object({ date: z.iso.date(), films: z.array(record).nonempty() })
  .refine(({ films }) => new Set(films.map((r) => r[0])).size === films.length, "Duplicate movie");
export type Records = z.infer<typeof historySchema>;
export function sourceSchema(world: boolean) {
  return historySchema.refine(
    ({ films }) =>
      films.every(([id, , year, , , , group, series, replay]) =>
        world
          ? id.startsWith("Q") && year <= 2023 && group === null && series === null
          : !id.startsWith("Q") && replay === null && (group === null) === (series === null),
      ),
    "Mismatched source",
  );
}
export function unpack({ films }: Records) {
  return films
    .map(([id, title, year, gross, cost, genres, group, series, replay]) => {
      const budget = cost && cost >= 10000 ? cost : null;
      return { id, title, year, gross, budget, genres, group, series, replay };
    })
    .sort((a, b) => b.gross - a.gross);
}
export type MovieRecord = ReturnType<typeof unpack>[number];
export function seriesList(films: MovieRecord[]) {
  const groups = new Map<number, MovieRecord[]>();
  for (const f of films) {
    if (f.group && f.series) {
      const group = groups.get(f.group) ?? [];
      group.push(f);
      groups.set(f.group, group);
    }
  }
  return [...groups]
    .flatMap(([id, rows]) =>
      rows.length < 2
        ? []
        : [
            {
              id,
              title: rows[0].series ?? "",
              peak: rows.reduce((a, b) => (a.gross > b.gross ? a : b)),
              gross: rows.reduce((n, r) => n + r.gross, 0),
              rows: rows.slice().sort((a, b) => a.year - b.year),
            },
          ],
    )
    .sort((a, b) => b.gross - a.gross);
}
export type Series = ReturnType<typeof seriesList>[number];
export function yearlyLeaders(films: MovieRecord[]) {
  const byYear = new Map<number, MovieRecord>();
  for (const f of films) if ((byYear.get(f.year)?.gross ?? 0) < f.gross) byYear.set(f.year, f);
  return [...byYear.values()].sort((a, b) => a.year - b.year);
}
export function lookup(value: string) {
  return value
    .toLowerCase()
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .replace(/[^\p{L}\p{N}]+/gu, "");
}
export function amountText(n: number) {
  if (n < 1000) return "$" + Math.round(n);
  if (n >= 1e9) return "$" + (n / 1e9).toFixed(2) + "B";
  if (n >= 1e6) return "$" + Number((n / 1e6).toFixed(n < 1e7 ? 1 : 0)) + "M";
  return "$" + Math.round(n / 1000).toLocaleString("en-US") + "K";
}

function medianGross(rows: MovieRecord[]) {
  const mid = Math.floor(rows.length / 2);
  return (rows[mid].gross + rows[Math.floor((rows.length - 1) / 2)].gross) / 2;
}
export function breakdown(films: MovieRecord[]) {
  const groups = new Map<number, MovieRecord[]>();
  for (const f of films) {
    const releases = groups.get(f.year) ?? [];
    releases.push(f);
    groups.set(f.year, releases);
  }
  return [...groups]
    .map(([year, rows]) => {
      rows.sort((a, b) => b.gross - a.gross);
      return {
        year,
        median: medianGross(rows),
        films: rows.length,
        billion: rows.filter((m) => m.gross >= 1e9).length,
        leader: rows[0],
      };
    })
    .sort((a, b) => b.year - a.year);
}

// Resolve IDs inside a single archive. Never join records by title across sources.
export function comparisonFilms(films: MovieRecord[], ids: string[]) {
  if (!ids.length) return [];
  const index = new Map(films.map((f) => [f.id, f]));
  return [...new Set(ids)].flatMap((id) => index.get(id) ?? []).slice(0, 4);
}

export function orderFilms(films: MovieRecord[], sort: string) {
  switch (sort) {
    case "budget":
      return [...films].sort((a, b) => (b.budget ?? 0) - (a.budget ?? 0));
    case "recent":
      return [...films].sort((a, b) => b.year - a.year);
    case "title":
      return [...films].sort((a, b) => a.title.localeCompare(b.title, "en"));
    default:
      return films;
  }
}

export function genreBreakdown(films: MovieRecord[]) {
  const groups = new Map<string, MovieRecord[]>();
  for (const film of films) {
    for (const name of new Set(film.genres)) {
      const group = groups.get(name) ?? [];
      group.push(film);
      groups.set(name, group);
    }
  }
  return [...groups]
    .map(([name, group]) => {
      const rows = group.sort((a, b) => b.gross - a.gross);
      return {
        name,
        count: rows.length,
        leader: rows[0],
        median: medianGross(rows),
      };
    })
    .sort((a, b) => b.median - a.median);
}
