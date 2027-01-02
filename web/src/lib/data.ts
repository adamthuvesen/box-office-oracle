import { calendarSchema } from "./calendar";
import { stageSchema } from "./stages";
import type { Slate } from "./slate";
import { watchSchema } from "./watch";
import { intelligenceSchema } from "./intelligence";
import { sourceSchema } from "./box-office";
import { slateSchema } from "./slate";
import { promises as fs } from "node:fs";
import path from "node:path";
import { z } from "zod";
import {
  movieSchema,
  oraclePredictionsSchema,
  modelMetaSchema,
  type Movie,
  type OraclePredictions,
  type ModelMeta,
} from "@/lib/types";

const DATA_DIR = path.join(process.cwd(), "data");

async function readJson<T>(file: string, schema: z.ZodType<T>): Promise<T | null> {
  let raw: string;
  try {
    raw = await fs.readFile(path.join(DATA_DIR, file), "utf-8");
  } catch {
    return null; // Snapshot not exported yet — pages render the empty state.
  }
  // Schema drift must fail loud, not render wrong figures.
  return schema.parse(JSON.parse(raw));
}

export async function loadMovies(): Promise<Movie[] | null> {
  "use cache";
  return readJson("movies.json", z.array(movieSchema));
}

export async function loadOraclePredictions(): Promise<OraclePredictions | null> {
  "use cache";
  return readJson("predictions.json", oraclePredictionsSchema);
}

export async function loadModelMeta(): Promise<ModelMeta | null> {
  "use cache";
  return readJson("model_meta.json", modelMetaSchema);
}

export async function loadMovie(tmdbId: number): Promise<Movie | null> {
  const movies = await loadMovies();
  return movies?.find((m) => m.tmdb_id === tmdbId) ?? null;
}

export async function loadSlate(): Promise<Slate | null> {
  if (process.env.ORACLE_RESEARCH_PREVIEW !== "1") return readJson("slate-2027.json", slateSchema);
  const [slate, updates, watch] = await Promise.all([
    readJson("slate-2027.json", slateSchema),
    readJson("stages.json", stageSchema).catch(() => undefined),
    loadWatch().catch(() => null),
  ]);
  if (!slate || updates === null) return slate;
  const now = Date.now();
  if (
    !updates ||
    Date.parse(updates.created) > now ||
    watch?.asOf !== slate.asOf ||
    !updates.films.every((f) =>
      slate.films.some(
        (movie) =>
          movie.title === f.title &&
          movie.retention?.cases[0].value === f.original &&
          watch.films.some(
            (w) =>
              w.title === f.title &&
              w.id === movie.id &&
              w.opening === f.opening &&
              w.base === f.original,
          ),
      ),
    )
  ) {
    return { ...slate, stageError: true };
  }
  return {
    ...slate,
    paths: updates.films.map((f) => ({
      ...f,
      history: f.history.filter((e) => Date.parse(e.issued) <= now),
    })),
  };
}

export function loadHistory(world: boolean) {
  return readJson(world ? "worldwide.json" : "box-office.json", sourceSchema(world));
}

export function loadIntelligence() {
  return readJson("intelligence.json", intelligenceSchema);
}

export function loadWatch() {
  return readJson("watch-2027.json", watchSchema);
}

export async function loadCalendar() {
  if (process.env.ORACLE_RESEARCH_PREVIEW !== "1") return null;
  return readJson("calendar-2027.json", calendarSchema);
}
