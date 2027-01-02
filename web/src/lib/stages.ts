import { z } from "zod";

export const stages = ["Early", "Campaign", "Final"] as const;
export const daysOut = [28, 14, 7, 2] as const;
const usd = z.int().positive();
const day = 86400000;
const entry = z.object({
  issued: z.iso.datetime({ offset: true }),
  stage: z.enum(stages),
  value: usd,
  anchor: usd,
  reason: z.string().min(8).max(250).nullable(),
  ranks: z.partialRecord(z.enum(["en", "es", "fr", "ja", "zh"]), z.number().min(0).max(1)),
  readLead: z.literal(daysOut).nullable(),
  midpoints: z.tuple([z.number().positive(), z.number().positive()]).nullable(),
  ratio: z.number().positive().nullable(),
  confirmed: z.boolean(),
});
export type Issue = z.infer<typeof entry>;
export const stageFilm = z
  .object({
    title: z.string().min(1),
    opening: z.iso.date(),
    original: usd,
    history: z.array(entry),
  })
  .refine((f) =>
    f.history.every((e, i) => {
      const t = Date.parse(e.issued);
      const left = Math.round((Date.parse(f.opening) - Math.floor(t / day) * day) / day);
      const prior = f.history[i - 1];
      const known = e.ranks.en;
      return (
        left > 0 &&
        (!prior || t > Date.parse(prior.issued)) &&
        e.stage === (left <= 8 ? "Final" : left <= 29 ? "Campaign" : "Early") &&
        (e.readLead === null ? !Object.keys(e.ranks).length : left <= e.readLead + 1) &&
        (e.ratio === null
          ? e.midpoints === null
          : e.stage === "Final" &&
            e.midpoints !== null &&
            e.midpoints[1] / e.midpoints[0] === e.ratio) &&
        (e.reason !== null || e.anchor === (prior?.anchor ?? f.original)) &&
        e.confirmed ===
          ((known ?? 0) >= 0.7 && (e.ratio ?? 0) > 1 && e.readLead === (left <= 3 ? 2 : 7)) &&
        Math.abs(Math.log((e.value + 1) / (e.anchor + 1))) <= 0.400001 &&
        (known !== undefined || e.ratio !== null || e.value === e.anchor)
      );
    }),
  );
export type StageFilm = z.infer<typeof stageFilm>;
export const stageSchema = z
  .object({
    created: z.iso.datetime({ offset: true }),
    films: z.array(stageFilm).length(10),
  })
  .refine(
    (s) =>
      new Set(s.films.map((f) => f.title)).size === s.films.length &&
      s.films.every(
        (f) =>
          Date.parse(s.created) < Date.parse(f.opening) &&
          f.history.every((e) => Date.parse(e.issued) > Date.parse(s.created)),
      ),
  );

export function nextCheck(opening: string, now: number, recorded?: Issue["readLead"]) {
  return daysOut
    .map((lead) => ({ lead, deadline: Date.parse(opening) - lead * day }))
    .find((c) => c.deadline > now && c.lead !== recorded);
}
