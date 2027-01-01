import { z } from "zod";
const day = 86400000;
export const leads = [182, 91, 56, 28] as const;
const trial = z.object({
  issued: z.iso.datetime({ offset: true }),
  lead: z.literal(leads),
  through: z.iso.date(),
  median: z.int().positive(),
  peers: z.int().min(15),
  value: z.int().positive(),
});
const watch = z
  .object({
    id: z.int().min(0).max(9),
    title: z.string().min(1),
    base: z.int().positive(),
    opening: z.iso.date(),
    reference: z.string().min(1),
    priorOpening: z.iso.date(),
    review: z.iso.date(),
    changed: z.boolean(),
    related: z.boolean(),
    proxy: z.boolean(),
    trials: z.array(trial).max(4),
  })
  .refine(
    (w) =>
      Date.parse(w.review) - Date.parse(w.priorOpening) === 180 * day &&
      w.priorOpening < w.opening &&
      new Set(w.trials.map((t) => t.lead)).size === w.trials.length &&
      w.trials.every((t) => {
        const deadline = Date.parse(w.opening) - t.lead * day;
        return (
          !w.related &&
          !w.proxy &&
          Date.parse(t.through) === deadline - 4 * day &&
          Date.parse(t.issued) >= deadline - 3 * day &&
          Date.parse(t.issued) < deadline &&
          Math.abs(Math.log((t.value + 1) / (w.base + 1))) <= 0.250001
        );
      }),
  );
export const watchSchema = z
  .object({
    asOf: z.iso.date(),
    films: z.array(watch).length(10),
    close: z
      .object({ correct: z.int().nonnegative(), pairs: z.int().positive() })
      .refine((c) => c.correct <= c.pairs),
  })
  .refine(
    (s) =>
      new Set(s.films.map((f) => f.id)).size === 10 &&
      s.films.every((f) => f.trials.every((t) => t.issued.slice(0, 10) >= s.asOf)),
  );
export type CloseRecord = z.infer<typeof watchSchema>["close"];
export type Watch = z.infer<typeof watch>;
export function schedule(w: Watch, now: number) {
  return leads.map((lead) => {
    const deadline = Date.parse(w.opening) - lead * day;
    const reading = w.trials.find((t) => t.lead === lead && Date.parse(t.issued) <= now);
    const state = reading
      ? "Recorded"
      : deadline <= now
        ? "Missed"
        : w.related || w.proxy
          ? "Context only"
          : "Pending";
    return { lead, deadline, state, reading };
  });
}
export function dayLabel(d: string | number) {
  return new Date(d).toLocaleDateString("en-US", {
    timeZone: "UTC",
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}
