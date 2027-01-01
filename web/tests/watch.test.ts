import { expect, it } from "vitest";
import { watchSchema, schedule } from "@/lib/watch";
const entry = {
  issued: "2027-01-19T13:00:00Z",
  lead: 56,
  through: "2027-01-17",
  median: 20,
  peers: 15,
  value: 103000000,
};
function fixture() {
  return {
    asOf: "2026-12-30",
    close: { correct: 2, pairs: 4 },
    films: Array.from({ length: 10 }, (_, id) => ({
      id,
      title: "Film " + id,
      base: 100000000,
      opening: "2027-03-18",
      reference: "Older",
      priorOpening: "2020-01-01",
      review: "2020-06-29",
      related: false,
      proxy: false,
      changed: false,
      trials: [entry],
    })),
  };
}
it("queues on the first opening clock and never shows a future record", () => {
  const w = watchSchema.parse(fixture()).films[0];
  expect(schedule(w, Date.parse("2027-01-19")).map((t) => t.state)).toEqual([
    "Missed",
    "Missed",
    "Pending",
    "Pending",
  ]);
  expect(schedule(w, Date.parse("2027-01-21"))[2].reading).toEqual(entry);
  expect(schedule({ ...w, trials: [] }, Date.parse("2027-01-21"))[2].state).toBe("Missed");
  expect(schedule({ ...w, proxy: true, trials: [] }, Date.parse("2027-01-18"))[2].state).toBe(
    "Context only",
  );
});
it("refuses backdating, unreviewed dates, proxies, duplicates and extreme shifts", () => {
  for (const patch of [
    { related: true },
    { proxy: true },
    { review: "2020-06-28" },
    { trials: [entry, entry] },
    ...[
      { issued: "2027-01-21T00:00:00Z" },
      { through: "2027-01-18" },
      { peers: 14 },
      { value: 150000000 },
    ].map((change) => ({ trials: [{ ...entry, ...change }] })),
  ]) {
    const s = fixture();
    Object.assign(s.films[0], patch);
    expect(watchSchema.safeParse(s).success).toBe(false);
  }
});
