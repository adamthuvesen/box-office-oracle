import { connection } from "next/server";
import { loadHistory, loadSlate, loadIntelligence } from "@/lib/data";
import { unpack } from "@/lib/box-office";
import { rankFilms, snapshotSource } from "@/lib/slate";
import { Reader, type Section } from "./reader";
import "../edition/edition.css";
import "./desk.css";

export async function Desk({ section }: { section: Section }) {
  await connection();
  const [data, slate, releases] = await Promise.all([
    loadIntelligence().catch(() => undefined),
    loadSlate().catch(() => null),
    section === "Overview" ? loadHistory(false).catch(() => null) : null,
  ]);
  const films = slate ? rankFilms(slate, snapshotSource(slate, null)) : [];
  const valid = data?.signals.every(
    (s) => !slate || films.some((f) => f.id === s.id && f.title === s.title),
  );
  // Only send the leading releases for each recent year.
  const archive = releases ? unpack(releases) : [];
  const charts = [2026, 2025, 2024]
    .map((year) => {
      const matches = archive.filter((m) => m.year === year);
      return {
        year,
        count: matches.length,
        films: matches.slice(0, 5).map(({ id, title, gross }) => ({ id, title, gross })),
      };
    })
    .filter((c) => c.count);
  return (
    <Reader
      section={section}
      data={valid ? data : null}
      films={films}
      charts={charts}
      archiveDate={releases?.date}
      forecastDate={slate?.asOf}
      invalid={data === undefined || (!!data && !valid)}
    />
  );
}
