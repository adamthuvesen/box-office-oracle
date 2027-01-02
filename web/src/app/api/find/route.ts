import { additions, releaseUrl } from "@/lib/calendar";
import { loadCalendar, loadHistory, loadSlate, loadIntelligence } from "@/lib/data";
import { lookup } from "@/lib/box-office";
import { campaign, dossier, profile } from "@/lib/intelligence";
export async function GET(request: Request) {
  const q = lookup((new URL(request.url).searchParams.get("q") ?? "").slice(0, 100));
  const options = { headers: { "Cache-Control": "private, no-store" } };
  if (q.length < 2) return Response.json([], options);
  const [slate, data, releases, world, calendar] = await Promise.all([
    loadSlate().catch(() => null),
    loadIntelligence().catch(() => null),
    loadHistory(false).catch(() => null),
    loadHistory(true).catch(() => null),
    loadCalendar().catch(() => null),
  ]);
  const matches = (title: string) => lookup(title).includes(q);
  const titles = slate?.films.filter((f) => matches(f.title)).slice(0, 3) ?? [];
  const brands =
    data?.brands.filter((b) => matches(b.name) || b.films.some((f) => matches(f[4]))).slice(0, 3) ??
    [];
  function movies(archive: typeof world, global: boolean) {
    return (
      archive?.films
        .filter((f) => matches(f[1]))
        .sort((a, b) => Number(lookup(b[1]) === q) - Number(lookup(a[1]) === q) || b[3] - a[3])
        .slice(0, 4)
        .map(([id, title, year]) => ({
          title,
          kind: year + (global ? " · Worldwide" : " · TMDB"),
          href: (global ? "/worldwide" : "/box-office") + "?movie=" + id,
        })) ?? []
    );
  }
  return Response.json(
    [
      ...titles.map((f) => ({ title: f.title, kind: "Forecast", href: dossier(f.id) })),
      ...(slate
        ? additions(calendar, slate.films)
            .filter((f) => matches(f.title))
            .slice(0, 3)
            .map((f) => ({ title: f.title, kind: "2027 release", href: releaseUrl(f.id) }))
        : []),
      ...brands.map((b) => ({ title: b.name, kind: "Franchise", href: profile(b.name) })),
      ...(data?.signals
        .filter((s) => matches(s.title))
        .slice(0, 2)
        .map((s) => ({ title: s.title, kind: "Anticipation", href: campaign(s.id) })) ?? []),
      ...movies(releases, false),
      ...movies(world, true),
    ],
    options,
  );
}
