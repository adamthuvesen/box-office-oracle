import Link from "next/link";
export function NoDataYet({ what = "the data snapshot" }: { what?: string }) {
  return (
    <section className="my-12 max-w-3xl border-y border-hairline py-9">
      <p className="font-mono text-xs tracking-widest text-actual uppercase">Local archive</p>
      <h2 className="my-4 font-serif text-4xl tracking-tight">This edition is unavailable</h2>
      <p className="max-w-prose text-dim">
        This view needs {what} from a separate export. You can still browse release charts or
        explore the worldwide archive and its historical forecasts.
      </p>
      <div className="mt-6 flex flex-wrap gap-6 text-sm font-medium">
        <Link href="/?year=all">All releases ↗</Link>
        <Link href="/worldwide?replay=1">Worldwide replays ↗</Link>
      </div>
    </section>
  );
}
