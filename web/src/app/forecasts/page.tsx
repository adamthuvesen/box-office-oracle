import { Suspense } from "react";
import { connection } from "next/server";
import Link from "next/link";
import { loadCalendar, loadIntelligence, loadSlate, loadWatch } from "@/lib/data";
import { Edition } from "@/components/edition/edition";
import { ThemeToggle } from "@/components/theme-toggle";
import "@/components/edition/edition.css";
import "@/components/edition/calendar.css";

export default function Home() {
  return (
    <Suspense
      fallback={
        <main className="p-10 text-dim" aria-busy="true">
          Loading the 2027 slate…
        </main>
      }
    >
      <Forecast />
    </Suspense>
  );
}
async function Forecast() {
  await connection();
  const [snapshot, data, watch, calendar] = await Promise.all([
    loadSlate().catch(() => undefined),
    loadIntelligence().catch(() => null),
    loadWatch().catch(() => null),
    loadCalendar().catch(() => undefined),
  ]);
  if (snapshot)
    return (
      <Edition
        slate={snapshot}
        calendar={calendar}
        now={Date.now()}
        record={watch?.asOf === snapshot.asOf ? watch.close : undefined}
        watches={watch?.asOf === snapshot.asOf ? watch.films : []}
        signals={data?.signals ?? []}
      />
    );
  return (
    <main className="mx-auto w-full max-w-3xl px-6 py-20">
      <div className="flex items-center justify-between">
        <h1 className="text-4xl">The 2027 slate</h1>
        <ThemeToggle />
      </div>
      <p className="my-8 text-dim">
        {snapshot === null
          ? "The local forecast snapshot is missing."
          : "The local forecast snapshot could not be validated."}{" "}
        See the slate export instructions in web/README.md.
      </p>
      <Link className="text-actual underline" href="/">
        Back to box office
      </Link>
    </main>
  );
}
