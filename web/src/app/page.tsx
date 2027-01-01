import { Suspense } from "react";
import { redirect } from "next/navigation";
import { Desk } from "@/components/desk/desk";
type Query = Promise<Record<string, string | string[] | undefined>>;
async function Entry({ params }: { params: Query }) {
  const query = await params;
  const keys = [
    "film",
    "source",
    "q",
    "view",
    "year",
    "movie",
    "group",
    "genre",
    "page",
    "sort",
    "compare",
  ];
  if (keys.some((k) => k in query)) {
    const search = new URLSearchParams();
    for (const k of keys) {
      const v = query[k];
      if (typeof v === "string") search.set(k, v);
    }
    redirect(
      (search.has("film") || search.has("source") ? "/forecasts" : "/box-office") + "?" + search,
    );
  }
  return <Desk section="Overview" />;
}
export default function Home({ searchParams }: { searchParams: Query }) {
  return (
    <Suspense fallback={<main className="p-10">Opening the edition…</main>}>
      <Entry params={searchParams} />
    </Suspense>
  );
}
