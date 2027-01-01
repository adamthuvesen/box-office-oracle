import { Suspense } from "react";
import { redirect } from "next/navigation";
import { Archive } from "@/components/box-office/archive";

type Params = Promise<Record<string, string | string[] | undefined>>;
export default function Charts({ searchParams }: { searchParams: Params }) {
  return (
    <Suspense fallback={<main className="p-10">Loading box office…</main>}>
      <Entry params={searchParams} />
    </Suspense>
  );
}
async function Entry({ params }: { params: Params }) {
  const { film, source } = await params;
  if (film !== undefined || source === "frozen" || source === "early" || source === "retention") {
    const query = new URLSearchParams();
    if (typeof film === "string" && /^\d$/.test(film)) query.set("film", film);
    if (source === "frozen" || source === "early" || source === "retention")
      query.set("source", source);
    redirect("/forecasts?" + query);
  }
  return <Archive world={false} />;
}
