import { NoDataYet } from "@/components/empty-state";
import { Suspense } from "react";
import { loadMovies, loadOraclePredictions } from "@/lib/data";
import { buildStarField } from "@/lib/constellation";
import { ConstellationHero } from "@/components/constellation/hero";

export default function Home() {
  return (
    <Suspense fallback={<HeroFallback />}>
      <HomeLive />
    </Suspense>
  );
}

async function HomeLive() {
  const [movies, predictions] = await Promise.all([loadMovies(), loadOraclePredictions()]);

  if (!movies)
    return (
      <div className="mx-auto max-w-6xl px-6 py-10">
        <header>
          <h1>Screening room</h1>
        </header>
        <NoDataYet what="the screening room catalog" />
      </div>
    );
  const field = buildStarField(movies, predictions);
  const totalGross = movies.reduce((sum, m) => sum + (m.worldwide_gross ?? 0), 0);

  return <ConstellationHero field={field} totalGross={totalGross} />;
}

function HeroFallback() {
  return (
    <div className="flex min-h-[70svh] items-end px-6 pb-16">
      <div className="mx-auto w-full max-w-6xl">
        <div className="h-4 w-64 animate-pulse rounded bg-surface" />
        <div className="mt-5 h-12 w-full max-w-2xl animate-pulse rounded bg-surface" />
        <div className="mt-4 h-6 w-80 animate-pulse rounded bg-surface" />
      </div>
    </div>
  );
}
