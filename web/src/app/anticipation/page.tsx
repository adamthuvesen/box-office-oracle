import { Suspense } from "react";
import { Desk } from "@/components/desk/desk";
export const metadata = { title: "Anticipation" };
export default function Page() {
  return (
    <Suspense fallback={<main className="p-10">Loading Anticipation…</main>}>
      <Desk section="Anticipation" />
    </Suspense>
  );
}
