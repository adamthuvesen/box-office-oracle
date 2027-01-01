import { Suspense } from "react";
import { Desk } from "@/components/desk/desk";
export const metadata = { title: "Franchises" };
export default function Page() {
  return (
    <Suspense fallback={<main className="p-10">Loading Franchises…</main>}>
      <Desk section="Franchises" />
    </Suspense>
  );
}
