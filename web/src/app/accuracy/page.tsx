import { Suspense } from "react";
import { Desk } from "@/components/desk/desk";
export const metadata = { title: "Accuracy" };
export default function Page() {
  return (
    <Suspense fallback={<main className="p-10">Loading Accuracy…</main>}>
      <Desk section="Accuracy" />
    </Suspense>
  );
}
