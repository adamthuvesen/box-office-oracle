import { Suspense } from "react";
import { Desk } from "@/components/desk/desk";
export const metadata = { title: "Compare" };
export default function Page() {
  return (
    <Suspense fallback={<main className="p-10">Loading Compare…</main>}>
      <Desk section="Compare" />
    </Suspense>
  );
}
