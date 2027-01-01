import { Suspense } from "react";
import { Archive } from "@/components/box-office/archive";
export const metadata = { title: "Worldwide archive" };
export default function Worldwide() {
  return (
    <Suspense fallback={<main className="p-10">Loading worldwide archive…</main>}>
      <Archive world />
    </Suspense>
  );
}
