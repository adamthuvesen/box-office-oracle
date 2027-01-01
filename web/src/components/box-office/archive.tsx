import { connection } from "next/server";
import { loadHistory } from "@/lib/data";
import { History } from "./history";
import "@/components/edition/edition.css";
import "./history.css";
import "./comparison.css";
export async function Archive({ world }: { world: boolean }) {
  await connection();
  const data = await loadHistory(world).catch(() => undefined);
  return <History data={data ?? null} invalid={data === undefined} world={world} />;
}
