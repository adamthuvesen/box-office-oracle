import Link from "next/link";
import { SiteNav } from "@/components/site-nav";

export default function ArchiveLayout({ children }: { children: React.ReactNode }) {
  return (
    <>
      <SiteNav />
      <main className="toolsPage flex-1">{children}</main>
      <footer className="mx-auto flex w-[88%] flex-wrap gap-5 justify-between border-t border-hairline py-7 text-sm text-dim">
        <Link href="/">Box Office Oracle</Link>
        <Link href="/forecasts">2027 forecasts ↗</Link>
      </footer>
    </>
  );
}
