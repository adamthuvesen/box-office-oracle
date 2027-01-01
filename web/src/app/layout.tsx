import type { Metadata } from "next";
import localFont from "next/font/local";
import Script from "next/script";
import "./globals.css";

const sans = localFont({
  src: "../../node_modules/next/dist/next-devtools/server/font/geist-latin.woff2",
  weight: "100 900",
  variable: "--font-instrument",
});
const mono = localFont({
  src: "../../node_modules/next/dist/next-devtools/server/font/geist-mono-latin.woff2",
  weight: "100 900",
  variable: "--font-geist-mono",
});

export const metadata: Metadata = {
  title: { default: "Box Office Oracle", template: "%s — Box Office Oracle" },
  description: "Explore box office by year, compare franchises and look ahead to the 2027 slate.",
  robots: { index: false, follow: false },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html
      lang="en"
      className={`h-full antialiased ${sans.variable} ${mono.variable}`}
      suppressHydrationWarning
    >
      <body className="flex min-h-full flex-col">
        <Script id="color-scheme" strategy="beforeInteractive">{`try {
   const t=localStorage.getItem('oracle.theme');
   if(t==='light'||t==='dark')document.documentElement.dataset.theme=t;
 }catch{}`}</Script>
        {children}
      </body>
    </html>
  );
}
