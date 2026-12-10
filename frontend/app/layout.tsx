// The root layout wraps every page: <html>, <body> and the top navigation.
// It is a Server Component (no "use client"): it has no state or browser APIs.

import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Opsforge",
  description: "RL environment and evaluation harness for tool-using LLM agents",
};

const NAV = [
  { href: "/runs", label: "Runs" },
  { href: "/tasks", label: "Tasks" },
  { href: "/tasks/new", label: "New task" },
  { href: "/review", label: "Review" },
  { href: "/analysis", label: "Analysis" },
];

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col">
        <header className="border-b border-line bg-surface">
          <nav className="mx-auto flex max-w-6xl items-center gap-6 px-6 py-3">
            <Link href="/" className="font-semibold">
              Opsforge
            </Link>
            {NAV.map((item) => (
              <Link key={item.href} href={item.href} className="text-sm text-ink-2 hover:text-ink">
                {item.label}
              </Link>
            ))}
          </nav>
        </header>
        <main className="mx-auto w-full max-w-6xl flex-1 px-6 py-8">{children}</main>
      </body>
    </html>
  );
}
