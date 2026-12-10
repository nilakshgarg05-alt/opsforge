// Small presentational building blocks used across pages.

import type { ReactNode } from "react";

export function PageTitle({ title, subtitle }: { title: string; subtitle?: ReactNode }) {
  return (
    <div className="mb-6">
      <h1 className="text-2xl font-semibold">{title}</h1>
      {subtitle && <p className="mt-1 text-sm text-ink-2">{subtitle}</p>}
    </div>
  );
}

export function Card({ title, children, actions }: {
  title?: string;
  children: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <section className="mb-6 rounded-lg border border-line bg-surface p-5">
      {(title || actions) && (
        <div className="mb-4 flex items-center justify-between gap-4">
          {title && <h2 className="font-semibold">{title}</h2>}
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

/** A single headline number. When the story is one number, the number is the chart. */
export function StatTile({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-lg border border-line bg-surface p-4">
      <div className="text-xs text-ink-2">{label}</div>
      <div className="mt-1 text-2xl font-semibold">{value}</div>
      {sub && <div className="mt-1 text-xs text-ink-2">{sub}</div>}
    </div>
  );
}

/** Pass/fail: always an icon and a word, never colour alone. */
export function PassFail({ passed, yes = "Pass", no = "Fail" }: {
  passed: boolean;
  yes?: string;
  no?: string;
}) {
  return passed ? (
    <span className="font-medium text-good-text">✓ {yes}</span>
  ) : (
    <span className="font-medium text-critical">✗ {no}</span>
  );
}

export function Pill({ children }: { children: ReactNode }) {
  return (
    <span className="inline-block rounded-full border border-line px-2 py-0.5 text-xs text-ink-2">
      {children}
    </span>
  );
}

export function ErrorBox({ message }: { message: string }) {
  return (
    <div role="alert" className="mb-6 rounded-lg border border-critical p-4 text-sm text-critical">
      ✗ {message}
    </div>
  );
}

export function Loading() {
  return <p className="text-sm text-ink-2">Loading…</p>;
}

export function Json({ value }: { value: unknown }) {
  return (
    // pre-wrap + break-words: long strings (an agent's reply) wrap instead of running off the card
    <pre className="whitespace-pre-wrap break-words rounded bg-page p-3 font-mono text-xs leading-relaxed">
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

export function Button({ children, onClick, disabled, kind = "primary", type = "button" }: {
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  kind?: "primary" | "secondary";
  type?: "button" | "submit";
}) {
  const style = kind === "primary"
    ? "bg-series-1 text-white hover:opacity-90"
    : "border border-line bg-surface hover:bg-page";
  return (
    <button type={type} onClick={onClick} disabled={disabled}
            className={`rounded-md px-3 py-1.5 text-sm font-medium disabled:opacity-50 ${style}`}>
      {children}
    </button>
  );
}

export const inputClass =
  "rounded-md border border-line bg-surface px-2 py-1.5 text-sm focus:outline-2 focus:outline-series-1";
