// Small formatting helpers shared by the pages.

export function pct(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "–" : `${(value * 100).toFixed(digits)}%`;
}

export function duration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return "–";
  if (ms < 1) return `${ms.toFixed(2)} ms`;
  if (ms < 1000) return `${ms.toFixed(0)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`;
  return `${(ms / 60_000).toFixed(1)} min`;
}

export function dateTime(iso: string | null): string {
  return iso ? new Date(iso).toLocaleString() : "–";
}

/** "double-charge-refund-s4417-tkt_0006" -> "double-charge-refund · tkt_0006" */
export function shortTask(slug: string): string {
  const match = slug.match(/^(.*)-s\d+-(tkt_\d+)$/);
  return match ? `${match[1]} · ${match[2]}` : slug;
}
