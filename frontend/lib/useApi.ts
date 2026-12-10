"use client";

// A tiny data-loading hook: fetch a path when the component mounts, optionally
// re-fetch every `pollMs` milliseconds (used while a benchmark run is in progress).
//
//   const { data, error, reload } = useApi<RunDetail>(`/runs/${id}`, { pollMs: 5000 });
//
// On a re-fetch the previous data stays on screen, so the page never flashes empty.

import { useCallback, useEffect, useState } from "react";
import { getJson } from "./api";

export function useApi<T>(path: string | null, options: { pollMs?: number } = {}) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [version, setVersion] = useState(0); // bump to force a reload

  const reload = useCallback(() => setVersion((v) => v + 1), []);

  useEffect(() => {
    if (path === null) return;
    let cancelled = false; // ignore answers that arrive after the component is gone

    async function load() {
      try {
        const result = await getJson<T>(path as string);
        if (!cancelled) {
          setData(result);
          setError(null);
        }
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      }
    }

    load();
    const timer = options.pollMs ? setInterval(load, options.pollMs) : undefined;
    return () => {
      cancelled = true;
      if (timer) clearInterval(timer);
    };
  }, [path, options.pollMs, version]);

  return { data, error, reload };
}
