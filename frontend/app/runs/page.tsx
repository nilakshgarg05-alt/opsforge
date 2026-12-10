"use client";
// "use client" = this page runs in the browser: it has a form (state) and polls the API.

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Heatmap } from "@/components/charts";
import { Button, Card, ErrorBox, Loading, PageTitle, inputClass } from "@/components/ui";
import { VARIANTS, getJson, postJson, type Metrics, type RunSummary, type Variant } from "@/lib/api";
import { dateTime, pct } from "@/lib/format";
import { useApi } from "@/lib/useApi";

export default function RunsPage() {
  const { data: runs, error } = useApi<RunSummary[]>("/runs", { pollMs: 10_000 });
  const metrics = useRunMetrics(runs);

  return (
    <>
      <PageTitle title="Runs" subtitle="Launch a benchmark, compare runs, find hard tasks." />
      <Launcher />
      {error && <ErrorBox message={`Cannot reach the API: ${error}. Is "opsforge serve" running?`} />}
      {!runs && !error && <Loading />}
      {runs && <Leaderboard runs={runs} metrics={metrics} />}
      {runs && <RunHeatmap runs={runs} metrics={metrics} />}
    </>
  );
}

/** Fetch /runs/{id}/metrics for every run that has episodes. */
function useRunMetrics(runs: RunSummary[] | null): Record<number, Metrics> {
  const [metrics, setMetrics] = useState<Record<number, Metrics>>({});
  // A key that changes whenever any run gains episodes, so metrics refresh during a run.
  const key = runs?.map((r) => `${r.id}:${r.episodes}`).join(",") ?? "";

  useEffect(() => {
    if (!runs) return;
    let cancelled = false;
    const withEpisodes = runs.filter((r) => r.episodes > 0);
    Promise.all(withEpisodes.map((r) => getJson<Metrics>(`/runs/${r.id}/metrics`)))
      .then((results) => {
        if (cancelled) return;
        const byId: Record<number, Metrics> = {};
        withEpisodes.forEach((r, i) => (byId[r.id] = results[i]));
        setMetrics(byId);
      })
      .catch(() => {}); // the leaderboard still shows the basic columns
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `key` summarises `runs`
  }, [key]);

  return metrics;
}

function Launcher() {
  const router = useRouter();
  const [agent, setAgent] = useState("ollama");
  const [model, setModel] = useState("qwen2.5:7b");
  const [nTasks, setNTasks] = useState("10");
  const [trials, setTrials] = useState("2");
  const [temperature, setTemperature] = useState("0.7");
  const [onlyApproved, setOnlyApproved] = useState(false);
  // Extra robustness variants; "base" is always played, so it isn't a choice.
  const [variants, setVariants] = useState<Variant[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function start() {
    setBusy(true);
    setError(null);
    try {
      const result = await postJson<{ run_id: number }>("/runs", {
        agent, model,
        n_tasks: nTasks ? Number(nTasks) : null,
        trials: Number(trials),
        temperature: Number(temperature),
        only_approved: onlyApproved,
        variants: ["base", ...variants],
      });
      router.push(`/runs/${result.run_id}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  return (
    <Card title="Launch a run">
      <div className="flex flex-wrap items-end gap-4 text-sm">
        <label className="flex flex-col gap-1">
          Agent
          <select className={inputClass} value={agent} onChange={(e) => setAgent(e.target.value)}>
            <option value="ollama">Ollama model</option>
            <option value="oracle">Oracle (reference solutions)</option>
            <option value="noop">No-op (just replies)</option>
          </select>
        </label>
        {agent === "ollama" && (
          <label className="flex flex-col gap-1">
            Model
            <input className={inputClass} value={model} onChange={(e) => setModel(e.target.value)} />
          </label>
        )}
        <label className="flex flex-col gap-1">
          Tasks (blank = all)
          <input className={`${inputClass} w-24`} type="number" min={1} value={nTasks}
                 onChange={(e) => setNTasks(e.target.value)} />
        </label>
        <label className="flex flex-col gap-1">
          Trials
          <input className={`${inputClass} w-20`} type="number" min={1} max={20} value={trials}
                 onChange={(e) => setTrials(e.target.value)} />
        </label>
        {agent === "ollama" && (
          <label className="flex flex-col gap-1">
            Temperature
            <input className={`${inputClass} w-20`} type="number" step={0.1} min={0} max={2}
                   value={temperature} onChange={(e) => setTemperature(e.target.value)} />
          </label>
        )}
        <label className="flex items-center gap-2 pb-2">
          <input type="checkbox" checked={onlyApproved}
                 onChange={(e) => setOnlyApproved(e.target.checked)} />
          Only approved tasks
        </label>
        <Button onClick={start} disabled={busy}>{busy ? "Starting…" : "Start run"}</Button>
      </div>
      <fieldset className="mt-4 flex flex-wrap items-center gap-4 text-sm">
        <legend className="mb-1 text-xs text-ink-2">
          Robustness variants (each one replays every task once more with one detail changed)
        </legend>
        {VARIANTS.filter((v) => v !== "base").map((v) => (
          <label key={v} className="flex items-center gap-2">
            <input type="checkbox" checked={variants.includes(v)}
                   onChange={(e) => setVariants(e.target.checked
                     ? [...variants, v] : variants.filter((x) => x !== v))} />
            {VARIANT_LABELS[v]}
          </label>
        ))}
      </fieldset>
      {agent === "ollama" && (
        <p className="mt-3 text-xs text-ink-2">
          On a CPU-only machine one episode takes about 1–3 minutes. Only one run can be active.
        </p>
      )}
      {error && <p className="mt-3 text-sm text-critical">✗ {error}</p>}
    </Card>
  );
}

const VARIANT_LABELS: Record<Variant, string> = {
  base: "Base",
  paraphrase: "Paraphrased ticket",
  distractor: "Look-alike customer",
  tool_order: "Shuffled tool list",
};

function Leaderboard({ runs, metrics }: { runs: RunSummary[]; metrics: Record<number, Metrics> }) {
  if (runs.length === 0) return <Card title="Leaderboard"><p className="text-sm">No runs yet.</p></Card>;
  return (
    <Card title="Leaderboard">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-ink-2">
            <tr className="border-b border-line">
              <th className="py-2 pr-3 font-normal">Run</th>
              <th className="pr-3 font-normal">Model / agent</th>
              <th className="pr-3 font-normal">Status</th>
              <th className="pr-3 text-right font-normal">Episodes</th>
              <th className="pr-3 text-right font-normal">Success</th>
              <th className="pr-3 text-right font-normal">95% CI</th>
              <th className="pr-3 text-right font-normal">pass^k (largest k)</th>
              <th className="font-normal">Started</th>
            </tr>
          </thead>
          <tbody className="tabular">
            {runs.map((run) => {
              const m = metrics[run.id];
              // A newer run that re-judged this one with newer task versions replaces its score.
              const supersededBy = runs.find((r) => r.rescored_from === run.id);
              const ks = m ? Object.keys(m.pass_hat_k).map(Number) : [];
              const kMax = ks.length ? Math.max(...ks) : null;
              return (
                <tr key={run.id} className="border-b border-line last:border-0">
                  <td className="py-2 pr-3"><Link className="text-series-1 hover:underline" href={`/runs/${run.id}`}>#{run.id}</Link></td>
                  <td className="pr-3">
                    {run.model}
                    {run.rescored_from && (
                      <span className="block text-xs text-ink-2">re-scored from #{run.rescored_from} with newer tasks</span>
                    )}
                    {supersededBy && (
                      <span className="block text-xs text-ink-2">outdated tasks · see #{supersededBy.id}</span>
                    )}
                  </td>
                  <td className="pr-3">{run.status === "running" ? "● running" : run.status}</td>
                  <td className="pr-3 text-right">{run.episodes}</td>
                  <td className="pr-3 text-right font-medium">{pct(run.success_rate)}</td>
                  <td className="pr-3 text-right text-ink-2">
                    {m ? `${pct(m.success_ci95[0], 0)}–${pct(m.success_ci95[1], 0)}` : "–"}
                  </td>
                  <td className="pr-3 text-right">
                    {m && kMax ? `${pct(m.pass_hat_k[String(kMax)])} (k=${kMax})` : "–"}
                  </td>
                  <td className="text-ink-2">{dateTime(run.started_at)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function RunHeatmap({ runs, metrics }: { runs: RunSummary[]; metrics: Record<number, Metrics> }) {
  // Up to the 8 most recent runs with results, shown oldest -> newest (left to right).
  const shown = runs.filter((r) => metrics[r.id]).slice(0, 8).reverse();
  if (shown.length === 0) return null;
  const tasks = [...new Set(shown.flatMap((r) => Object.keys(metrics[r.id].by_task)))].sort();
  return (
    <Card title="Per-task success across runs">
      <p className="mb-4 text-xs text-ink-2">
        Rows every run fails (or every run passes) don&apos;t tell models apart; mixed rows do.
      </p>
      <Heatmap
        tasks={tasks}
        runs={shown.map((r) => ({ id: r.id, label: `#${r.id} ${r.model}` }))}
        rate={(task, runId) => metrics[runId]?.by_task[task]?.success_rate ?? null}
      />
    </Card>
  );
}
