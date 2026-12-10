"use client";
// Task difficulty and discrimination across models (Phase 7).
// Which tasks actually tell models apart, and which ones every model fails or passes?

import Link from "next/link";
import { Card, ErrorBox, Loading, PageTitle, StatTile } from "@/components/ui";
import type { TaskAnalysis } from "@/lib/api";
import { pct, shortTask } from "@/lib/format";
import { useApi } from "@/lib/useApi";

// Flags carry an icon and a word, never colour alone.
const FLAG_LABELS: Record<NonNullable<TaskAnalysis["tasks"][number]["flag"]>, string> = {
  all_fail: "✗ every model fails",
  all_pass: "✓ every model passes",
  no_spread: "= no separation",
};

export default function AnalysisPage() {
  const { data, error } = useApi<TaskAnalysis>("/analysis/tasks");

  return (
    <>
      <PageTitle
        title="Task analysis"
        subtitle="Which tasks separate models? Built from base-variant episodes of LLM runs (oracle and no-op runs are left out)."
      />
      {error && <ErrorBox message={error} />}
      {!data && !error && <Loading />}
      {data && data.tasks.length === 0 && (
        <Card><p className="text-sm">No LLM episodes yet. Run a benchmark with an Ollama model first.</p></Card>
      )}
      {data && data.tasks.length > 0 && <AnalysisView a={data} />}
    </>
  );
}

function AnalysisView({ a }: { a: TaskAnalysis }) {
  const models = a.models.map((m) => m.model);
  return (
    <>
      {a.note && (
        <p className="mb-6 rounded-lg border border-line bg-surface p-4 text-sm">ⓘ {a.note}</p>
      )}
      <div className="mb-6 grid grid-cols-2 gap-3 md:grid-cols-4">
        <StatTile label="Tasks analysed" value={String(a.tasks.length)} sub={`${models.length} model(s)`} />
        <StatTile label="Every model fails" value={String(a.flag_counts.all_fail)} sub="too hard, or broken?" />
        <StatTile label="Every model passes" value={String(a.flag_counts.all_pass)} sub="too easy" />
        <StatTile label="No separation" value={String(a.flag_counts.no_spread)} sub="models tie" />
      </div>

      <Card title="Model ability (Rasch model, logit scale)">
        <table className="text-sm">
          <tbody className="tabular">
            {a.models.map((m) => (
              <tr key={m.model}>
                <td className="py-1 pr-6">{m.model}</td>
                <td className="pr-6 text-right font-medium">{m.ability.toFixed(2)}</td>
                <td className="text-ink-2">{m.episodes} episodes</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-xs text-ink-2">
          P(model solves task) = sigmoid(ability − difficulty). Tasks average 0 difficulty, so an
          ability of 0 means a 50% chance on an average task.
        </p>
      </Card>

      <Card title="Tasks, most useful first">
        <p className="mb-3 text-xs text-ink-2">
          Spread = best model&apos;s success rate minus the worst&apos;s. Sorted by spread, then by
          how close the overall success rate is to 50%.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-ink-2">
              <tr className="border-b border-line">
                <th className="py-2 pr-3 font-normal">Task</th>
                {models.map((m) => <th key={m} className="pr-3 text-right font-normal">{m}</th>)}
                <th className="pr-3 text-right font-normal">Spread</th>
                <th className="pr-3 text-right font-normal">Difficulty</th>
                <th className="font-normal">Flag</th>
              </tr>
            </thead>
            <tbody className="tabular">
              {a.tasks.map((t) => (
                <tr key={t.task_id} className="border-b border-line last:border-0">
                  <td className="py-2 pr-3">
                    <Link className="text-series-1 hover:underline" href={`/tasks/${t.task_id}`}>
                      {shortTask(t.task_id)}
                    </Link>
                  </td>
                  {models.map((m) => (
                    <td key={m} className="pr-3 text-right">{pct(t.model_rates[m] ?? null, 0)}</td>
                  ))}
                  <td className="pr-3 text-right">{t.spread.toFixed(2)}</td>
                  <td className="pr-3 text-right">{t.difficulty.toFixed(2)}</td>
                  <td className="text-ink-2">{t.flag ? FLAG_LABELS[t.flag] : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
