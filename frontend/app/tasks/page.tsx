"use client";
// All tasks with their review status and validity-gate results, filterable.

import Link from "next/link";
import { useState } from "react";
import { Card, ErrorBox, Loading, PageTitle, PassFail, Pill, inputClass } from "@/components/ui";
import type { TaskRow } from "@/lib/api";
import { pct, shortTask } from "@/lib/format";
import { useApi } from "@/lib/useApi";

const STATUS_LABEL: Record<string, string> = {
  draft: "draft", in_review: "in review", approved: "✓ approved", retired: "retired",
};

export default function TasksPage() {
  const { data: tasks, error } = useApi<TaskRow[]>("/tasks");
  const [family, setFamily] = useState("");
  const [status, setStatus] = useState("");

  if (error) return <ErrorBox message={`Cannot reach the API: ${error}`} />;
  if (!tasks) return <Loading />;

  const families = [...new Set(tasks.map((t) => t.family))].sort();
  const shown = tasks.filter((t) => (!family || t.family === family) && (!status || t.status === status));

  return (
    <>
      <PageTitle title="Tasks"
                 subtitle={`${tasks.length} tasks · ${tasks.filter((t) => t.status === "approved").length} approved`} />
      {/* one filter row above the table it scopes */}
      <div className="mb-4 flex flex-wrap gap-3 text-sm">
        <select className={inputClass} value={family} onChange={(e) => setFamily(e.target.value)}
                aria-label="Filter by family">
          <option value="">All families</option>
          {families.map((f) => <option key={f}>{f}</option>)}
        </select>
        <select className={inputClass} value={status} onChange={(e) => setStatus(e.target.value)}
                aria-label="Filter by status">
          <option value="">All statuses</option>
          {Object.entries(STATUS_LABEL).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select>
      </div>
      <Card>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-ink-2">
              <tr className="border-b border-line">
                <th className="py-2 pr-3 font-normal">Task</th>
                <th className="pr-3 font-normal">Difficulty</th>
                <th className="pr-3 font-normal">Version</th>
                <th className="pr-3 font-normal">Status</th>
                <th className="pr-3 font-normal">Oracle</th>
                <th className="pr-3 font-normal">No-op</th>
                <th className="text-right font-normal">Mutants killed</th>
              </tr>
            </thead>
            <tbody className="tabular">
              {shown.map((t) => (
                <tr key={t.slug} className="border-b border-line last:border-0">
                  <td className="py-2 pr-3">
                    <Link className="text-series-1 hover:underline" href={`/tasks/${t.slug}`}>{shortTask(t.slug)}</Link>
                  </td>
                  <td className="pr-3">{t.difficulty}</td>
                  <td className="pr-3">v{t.version}</td>
                  <td className="pr-3"><Pill>{STATUS_LABEL[t.status]}</Pill></td>
                  <td className="pr-3"><PassFail passed={t.gate.oracle_passed} yes="solves" no="fails" /></td>
                  <td className="pr-3"><PassFail passed={t.gate.noop_failed} yes="fails" no="passes" /></td>
                  <td className="text-right">{pct(t.gate.mutation_score, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
