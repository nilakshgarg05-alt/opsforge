"use client";
// One task: what the agent sees, what counts as success, the reference solution,
// gate results per version, reviews, and the actions that move it through review.

import Link from "next/link";
import { useParams } from "next/navigation";
import { Suspense, useState } from "react";
import { ReviewForm } from "@/components/ReviewForm";
import { Button, Card, ErrorBox, Json, Loading, PageTitle, PassFail, Pill } from "@/components/ui";
import { postJson, type TaskDetail, type ValidationReport } from "@/lib/api";
import { dateTime, pct } from "@/lib/format";
import { useApi } from "@/lib/useApi";

// Reading the URL (useParams) must happen inside <Suspense>: see app/episodes/[id]/page.tsx.
export default function TaskPage() {
  return (
    <Suspense fallback={<Loading />}>
      <TaskView />
    </Suspense>
  );
}

function TaskView() {
  const { slug } = useParams<{ slug: string }>();
  const { data: task, error, reload } = useApi<TaskDetail>(`/tasks/${slug}`);

  if (error) return <ErrorBox message={error} />;
  if (!task) return <Loading />;
  const spec = task.spec;

  return (
    <>
      <PageTitle
        title={spec.id}
        subtitle={<>
          {spec.family} · {spec.difficulty} · v{spec.version} · status <b>{task.status.replace("_", " ")}</b>
          {task.author_id && ` · author ${task.author_id}`}
        </>}
      />
      <Actions task={task} onChange={reload} />

      <div className="grid gap-6 md:grid-cols-2">
        <Card title="Ticket (what the agent sees)">
          <p className="text-xs text-ink-2">{spec.ticket_id} from {spec.ticket.sender}</p>
          <p className="mt-1 font-medium">{spec.ticket.subject}</p>
          <p className="mt-2 text-sm">{spec.ticket.body}</p>
          <p className="mt-3 text-xs text-ink-2">
            World seed {spec.world_seed}, {spec.n_customers} customers · max {spec.max_steps} steps
          </p>
        </Card>
        <Card title="Correct behaviour">
          <p className="text-sm">{spec.correct_behaviour}</p>
        </Card>
      </div>

      <Card title="Expected final state (what the verifier checks)">
        <Json value={spec.expected} />
      </Card>

      <Card title="Reference solution (replayed by the oracle)">
        <ol className="space-y-1 font-mono text-xs">
          {spec.reference_solution.map((call, i) => (
            <li key={i}>{i + 1}. {call.tool}({JSON.stringify(call.args)})</li>
          ))}
        </ol>
      </Card>

      <Card title="Versions">
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-ink-2">
            <tr className="border-b border-line">
              <th className="py-2 pr-3 font-normal">Version</th>
              <th className="pr-3 font-normal">Created</th>
              <th className="pr-3 font-normal">Gate</th>
              <th className="text-right font-normal">Mutation score</th>
            </tr>
          </thead>
          <tbody className="tabular">
            {task.versions.map((v) => (
              <tr key={v.id} className="border-b border-line last:border-0">
                <td className="py-2 pr-3">v{v.version}</td>
                <td className="pr-3">{dateTime(v.created_at)}</td>
                <td className="pr-3"><PassFail passed={v.gate.passed} yes="passes" no="fails" /></td>
                <td className="text-right">{pct(v.gate.mutation_score, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>

      <Card title="Reviews">
        {task.reviews.length === 0 ? <p className="text-sm text-ink-2">No reviews yet.</p> : (
          <ul className="space-y-2 text-sm">
            {task.reviews.map((r, i) => (
              <li key={i}>
                <PassFail passed={r.decision === "approve"} yes="approved" no="rejected" /> by <b>{r.reviewer_id}</b>
                {r.comment && <> — “{r.comment}”</>} <span className="text-ink-2">({dateTime(r.created_at)})</span>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </>
  );
}

function Actions({ task, onChange }: { task: TaskDetail; onChange: () => void }) {
  const [report, setReport] = useState<ValidationReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card title="Workflow"
          actions={<Link className="text-sm text-series-1 hover:underline" href={`/tasks/new?from=${task.slug}`}>
            Edit as new version →</Link>}>
      <div className="flex flex-wrap items-center gap-3">
        <Button kind="secondary" disabled={busy} onClick={() => run(async () => {
          setReport(await postJson<ValidationReport>(`/tasks/${task.slug}/validate`));
        })}>Run validity gate</Button>
        {task.status === "draft" && (
          <Button disabled={busy} onClick={() => run(async () => {
            await postJson(`/tasks/${task.slug}/submit`);
            onChange();
          })}>Submit for review</Button>
        )}
        {busy && <span className="text-sm text-ink-2">Working…</span>}
      </div>
      {error && <p className="mt-3 text-sm text-critical">✗ {error}</p>}
      {task.status === "in_review" && (
        <div className="mt-4"><ReviewForm slug={task.slug} onDone={onChange} /></div>
      )}
      {report && <GateReport report={report} />}
    </Card>
  );
}

function GateReport({ report }: { report: ValidationReport }) {
  const killed = report.mutants.filter((m) => m.killed).length;
  return (
    <div className="mt-4 space-y-3 text-sm">
      <div className="flex flex-wrap gap-4">
        <PassFail passed={report.gate_passed} yes="Gate passes" no="Gate fails" />
        <span>Oracle: <PassFail passed={report.oracle.passed} yes="solves it" no="fails" /></span>
        <span>No-op: <PassFail passed={!report.noop.passed} yes="fails (good)" no="passes (task too easy)" /></span>
        <span>Mutants killed: <b>{killed}/{report.mutants.length}</b></span>
      </div>
      {report.oracle.failed_checks.map((c, i) => (
        <p key={i} className="text-critical">✗ oracle failed [{c.group}] {c.name} {c.detail}</p>
      ))}
      <table className="w-full text-sm">
        <thead className="text-left text-xs text-ink-2">
          <tr className="border-b border-line">
            <th className="py-1 pr-3 font-normal">Mutant (a deliberately wrong solution)</th>
            <th className="pr-3 font-normal">Caught?</th>
            <th className="font-normal">Verifier said</th>
          </tr>
        </thead>
        <tbody>
          {report.mutants.map((m) => (
            <tr key={m.name} className="border-b border-line last:border-0">
              <td className="py-1 pr-3">{m.name}</td>
              <td className="pr-3"><PassFail passed={m.killed} yes="caught" no="SURVIVED" /></td>
              <td>{m.failure_tag && <Pill>{m.failure_tag}</Pill>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
