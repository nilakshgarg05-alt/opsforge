"use client";
// Trace viewer: what the agent saw and did, step by step, how the verifier judged it,
// and exactly what changed in the database.

import Link from "next/link";
import { useParams } from "next/navigation";
import { Suspense } from "react";
import { Card, ErrorBox, Json, Loading, PageTitle, PassFail, Pill } from "@/components/ui";
import type { DiffTable, EpisodeDetail } from "@/lib/api";
import { duration, shortTask } from "@/lib/format";
import { useApi } from "@/lib/useApi";

// The episode id comes from the URL, which is only known in the browser. Next.js
// prepares the page shell ahead of time, so the part that reads the URL must sit
// inside <Suspense> (the fallback shows until the id is available).
export default function EpisodePage() {
  return (
    <Suspense fallback={<Loading />}>
      <EpisodeView />
    </Suspense>
  );
}

function EpisodeView() {
  const { id } = useParams<{ id: string }>();
  const { data: ep, error } = useApi<EpisodeDetail>(`/episodes/${id}`);

  if (error) return <ErrorBox message={error} />;
  if (!ep) return <Loading />;

  return (
    <>
      <PageTitle
        title={`Episode #${ep.id}`}
        subtitle={<>
          <Link className="text-series-1 hover:underline" href={`/runs/${ep.run_id}`}>Run #{ep.run_id}</Link>
          {" · "}
          <Link className="text-series-1 hover:underline" href={`/tasks/${ep.task_id}`}>{shortTask(ep.task_id)}</Link>
          {` · trial ${ep.trial_idx} · seed ${ep.seed} · ${duration(ep.latency_ms)}`}
          {ep.variant !== "base" && <>{" · "}<Pill>variant: {ep.variant}</Pill></>}
        </>}
      />

      <div className="mb-6 flex flex-wrap items-center gap-3 text-sm">
        <PassFail passed={ep.success} yes="Success (reward 1)" no="Failed (reward 0)" />
        {ep.failure_tag && <Pill>{ep.failure_tag}</Pill>}
        <Pill>ended by: {ep.termination_reason ?? "–"}</Pill>
        <span title="The stored actions were replayed on a fresh copy of the world; this says whether every observation came out identical.">
          <PassFail passed={ep.replay_matches} yes="Replay matches" no="Replay differs" />
        </span>
      </div>
      {ep.error && <ErrorBox message={`Infrastructure error: ${ep.error}`} />}

      <div className="grid gap-6 md:grid-cols-2">
        <Card title="Ticket">
          <p className="text-xs text-ink-2">From {ep.ticket.sender}</p>
          <p className="mt-1 font-medium">{ep.ticket.subject}</p>
          <p className="mt-2 text-sm">{ep.ticket.body}</p>
        </Card>
        <Card title="Correct behaviour">
          <p className="text-sm">{ep.correct_behaviour}</p>
        </Card>
      </div>

      <Card title="Verifier checks">
        <ul className="space-y-1 text-sm">
          {ep.checks.map((c, i) => (
            <li key={i} className="flex flex-wrap gap-2">
              <PassFail passed={c.passed} />
              <span className="text-ink-2">[{c.group}]</span>
              <span>{c.name}</span>
              {c.detail && !c.passed && <span className="text-ink-2">— {c.detail}</span>}
            </li>
          ))}
        </ul>
      </Card>

      <Card title={`Steps (${ep.steps.length})`}>
        <ol className="space-y-3">
          {ep.steps.map((s) => (
            <li key={s.idx} className="rounded-md border border-line p-3">
              <div className="flex flex-wrap items-center gap-3 text-sm">
                <span className="tabular text-ink-2">#{s.idx}</span>
                <span className="font-mono font-medium">{s.action.tool}</span>
                <PassFail passed={s.valid} yes="valid" no="rejected" />
                <span className="ml-auto text-xs text-ink-2">
                  LLM {duration(s.llm_latency_ms)} · tool {duration(s.tool_latency_ms)}
                  {s.prompt_tokens !== null && ` · ${s.prompt_tokens} prompt / ${s.completion_tokens} completion tokens`}
                </span>
              </div>
              <div className="mt-2"><Json value={s.action.args} /></div>
              <details className="mt-2">
                <summary className="cursor-pointer text-xs text-ink-2">Observation</summary>
                <div className="mt-2"><Json value={s.observation} /></div>
              </details>
            </li>
          ))}
        </ol>
      </Card>

      <Card title="Database changes (final state vs. start)">
        {Object.keys(ep.diff).length === 0
          ? <p className="text-sm">Nothing changed.</p>
          : Object.entries(ep.diff).map(([table, d]) => <DiffView key={table} table={table} diff={d} />)}
      </Card>
    </>
  );
}

function DiffView({ table, diff }: { table: string; diff: DiffTable }) {
  return (
    <div className="mb-4">
      <h3 className="mb-2 font-mono text-sm font-medium">{table}</h3>
      <ul className="space-y-1 font-mono text-xs">
        {diff.added.map((row) => (
          <li key={`a-${row.id}`}>+ added {JSON.stringify(row)}</li>
        ))}
        {diff.removed.map((row) => (
          <li key={`r-${row.id}`}>− removed {JSON.stringify(row)}</li>
        ))}
        {diff.modified.map((m) => (
          <li key={`m-${m.id}`}>
            ~ {String(m.id)}: {m.changed_fields.map((f) =>
              `${f}: ${JSON.stringify(m.before[f])} → ${JSON.stringify(m.after[f])}`).join(", ")}
          </li>
        ))}
      </ul>
    </div>
  );
}
