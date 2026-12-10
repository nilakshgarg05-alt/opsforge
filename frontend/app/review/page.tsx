"use client";
// Review queue: every task waiting for a second person. Each card shows what a
// reviewer needs to judge the task without opening another page.

import Link from "next/link";
import { ReviewForm } from "@/components/ReviewForm";
import { Card, ErrorBox, Json, Loading, PageTitle, PassFail } from "@/components/ui";
import type { TaskDetail, TaskRow } from "@/lib/api";
import { pct } from "@/lib/format";
import { useApi } from "@/lib/useApi";

export default function ReviewPage() {
  const { data: tasks, error, reload } = useApi<TaskRow[]>("/tasks");

  if (error) return <ErrorBox message={`Cannot reach the API: ${error}`} />;
  if (!tasks) return <Loading />;
  const queue = tasks.filter((t) => t.status === "in_review");

  return (
    <>
      <PageTitle title="Review queue"
                 subtitle="Approve only if the expected outcome is right and the checks can't be gamed. You cannot review your own task." />
      {queue.length === 0 && (
        <Card>
          <p className="text-sm">Nothing waiting. Submit a draft from its <Link className="text-series-1 hover:underline" href="/tasks">task page</Link>.</p>
        </Card>
      )}
      {queue.map((t) => <QueueItem key={t.slug} row={t} onDone={reload} />)}
    </>
  );
}

function QueueItem({ row, onDone }: { row: TaskRow; onDone: () => void }) {
  const { data: task } = useApi<TaskDetail>(`/tasks/${row.slug}`);
  return (
    <Card title={row.slug}
          actions={<Link className="text-sm text-series-1 hover:underline" href={`/tasks/${row.slug}`}>Full task →</Link>}>
      <p className="mb-3 text-sm text-ink-2">
        {row.family} · {row.difficulty} · v{row.version} · author {row.author_id ?? "unknown"} ·
        gate <PassFail passed={row.gate.passed} yes="passes" no="fails" /> · mutants killed {pct(row.gate.mutation_score, 0)}
      </p>
      {task ? (
        <div className="mb-4 grid gap-4 md:grid-cols-2">
          <div className="text-sm">
            <p className="text-xs text-ink-2">Ticket from {task.spec.ticket.sender}</p>
            <p className="font-medium">{task.spec.ticket.subject}</p>
            <p className="mt-1">{task.spec.ticket.body}</p>
            <p className="mt-3 text-xs text-ink-2">Correct behaviour</p>
            <p>{task.spec.correct_behaviour}</p>
          </div>
          <Json value={task.spec.expected} />
        </div>
      ) : <Loading />}
      <ReviewForm slug={row.slug} onDone={onDone} />
    </Card>
  );
}
