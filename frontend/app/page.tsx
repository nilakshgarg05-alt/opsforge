"use client";
// Home: is the API up, and where to go next.

import Link from "next/link";
import { Card, ErrorBox, Loading, PageTitle, StatTile } from "@/components/ui";
import { API_URL } from "@/lib/api";
import { useApi } from "@/lib/useApi";

type Health = { status: string; tasks: number; runs: number; task_sync_problems: string[] };

export default function Home() {
  const { data, error } = useApi<Health>("/health");

  return (
    <>
      <PageTitle
        title="Opsforge"
        subtitle="A reproducible environment and evaluation harness for tool-using LLM agents on a simulated SaaS support and billing system. Success is judged from the final database state, not the agent's text."
      />
      {error && (
        <ErrorBox message={`The API at ${API_URL} is not reachable (${error}). Start it from backend/ with: .\\.venv\\Scripts\\opsforge serve`} />
      )}
      {!data && !error && <Loading />}
      {data && (
        <div className="mb-6 grid grid-cols-2 gap-3 md:grid-cols-3">
          <StatTile label="API" value={data.status === "ok" ? "✓ online" : data.status} />
          <StatTile label="Tasks" value={String(data.tasks)} />
          <StatTile label="Benchmark runs" value={String(data.runs)} />
        </div>
      )}
      {data && data.task_sync_problems.length > 0 && (
        <ErrorBox message={`Task files with problems: ${data.task_sync_problems.join("; ")}`} />
      )}
      <div className="grid gap-4 md:grid-cols-2">
        <Card title="Benchmark">
          <p className="text-sm">Launch runs, compare models and read failures step by step.</p>
          <Link className="mt-3 inline-block text-sm text-series-1 hover:underline" href="/runs">Runs →</Link>
        </Card>
        <Card title="Tasks">
          <p className="text-sm">Author tasks, run the validity gate, and review other people&apos;s tasks.</p>
          <div className="mt-3 flex gap-4 text-sm">
            <Link className="text-series-1 hover:underline" href="/tasks">All tasks →</Link>
            <Link className="text-series-1 hover:underline" href="/review">Review queue →</Link>
          </div>
        </Card>
      </div>
    </>
  );
}
