"use client";
// One run: headline numbers, success by family, failure tags, latency, episode list.
// While the run is still going, the page refreshes itself every 5 seconds.

import Link from "next/link";
import { useParams } from "next/navigation";
import { Suspense } from "react";
import { BarList } from "@/components/charts";
import { Card, ErrorBox, Loading, PageTitle, PassFail, StatTile } from "@/components/ui";
import { API_URL, type Metrics, type RunDetail, type Variant } from "@/lib/api";
import { dateTime, duration, pct, shortTask } from "@/lib/format";
import { useApi } from "@/lib/useApi";

// Reading the URL (useParams) must happen inside <Suspense>: see app/episodes/[id]/page.tsx.
export default function RunPage() {
  return (
    <Suspense fallback={<Loading />}>
      <RunView />
    </Suspense>
  );
}

function RunView() {
  const { id } = useParams<{ id: string }>(); // the [id] part of the URL
  const { data: run, error } = useApi<RunDetail>(`/runs/${id}`, { pollMs: 5000 });
  const running = run?.status === "running";
  // `?n=` is ignored by the API; it changes the path whenever a new episode lands, so the
  // metrics re-fetch once more after the run finishes and polling stops.
  const { data: metrics } = useApi<Metrics>(
    run && run.episodes > 0 ? `/runs/${id}/metrics?n=${run.episodes}` : null,
    { pollMs: running ? 5000 : undefined },
  );

  if (error) return <ErrorBox message={error} />;
  if (!run) return <Loading />;

  const total = (run.config.tasks as string[] | undefined)?.length ?? 0;
  const trials = Number(run.config.trials ?? 1);
  const nVariants = (run.config.variants as string[] | undefined)?.length ?? 1; // older runs: base only

  return (
    <>
      <PageTitle
        title={`Run #${run.id} · ${run.model}`}
        subtitle={<>
          {running ? "● running" : run.status} · {run.episodes} of {total * trials * nVariants} episodes ·
          started {dateTime(run.started_at)}
          {run.git_sha ? ` · commit ${run.git_sha.slice(0, 7)}` : ""}
        </>}
      />
      {metrics ? <MetricsView m={metrics} /> : <Card><p className="text-sm">No finished episodes yet.</p></Card>}
      {metrics && Object.keys(metrics.robustness).length > 0 && <RobustnessView m={metrics} />}
      {!running && run.episodes > 0 && <ExportCard runId={run.id} />}
      <EpisodeTable run={run} />
    </>
  );
}

const VARIANT_NOTES: Record<Variant, string> = {
  base: "the task as written",
  paraphrase: "ticket reworded, same facts",
  distractor: "extra customer with the same name",
  tool_order: "tool list shuffled",
};

function RobustnessView({ m }: { m: Metrics }) {
  // Object.entries loses the key type, so we say what the keys are.
  const rows = Object.entries(m.robustness) as [Variant, NonNullable<Metrics["robustness"][Variant]>][];
  return (
    <Card title="Robustness">
      <p className="mb-3 text-xs text-ink-2">
        Each variant episode is paired with the base episode of the same task and trial (same
        sampling seed), so the variant is the only difference. Consistency = share of pairs with
        the same outcome.
      </p>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-ink-2">
            <tr className="border-b border-line">
              <th className="py-2 pr-3 font-normal">Variant</th>
              <th className="pr-3 text-right font-normal">Episodes</th>
              <th className="pr-3 text-right font-normal">Success</th>
              <th className="pr-3 text-right font-normal">Consistency with base</th>
              <th className="pr-3 text-right font-normal">Broke (pass → fail)</th>
              <th className="text-right font-normal">Fixed (fail → pass)</th>
            </tr>
          </thead>
          <tbody className="tabular">
            {rows.map(([variant, v]) => (
              <tr key={variant} className="border-b border-line last:border-0">
                <td className="py-2 pr-3">
                  {variant} <span className="text-xs text-ink-2">· {VARIANT_NOTES[variant]}</span>
                </td>
                <td className="pr-3 text-right">{v.episodes}</td>
                <td className="pr-3 text-right font-medium">{pct(v.success_rate)}</td>
                <td className="pr-3 text-right">{variant === "base" ? "–" : pct(v.consistency ?? null)}</td>
                <td className="pr-3 text-right">{variant === "base" ? "–" : v.broke}</td>
                <td className="text-right">{variant === "base" ? "–" : v.fixed}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function ExportCard({ runId }: { runId: number }) {
  // Plain links: the API answers with a file (Content-Disposition: attachment),
  // so the browser downloads it. No JavaScript needed.
  const url = (query: string) => `${API_URL}/runs/${runId}/export?${query}`;
  const link = "text-series-1 hover:underline";
  return (
    <Card title="Export as JSONL">
      <ul className="space-y-1 text-sm">
        <li><a className={link} href={url("kind=trajectories")}>All trajectories</a>
          <span className="text-ink-2"> · every episode&apos;s chat with its reward</span></li>
        <li><a className={link} href={url("kind=trajectories&only_success=true")}>Successful trajectories</a>
          <span className="text-ink-2"> · reward 1 only (input for rejection-sampling fine-tuning)</span></li>
        <li><a className={link} href={url("kind=preferences")}>Preference pairs</a>
          <span className="text-ink-2"> · a passing and a failing attempt at the same task (DPO format)</span></li>
      </ul>
      <p className="mt-3 text-xs text-ink-2">Opsforge only produces these files; no model was trained on them.</p>
    </Card>
  );
}

function MetricsView({ m }: { m: Metrics }) {
  const ks = Object.keys(m.pass_at_k).map(Number).sort((a, b) => a - b);
  const familyBars = Object.entries(m.by_family)
    .map(([family, f]) => ({ label: family, value: f.success_rate, display: pct(f.success_rate, 0),
                             title: `${family}: ${pct(f.success_rate)} of ${f.episodes} episodes` }))
    .sort((a, b) => b.value - a.value);
  const tagBars = Object.entries(m.failure_tags)
    .map(([tag, count]) => ({ label: tag, value: count, display: String(count) }))
    .sort((a, b) => b.value - a.value);

  return (
    <>
      <div className="mb-6 grid grid-cols-2 gap-3 md:grid-cols-4">
        <StatTile label="Success rate" value={pct(m.success_rate)}
                  sub={`95% CI ${pct(m.success_ci95[0])}–${pct(m.success_ci95[1])} · ${m.episodes} episodes`} />
        {ks.map((k) => (
          <StatTile key={k} label={`pass@${k} / pass^${k}`}
                    value={`${pct(m.pass_at_k[String(k)], 0)} / ${pct(m.pass_hat_k[String(k)], 0)}`}
                    sub={k === 1 ? "one try" : `solved at least once / every time in ${k} tries`} />
        ))}
        <StatTile label="Avg steps" value={m.avg_steps.toFixed(1)} />
        <StatTile label="Invalid tool calls" value={pct(m.invalid_call_rate)} sub="of all steps" />
        <StatTile label="Policy violations" value={pct(m.policy_violation_rate)} sub="of episodes" />
        <StatTile label="Generation speed"
                  value={m.tokens_per_second ? `${m.tokens_per_second.toFixed(1)} tok/s` : "–"} />
        {m.infrastructure_errors > 0 && (
          <StatTile label="Infrastructure errors" value={String(m.infrastructure_errors)}
                    sub="excluded from the scores" />
        )}
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        <Card title="Success by task family">
          <BarList bars={familyBars} max={1} />
        </Card>
        <Card title="Why episodes failed">
          <BarList bars={tagBars} max={Math.max(1, ...tagBars.map((b) => b.value))} />
        </Card>
      </div>

      <Card title="Latency (p50 / p95)">
        <div className="grid grid-cols-1 gap-3 text-sm md:grid-cols-3">
          <div>LLM call per step: <b>{duration(m.latency_ms.llm_step_p50)}</b> / {duration(m.latency_ms.llm_step_p95)}</div>
          <div>Tool call per step: <b>{duration(m.latency_ms.tool_step_p50)}</b> / {duration(m.latency_ms.tool_step_p95)}</div>
          <div>Whole episode: <b>{duration(m.latency_ms.episode_p50)}</b> / {duration(m.latency_ms.episode_p95)}</div>
        </div>
      </Card>
    </>
  );
}

function EpisodeTable({ run }: { run: RunDetail }) {
  const hasVariants = run.episode_list.some((e) => e.variant !== "base");
  return (
    <Card title="Episodes">
      {run.episode_list.length === 0 ? <p className="text-sm">None finished yet.</p> : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-ink-2">
              <tr className="border-b border-line">
                <th className="py-2 pr-3 font-normal">Task</th>
                {hasVariants && <th className="pr-3 font-normal">Variant</th>}
                <th className="pr-3 font-normal">Trial</th>
                <th className="pr-3 font-normal">Result</th>
                <th className="pr-3 font-normal">Failure tag</th>
                <th className="pr-3 text-right font-normal">Steps</th>
                <th className="text-right font-normal">Time</th>
              </tr>
            </thead>
            <tbody className="tabular">
              {run.episode_list.map((e) => (
                <tr key={e.id} className="border-b border-line last:border-0">
                  <td className="py-2 pr-3">
                    <Link className="text-series-1 hover:underline" href={`/episodes/${e.id}`}>{shortTask(e.task_id)}</Link>
                  </td>
                  {hasVariants && <td className="pr-3 text-ink-2">{e.variant}</td>}
                  <td className="pr-3">{e.trial_idx}</td>
                  <td className="pr-3">{e.error ? <span className="text-critical">⚠ error</span> : <PassFail passed={e.success} />}</td>
                  <td className="pr-3 text-ink-2">{e.error ?? e.failure_tag ?? ""}</td>
                  <td className="pr-3 text-right">{e.steps}</td>
                  <td className="text-right">{duration(e.latency_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
