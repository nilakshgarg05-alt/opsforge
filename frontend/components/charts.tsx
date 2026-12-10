// Two small charts, drawn with plain HTML/CSS (no chart library needed).
//
// BarList  - horizontal bars for one series (e.g. success rate per task family).
//            One colour for every bar: the bars are categories with no order, so
//            colouring them darker-when-bigger would only repeat the bar length.
// Heatmap  - task x run grid of success rates on a 5-step single-hue blue scale.
//            Each cell also prints its value, so colour is never the only channel,
//            and the grid doubles as the table view.

import Link from "next/link";
import { pct, shortTask } from "@/lib/format";

export type Bar = { label: string; value: number; display: string; title?: string };

export function BarList({ bars, max }: { bars: Bar[]; max: number }) {
  if (bars.length === 0) return <p className="text-sm text-ink-2">No data.</p>;
  return (
    <div className="space-y-2">
      {bars.map((bar) => (
        <div key={bar.label} className="grid grid-cols-[minmax(0,14rem)_1fr] items-center gap-3"
             title={bar.title ?? `${bar.label}: ${bar.display}`}>
          <div className="truncate text-sm">{bar.label}</div>
          <div className="flex items-center gap-2">
            {/* the track is a hairline baseline; the bar is thin with a rounded data end */}
            <div className="relative h-3 flex-1 border-l border-axis">
              <div className="h-3 rounded-r bg-series-1"
                   style={{ width: `${max > 0 ? (bar.value / max) * 100 : 0}%`,
                            minWidth: bar.value > 0 ? 2 : 0 }} />
            </div>
            <div className="tabular w-14 text-right text-sm text-ink-2">{bar.display}</div>
          </div>
        </div>
      ))}
    </div>
  );
}

const STEPS = ["0%", "1–33%", "34–66%", "67–99%", "100%"];

function step(rate: number): number {
  if (rate <= 0) return 0;
  if (rate >= 1) return 4;
  if (rate <= 1 / 3) return 1;
  if (rate <= 2 / 3) return 2;
  return 3;
}

export function Heatmap({ tasks, runs, rate }: {
  tasks: string[];
  runs: { id: number; label: string }[];
  rate: (task: string, runId: number) => number | null;
}) {
  return (
    <div>
      <div className="overflow-x-auto">
        <table className="text-sm">
          <thead>
            <tr>
              <th className="pr-3 text-left font-normal text-ink-2">Task</th>
              {runs.map((run) => (
                <th key={run.id} className="px-1 pb-2 text-center text-xs font-normal text-ink-2">
                  <Link href={`/runs/${run.id}`} className="hover:text-ink">{run.label}</Link>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {tasks.map((task) => (
              <tr key={task}>
                <td className="whitespace-nowrap pr-3 text-xs">
                  <Link href={`/tasks/${task}`} className="hover:underline">{shortTask(task)}</Link>
                </td>
                {runs.map((run) => {
                  const value = rate(task, run.id);
                  if (value === null) {
                    return (
                      <td key={run.id} className="p-px">
                        <div className="tabular flex h-7 w-16 items-center justify-center text-xs text-ink-2"
                             title={`${task} was not in run ${run.id}`}>–</div>
                      </td>
                    );
                  }
                  const s = step(value);
                  return (
                    <td key={run.id} className="p-px">
                      <div className="tabular flex h-7 w-16 items-center justify-center rounded-sm text-xs"
                           style={{ background: `var(--seq-${s})`, color: `var(--seq-text-${s})` }}
                           title={`${task} · run ${run.id}: ${pct(value, 0)} success`}>
                        {pct(value, 0)}
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {/* scale legend */}
      <div className="mt-3 flex items-center gap-1 text-xs text-ink-2">
        <span className="mr-1">Success rate</span>
        {STEPS.map((label, i) => (
          <span key={label} className="flex items-center gap-1 pr-2">
            <span className="inline-block h-3 w-5 rounded-sm" style={{ background: `var(--seq-${i})` }} />
            {label}
          </span>
        ))}
      </div>
    </div>
  );
}
