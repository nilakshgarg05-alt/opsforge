// Typed access to the Opsforge FastAPI backend.
//
// The `type` declarations mirror what each backend route returns. TypeScript checks
// every page against them at build time: using a field the API doesn't send is a
// compile error, not a blank cell at runtime.

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

// ---------- response types ----------

export type Gate = {
  oracle_passed: boolean;
  noop_failed: boolean;
  mutation_score: number;
  passed: boolean;
};

export type TaskStatus = "draft" | "in_review" | "approved" | "retired";

export type TaskRow = {
  slug: string;
  status: TaskStatus;
  author_id: string | null;
  version: number;
  task_version_id: number;
  family: string;
  difficulty: "easy" | "medium" | "hard";
  gate: Gate;
};

export type ToolCall = { tool: string; args: Record<string, unknown> };

export type TaskSpec = {
  id: string;
  version: number;
  family: string;
  difficulty: "easy" | "medium" | "hard";
  world_seed: number;
  n_customers: number;
  world_fingerprint: string;
  ticket_id: string;
  ticket: { sender: string; subject: string; body: string };
  max_steps: number;
  correct_behaviour: string;
  expected: Record<string, unknown>;
  reference_solution: ToolCall[];
};

export type TaskDetail = {
  slug: string;
  status: TaskStatus;
  author_id: string | null;
  spec: TaskSpec;
  versions: { id: number; version: number; created_at: string; gate: Gate }[];
  reviews: {
    task_version_id: number;
    reviewer_id: string;
    decision: string;
    comment: string;
    created_at: string;
  }[];
};

export type ValidationReport = {
  slug: string;
  version: number;
  gate_passed: boolean;
  oracle: { passed: boolean; failed_checks: { group: string; name: string; detail: string }[] };
  noop: { passed: boolean };
  mutation_score: number;
  mutants: { name: string; killed: boolean; failure_tag: string | null }[];
};

export type RunSummary = {
  id: number;
  model: string;
  provider: string;
  status: "running" | "finished" | "interrupted" | "failed";
  started_at: string;
  finished_at: string | null;
  episodes: number;
  success_rate: number | null;
  rescored_from: number | null; // set when this run re-judged another run's stored actions
};

// Robustness variants (Phase 7): the same task with one surface detail changed.
export const VARIANTS = ["base", "paraphrase", "distractor", "tool_order"] as const;
export type Variant = (typeof VARIANTS)[number]; // "base" | "paraphrase" | ...

export type EpisodeRow = {
  id: number;
  task_id: string;
  trial_idx: number;
  variant: Variant;
  success: boolean;
  failure_tag: string | null;
  steps: number;
  latency_ms: number;
  error: string | null;
};

export type RunDetail = RunSummary & {
  config: Record<string, unknown>;
  git_sha: string | null;
  episode_list: EpisodeRow[];
};

export type Metrics = {
  episodes: number;
  tasks: number;
  infrastructure_errors: number;
  success_rate: number;
  success_ci95: [number, number];
  pass_at_k: Record<string, number>; // JSON object keys are strings: "1", "2", ...
  pass_hat_k: Record<string, number>;
  avg_steps: number;
  invalid_call_rate: number;
  policy_violation_rate: number;
  failure_tags: Record<string, number>;
  termination: Record<string, number>;
  by_family: Record<string, { episodes: number; success_rate: number }>;
  by_task: Record<string, { episodes: number; success_rate: number }>;
  latency_ms: Record<
    | "llm_step_p50" | "llm_step_p95" | "tool_step_p50"
    | "tool_step_p95" | "episode_p50" | "episode_p95",
    number | null
  >;
  tokens_per_second: number | null;
  // Empty object when the run had no variants. `Partial` = not every key is present.
  robustness: Partial<Record<Variant, Robustness>>;
};

export type Robustness = {
  episodes: number;
  success_rate: number;
  // Only on non-base variants: comparison with the base episode of the same task + trial.
  pairs?: number;
  consistency?: number | null;
  broke?: number;
  fixed?: number;
};

export type TaskAnalysis = {
  models: { model: string; ability: number; episodes: number }[];
  tasks: {
    task_id: string;
    family: string;
    episodes: number;
    success_rate: number;
    model_rates: Record<string, number>;
    spread: number;
    difficulty: number;
    flag: "all_fail" | "all_pass" | "no_spread" | null;
  }[];
  flag_counts: Record<"all_fail" | "all_pass" | "no_spread", number>;
  note: string | null;
};

export type Check = { group: string; name: string; passed: boolean; detail: string };

export type DiffTable = {
  added: Record<string, unknown>[];
  removed: Record<string, unknown>[];
  modified: {
    id: string | number;
    before: Record<string, unknown>;
    after: Record<string, unknown>;
    changed_fields: string[];
  }[];
};

export type EpisodeDetail = {
  id: number;
  run_id: number;
  task_id: string;
  task_version_id: number;
  trial_idx: number;
  variant: Variant;
  seed: number;
  success: boolean;
  reward: number;
  failure_tag: string | null;
  termination_reason: string | null;
  latency_ms: number;
  error: string | null;
  ticket: { sender: string; subject: string; body: string };
  correct_behaviour: string;
  checks: Check[];
  steps: {
    idx: number;
    action: ToolCall;
    observation: Record<string, unknown>;
    valid: boolean;
    llm_latency_ms: number | null;
    tool_latency_ms: number;
    prompt_tokens: number | null;
    completion_tokens: number | null;
  }[];
  diff: Record<string, DiffTable>;
  replay_matches: boolean;
};

export type DatasetReport = {
  id: string;
  seed: number;
  scale: number;
  fingerprint: string;
  tables: Record<string, number>;
  invariants: Record<string, number>;
  edge_cases: Record<string, number>;
  manifest: ({ kind: string; customer_id: string; ticket_id: string } & Record<string, unknown>)[];
};

export type Ticket = {
  id: string;
  sender: string;
  subject: string;
  body: string;
  status: string;
  customer_id: string;
};

// ---------- fetch helpers ----------

/** An error from the API, carrying the HTTP status and FastAPI's `detail` message. */
export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    let message = response.statusText;
    try {
      const body = await response.json();
      message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      // body was not JSON; keep the status text
    }
    throw new ApiError(response.status, message);
  }
  return response.status === 204 ? (undefined as T) : response.json();
}

export const getJson = <T>(path: string) => request<T>(path);

export const postJson = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });
