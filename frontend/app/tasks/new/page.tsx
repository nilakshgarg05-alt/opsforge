"use client";
// Task authoring form. Start blank, or clone an existing task with ?from=<slug>
// ("Edit as new version"). Saving stores a draft and runs the validity gate at once;
// the backend picks the version number, so history is never overwritten.

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { Button, Card, ErrorBox, Loading, PageTitle, PassFail, inputClass } from "@/components/ui";
import { getJson, postJson, type DatasetReport, type Gate, type TaskDetail, type TaskSpec, type Ticket } from "@/lib/api";
import { useIdentity } from "@/lib/identity";

// useSearchParams() reads the URL in the browser, so Next.js asks for a <Suspense>
// boundary around it: the page shell can be prepared without knowing the query string.
export default function NewTaskPage() {
  return (
    <Suspense fallback={<Loading />}>
      <NewTaskForm />
    </Suspense>
  );
}

const POLICY_CHECKS = ["identity_check_before_account_change", "refunds_within_threshold"];

/** A starting point for a ticket: resolve it and reply. Authors then edit the JSON. */
function template(ticketId: string) {
  return {
    expected: {
      must: [{ type: "field_equals", table: "tickets", id: ticketId, field: "status", value: "resolved" }],
      must_not: [],
      allowed_changes: { tickets: { id: ticketId }, notes: { ticket_id: ticketId }, audit_log: null },
      policy_checks: POLICY_CHECKS,
    },
    solution: [
      { tool: "update_ticket_status", args: { ticket_id: ticketId, status: "resolved" } },
      { tool: "reply_to_customer", args: { message: "..." } },
    ],
  };
}

const pretty = (value: unknown) => JSON.stringify(value, null, 2);

function NewTaskForm() {
  const from = useSearchParams().get("from");
  const { name, setName } = useIdentity();

  const [id, setId] = useState("");
  const [family, setFamily] = useState("custom");
  const [difficulty, setDifficulty] = useState<TaskSpec["difficulty"]>("medium");
  const [seed, setSeed] = useState(4417);
  const [nCustomers, setNCustomers] = useState(50);
  const [ticketId, setTicketId] = useState("");
  const [maxSteps, setMaxSteps] = useState(15);
  const [behaviour, setBehaviour] = useState("");
  const [expected, setExpected] = useState("");
  const [solution, setSolution] = useState("");

  const [tickets, setTickets] = useState<Ticket[]>([]);
  const [fingerprint, setFingerprint] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<{ slug: string; version: number; gate: Gate } | null>(null);
  const [busy, setBusy] = useState(false);

  // Clone an existing task once, if ?from= is given.
  useEffect(() => {
    if (!from) return;
    getJson<TaskDetail>(`/tasks/${from}`).then(({ spec }) => {
      setId(spec.id);
      setFamily(spec.family);
      setDifficulty(spec.difficulty);
      setSeed(spec.world_seed);
      setNCustomers(spec.n_customers);
      setTicketId(spec.ticket_id);
      setMaxSteps(spec.max_steps);
      setBehaviour(spec.correct_behaviour);
      setExpected(pretty(spec.expected));
      setSolution(pretty(spec.reference_solution));
    }).catch((e) => setError(String(e)));
  }, [from]);

  // Whenever the world changes, load its tickets and fingerprint.
  useEffect(() => {
    const dataset = `seed${seed}-n${nCustomers}`;
    Promise.all([
      getJson<Ticket[]>(`/datasets/${dataset}/tickets`),
      getJson<DatasetReport>(`/datasets/${dataset}/report`),
    ]).then(([t, report]) => {
      setTickets(t);
      setFingerprint(report.fingerprint);
    }).catch((e) => setError(`Cannot load world ${dataset}: ${e}`));
  }, [seed, nCustomers]);

  const ticket = tickets.find((t) => t.id === ticketId);

  function applyTemplate(forTicket: string) {
    const t = template(forTicket);
    setExpected(pretty(t.expected));
    setSolution(pretty(t.solution));
  }

  async function save() {
    setError(null);
    setSaved(null);
    if (!ticket) return setError("Pick a ticket.");
    let expectedJson, solutionJson;
    try {
      expectedJson = JSON.parse(expected);
      solutionJson = JSON.parse(solution);
    } catch (e) {
      return setError(`The JSON is not valid: ${e instanceof Error ? e.message : e}`);
    }
    const spec: TaskSpec = {
      id, version: 1, family, difficulty, world_seed: seed, n_customers: nCustomers,
      world_fingerprint: fingerprint, ticket_id: ticket.id,
      ticket: { sender: ticket.sender, subject: ticket.subject, body: ticket.body },
      max_steps: maxSteps, correct_behaviour: behaviour,
      expected: expectedJson, reference_solution: solutionJson,
    };
    setBusy(true);
    try {
      setSaved(await postJson("/tasks", { spec, author_id: name }));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const label = "flex flex-col gap-1 text-sm";
  return (
    <>
      <PageTitle title={from ? `New version of ${from}` : "New task"}
                 subtitle="Saving stores a draft and runs the validity gate: oracle must pass, no-op must fail, every mutant must be caught." />
      {error && <ErrorBox message={error} />}

      <Card title="Task">
        <div className="grid gap-4 md:grid-cols-3">
          <label className={label}>Task id (slug)
            <input className={inputClass} value={id} onChange={(e) => setId(e.target.value)}
                   placeholder="refund-partial-s4417-tkt_0030" disabled={!!from} />
          </label>
          <label className={label}>Family
            <input className={inputClass} value={family} onChange={(e) => setFamily(e.target.value)} />
          </label>
          <label className={label}>Difficulty
            <select className={inputClass} value={difficulty}
                    onChange={(e) => setDifficulty(e.target.value as TaskSpec["difficulty"])}>
              <option>easy</option><option>medium</option><option>hard</option>
            </select>
          </label>
          <label className={label}>World seed
            <input className={inputClass} type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
          </label>
          <label className={label}>Customers in world
            <input className={inputClass} type="number" min={10} max={2000} value={nCustomers}
                   onChange={(e) => setNCustomers(Number(e.target.value))} />
          </label>
          <label className={label}>Max steps
            <input className={inputClass} type="number" min={1} max={50} value={maxSteps}
                   onChange={(e) => setMaxSteps(Number(e.target.value))} />
          </label>
        </div>
        <p className="mt-3 font-mono text-xs text-ink-2">world fingerprint {fingerprint ? fingerprint.slice(0, 16) + "…" : "loading…"}</p>
      </Card>

      <Card title="Ticket">
        <select className={`${inputClass} w-full`} value={ticketId} aria-label="Ticket"
                onChange={(e) => {
                  setTicketId(e.target.value);
                  if (!expected && !solution) applyTemplate(e.target.value);
                }}>
          <option value="">Choose a ticket…</option>
          {tickets.map((t) => (
            <option key={t.id} value={t.id}>{t.id} [{t.status}] {t.subject} — {t.sender}</option>
          ))}
        </select>
        {ticket && (
          <div className="mt-3 rounded-md bg-page p-3 text-sm">
            <p className="text-xs text-ink-2">From {ticket.sender} (customer {ticket.customer_id})</p>
            <p className="font-medium">{ticket.subject}</p>
            <p className="mt-1">{ticket.body}</p>
          </div>
        )}
      </Card>

      <Card title="Success criteria"
            actions={ticket && <Button kind="secondary" onClick={() => applyTemplate(ticket.id)}>Reset to template</Button>}>
        <label className={label}>Correct behaviour (one sentence for the reviewer)
          <input className={inputClass} value={behaviour} onChange={(e) => setBehaviour(e.target.value)} />
        </label>
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          <label className={label}>Expected (must, must_not, allowed_changes, policy_checks)
            <textarea className={`${inputClass} h-80 font-mono text-xs`} value={expected}
                      onChange={(e) => setExpected(e.target.value)} spellCheck={false} />
          </label>
          <label className={label}>Reference solution (tool calls the oracle replays)
            <textarea className={`${inputClass} h-80 font-mono text-xs`} value={solution}
                      onChange={(e) => setSolution(e.target.value)} spellCheck={false} />
          </label>
        </div>
      </Card>

      <Card>
        <div className="flex flex-wrap items-center gap-3">
          <input className={`${inputClass} w-40`} placeholder="Your name" value={name}
                 onChange={(e) => setName(e.target.value)} aria-label="Author name" />
          <Button onClick={save} disabled={busy || !name || !id || !fingerprint}>
            {busy ? "Saving and validating…" : "Save draft + validate"}
          </Button>
        </div>
        {saved && (
          <div className="mt-4 space-y-1 text-sm">
            <p>Saved <Link className="text-series-1 hover:underline" href={`/tasks/${saved.slug}`}>{saved.slug}</Link> as version {saved.version}.</p>
            <p>Gate: <PassFail passed={saved.gate.passed} yes="passes — ready to submit for review" no="fails — open the task and run the gate for details" /></p>
          </div>
        )}
      </Card>
    </>
  );
}
