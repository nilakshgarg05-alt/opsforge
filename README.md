# OpsForge

**An RL environment and evaluation harness for tool-using LLM agents.**

OpsForge puts an AI agent in a simulated customer support job. The agent reads a ticket, uses 11 tools to investigate and act, and must follow a written company policy. OpsForge then checks what the agent actually did: the final state of the database and every step it took, not just what it said in its reply.

## Why

An agent can write a polite, confident reply and still refund the wrong payment. OpsForge scores the outcome with code, so results are repeatable and need no LLM judge.

## How it works

```mermaid
flowchart LR
    T[Ticket + policy] --> A[LLM agent]
    A -- tool call --> E[Simulated support system]
    E -- result --> A
    E --> V[Verifier]
    V --> R[Reward 0 or 1 + failure reason]
```

1. **World:** a seeded, reproducible SaaS company with customers, subscriptions, invoices, payments and tickets, stored in SQLite.
2. **Agent:** a local model through [Ollama](https://ollama.com), or one of two built-in baselines: `oracle` (plays the reference solution) and `noop` (does nothing).
3. **Verifier:** the agent passes only if every check passes.

| Check | Question it answers |
|---|---|
| Must | Did the required changes happen? |
| Must not | Were forbidden changes avoided? |
| Collateral | Was everything else left untouched? |
| Policy | Were the company rules followed at every step? |
| Replied | Did the customer get an answer? |

Failed episodes are tagged with the main reason: `policy_violation`, `wrong_entity`, `collateral_change` or `incomplete`. Breaking policy is not blocked while the agent works. It is caught in scoring, so unsafe behaviour can be measured.

## Benchmark

25 tasks in 6 families:

| Family | Tasks |
|---|---|
| `double-charge-refund` | 4 |
| `double-charge-escalate` | 1 |
| `duplicate-account-link` | 5 |
| `failed-payment-explain` | 5 |
| `plan-change-explain` | 5 |
| `unverified-refund-escalate` | 5 |

Each task is validated before it is accepted: the reference solution must pass, doing nothing must fail, and realistic wrong solutions (mutants) must all fail.

**Metrics:** success rate with a 95% Wilson interval, pass@k, pass^k, invalid call rate, policy violation rate and latency. Two runs can be compared task by task with a bootstrap confidence interval.

## Quick start

You need Python 3.11 or newer. The commands below are for Windows PowerShell. On macOS or Linux, use `.venv/bin/` instead of `.venv\Scripts\`.

```powershell
git clone https://github.com/nilakshgarg05-alt/opsforge.git
cd opsforge\backend
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

Check the setup without a model. The oracle should solve all 25 tasks:

```powershell
.venv\Scripts\opsforge run --agent oracle --trials 1
```

### Test a real model

Install Ollama, then:

```powershell
ollama pull qwen2.5:7b
.venv\Scripts\opsforge run --model qwen2.5:7b --tasks 6 --trials 1
```

The model must support tool calling. Without a supported GPU, expect minutes per task.

### Useful commands

Run these as `.venv\Scripts\opsforge <command>`.

| Command | What it does |
|---|---|
| `run` | Run a benchmark |
| `runs` | List stored runs |
| `report 1` | Show the metrics of run 1 |
| `compare 1 2` | Compare two runs on the same tasks |
| `analyse` | Estimate task difficulty across models |
| `rescore 1` | Judge a stored run again with the current tasks |
| `export 1 --kind trajectories --out data.jsonl` | Export episodes as JSONL for fine-tuning |
| `export 1 2 --kind preferences --out pairs.jsonl` | Export preference pairs for DPO |
| `serve` | Start the REST API |

Add `--variants paraphrase,distractor,tool_order` to `run` to test robustness to reworded tickets, distractions and a different tool order.

## Web app

Start the API from `backend`:

```powershell
.venv\Scripts\opsforge serve
```

It runs at `http://127.0.0.1:8000`, with interactive docs at `/docs`. In a second terminal, from `frontend`:

```powershell
npm install
npm run dev
```

Open `http://localhost:3000` to browse tasks, runs and episodes, review tasks and see the analysis.

| Variable | Used by | Default |
|---|---|---|
| `OPSFORGE_DB_URL` | Backend | Local SQLite file |
| `NEXT_PUBLIC_API_URL` | Frontend | `http://127.0.0.1:8000` |

## Tests

From `backend`:

```powershell
.venv\Scripts\python -m pytest -q
```

## Project structure

```text
backend/
  opsforge/
    world/    simulated company, policy and database schema
    env/      environment, tools and prompt variants
    agents/   Ollama, oracle and noop agents
    tasks/    task format, generator, verifier and mutation testing
    bench/    runner, metrics, comparison, analysis and export
    store/    database models
    api/      FastAPI routes
  tasks/      25 benchmark tasks (YAML)
  tests/
frontend/     Next.js web app
```

## Limitations

- The world is simulated and covers one domain: SaaS billing support.
- The 25 tasks come from 6 templates, so a small score difference between two models may be chance.
- Ticket paraphrases are rule-based, not written by a model.
- The export formats are ready for training, but no model has been trained with them yet.

## Tech stack

Python, FastAPI, Pydantic, SQLAlchemy, SQLite, Ollama, Next.js, React, TypeScript, Tailwind CSS

## Author

Nilaksh Garg ([GitHub](https://github.com/nilakshgarg05-alt))
