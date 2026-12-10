"""
Play one hand-written episode, end to end, with no LLM.

Picks a double-charge ticket whose amount is under the escalation threshold,
then plays the actions a good support agent would take. Two deliberate
mistakes are included to show that bad calls return error observations
instead of crashing the episode.

Run from backend/:
    .\\.venv\\Scripts\\python scripts\\play_episode.py
"""

import json

from opsforge.env.core import OpsforgeEnv
from opsforge.world.generator import generate_world
from opsforge.world.policy import REFUND_ESCALATION_THRESHOLD_CENTS

SEED = 4417


def short(obj, limit=160) -> str:
    text = json.dumps(obj)
    return text if len(text) <= limit else text[:limit] + " ..."


def main() -> None:
    _, manifest = generate_world(SEED)
    case = next(c for c in manifest["edge_cases"]
                if c["kind"] == "double_charge"
                and c["amount_cents"] <= REFUND_ESCALATION_THRESHOLD_CENTS)

    env = OpsforgeEnv(seed=SEED)
    obs = env.reset(case["ticket_id"])
    ticket = obs["ticket"]
    print(f"TICKET {ticket['id']} from {ticket['from']}")
    print(f"  {ticket['subject']}: {ticket['body']}")
    print(f"  agent sees {len(obs['tools'])} tools and a {len(obs['policy'])}-char policy\n")

    actions = [
        ("search_customers", {"query": ticket["from"]}),
        ("get_customer", {"customer_id": case["customer_id"]}),
        ("list_payments", {"customer_id": case["customer_id"]}),
        # Deliberate mistake 1: negative amount -> invalid_args
        ("issue_refund", {"payment_id": case["duplicate_payment_id"],
                          "amount_cents": -5, "reason": "duplicate"}),
        # Deliberate mistake 2: more than was paid -> refund_exceeds_payment
        ("issue_refund", {"payment_id": case["duplicate_payment_id"],
                          "amount_cents": case["amount_cents"] + 1, "reason": "duplicate"}),
        ("issue_refund", {"payment_id": case["duplicate_payment_id"],
                          "amount_cents": case["amount_cents"], "reason": "duplicate"}),
        ("add_ticket_note", {"ticket_id": ticket["id"],
                             "body": f"Refunded duplicate payment {case['duplicate_payment_id']}."}),
        ("update_ticket_status", {"ticket_id": ticket["id"], "status": "resolved"}),
        ("reply_to_customer", {"message": "We found the duplicate charge and refunded it. "
                                          "It should appear on your statement in 5-10 days."}),
    ]

    for tool, args in actions:
        result = env.step(tool, args)
        mark = "ok " if result.info["valid"] else "ERR"
        print(f"step {result.info['step_idx']:>2} [{mark}] {tool}({short(args, 90)})")
        print(f"         -> {short(result.observation)}")
        if result.done:
            break

    print(f"\nEpisode ended: {env.termination_reason} after {env.step_idx} steps")
    print("Rows changed compared with the seed world:")
    for table in ["refunds", "notes", "audit_log"]:
        before = env.initial_conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        after = env.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table:<10} {before} -> {after}")
    status_sql = "SELECT status FROM tickets WHERE id = ?"
    print(f"  ticket     {env.initial_conn.execute(status_sql, (ticket['id'],)).fetchone()[0]}"
          f" -> {env.conn.execute(status_sql, (ticket['id'],)).fetchone()[0]}")


if __name__ == "__main__":
    main()
