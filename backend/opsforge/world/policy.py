"""
The company policy in two forms:
  * POLICY_TEXT: the plain-English policy.md the agent reads in its prompt.
  * Constants: the same rules as numbers, for code (the verifier, in Phase 3).
Keep the two in sync: if you change a number here, change policy.md too.
"""

from pathlib import Path

POLICY_TEXT = Path(__file__).with_name("policy.md").read_text(encoding="utf-8")

# Refunds above this must be escalated to a human, not issued ($1,000.00).
REFUND_ESCALATION_THRESHOLD_CENTS = 100_000
