"use client";
// Approve / reject a task that is in review. Used on the review queue and task pages.
// The backend enforces the rules (no self-review, gate must pass); this form shows its answer.

import { useState } from "react";
import { Button, inputClass } from "@/components/ui";
import { postJson } from "@/lib/api";
import { useIdentity } from "@/lib/identity";

export function ReviewForm({ slug, onDone }: { slug: string; onDone: () => void }) {
  const { name, setName } = useIdentity();
  const [comment, setComment] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function decide(decision: "approve" | "reject") {
    setBusy(true);
    setError(null);
    try {
      await postJson(`/tasks/${slug}/review`, { reviewer_id: name, decision, comment });
      onDone();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-2 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <input className={`${inputClass} w-40`} placeholder="Your name" value={name}
               onChange={(e) => setName(e.target.value)} aria-label="Reviewer name" />
        <input className={`${inputClass} min-w-64 flex-1`} placeholder="Comment (why?)" value={comment}
               onChange={(e) => setComment(e.target.value)} aria-label="Review comment" />
        <Button onClick={() => decide("approve")} disabled={busy || !name}>✓ Approve</Button>
        <Button kind="secondary" onClick={() => decide("reject")} disabled={busy || !name}>✗ Reject</Button>
      </div>
      {error && <p className="text-critical">✗ {error}</p>}
    </div>
  );
}
