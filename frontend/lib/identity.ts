"use client";

// There is no login (a local tool). The user types their name once; it is kept in
// the browser's localStorage and sent as author_id / reviewer_id. The backend uses it
// to stop authors approving their own tasks.
//
// localStorage lives outside React, so we read it with useSyncExternalStore: React's
// hook for "a value kept somewhere else that can change". Every component using the
// name re-renders when it changes, including in other browser tabs ("storage" event).

import { useSyncExternalStore } from "react";

const KEY = "opsforge.name";
const CHANGED = "opsforge-name-changed"; // our own event: "storage" only fires in OTHER tabs

function subscribe(onChange: () => void) {
  window.addEventListener("storage", onChange);
  window.addEventListener(CHANGED, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(CHANGED, onChange);
  };
}

export function useIdentity() {
  const name = useSyncExternalStore(
    subscribe,
    () => localStorage.getItem(KEY) ?? "", // in the browser
    () => "",                              // while pre-rendering on the server: no storage
  );

  function setName(value: string) {
    localStorage.setItem(KEY, value);
    window.dispatchEvent(new Event(CHANGED));
  }

  return { name, setName };
}
