/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * Live peek: the viewer follows a running job by reloading its latest frame.
 *
 * The state machine is pure (and tested); App runs the poll. A frame is only
 * applied when its stamp -- the simulated time the md service writes into the
 * frame -- has moved on, and the job finishing ends the live view with an
 * offer to play the trajectory. A running MD job is followed without a click
 * (autoFollowCandidate) unless something else was asked for since it was submitted.
 */

export const LIVE_POLL_MS = 3000;

export type LiveStatus = "idle" | "live" | "finished" | "stopped" | "error";

export interface LiveState {
  status: LiveStatus;
  jobId: string | null;
  /** Simulated time (ps) of the frame on screen. */
  shownPs: number | null;
  error: string | null;
}

export type LiveEvent =
  | { type: "start"; jobId: string }
  | { type: "frame"; simulatedPs: number | null }
  | { type: "job"; jobId: string; status: string; error?: string | null }
  | { type: "stop" }
  | { type: "error"; message: string };

export const IDLE: LiveState = { status: "idle", jobId: null, shownPs: null, error: null };

const RUNNING = new Set(["pending", "queued_upstream", "running"]);

export function liveReducer(state: LiveState, event: LiveEvent): LiveState {
  switch (event.type) {
    case "start":
      return { status: "live", jobId: event.jobId, shownPs: null, error: null };
    case "frame":
      return state.status === "live" ? { ...state, shownPs: event.simulatedPs ?? state.shownPs } : state;
    case "job":
      if (event.jobId !== state.jobId || state.status !== "live" || RUNNING.has(event.status)) return state;
      if (event.status === "completed") return { ...state, status: "finished" };
      return { ...state, status: "error", error: event.error || `The job ${event.status}.` };
    case "stop":
      return state.status === "idle" ? state : { ...state, status: "stopped" };
    case "error":
      return state.status === "live" ? { ...state, status: "error", error: event.message } : state;
  }
}

/** Job types whose runs can be auto-followed live in the viewer. */
const FOLLOWABLE = new Set(["MDeq", "MDsm", "DockLib"]);

export interface FollowableJob {
  id: string;
  job_type: string | null;
  status: string;
}

/**
 * The running job the viewer should start following by itself, or null.
 *
 * Only while it is not already following a running job, and only a job first
 * seen (``firstSeen``, ms) no earlier than the last time anything was put on
 * screen on purpose (``claimedAt``): what the user or the agent asked to see
 * wins over a job that is merely new. Each job is taken once (``taken``), so a
 * live view that was closed or replaced stays that way. The newest job wins.
 */
export function autoFollowCandidate<J extends FollowableJob>(
  jobs: readonly J[],
  live: LiveState,
  firstSeen: ReadonlyMap<string, number>,
  taken: ReadonlySet<string>,
  claimedAt: number,
  alreadyFollowing = false,
): J | null {
  if (live.status === "live" || alreadyFollowing) return null;
  let best: J | null = null;
  let bestSeen = -Infinity;
  for (const job of jobs) {
    if (job.status !== "running" || !FOLLOWABLE.has(job.job_type ?? "") || taken.has(job.id)) continue;
    const seen = firstSeen.get(job.id);
    if (seen === undefined || seen < claimedAt || seen <= bestSeen) continue;
    best = job;
    bestSeen = seen;
  }
  return best;
}

/** Whether a fetched frame is worth applying: a different instant from the one shown. */
export function isNewFrame(state: LiveState, simulatedPs: number | null): boolean {
  return state.status === "live" && (simulatedPs === null || simulatedPs !== state.shownPs);
}

/** The stamp the md service writes on a peek frame: ``REMARK   1 AEVOM simulated_ps=<t> step=<n>``. */
export function parseFrameStamp(pdb: string): { simulatedPs: number; step: number } | null {
  const match = /^REMARK\s+1 AEVOM simulated_ps=([-\d.]+) step=(\d+)/m.exec(pdb.slice(0, 400));
  return match ? { simulatedPs: Number(match[1]), step: Number(match[2]) } : null;
}
