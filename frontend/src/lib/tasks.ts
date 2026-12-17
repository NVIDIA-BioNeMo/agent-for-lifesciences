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
 * Background jobs as the Task strip shows them: GET /api/jobs rows turned
 * into a state, a percentage, an ETA and warnings. Pure, so it is testable
 * without React.
 */

export interface JobWarning {
  code: string;
  message: string;
}

export interface JobProgress {
  phase?: string;
  fraction?: number;
  simulated_ps?: number;
  total_ps?: number;
  ns_per_day?: number | null;
  eta_s?: number | null;
  platform?: string;
  device?: string;
  atoms?: number;
  queue_position?: number;
  warnings?: JobWarning[];
  /** MDsm: chunks the md service has finished, and how many the run has. */
  chunks?: { index: number; name: string; ligand_rmsd_nm_max?: number }[];
  chunk_count?: number;
  /** A job waiting for another (depends_on) to finish. */
  waiting_for?: string;
  /** Live stats of the latest progress report. */
  temperature_k?: number;
  potential_energy_kj_mol?: number;
  density_g_ml?: number;
  box_volume_nm3?: number;
  /** DockLib progress fields. */
  chunks_done?: number;
  total_chunks?: number;
  compounds_done?: number;
  total_compounds?: number;
  docked?: number;
  failed?: number;
  best_affinity_kcal_mol?: number;
  best_compound?: string;
  receptor_ref?: string;
  center?: [number, number, number];
  box_size?: number;
  preview_count?: number;
}

export interface BackgroundJob {
  id: string;
  tool_name: string;
  job_type: string | null;
  status: string;
  progress: JobProgress | null;
  error: string | null;
  result: Record<string, unknown> | null;
  created_at: string | null;
  updated_at: string | null;
}

export type TaskState = "queued" | "running" | "completed" | "failed" | "cancelled";

/** The backend's job statuses, folded into the five the strip shows. */
export function taskState(job: BackgroundJob): TaskState {
  switch (job.status) {
    case "running":
      return "running";
    case "completed":
      return "completed";
    case "failed":
      return "failed";
    case "cancelled":
      return "cancelled";
    default:
      // pending, queued_upstream
      return "queued";
  }
}

export function isActive(job: BackgroundJob): boolean {
  const state = taskState(job);
  return state === "queued" || state === "running";
}

export function anyActive(jobs: BackgroundJob[]): boolean {
  return jobs.some(isActive);
}

/** Whole-number percent done, or null when the job has not reported any. */
export function percentDone(job: BackgroundJob): number | null {
  if (taskState(job) === "completed") return 100;
  const fraction = job.progress?.fraction;
  if (typeof fraction !== "number" || !Number.isFinite(fraction)) return null;
  return Math.max(0, Math.min(100, Math.round(fraction * 100)));
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))} s`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return rest ? `${hours} h ${rest} min` : `${hours} h`;
}

/** "about 3 min left", or "" when there is no estimate. */
export function etaText(job: BackgroundJob): string {
  if (taskState(job) !== "running") return "";
  const eta = job.progress?.eta_s;
  if (typeof eta !== "number") return "";
  return `about ${formatDuration(eta)} left`;
}

export function warnings(job: BackgroundJob): JobWarning[] {
  return job.progress?.warnings ?? [];
}

/** True when the job fell back from the GPU to the CPU. */
export function ranOnCpu(job: BackgroundJob): boolean {
  return warnings(job).some((w) => w.code === "cpu_fallback");
}

export function chipLabel(job: BackgroundJob): string {
  return job.job_type || "TASK";
}

export function statusText(job: BackgroundJob): string {
  const state = taskState(job);
  if (state === "queued") {
    if (job.status === "pending" && job.progress?.waiting_for) {
      return `Waiting for job ${job.progress.waiting_for.slice(0, 8)}`;
    }
    const position = job.progress?.queue_position ?? -1;
    return position > 0 ? `Queued (${position} ahead)` : "Queued";
  }
  if (state === "running") {
    const percent = percentDone(job);
    const phase = job.progress?.phase;
    if (phase === "finalizing") {
      return "Finalizing results...";
    }
    return [phase ? `Running: ${phase}` : "Running", percent !== null ? `${percent}%` : ""]
      .filter(Boolean)
      .join(", ");
  }
  return { completed: "Completed", failed: "Failed", cancelled: "Cancelled" }[state];
}

/** Detail lines for the popover, most useful first. */
export function detailLines(job: BackgroundJob): string[] {
  const p = job.progress ?? {};
  const lines: string[] = [statusText(job)];
  const eta = etaText(job);
  if (eta) lines.push(eta);
  if (job.job_type === "DockLib") {
    if (taskState(job) === "completed" && job.result) {
      const docked = job.result.docked as number | undefined;
      const requested = job.result.requested as number | undefined;
      if (typeof docked === "number" && typeof requested === "number") {
        lines.push(`Docked ${docked} of ${requested} compounds`);
      }
      const topAff = job.result.top_affinity_kcal_mol as number | undefined;
      if (typeof topAff === "number") {
        lines.push(`Top affinity: ${topAff.toFixed(2)} kcal/mol`);
      }
      const pb = job.result.pose_validation as { passed?: number; total?: number } | undefined;
      if (pb && typeof pb.total === "number" && pb.total > 0) {
        lines.push(`PoseBusters: ${pb.passed ?? 0}/${pb.total} passed`);
      }
    } else if (typeof p.total_compounds === "number") {
      const done = p.compounds_done ?? 0;
      const docked = p.docked ?? 0;
      const failed = p.failed ?? 0;
      const counts = docked || failed ? ` (${docked} docked${failed ? `, ${failed} failed` : ""})` : "";
      lines.push(`${done} of ${p.total_compounds} compounds${counts}`);
      if (typeof p.best_affinity_kcal_mol === "number") {
        const who = p.best_compound ? ` (${p.best_compound})` : "";
        lines.push(`Best affinity: ${p.best_affinity_kcal_mol.toFixed(2)} kcal/mol${who}`);
      }
    }
  }
  if (typeof p.simulated_ps === "number" && typeof p.total_ps === "number") {
    lines.push(`${p.simulated_ps} of ${p.total_ps} ps simulated`);
  }
  if (p.ns_per_day) lines.push(`${p.ns_per_day} ns/day`);
  if (p.platform) {
    // The CPU platform's device name already says "CPU (N threads)".
    lines.push(!p.device ? p.platform : p.device.startsWith(p.platform) ? p.device : `${p.platform} (${p.device})`);
  }
  if (taskState(job) === "failed" && job.error) lines.push(job.error);
  const chunks = chunkText(job);
  if (chunks) lines.push(chunks);
  const convergence = convergenceText(job);
  if (convergence) lines.push(convergence);
  const ligand = ligandText(job);
  if (ligand) lines.push(ligand);
  return lines;
}

/** "Ligand RMSD 0.12 nm" for a protein-ligand run: the MDeq check, or the worst chunk of an MDsm so far. */
export function ligandText(job: BackgroundJob): string {
  const checks = (job.result?.convergence as { checks?: ConvergenceCheck[] } | undefined)?.checks ?? [];
  const check = checks.find((c) => c.name === "ligand_rmsd_nm");
  if (check && taskState(job) === "completed") return `Ligand RMSD ${check.value.toFixed(2)} nm`;
  const chunks = (job.progress?.chunks ?? []).filter((c) => typeof c.ligand_rmsd_nm_max === "number");
  if (!chunks.length) return "";
  const worst = Math.max(...chunks.map((c) => c.ligand_rmsd_nm_max as number));
  return `Ligand RMSD up to ${worst.toFixed(2)} nm`;
}

/** "3 of 10 chunks stored" for a production run, or "" for jobs without chunks. */
export function chunkText(job: BackgroundJob): string {
  const total = (job.result?.chunk_count as number | undefined) ?? job.progress?.chunk_count;
  const stored = (job.result?.chunks_stored as number | undefined) ?? 0;
  if (!total) return "";
  return `${stored} of ${total} chunk${total === 1 ? "" : "s"} stored`;
}

/** The coordinate format of a finished job's playback trajectory. */
export function trajectoryFormat(job: BackgroundJob): "dcd" | "xtc" {
  return job.result?.trajectory_format === "xtc" ? "xtc" : "dcd";
}

interface ConvergenceCheck {
  name: string;
  value: number;
  passed: boolean;
}

const CHECK_NAMES: Record<string, string> = {
  density_g_ml: "density",
  temperature_k: "temperature",
  volume_drift_percent: "volume drift",
};

/** One line on whether a finished explicit-solvent equilibration settled, or "" when it was not judged. */
export function convergenceText(job: BackgroundJob): string {
  if (taskState(job) !== "completed") return "";
  const convergence = job.result?.convergence as { passed?: boolean | null; checks?: ConvergenceCheck[] } | undefined;
  if (!convergence || convergence.passed == null) return "";
  const checks = convergence.checks ?? [];
  if (convergence.passed) {
    const density = checks.find((c) => c.name === "density_g_ml");
    return density ? `Converged: density ${density.value.toFixed(2)} g/mL` : "Converged";
  }
  const failed = checks.filter((c) => !c.passed).map((c) => CHECK_NAMES[c.name] ?? c.name);
  return `Not converged: ${failed.join(", ")}`;
}

/** What clicking the chip does. */
export function clickAction(job: BackgroundJob): "play" | "peek" | "none" {
  const state = taskState(job);
  if (state === "completed") return "play";
  if (state === "running") return "peek";
  return "none";
}


/** "450 ps" below a nanosecond, "12.3 ns" above. */
export function formatSimTime(ps: number): string {
  if (!Number.isFinite(ps)) return "";
  if (Math.abs(ps) < 1000) return `${Math.round(ps)} ps`;
  const ns = ps / 1000;
  return `${ns >= 100 ? ns.toFixed(0) : ns >= 10 ? ns.toFixed(1) : ns.toFixed(2)} ns`;
}

/** When playback frames were recorded: the time of the first one and the spacing (the job result says). */
export interface FrameTiming {
  firstFramePs: number;
  frameIntervalPs: number;
}

export function frameTiming(job: BackgroundJob): FrameTiming | null {
  const interval = job.result?.frame_interval_ps;
  const first = job.result?.first_frame_ps;
  if (typeof interval !== "number" || interval <= 0 || typeof first !== "number") return null;
  return { firstFramePs: first, frameIntervalPs: interval };
}

/** Simulated time (ps) of playback frame ``index``. */
export function frameTime(index: number, timing: FrameTiming): number {
  return timing.firstFramePs + index * timing.frameIntervalPs;
}

/** The live overlay's lines for a running job, and the instant shown if the frame is stamped. */
export function liveLines(job: BackgroundJob, shownPs: number | null): string[] {
  const p = job.progress ?? {};
  const lines: string[] = [];
  if (typeof p.simulated_ps === "number" && typeof p.total_ps === "number") {
    lines.push(`${formatSimTime(p.simulated_ps)} of ${formatSimTime(p.total_ps)}${p.phase ? ` (${p.phase})` : ""}`);
  }
  const speed = [p.ns_per_day ? `${p.ns_per_day} ns/day` : "", etaText(job)].filter(Boolean).join(", ");
  if (speed) lines.push(speed);
  const physics = [
    typeof p.temperature_k === "number" ? `T ${p.temperature_k.toFixed(1)} K` : "",
    typeof p.density_g_ml === "number" ? `${p.density_g_ml.toFixed(3)} g/mL` : "",
    typeof p.potential_energy_kj_mol === "number" ? `E ${Math.round(p.potential_energy_kj_mol).toLocaleString("en-US")} kJ/mol` : "",
  ].filter(Boolean).join(" · ");
  if (physics) lines.push(physics);
  if (shownPs !== null) lines.push(`Showing the frame at ${formatSimTime(shownPs)}`);
  return lines;
}
