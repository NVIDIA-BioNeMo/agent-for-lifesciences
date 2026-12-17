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

import { convergenceText, ligandText, liveLines, ranOnCpu, type BackgroundJob } from "../lib/tasks";
import type { LiveState } from "../lib/livePeek";

interface JobOverlayProps {
  job: BackgroundJob | undefined;
  live: LiveState;
  onPlay: (job: BackgroundJob) => void;
  onClose: () => void;
}

/**
 * What the viewer is showing of a running job: its live stats while the frame
 * refreshes, then an offer to play the trajectory once the job has finished.
 */
export default function JobOverlay({ job, live, onPlay, onClose }: JobOverlayProps) {
  if (!job || live.status === "idle" || live.status === "stopped") return null;
  const finished = live.status === "finished";
  const lines = finished
    ? [convergenceText(job), ligandText(job)].filter(Boolean)
    : live.status === "live"
      ? liveLines(job, live.shownPs)
      : [];
  return (
    <div className="job-overlay" role="status" aria-live="polite">
      <div className="job-overlay-header">
        <span className="job-overlay-title">
          {finished ? "Finished" : live.status === "error" ? "Stopped" : "Live"} · {job.job_type ?? "job"}{" "}
          {job.id.slice(0, 8)}
        </span>
        {live.status === "live" && <span className="job-overlay-dot" aria-hidden />}
        {ranOnCpu(job) && <span className="task-cpu-badge">CPU</span>}
        <button type="button" className="job-overlay-close" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>
      {lines.map((line, i) => (
        <div key={i} className="job-overlay-line">
          {line}
        </div>
      ))}
      {live.status === "error" && live.error && <div className="job-overlay-line viewer-error">{live.error}</div>}
      {finished && (
        <button type="button" className="job-overlay-play" onClick={() => onPlay(job)}>
          ▶ Play trajectory
        </button>
      )}
    </div>
  );
}
