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

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

import {
  type BackgroundJob,
  chipLabel,
  clickAction,
  detailLines,
  percentDone,
  isActive,
  ranOnCpu,
  taskState,
  warnings,
} from "../lib/tasks";

interface TaskStripProps {
  /** Background jobs of this session, newest first. */
  jobs: BackgroundJob[];
  /** Chip clicked: play a finished job's trajectory or show a running one's latest frame. */
  onOpen: (job: BackgroundJob) => void;
  /** Cancel clicked in a queued or running job's popover. */
  onCancel?: (job: BackgroundJob) => void;
}

const STATE_ICON: Record<string, string> = {
  queued: "⏳",
  running: "⚙️",
  completed: "▶️",
  failed: "⚠️",
  cancelled: "⏹️",
};

/** Gap between a chip and its popover, and the minimum viewport margin. */
const POPOVER_GAP = 8;
const VIEWPORT_MARGIN = 8;
const POPOVER_CLOSE_DELAY_MS = 150;

function TaskPopover({
  job,
  anchor,
  onHoverStart,
  onHoverEnd,
  onCancel,
}: {
  job: BackgroundJob;
  anchor: DOMRect;
  onHoverStart: () => void;
  onHoverEnd: () => void;
  onCancel?: (job: BackgroundJob) => void;
}) {
  const panelRef = useRef<HTMLDivElement>(null);
  const [placement, setPlacement] = useState<{ left: number; top: number; above: boolean; arrowLeft: number } | null>(
    null
  );

  useLayoutEffect(() => {
    const panel = panelRef.current;
    if (!panel) return;
    const rect = panel.getBoundingClientRect();
    const anchorCenter = anchor.left + anchor.width / 2;
    const left = Math.max(
      VIEWPORT_MARGIN,
      Math.min(anchorCenter - rect.width / 2, window.innerWidth - rect.width - VIEWPORT_MARGIN)
    );
    const above = anchor.bottom + POPOVER_GAP + rect.height > window.innerHeight - VIEWPORT_MARGIN;
    const top = above ? anchor.top - POPOVER_GAP - rect.height : anchor.bottom + POPOVER_GAP;
    setPlacement({ left, top, above, arrowLeft: anchorCenter - left });
  }, [anchor, job]);

  const action = clickAction(job);
  return (
    <div
      ref={panelRef}
      className={`artifact-popover task-popover${placement?.above ? " is-above" : ""}`}
      style={{
        position: "fixed",
        left: placement?.left ?? 0,
        top: placement?.top ?? 0,
        visibility: placement ? "visible" : "hidden",
        ["--arrow-left" as string]: `${placement?.arrowLeft ?? 0}px`,
      }}
      onMouseEnter={onHoverStart}
      onMouseLeave={onHoverEnd}
    >
      <div className="artifact-popover-header">
        <span className="artifact-popover-type">{chipLabel(job)}</span>
        <code className="artifact-popover-count">{job.id.slice(0, 8)}</code>
      </div>
      <div className="task-popover-lines">
        {detailLines(job).map((line, i) => (
          <div key={i} className={i === 0 ? "task-popover-status" : "task-popover-line"}>
            {line}
          </div>
        ))}
        {warnings(job).map((w, i) => (
          <div key={`w${i}`} className="task-popover-warning">
            {w.message}
          </div>
        ))}
      </div>
      {action !== "none" && (
        <div className="artifact-popover-hint">
          {job.job_type === "DockLib"
            ? action === "play"
              ? "Click to review ranked poses"
              : "Click to view live docked poses"
            : action === "play"
              ? "Click to play the trajectory"
              : "Click to show the latest frame"}
        </div>
      )}
      <div className="task-popover-footnote">Jobs and results last for this session and are cleared on redeploy.</div>
      {onCancel && isActive(job) && (
        <button type="button" className="task-cancel-button" onClick={() => onCancel(job)}>
          Cancel
        </button>
      )}
    </div>
  );
}

/**
 * Horizontal strip of this session's background jobs (MDeq, ...).
 *
 * Each chip shows the job type, its state, a progress bar and a CPU badge when
 * the job fell back from the GPU. Hover for details; click a finished job to
 * play its trajectory, or a running one to see its latest frame; the popover of
 * an unfinished job has a Cancel button. Hidden when
 * there are no jobs.
 */
export default function TaskStrip({ jobs, onOpen, onCancel }: TaskStripProps) {
  const [hovered, setHovered] = useState<{ id: string; anchor: DOMRect } | null>(null);
  const closeTimerRef = useRef<number | null>(null);

  const cancelClose = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const scheduleClose = useCallback(() => {
    cancelClose();
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      setHovered(null);
    }, POPOVER_CLOSE_DELAY_MS);
  }, [cancelClose]);

  useEffect(() => cancelClose, [cancelClose]);

  if (jobs.length === 0) return null;
  const hoveredJob = hovered ? jobs.find((job) => job.id === hovered.id) : undefined;

  return (
    <div className="storage-strip task-strip">
      <div className="storage-strip-label">Tasks:</div>
      <div className="storage-strip-items">
        {jobs.map((job) => {
          const state = taskState(job);
          const percent = percentDone(job);
          const action = clickAction(job);
          return (
            <div
              key={job.id}
              className={`artifact-item task-item task-${state}${action === "none" ? " task-inert" : ""}`}
              role="button"
              tabIndex={0}
              aria-label={`${chipLabel(job)} job, ${state}${percent !== null ? `, ${percent}%` : ""}`}
              onMouseEnter={(e) => {
                cancelClose();
                setHovered({ id: job.id, anchor: e.currentTarget.getBoundingClientRect() });
              }}
              onMouseLeave={scheduleClose}
              onClick={() => action !== "none" && onOpen(job)}
              onKeyDown={(e) => {
                if ((e.key === "Enter" || e.key === " ") && action !== "none") {
                  e.preventDefault();
                  onOpen(job);
                }
              }}
            >
              <span className="artifact-icon">{STATE_ICON[state]}</span>
              <span className="artifact-label">{chipLabel(job)}</span>
              {ranOnCpu(job) && (
                <span className="task-cpu-badge" title="Running on CPU: no GPU was available">
                  CPU
                </span>
              )}
              {(state === "running" || state === "queued") && (
                <span className="task-progress" aria-hidden>
                  <span className="task-progress-fill" style={{ width: `${percent ?? 0}%` }} />
                </span>
              )}
            </div>
          );
        })}
      </div>
      {hovered && hoveredJob && (
        <TaskPopover
          job={hoveredJob}
          anchor={hovered.anchor}
          onHoverStart={cancelClose}
          onHoverEnd={scheduleClose}
          onCancel={onCancel}
        />
      )}
    </div>
  );
}
