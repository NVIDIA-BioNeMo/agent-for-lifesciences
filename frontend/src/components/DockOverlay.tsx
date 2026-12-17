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

import { useState } from "react";

import {
  currentFrame,
  isDockPreviewActive,
  orderedFrames,
  type DockPoseFrame,
  type DockPreviewState,
} from "../lib/dockPreview";
import { ranOnCpu, taskState, type BackgroundJob } from "../lib/tasks";

interface DockOverlayProps {
  job: BackgroundJob | undefined;
  preview: DockPreviewState;
  savingCompound: string | null;
  onSavePose: (frame: DockPoseFrame) => void;
  onAskInChat: (frame: DockPoseFrame, savedRef?: string | null) => void;
  onInjectRef: (reference: string) => void;
  onReviewRanked: () => void;
  onClose: () => void;
}

export default function DockOverlay({
  job,
  preview,
  savingCompound,
  onSavePose,
  onAskInChat,
  onInjectRef,
  onReviewRanked,
  onClose,
}: DockOverlayProps) {
  const [copiedField, setCopiedField] = useState<string | null>(null);

  if (!isDockPreviewActive(preview) || !preview.jobId) return null;

  const frame = currentFrame(preview);
  const deck = orderedFrames(preview);
  const state = job ? taskState(job) : preview.jobStatus === "completed" ? "completed" : "running";
  const progress = job?.progress ?? {};
  const isFinalizing = state === "running" && progress.phase === "finalizing";
  const isCompleted = state === "completed" || preview.jobStatus === "completed";

  const copyText = (field: string, value: string) => {
    navigator.clipboard?.writeText(value).catch(() => {});
    setCopiedField(field);
    window.setTimeout(() => {
      setCopiedField((curr) => (curr === field ? null : curr));
    }, 1500);
  };

  let statusBadge = "Live";
  if (preview.error) {
    statusBadge = "Stopped";
  } else if (isFinalizing) {
    statusBadge = "Finalizing";
  } else if (preview.mode === "paused") {
    statusBadge = "Paused";
  } else if (preview.source === "ranked") {
    statusBadge = "Top Ranked";
  } else if (isCompleted) {
    statusBadge = "Finished";
  }

  const progressLines: string[] = [];
  if (isFinalizing) {
    progressLines.push("Finalizing results — validating geometry & writing outputs...");
  } else if (isCompleted && job?.result) {
    const docked = job.result.docked as number | undefined;
    const requested = job.result.requested as number | undefined;
    const topAff = job.result.top_affinity_kcal_mol as number | undefined;
    const parts: string[] = [];
    if (typeof docked === "number" && typeof requested === "number") {
      parts.push(`Docked ${docked}/${requested}`);
    }
    if (typeof topAff === "number") {
      parts.push(`Top ${topAff.toFixed(2)} kcal/mol`);
    }
    if (parts.length) progressLines.push(parts.join(" · "));
  } else if (typeof progress.total_compounds === "number") {
    const done = progress.compounds_done ?? 0;
    const parts = [`${done}/${progress.total_compounds} compounds`];
    if (typeof progress.chunks_done === "number" && typeof progress.total_chunks === "number") {
      parts.push(`chunk ${progress.chunks_done}/${progress.total_chunks}`);
    }
    if (typeof progress.best_affinity_kcal_mol === "number") {
      parts.push(`best ${progress.best_affinity_kcal_mol.toFixed(2)} kcal/mol`);
    }
    progressLines.push(parts.join(" · "));
  }

  const savedRef = frame ? preview.savedRefs[frame.compound] ?? null : null;
  const isSaving = frame !== null && savingCompound === frame.compound;

  return (
    <div className="job-overlay dock-overlay" role="status" aria-live="polite">
      <div className="job-overlay-header">
        <span className="job-overlay-title">
          {statusBadge} · DockLib {preview.jobId.slice(0, 8)}
        </span>
        {preview.mode === "live" && !isCompleted && (
          <span
            className={`job-overlay-dot${isFinalizing ? " dock-overlay-dot-finalizing" : ""}`}
            aria-hidden
          />
        )}
        {job && ranOnCpu(job) && <span className="task-cpu-badge">CPU</span>}
        <button type="button" className="job-overlay-close" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>

      {progressLines.map((line, i) => (
        <div key={i} className="job-overlay-line">
          {line}
        </div>
      ))}

      {preview.error && <div className="job-overlay-line viewer-error">{preview.error}</div>}

      {!frame && !preview.error && (
        <div className="dock-overlay-waiting">
          {preview.receptorLoaded
            ? "Receptor pocket ready — waiting for first docked chunk..."
            : "Loading docking receptor..."}
        </div>
      )}

      {frame && (
        <div className="dock-pose-card">
          <div className="dock-pose-head">
            <button
              type="button"
              className="dock-copy-id"
              title="Click to copy compound ID"
              onClick={() => copyText("compound", frame.compound)}
            >
              <code>{frame.compound}</code>
              <span className="dock-copy-hint">
                {copiedField === "compound" ? "Copied" : "Copy"}
              </span>
            </button>
            {frame.affinity_kcal_mol !== null && (
              <span className="dock-affinity-badge">
                {frame.affinity_kcal_mol.toFixed(2)} kcal/mol
              </span>
            )}
          </div>

          <div className="dock-pose-badges">
            {frame.rank != null && (
              <span className="dock-meta-pill dock-meta-rank">#{frame.rank}</span>
            )}
            {frame.chunk_index != null && (
              <span className="dock-meta-pill">Chunk {frame.chunk_index + 1}</span>
            )}
            {frame.is_chunk_best && (
              <span className="dock-meta-pill dock-meta-best">
                {preview.source === "ranked" ? "Top hit" : "Chunk best"}
              </span>
            )}
            {frame.rotatable_bonds != null && (
              <span className="dock-meta-pill">{frame.rotatable_bonds} rot</span>
            )}
            {frame.posebusters_passed === true && (
              <span className="dock-meta-pill dock-meta-pb-ok" title="Passed PoseBusters geometry & clash checks">
                PoseBusters OK
              </span>
            )}
            {frame.posebusters_passed === false && (
              <span
                className="dock-meta-pill dock-meta-pb-warn"
                title={
                  frame.posebusters_failed_checks?.length
                    ? `Failed checks: ${frame.posebusters_failed_checks.join(", ")}`
                    : "Failed PoseBusters check"
                }
              >
                PoseBusters warn
              </span>
            )}
            <span className="dock-meta-pill dock-meta-count">
              {preview.cursor + 1}/{deck.length}
            </span>
          </div>

          {frame.smiles && (
            <div className="dock-pose-smiles-row">
              <code className="dock-pose-smiles" title={frame.smiles}>
                {frame.smiles}
              </code>
              <button
                type="button"
                className="dock-inline-btn"
                onClick={() => copyText("smiles", frame.smiles!)}
                title="Copy SMILES"
              >
                {copiedField === "smiles" ? "Copied" : "SMILES"}
              </button>
            </div>
          )}

          <div className="dock-pose-refs">
            {preview.receptorRef && (
              <button
                type="button"
                className="dock-ref-chip"
                onClick={() => onInjectRef(preview.receptorRef!)}
                title="Insert receptor ref into chat"
              >
                {preview.receptorRef}
              </button>
            )}
            {frame.pose_ref && (
              <button
                type="button"
                className="dock-ref-chip dock-ref-pose"
                onClick={() => onInjectRef(frame.pose_ref!)}
                title="Insert permanent pose ref into chat"
              >
                {frame.pose_ref}
              </button>
            )}
          </div>

          <div className="dock-pose-actions">
            {savedRef ? (
              <button
                type="button"
                className="dock-action-btn dock-action-saved"
                onClick={() => onInjectRef(savedRef)}
                title="Saved in session storage — click to insert into chat"
              >
                ✓ {savedRef}
              </button>
            ) : (
              <button
                type="button"
                className="dock-action-btn"
                disabled={isSaving}
                onClick={() => onSavePose(frame)}
                title="Save this docked pose as a permanent SDF artifact in session storage"
              >
                {isSaving ? "Saving..." : "Save pose"}
              </button>
            )}
            <button
              type="button"
              className="dock-action-btn dock-action-primary"
              onClick={() => onAskInChat(frame, savedRef)}
              title="Reference this pose in the chat composer"
            >
              Ask in chat
            </button>
          </div>
        </div>
      )}

      {isCompleted && preview.source === "sampled" && (
        <button type="button" className="job-overlay-play" onClick={onReviewRanked}>
          ▶ Review top ranked
        </button>
      )}
    </div>
  );
}
