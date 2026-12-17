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

import { useEffect } from "react";

import {
  DOCK_PACE_OPTIONS_MS,
  currentFrame,
  orderedFrames,
  type DockPreviewState,
  type DockSortOrder,
} from "../lib/dockPreview";

interface DockPlaybackBarProps {
  preview: DockPreviewState;
  onStep: (delta: number) => void;
  onSeek: (index: number) => void;
  onPause: () => void;
  onResumeLive: () => void;
  onSetPace: (stepMs: number) => void;
  onSetOrder: (order: DockSortOrder) => void;
}

function isTyping(target: EventTarget | null): boolean {
  const element = target as HTMLElement | null;
  return (
    !!element &&
    (element.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(element.tagName))
  );
}

/**
 * Pose review & live-stream control bar beneath the Mol* viewer for DockLib.
 *
 * Mirrors PlaybackBar: Prev / Pause-Live / Next, Jump to live (+N new),
 * history scrubber, compound/affinity readout, pace selector, and sort toggle.
 */
export default function DockPlaybackBar({
  preview,
  onStep,
  onSeek,
  onPause,
  onResumeLive,
  onSetPace,
  onSetOrder,
}: DockPlaybackBarProps) {
  const deck = orderedFrames(preview);
  const frame = currentFrame(preview);
  const total = deck.length;
  const last = Math.max(0, total - 1);
  const isPlaying =
    preview.mode === "live" || (preview.mode === "review" && preview.reviewPlaying);
  const jobRunning =
    preview.jobStatus === "running" ||
    preview.jobStatus === "pending" ||
    preview.jobStatus === "queued_upstream";

  useEffect(() => {
    if (total === 0) return;
    const onKey = (event: KeyboardEvent) => {
      if (isTyping(event.target) || event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === " ") {
        event.preventDefault();
        if (isPlaying) onPause();
        else onResumeLive();
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        onStep(-1);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        onStep(1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [total, isPlaying, onPause, onResumeLive, onStep]);

  if (preview.mode === "idle" || total === 0) return null;

  const showJumpToLive =
    preview.mode === "paused" && (jobRunning || preview.unseenCount > 0);

  return (
    <div className="playback-bar dock-playback-bar" role="group" aria-label="Docking pose review">
      <button
        type="button"
        className="playback-button"
        disabled={preview.cursor <= 0}
        onClick={() => onStep(-1)}
        aria-label="Previous pose"
        title="Previous pose (Left arrow)"
      >
        ⏮
      </button>
      <button
        type="button"
        className="playback-button playback-play"
        onClick={() => (isPlaying ? onPause() : onResumeLive())}
        aria-label={isPlaying ? "Pause" : jobRunning ? "Resume live" : "Play poses"}
        title={isPlaying ? "Pause (Space)" : jobRunning ? "Resume live (Space)" : "Play (Space)"}
      >
        {isPlaying ? "⏸" : "▶"}
      </button>
      <button
        type="button"
        className="playback-button"
        disabled={preview.cursor >= last}
        onClick={() => onStep(1)}
        aria-label="Next pose"
        title="Next pose (Right arrow)"
      >
        ⏭
      </button>

      {showJumpToLive && (
        <button
          type="button"
          className="dock-jump-live"
          onClick={onResumeLive}
          title="Jump to newest docked pose and resume live streaming"
        >
          Jump to live{preview.unseenCount > 0 ? ` (+${preview.unseenCount})` : ""}
        </button>
      )}

      <input
        className="playback-slider"
        type="range"
        min={0}
        max={last}
        value={Math.min(preview.cursor, last)}
        onChange={(e) => onSeek(Number(e.target.value))}
        aria-label="Docked pose"
        aria-valuetext={
          frame
            ? `${frame.compound}${frame.affinity_kcal_mol != null ? ` (${frame.affinity_kcal_mol.toFixed(2)} kcal/mol)` : ""}`
            : `pose ${preview.cursor + 1}`
        }
      />

      <span className="playback-time dock-playback-readout">
        <strong>{frame?.compound ?? "—"}</strong>
        {frame?.affinity_kcal_mol != null && (
          <span className="dock-playback-aff"> {frame.affinity_kcal_mol.toFixed(2)} kcal/mol</span>
        )}
        <span className="playback-dim">
          {" "}
          · {preview.cursor + 1}/{total}
        </span>
      </span>

      <label className="playback-field">
        pace
        <select
          value={preview.stepMs}
          onChange={(e) => onSetPace(Number(e.target.value))}
          aria-label="Playback pace"
        >
          {DOCK_PACE_OPTIONS_MS.map((ms) => (
            <option key={ms} value={ms}>
              {ms / 1000}s
            </option>
          ))}
        </select>
      </label>

      {preview.source !== "ranked" && (
        <label className="playback-field">
          order
          <select
            value={preview.sortOrder}
            onChange={(e) => onSetOrder(e.target.value as DockSortOrder)}
            aria-label="Pose sort order"
          >
            <option value="arrival">Sampled</option>
            <option value="affinity">By affinity</option>
          </select>
        </label>
      )}
    </div>
  );
}
