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

import { useEffect, useState } from "react";
import type { FrameStepper, PlaybackMode, StepperState } from "../lib/molstar/stepper";
import { formatSimTime, frameTime, type FrameTiming } from "../lib/tasks";

const FPS_CHOICES = [5, 10, 15, 30, 60];
const STRIDE_CHOICES = [1, 2, 5, 10, 20];

interface PlaybackBarProps {
  stepper: FrameStepper;
  /** When each frame was recorded; without it the bar counts frames only. */
  timing: FrameTiming | null;
}

function isTyping(target: EventTarget | null): boolean {
  const element = target as HTMLElement | null;
  return !!element && (element.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(element.tagName));
}

/**
 * Trajectory playback under the viewer: play/pause, a frame slider labelled in
 * simulated time, frame rate, stride and loop/once. Space plays and pauses,
 * the arrow keys step (when no text field has the focus).
 */
export default function PlaybackBar({ stepper, timing }: PlaybackBarProps) {
  const [state, setState] = useState<StepperState>(stepper.snapshot);

  useEffect(() => stepper.subscribe(setState), [stepper]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (isTyping(event.target) || event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === " ") {
        event.preventDefault();
        stepper.toggle();
      } else if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault();
        void stepper.step(event.key === "ArrowRight" ? 1 : -1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [stepper]);

  const at = (index: number) => (timing ? formatSimTime(frameTime(index, timing)) : `frame ${index + 1}`);
  const last = Math.max(0, state.frameCount - 1);

  return (
    <div className="playback-bar" role="group" aria-label="Trajectory playback">
      <button type="button" className="playback-button" onClick={() => void stepper.step(-1)} aria-label="Step back">
        ⏮
      </button>
      <button type="button" className="playback-button playback-play" onClick={() => stepper.toggle()}
              aria-label={state.playing ? "Pause" : "Play"}>
        {state.playing ? "⏸" : "▶"}
      </button>
      <button type="button" className="playback-button" onClick={() => void stepper.step(1)} aria-label="Step forward">
        ⏭
      </button>
      <input
        className="playback-slider"
        type="range"
        min={0}
        max={last}
        value={state.index}
        onChange={(event) => void stepper.seek(Number(event.target.value))}
        aria-label="Frame"
        aria-valuetext={at(state.index)}
      />
      <span className="playback-time">
        {at(state.index)} <span className="playback-dim">/ {at(last)}</span>
        <span className="playback-dim"> · frame {state.index + 1} of {state.frameCount}</span>
      </span>
      <label className="playback-field">
        fps
        <select value={state.fps} onChange={(event) => stepper.configure({ fps: Number(event.target.value) })}>
          {FPS_CHOICES.map((fps) => <option key={fps} value={fps}>{fps}</option>)}
        </select>
      </label>
      <label className="playback-field">
        stride
        <select value={state.stride} onChange={(event) => stepper.configure({ stride: Number(event.target.value) })}>
          {STRIDE_CHOICES.map((stride) => <option key={stride} value={stride}>{stride}</option>)}
        </select>
      </label>
      <label className="playback-field">
        <select value={state.mode}
                onChange={(event) => stepper.configure({ mode: event.target.value as PlaybackMode })}>
          <option value="loop">loop</option>
          <option value="once">once</option>
        </select>
      </label>
      {state.playing && (
        <span className="playback-dim playback-achieved" title="Frames actually shown in the last second">
          {state.achievedFps} fps
        </span>
      )}
    </div>
  );
}
