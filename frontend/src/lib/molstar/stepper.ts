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
 * Trajectory playback: a requestAnimationFrame clock that moves the frame by
 * ``stride`` at up to ``fps``, looping or stopping at the end.
 *
 * Mol*'s AnimateModelIndex has no stride, and its own control is hidden behind
 * Aevom's playback bar, so stepping is done here. A frame is only requested
 * once the previous one has been applied: when the viewer is slower than the
 * target rate, frames are skipped rather than queued.
 */

export type PlaybackMode = "loop" | "once";

export interface StepperSettings {
  fps: number;
  stride: number;
  mode: PlaybackMode;
}

export interface StepperState extends StepperSettings {
  index: number;
  frameCount: number;
  playing: boolean;
  /** Frames actually shown per second over the last second of playback. */
  achievedFps: number;
}

export const DEFAULT_SETTINGS: StepperSettings = { fps: 30, stride: 1, mode: "loop" };

/** The frame after ``index``, and whether playback stops there. */
export function nextFrame(
  index: number,
  frameCount: number,
  stride: number,
  mode: PlaybackMode
): { index: number; stop: boolean } {
  if (frameCount <= 1) return { index: 0, stop: true };
  const next = index + Math.max(1, stride);
  if (next < frameCount) return { index: next, stop: false };
  if (mode === "loop") return { index: 0, stop: false };
  return { index: frameCount - 1, stop: true };
}

/**
 * Animation-frame ticks arrive every ~16.7 ms with jitter, so a frame due at
 * 33.3 ms can see its tick at 33.1: without slack it waits a whole extra tick
 * and 30 fps plays at ~22.
 */
const TICK_SLACK_MS = 4;

/** Whether a tick at ``now`` (ms) may request the next frame. */
export function due(now: number, lastShownAt: number, fps: number, busy: boolean): boolean {
  const interval = 1000 / Math.max(1, fps);
  return !busy && now - lastShownAt >= interval - Math.min(TICK_SLACK_MS, interval / 4);
}

/** When the frame just requested counts as shown: on the fps grid, unless playback fell behind it. */
export function nextShownAt(now: number, lastShownAt: number, fps: number): number {
  const interval = 1000 / Math.max(1, fps);
  return now - lastShownAt > 2 * interval ? now : lastShownAt + interval;
}

export interface StepperClock {
  now(): number;
  request(callback: (now: number) => void): number;
  cancel(handle: number): void;
}

const browserClock: StepperClock = {
  now: () => performance.now(),
  request: (callback) => requestAnimationFrame(callback),
  cancel: (handle) => cancelAnimationFrame(handle),
};

export class FrameStepper {
  private state: StepperState;
  private handle: number | null = null;
  private busy = false;
  private lastShownAt = -Infinity;
  private shownTimes: number[] = [];
  private listeners = new Set<(state: StepperState) => void>();

  constructor(
    frameCount: number,
    private readonly show: (index: number) => Promise<void>,
    settings: StepperSettings = DEFAULT_SETTINGS,
    private readonly clock: StepperClock = browserClock
  ) {
    this.state = { ...settings, index: 0, frameCount, playing: false, achievedFps: 0 };
  }

  get snapshot(): StepperState {
    return { ...this.state };
  }

  subscribe(listener: (state: StepperState) => void): () => void {
    this.listeners.add(listener);
    listener(this.snapshot);
    return () => this.listeners.delete(listener);
  }

  play(): void {
    if (this.state.playing || this.state.frameCount <= 1) return;
    if (this.state.mode === "once" && this.state.index >= this.state.frameCount - 1) this.state.index = 0;
    this.state.playing = true;
    this.shownTimes = [];
    this.emit();
    this.schedule();
  }

  pause(): void {
    this.state.playing = false;
    this.state.achievedFps = 0;
    if (this.handle !== null) this.clock.cancel(this.handle);
    this.handle = null;
    this.emit();
  }

  toggle(): void {
    if (this.state.playing) this.pause();
    else this.play();
  }

  async seek(index: number): Promise<void> {
    const clamped = Math.max(0, Math.min(this.state.frameCount - 1, Math.round(index)));
    await this.apply(clamped);
  }

  async step(direction: 1 | -1): Promise<void> {
    await this.seek(this.state.index + direction * this.state.stride);
  }

  configure(settings: Partial<StepperSettings>): void {
    this.state = { ...this.state, ...settings };
    this.emit();
  }

  dispose(): void {
    this.pause();
    this.listeners.clear();
  }

  private schedule(): void {
    this.handle = this.clock.request((now) => this.tick(now));
  }

  private tick(now: number): void {
    if (!this.state.playing) return;
    if (due(now, this.lastShownAt, this.state.fps, this.busy)) {
      const { index, stop } = nextFrame(this.state.index, this.state.frameCount, this.state.stride, this.state.mode);
      this.lastShownAt = nextShownAt(now, this.lastShownAt, this.state.fps);
      void this.apply(index).then(() => {
        this.shownTimes.push(this.clock.now());
        const cutoff = this.clock.now() - 1000;
        this.shownTimes = this.shownTimes.filter((t) => t >= cutoff);
        this.state.achievedFps = this.shownTimes.length;
        if (stop) this.pause();
        else this.emit();
      });
    }
    if (this.state.playing) this.schedule();
  }

  private async apply(index: number): Promise<void> {
    this.busy = true;
    try {
      await this.show(index);
      this.state.index = index;
    } finally {
      this.busy = false;
    }
    this.emit();
  }

  private emit(): void {
    const snapshot = this.snapshot;
    for (const listener of this.listeners) listener(snapshot);
  }
}
