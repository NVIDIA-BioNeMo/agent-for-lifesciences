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

import test from 'node:test';
import assert from 'node:assert/strict';

import { DEFAULT_SETTINGS, FrameStepper, due, nextFrame, nextShownAt, type StepperClock } from '../src/lib/molstar/stepper';

/** A clock the test advances by hand: each ``tick(ms)`` runs the pending frame callback. */
class FakeClock implements StepperClock {
  time = 0;
  private pending: ((now: number) => void) | null = null;
  now() {
    return this.time;
  }
  request(callback: (now: number) => void) {
    this.pending = callback;
    return 1;
  }
  cancel() {
    this.pending = null;
  }
  async tick(ms: number) {
    this.time += ms;
    const callback = this.pending;
    this.pending = null;
    callback?.(this.time);
    await new Promise((resolve) => setImmediate(resolve));
  }
}

test('frames advance by the stride, then loop or stop at the end', () => {
  assert.deepEqual(nextFrame(0, 10, 1, 'loop'), { index: 1, stop: false });
  assert.deepEqual(nextFrame(0, 10, 5, 'loop'), { index: 5, stop: false });
  assert.deepEqual(nextFrame(8, 10, 5, 'loop'), { index: 0, stop: false });
  assert.deepEqual(nextFrame(8, 10, 5, 'once'), { index: 9, stop: true });
  assert.deepEqual(nextFrame(0, 1, 1, 'loop'), { index: 0, stop: true });
});

test('a frame is due once per 1/fps, and never while the last one is still drawing', () => {
  assert.equal(due(100, 66, 30, false), true);
  assert.equal(due(100, 80, 30, false), false);
  assert.equal(due(1000, 0, 30, true), false);
  // A tick a fraction of a millisecond early still counts.
  assert.equal(due(33.1, 0, 30, false), true);
});

test('frames are counted on the fps grid, and the grid restarts after a stall', () => {
  assert.equal(nextShownAt(33.1, 0, 30), 1000 / 30);
  assert.equal(nextShownAt(500, 0, 30), 500);
});

for (const fps of [30, 60]) {
  test(`jittered 60 Hz ticks play ${fps} fps at ${fps} fps, not a tick-rounded rate`, async () => {
    const clock = new FakeClock();
    let shown = 0;
    const stepper = new FrameStepper(10000, async () => void (shown += 1), { ...DEFAULT_SETTINGS, fps }, clock);

    stepper.play();
    for (let i = 0; i < 120; i++) await clock.tick(1000 / 60 + (i % 2 ? 0.4 : -0.4));

    assert.ok(Math.abs(shown / 2 - fps) <= 1, `${fps} fps showed ${shown / 2} per second`);
    stepper.dispose();
  });
}

test('the stepper plays at the requested rate and reports what it achieved', async () => {
  const clock = new FakeClock();
  const shown: number[] = [];
  const stepper = new FrameStepper(1000, async (i) => void shown.push(i), { ...DEFAULT_SETTINGS, fps: 10 }, clock);

  stepper.play();
  for (let i = 0; i < 60; i++) await clock.tick(1000 / 60);

  // One second at 60 Hz ticks, 10 fps requested: about ten frames, not sixty.
  assert.ok(shown.length >= 9 && shown.length <= 11, `showed ${shown.length}`);
  assert.deepEqual(shown.slice(0, 3), [1, 2, 3]);
  assert.ok(stepper.snapshot.achievedFps >= 9 && stepper.snapshot.achievedFps <= 11);
});

test('a slow frame is skipped past, not queued behind', async () => {
  const clock = new FakeClock();
  let release: () => void = () => {};
  let calls = 0;
  const stepper = new FrameStepper(
    100,
    () => {
      calls += 1;
      return new Promise<void>((resolve) => (release = resolve));
    },
    { ...DEFAULT_SETTINGS, fps: 60 },
    clock,
  );

  stepper.play();
  for (let i = 0; i < 30; i++) await clock.tick(20);
  assert.equal(calls, 1);

  release();
  await clock.tick(20);
  await clock.tick(20);
  assert.equal(calls, 2);
  assert.equal(stepper.snapshot.index, 1);
});

test('once stops on the last frame; play again starts over', async () => {
  const clock = new FakeClock();
  const stepper = new FrameStepper(5, async () => {}, { fps: 60, stride: 2, mode: 'once' }, clock);

  stepper.play();
  for (let i = 0; i < 20; i++) await clock.tick(20);
  assert.equal(stepper.snapshot.playing, false);
  assert.equal(stepper.snapshot.index, 4);

  stepper.play();
  assert.equal(stepper.snapshot.index, 0);
  assert.equal(stepper.snapshot.playing, true);
  stepper.dispose();
});

test('seek and step clamp to the trajectory, and step moves by the stride', async () => {
  const shown: number[] = [];
  const stepper = new FrameStepper(50, async (i) => void shown.push(i), { fps: 30, stride: 10, mode: 'loop' }, new FakeClock());

  await stepper.seek(80);
  assert.equal(stepper.snapshot.index, 49);
  await stepper.step(-1);
  assert.equal(stepper.snapshot.index, 39);
  await stepper.seek(-3);
  await stepper.step(-1);
  assert.equal(stepper.snapshot.index, 0);
  assert.deepEqual(shown, [49, 39, 0, 0]);
});

test('listeners hear every change, and pause stops the clock', async () => {
  const clock = new FakeClock();
  const stepper = new FrameStepper(10, async () => {}, DEFAULT_SETTINGS, clock);
  const states: boolean[] = [];
  stepper.subscribe((s) => states.push(s.playing));

  stepper.play();
  stepper.configure({ fps: 5 });
  stepper.pause();
  await clock.tick(1000);

  assert.equal(stepper.snapshot.fps, 5);
  assert.equal(stepper.snapshot.index, 0);
  assert.deepEqual(states, [false, true, true, false]);
});
