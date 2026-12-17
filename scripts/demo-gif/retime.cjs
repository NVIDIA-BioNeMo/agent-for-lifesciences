// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/*
 * Map a recording from record.cjs onto a fixed-rate timeline and link the
 * chosen frames into DIR/seq as 0000.png, 0001.png, ... for ffmpeg.
 *
 *   node retime.cjs DIR [--fps 10] [--type-speed 4.5] [--run 1.4] [--viewer 1.4,6]
 *                       [--motion-speed 1] [--pause 0.5] [--hold 1.5]
 *
 * For each turn, typing plays sped up by --type-speed, then the agent working
 * until a new structure appears (--run) and the structure being loaded and
 * annotated (--viewer) each get a fixed number of seconds; give one value for
 * every turn or a comma-separated value per turn. The mouse drag after each
 * answer plays at --motion-speed, turns are separated by a --pause, and the
 * GIF ends with a --hold on the final state.
 */

const fs = require("node:fs");
const path = require("node:path");

function parseArgs(argv) {
  const args = {
    dir: null,
    fps: 10,
    typeSpeed: 4.5,
    run: [1.4],
    viewer: [1.4, 6],
    motionSpeed: 1,
    pause: 0.5,
    hold: 1.5,
  };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    if (flag.startsWith("--")) {
      const key = flag.slice(2).replace(/-(\w)/g, (_, c) => c.toUpperCase());
      if (!(key in args) || key === "dir") throw new Error(`Unknown argument: ${flag}`);
      const value = argv[++i];
      args[key] = Array.isArray(args[key]) ? value.split(",").map(Number) : Number(value);
    } else {
      args.dir = flag;
    }
  }
  if (!args.dir) throw new Error("Recording directory is required");
  return args;
}

/** The last frame painted at or before time t: the one on screen at t. */
function frameAt(frames, t) {
  let lo = 0;
  let hi = frames.length - 1;
  if (t <= frames[0].t) return frames[0];
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (frames[mid].t <= t) lo = mid;
    else hi = mid - 1;
  }
  return frames[lo];
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const manifest = JSON.parse(fs.readFileSync(path.join(args.dir, "manifest.json"), "utf8"));
  const { frames, markers: m } = manifest;
  if (!m.end) throw new Error("The recording has no 'end' marker; the run did not finish");

  const perTurn = (values, i) => values[Math.min(i, values.length - 1)];
  const segments = [];
  m.turns.forEach((turn, i) => {
    if (i > 0) segments.push({ name: "pause", from: turn.typeStart, to: turn.typeStart, seconds: args.pause });
    const typing = turn.send + 0.3 - (turn.typeStart - 0.3);
    const motion = turn.motionEnd + 0.2 - (turn.motionStart - 0.2);
    // Without a structure marker the agent never showed one; split the run evenly.
    const structure = turn.structure ?? (turn.send + turn.done) / 2;
    segments.push(
      { name: `type${i + 1}`, from: turn.typeStart - 0.3, to: turn.send + 0.3, seconds: typing / args.typeSpeed },
      { name: `run${i + 1}`, from: turn.send + 0.3, to: structure, seconds: perTurn(args.run, i) },
      { name: `viewer${i + 1}`, from: structure, to: turn.settled, seconds: perTurn(args.viewer, i) },
      {
        name: `motion${i + 1}`,
        from: turn.motionStart - 0.2,
        to: turn.motionEnd + 0.2,
        seconds: motion / args.motionSpeed,
      },
    );
  });
  segments.push({ name: "hold", from: m.end, to: m.end, seconds: args.hold });

  const seqDir = path.join(args.dir, "seq");
  fs.rmSync(seqDir, { recursive: true, force: true });
  fs.mkdirSync(seqDir);

  let n = 0;
  for (const seg of segments) {
    const count = Math.round(seg.seconds * args.fps);
    for (let i = 0; i < count; i++) {
      const t = seg.from + ((seg.to - seg.from) * i) / Math.max(count - 1, 1);
      const frame = frameAt(frames, t);
      fs.linkSync(path.join(args.dir, "frames", frame.file), path.join(seqDir, `${String(n++).padStart(4, "0")}.png`));
    }
    const speed = seg.to > seg.from ? ((seg.to - seg.from) / seg.seconds).toFixed(1) : "-";
    console.log(`${seg.name.padEnd(8)} ${(seg.to - seg.from).toFixed(1).padStart(6)} s -> ${seg.seconds.toFixed(1)} s (${speed}x)`);
  }
  console.log(`${n} frames, ${(n / args.fps).toFixed(1)} s at ${args.fps} fps`);
}

main();
