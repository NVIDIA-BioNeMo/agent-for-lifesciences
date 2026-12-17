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
 * Drive the Aevom UI through two prompts, nudging the structure with a small
 * circular mouse drag after each answer, and save every frame Chromium paints
 * with timestamps and phase markers for retime.cjs.
 *
 *   node record.cjs --out DIR [--url URL] [--width 1280] [--height 800]
 *                   [--model ID] [--circle-radius 20] [--circle-seconds 2] [--probe]
 *
 * --model picks an id from /api/models; without it the stack's default runs.
 * --circle-radius is the drag circle's radius in CSS pixels and
 * --circle-seconds how long the mouse takes to go round it once.
 *
 * The width must stay above 1024, where the app switches to its stacked
 * tablet layout. Frames are saved at full size and scaled down when encoding:
 * Chromium's own fractional deviceScaleFactor rendering collapses word spacing.
 *
 * --probe types the first prompt, takes one screenshot and exits without
 * sending, which is enough to judge whether text is readable at a given size.
 */

const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

// The first suggestion in frontend/src/components/Chat.tsx and a follow-up,
// typed rather than clicked so the GIF shows the prompts being written.
const PROMPTS = [
  "Analyze the crystal structure of Gefitinib-resistant double mutant Epidermal Growth Factor " +
    "Receptor kinase domain. Based on your analysis of the structure, identify key stabilizing " +
    "interactions, show me the key residues involved, and explain the basis of your conclusions.",
  "I want to understand the GLP-1 receptor complex. Find a structure of the complete " +
    "transmembrane complex and go chain by chain, selecting each, and telling me what each is.",
];

const TYPE_DELAY_MS = 25;
const RUN_TIMEOUT_MS = 20 * 60 * 1000;
const SETTLE_MS = 4000;
const HOLD_MS = 2000;

function parseArgs(argv) {
  const args = {
    url: "http://localhost:5180",
    width: 1280,
    height: 800,
    model: null,
    circleRadius: 20,
    circleSeconds: 2,
    probe: false,
    out: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    if (flag === "--probe") args.probe = true;
    else if (flag === "--url") args.url = argv[++i];
    else if (flag === "--out") args.out = argv[++i];
    else if (flag === "--width") args.width = Number(argv[++i]);
    else if (flag === "--height") args.height = Number(argv[++i]);
    else if (flag === "--model") args.model = argv[++i] || null;
    else if (flag === "--circle-radius") args.circleRadius = Number(argv[++i]);
    else if (flag === "--circle-seconds") args.circleSeconds = Number(argv[++i]);
    else throw new Error(`Unknown argument: ${flag}`);
  }
  if (!args.out) throw new Error("--out is required");
  return args;
}

const now = () => Date.now() / 1000;

/** Drag the chat/viewer divider as far right as the chat panel's max size allows. */
async function widenChat(page) {
  const box = await page.locator(".panel-separator").boundingBox();
  const y = box.y + box.height / 2;
  await page.mouse.move(box.x + box.width / 2, y);
  await page.mouse.down();
  await page.mouse.move(page.viewportSize().width - 1, y, { steps: 20 });
  await page.mouse.up();
  await page.mouse.move(page.viewportSize().width / 2, 10);
}

/** Type a prompt, send it and wait for the answer; returns the turn's markers. */
async function runTurn(page, prompt) {
  const turn = {};
  const label = page.locator(".viewer-info .smiles-display");
  const labelBefore = (await label.count()) ? await label.textContent() : null;

  await page.locator(".chat-input-editor").click();
  turn.typeStart = now();
  await page.keyboard.type(prompt, { delay: TYPE_DELAY_MS });
  await page.waitForTimeout(500);

  turn.send = now();
  await page.keyboard.press("Enter");
  await page.locator(".stop-btn").waitFor({ state: "visible", timeout: 30000 });

  page
    .waitForFunction(
      (before) => {
        const el = document.querySelector(".viewer-info .smiles-display");
        return el && el.textContent !== before;
      },
      labelBefore,
      { timeout: RUN_TIMEOUT_MS, polling: 200 },
    )
    .then(() => (turn.structure = now()))
    .catch(() => {});

  await page.locator(".stop-btn").waitFor({ state: "detached", timeout: RUN_TIMEOUT_MS });
  turn.done = now();
  console.log(`Turn finished in ${(turn.done - turn.send).toFixed(0)} s`);
  await page.waitForTimeout(SETTLE_MS);
  turn.settled = now();
  return turn;
}

/**
 * Drag the mouse once round a small circle centred on the Mol* canvas, which
 * wobbles the structure to show its depth. The pace eases in and out so the
 * trackball has no momentum left to spin on after the release, and the mouse
 * then leaves the canvas so no hover highlight lingers.
 */
async function circleDrag(page, radius, seconds) {
  const box = await page.locator(".viewer-panel canvas").first().boundingBox();
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  const durationMs = seconds * 1000;
  const steps = Math.round(durationMs / 16);
  const at = (angle) => [cx + radius * Math.cos(angle), cy + radius * Math.sin(angle)];

  await page.mouse.move(...at(0));
  await page.mouse.down();
  const start = Date.now();
  for (let i = 1; i <= steps; i++) {
    const ease = (1 - Math.cos((Math.PI * i) / steps)) / 2;
    await page.mouse.move(...at(2 * Math.PI * ease));
    const wait = start + (durationMs * i) / steps - Date.now();
    if (wait > 0) await page.waitForTimeout(wait);
  }
  await page.mouse.up();
  await page.mouse.move(cx, box.y - 5);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const framesDir = path.join(args.out, "frames");
  fs.rmSync(args.out, { recursive: true, force: true });
  fs.mkdirSync(framesDir, { recursive: true });

  // Headless Chromium has no GPU here; Mol* needs WebGL, which SwiftShader provides.
  const browser = await chromium.launch({
    args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
  });
  const context = await browser.newContext({
    viewport: { width: args.width, height: args.height },
    deviceScaleFactor: 1,
  });
  const page = await context.newPage();
  page.on("console", (msg) => {
    if (msg.type() === "error") console.error(`[page] ${msg.text()}`);
  });

  await page.goto(args.url, { waitUntil: "networkidle" });
  await page.locator("select.model-selector option:not([value=''])").first().waitFor({ state: "attached" });
  await page.locator(".welcome-message").waitFor();
  if (args.model) await page.selectOption("select.model-selector", args.model);
  await widenChat(page);

  if (args.probe) {
    await page.locator(".chat-input-editor").click();
    await page.keyboard.type(PROMPTS[0]);
    await page.screenshot({ path: path.join(args.out, "probe-typed.png") });
    await browser.close();
    return;
  }

  const frames = [];
  const markers = { turns: [] };
  const cdp = await context.newCDPSession(page);
  let pending = Promise.resolve();
  cdp.on("Page.screencastFrame", ({ data, metadata, sessionId }) => {
    const file = `${String(frames.length).padStart(5, "0")}.png`;
    frames.push({ file, t: metadata.timestamp ?? now() });
    pending = pending.then(() => fs.promises.writeFile(path.join(framesDir, file), Buffer.from(data, "base64")));
    cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
  });
  await cdp.send("Page.startScreencast", { format: "png", everyNthFrame: 1 });
  await page.waitForTimeout(1000);

  for (const prompt of PROMPTS) {
    const turn = await runTurn(page, prompt);
    turn.motionStart = now();
    await circleDrag(page, args.circleRadius, args.circleSeconds);
    turn.motionEnd = now();
    await page.waitForTimeout(500);
    markers.turns.push(turn);
  }
  await page.waitForTimeout(HOLD_MS);
  markers.end = now();

  await cdp.send("Page.stopScreencast");
  await page.screenshot({ path: path.join(args.out, "final.png") });
  await pending;
  await browser.close();

  fs.writeFileSync(
    path.join(args.out, "manifest.json"),
    JSON.stringify({ width: args.width, height: args.height, markers, frames }, null, 2),
  );
  console.log(`Saved ${frames.length} frames to ${framesDir}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
