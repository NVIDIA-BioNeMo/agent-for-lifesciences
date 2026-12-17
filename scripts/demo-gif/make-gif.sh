#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#
# Record the README demo GIF from a running stack (make up or make dev).
#
#   scripts/demo-gif/make-gif.sh record [TAKE]   # drive the UI, save frames
#   scripts/demo-gif/make-gif.sh encode [TAKE]   # retime and encode the GIF
#   scripts/demo-gif/make-gif.sh                 # both
#
# Each take lands in scripts/demo-gif/out/TAKE. The model's answer differs
# from run to run, so record a few takes and encode the best one. Encoding
# writes docs/images/aevom-demo.gif. Settings are environment variables:
#
#   AEVOM_URL      UI address                    (http://localhost:5180)
#   MODEL          model id from /api/models          (the stack's default)
#   CIRCLE_RADIUS  radius of the circular drag after each answer, CSS px (20)
#   CIRCLE_SECONDS time the mouse takes to go round that circle once      (2)
#   GIF_WIDTH      GIF width; frames are 1280x800  (800, the narrowest
#                  at which the chat text stays readable)
#   GIF_FPS        frame rate                    (10)
#   GIF_LOSSY      gifsicle --lossy level        (0; streaks appear by 30)
#   RETIME_ARGS    extra flags for retime.cjs, e.g. "--viewer 1.4,3 --hold 1"
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Docker may run on a host that sees the checkout at a different path (the
# devcontainer uses docker-outside-of-docker), so mount the host's path.
HOST_ROOT="${HOST_PROJECT_PATH:-$REPO_ROOT}"
IMAGE=aevom-demo-gif

ACTION="${1:-all}"
TAKE="${2:-take}"
AEVOM_URL="${AEVOM_URL:-http://localhost:5180}"
MODEL="${MODEL:-}"
CIRCLE_RADIUS="${CIRCLE_RADIUS:-20}"
CIRCLE_SECONDS="${CIRCLE_SECONDS:-2}"
GIF_WIDTH="${GIF_WIDTH:-800}"
GIF_FPS="${GIF_FPS:-10}"
GIF_LOSSY="${GIF_LOSSY:-0}"
RETIME_ARGS="${RETIME_ARGS:-}"
OUTPUT=docs/images/aevom-demo.gif

run() {
    docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -v "$HOST_ROOT:/repo" -w /repo "$IMAGE" "$@"
}

build() {
    docker build -q -t "$IMAGE" "$REPO_ROOT/scripts/demo-gif" >/dev/null
}

record() {
    run node scripts/demo-gif/record.cjs --url "$AEVOM_URL" --model "$MODEL" \
        --width 1280 --height 800 --circle-radius "$CIRCLE_RADIUS" --circle-seconds "$CIRCLE_SECONDS" \
        --out "scripts/demo-gif/out/$TAKE"
}

encode() {
    local dir="scripts/demo-gif/out/$TAKE"
    # shellcheck disable=SC2086
    run node scripts/demo-gif/retime.cjs "$dir" --fps "$GIF_FPS" $RETIME_ARGS
    mkdir -p "$REPO_ROOT/docs/images"
    run sh -c "
        ffmpeg -loglevel error -y -framerate $GIF_FPS -i $dir/seq/%04d.png \
            -vf 'scale=$GIF_WIDTH:-2:flags=area,split[a][b];[a]palettegen=stats_mode=full:max_colors=256[p];[b][p]paletteuse=dither=none:diff_mode=rectangle' \
            -loop 0 $dir/raw.gif &&
        gifsicle -O3 --lossy=$GIF_LOSSY $dir/raw.gif -o $OUTPUT"
    echo "Wrote $OUTPUT ($(du -h "$REPO_ROOT/$OUTPUT" | cut -f1))"
}

build
case "$ACTION" in
    record) record ;;
    encode) encode ;;
    all) record && encode ;;
    *) echo "Usage: $0 [record|encode|all] [TAKE]" >&2; exit 2 ;;
esac
