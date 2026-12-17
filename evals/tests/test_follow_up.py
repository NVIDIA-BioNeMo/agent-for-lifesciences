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

"""Follow-up turns after background jobs, which is how an MD task gets past submission."""

from __future__ import annotations

import argparse

from aevom_eval.driver import run_task
from aevom_eval.driver.trajectory import Trajectory


def _job(job_id, status):
    return {"id": job_id, "status": status}


def test_a_synchronous_task_gets_no_follow_up():
    assert not run_task.should_follow_up(set(), [])


def test_nothing_is_said_while_a_job_is_still_running():
    jobs = [_job("a", "completed"), _job("b", "running")]
    assert not run_task.should_follow_up(set(), jobs)


def test_a_job_finished_during_the_turn_earns_a_follow_up_once():
    jobs = [_job("a", "completed")]
    assert run_task.should_follow_up(set(), jobs)
    assert not run_task.should_follow_up({"a"}, jobs), "the same finished job twice"


class FakeClient:
    """Each turn of md work submits a job that is finished by the next poll."""

    def __init__(self, turns_with_jobs: int):
        self.turns_with_jobs = turns_with_jobs
        self.messages: list[str] = []
        self.jobs_list: list[dict] = []

    def chat(self, message, session_id, **_):
        self.messages.append(message)
        if len(self.messages) <= self.turns_with_jobs:
            self.jobs_list.append(_job(str(len(self.messages)), "completed"))
        yield {"content": f"turn {len(self.messages)}"}

    def jobs(self, session_id):
        return list(self.jobs_list)


class FakeBridge:
    def __init__(self):
        self.events: list = []

    def note_tool_event(self, *_):
        pass


def _args(**overrides):
    defaults = {"model": None, "max_tokens": 10, "temperature": None, "turn_timeout": 5.0,
                "max_follow_ups": 4, "job_wait_timeout": 5.0}
    return argparse.Namespace(**{**defaults, **overrides})


def _drive(client, **overrides) -> Trajectory:
    trajectory = Trajectory(instruction="x", session_id="s", model_id=None)
    args = _args(**overrides)
    run_task._turn(client, FakeBridge(), trajectory, "go", "s", args)
    run_task._follow_up(client, FakeBridge(), trajectory, "s", args)
    return trajectory


def test_the_driver_follows_each_finished_job_until_the_model_stops_starting_them():
    client = FakeClient(turns_with_jobs=2)
    trajectory = _drive(client)
    assert client.messages == ["go", run_task.FOLLOW_UP, run_task.FOLLOW_UP]
    assert trajectory.follow_ups == 2
    assert trajectory.final_content == "turn 3", "the answer is the last turn, not every turn"


def test_follow_ups_are_capped():
    client = FakeClient(turns_with_jobs=10)
    trajectory = _drive(client, max_follow_ups=1)
    assert trajectory.follow_ups == 1


def test_usage_is_summed_over_turns():
    trajectory = Trajectory(instruction="x", session_id="s", model_id=None)
    trajectory.record({"usage": {"input_tokens": 10, "output_tokens": 2}})
    trajectory.start_turn()
    trajectory.record({"usage": {"input_tokens": 5, "output_tokens": 1}})
    assert trajectory.usage == {"input_tokens": 15, "output_tokens": 3}
