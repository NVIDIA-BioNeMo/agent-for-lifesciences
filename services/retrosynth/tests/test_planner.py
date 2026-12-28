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

"""Tests for the planner's behaviour without models installed.

The search itself is not tested here -- it needs the ~1 GB download, which CI
does not have. What is tested is the path a deployment without that download
actually takes, because that is the common case and the one where a bad error
message costs somebody an afternoon.
"""

import pytest

from app.planner import (
    DEFAULT_TIME_LIMIT_S,
    MAX_TIME_LIMIT_S,
    ModelUnavailableError,
    RetrosynthesisPlanner,
    _scalar_score,
)


class TestScalarScore:
    """The shape AiZynthFinder actually returns.

    Pinned by a live run against aizynthfinder 4.4.1, not by reading the docs:
    ``RouteCollection.scores`` is a list of dicts keyed by scorer name. This
    module previously assumed a bare float and raised "float() argument must
    be a string or a real number, not 'dict'" on every search -- a failure no
    stubbed test could see, because the stub produced the shape the code
    expected rather than the shape the library returns.
    """

    def test_the_real_shape_from_aizynthfinder_4_4_1(self):
        assert _scalar_score({"state score": 0.9976287063411217}) == pytest.approx(
            0.9976287063411217
        )

    def test_a_bare_float_still_works(self):
        # Kept tolerant: the shape differed once already.
        assert _scalar_score(0.5) == 0.5

    def test_extra_scorers_do_not_change_which_one_is_reported(self):
        entry = {"number of reactions": 3, "state score": 0.75}
        assert _scalar_score(entry) == 0.75

    def test_falls_back_to_any_number_when_the_primary_scorer_is_absent(self):
        assert _scalar_score({"number of reactions": 3}) == 3.0

    def test_unscorable_entries_give_none_rather_than_raising(self):
        # The score only breaks ties, so losing it must not lose the route.
        assert _scalar_score({}) is None
        assert _scalar_score(None) is None
        assert _scalar_score({"label": "best"}) is None

    def test_booleans_are_not_scores(self):
        assert _scalar_score(True) is None
        assert _scalar_score({"state score": True}) is None


class TestMissingModels:
    def test_absent_config_is_not_ready(self, tmp_path):
        planner = RetrosynthesisPlanner(config_path=str(tmp_path / "nope.yml"))
        assert planner.config_present() is False
        assert planner.ready() is False

    def test_plan_without_models_raises_with_the_fix_in_the_message(self, tmp_path):
        planner = RetrosynthesisPlanner(config_path=str(tmp_path / "nope.yml"))
        with pytest.raises(ModelUnavailableError) as excinfo:
            planner.plan("CCO")
        message = str(excinfo.value)
        # The message has to carry the remedy: this is what an operator sees
        # when the optional mount was forgotten.
        assert "download_public_data" in message
        assert str(tmp_path / "nope.yml") in message

    def test_describe_reports_the_missing_config(self, tmp_path):
        planner = RetrosynthesisPlanner(config_path=str(tmp_path / "nope.yml"))
        info = planner.describe()
        assert info["config_present"] is False
        assert info["loaded"] is False
        assert info["default_time_limit_s"] == DEFAULT_TIME_LIMIT_S

    def test_ready_does_not_raise_when_loading_fails(self, tmp_path):
        # /ready calls this on every healthcheck; an exception there would turn
        # a missing optional mount into a crash loop.
        planner = RetrosynthesisPlanner(config_path=str(tmp_path / "nope.yml"))
        assert planner.ready() is False
        assert planner.ready() is False


class TestSmilesValidation:
    """An unreadable SMILES must explain itself.

    The live service, before this check, answered with RDKit's
    ``'NoneType' object has no attribute 'GetNumAtoms'`` -- which is what the
    model would have been told about its own molecule.
    """

    def test_unparseable_smiles_says_so(self, tmp_path):
        planner = RetrosynthesisPlanner(config_path=str(tmp_path / "nope.yml"))
        with pytest.raises(ValueError, match="not a valid SMILES"):
            planner.plan("not_a_smiles")

    def test_validation_happens_before_the_models_are_needed(self, tmp_path):
        # The config is missing here, so reaching the model load would raise
        # ModelUnavailableError instead -- the ValueError proves the order.
        planner = RetrosynthesisPlanner(config_path=str(tmp_path / "nope.yml"))
        with pytest.raises(ValueError):
            planner.plan("((((")

    def test_a_valid_smiles_gets_past_validation(self, tmp_path):
        # ...and then fails on the missing models, which is the next gate.
        planner = RetrosynthesisPlanner(config_path=str(tmp_path / "nope.yml"))
        with pytest.raises(ModelUnavailableError):
            planner.plan("CCO")


class TestTimeLimitClamping:
    def test_default_when_unset(self):
        assert RetrosynthesisPlanner._clamp_time_limit(None) == DEFAULT_TIME_LIMIT_S

    def test_caller_budget_is_honoured_below_the_ceiling(self):
        assert RetrosynthesisPlanner._clamp_time_limit(10) == 10.0

    def test_over_the_ceiling_is_clamped(self):
        # One caller must not be able to occupy the single search worker for
        # an unbounded time.
        assert RetrosynthesisPlanner._clamp_time_limit(10_000) == MAX_TIME_LIMIT_S

    @pytest.mark.parametrize("bad", [0, -5, "abc", object()])
    def test_nonsense_budgets_fall_back_to_the_default(self, bad):
        assert RetrosynthesisPlanner._clamp_time_limit(bad) == DEFAULT_TIME_LIMIT_S
