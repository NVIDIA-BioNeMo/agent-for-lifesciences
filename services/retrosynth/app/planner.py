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

"""AiZynthFinder behind a narrow interface.

Why the indirection: AiZynthFinder needs a policy network and one or more stock
files, together about a gigabyte, which cannot be vendored into the repository
and are not present in CI. Everything interesting about the response shape is
therefore kept in ``routes.py``, and this module is the thin, untested-in-CI
layer that drives the search itself.

Model files are resolved from a config file at ``AIZYNTH_CONFIG``. When it is
absent the service starts anyway and reports itself not ready, so a deployment
that has not downloaded the models fails at ``/ready`` with an actionable
message instead of at the first request with a traceback.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Optional

from . import routes

logger = logging.getLogger(__name__)

# Where the AiZynthFinder config lives inside the image. The Dockerfile does not
# create it: an operator mounts it, having run `download_public_data`.
DEFAULT_CONFIG_PATH = "/models/config.yml"

# Per-molecule search budget, in seconds. AiZynthFinder's own default is 100,
# which is far too long for a tool call that blocks the agent: a batch of eight
# would be thirteen minutes. Thirty seconds finds a route for the large majority
# of drug-like inputs, and the result says when the budget was the reason a
# search came back unsolved.
DEFAULT_TIME_LIMIT_S = 30.0

# Hard ceiling on what a caller may ask for per molecule, so one request cannot
# occupy the service indefinitely.
MAX_TIME_LIMIT_S = 120.0


# The scorer whose value is reported when several are configured. AiZynthFinder
# returns one dict per route keyed by scorer name, and "state score" is the one
# its own default configuration computes.
PRIMARY_SCORER = "state score"


def _reject_unparseable(smiles: str) -> None:
    """Fail an unreadable SMILES with a sentence a reader can act on.

    Without this the search dereferences RDKit's None and the caller is told
    ``'NoneType' object has no attribute 'GetNumAtoms'``, which travels all the
    way to the model as the explanation for why its molecule was skipped.
    Confirmed against the live service before this check existed.
    """
    try:
        from rdkit import Chem
    except ImportError:  # pragma: no cover - rdkit ships with aizynthfinder
        return
    if Chem.MolFromSmiles(smiles) is None:
        raise ValueError(f"not a valid SMILES: {smiles[:80]!r}")


class ModelUnavailableError(RuntimeError):
    """Raised when the policy or stock files are not installed."""


def _scalar_score(entry: Any) -> Optional[float]:
    """Reduce one route's score entry to a single number.

    ``RouteCollection.scores`` is a list of dicts keyed by scorer name --
    ``{"state score": 0.9976}`` with the default configuration, and more keys
    when extra scorers are configured. An earlier version of this module
    assumed a bare float and raised ``float() argument must be a string or a
    real number, not 'dict'`` on every single search, which no stubbed test
    could have caught; hence the explicit handling of each shape.

    Returns None rather than guessing when nothing numeric is present: the
    score only breaks ties in route selection, so losing it costs an ordering
    preference, not a result.
    """
    if isinstance(entry, (int, float)) and not isinstance(entry, bool):
        return float(entry)
    if isinstance(entry, dict):
        preferred = entry.get(PRIMARY_SCORER)
        if isinstance(preferred, (int, float)) and not isinstance(preferred, bool):
            return float(preferred)
        for value in entry.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
    return None


class RetrosynthesisPlanner:
    """Owns the AiZynthFinder instance and serializes access to it.

    AiZynthFinder is not thread-safe and holds a loaded policy network, so one
    instance is shared behind a lock rather than constructed per request. The
    service is deployed as a single uvicorn worker for the same reason.
    """

    def __init__(self, config_path: Optional[str] = None) -> None:
        self._config_path = config_path or os.environ.get(
            "AIZYNTH_CONFIG", DEFAULT_CONFIG_PATH
        )
        self._finder: Any = None
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None

    @property
    def config_path(self) -> str:
        return self._config_path

    def config_present(self) -> bool:
        """Whether the config file the search needs is on disk."""
        return bool(self._config_path) and os.path.isfile(self._config_path)

    def load_error(self) -> Optional[str]:
        return self._load_error

    def ready(self) -> bool:
        """Whether a search would run right now."""
        if self._finder is not None:
            return True
        if not self.config_present():
            return False
        try:
            self._ensure_loaded()
        except ModelUnavailableError:
            return False
        return self._finder is not None

    def _ensure_loaded(self) -> Any:
        """Construct the finder on first use, remembering any failure."""
        if self._finder is not None:
            return self._finder

        if not self.config_present():
            self._load_error = (
                f"No AiZynthFinder config at {self._config_path}. Download the "
                f"public models with `download_public_data <dir>` and mount the "
                f"directory, or set AIZYNTH_CONFIG to an existing config."
            )
            raise ModelUnavailableError(self._load_error)

        try:
            # Imported here, not at module scope: the service must start and
            # answer /health even in an image where the dependency is missing,
            # so that /ready can explain why rather than the process dying.
            from aizynthfinder.aizynthfinder import AiZynthFinder

            finder = AiZynthFinder(configfile=self._config_path)
            finder.stock.select(finder.stock.items)
            finder.expansion_policy.select(finder.expansion_policy.items)
            if getattr(finder, "filter_policy", None) and finder.filter_policy.items:
                finder.filter_policy.select(finder.filter_policy.items)
        except ModelUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            self._load_error = f"Could not load AiZynthFinder: {exc}"
            logger.exception("AiZynthFinder failed to load")
            raise ModelUnavailableError(self._load_error) from exc

        self._finder = finder
        self._load_error = None
        logger.info("AiZynthFinder loaded from %s", self._config_path)
        return finder

    def describe(self) -> dict[str, Any]:
        """What the service is configured with, for /config and /ready."""
        info: dict[str, Any] = {
            "config_path": self._config_path,
            "config_present": self.config_present(),
            "loaded": self._finder is not None,
            "default_time_limit_s": DEFAULT_TIME_LIMIT_S,
            "max_time_limit_s": MAX_TIME_LIMIT_S,
        }
        if self._load_error:
            info["error"] = self._load_error
        if self._finder is not None:
            try:
                info["stocks"] = list(self._finder.stock.selection or [])
                info["expansion_policies"] = list(
                    self._finder.expansion_policy.selection or []
                )
            except Exception:  # noqa: BLE001 - description must not fail
                logger.debug("Could not describe the loaded finder", exc_info=True)
        return info

    def plan(self, smiles: str, time_limit_s: Optional[float] = None) -> dict[str, Any]:
        """Search for routes to one molecule and summarize them.

        Raises:
            ModelUnavailableError: the models are not installed.
        """
        budget = self._clamp_time_limit(time_limit_s)
        _reject_unparseable(smiles)
        finder = self._ensure_loaded()

        with self._lock:
            started = time.perf_counter()
            finder.config.search.time_limit = budget
            finder.target_smiles = smiles
            finder.tree_search()
            finder.build_routes()
            elapsed = time.perf_counter() - started

            trees = list(getattr(finder.routes, "dicts", []) or [])
            scores = [
                _scalar_score(entry)
                for entry in (getattr(finder.routes, "scores", []) or [])
            ]
            # AiZynthFinder reports the stop reason on the search tree; absent
            # that, a search that used its whole budget is treated as exhausted.
            exhausted = bool(elapsed >= budget * 0.98)

        return routes.summarize_search(
            smiles=smiles,
            trees=trees,
            scores=scores,
            search_seconds=elapsed,
            exhausted=exhausted,
        )

    @staticmethod
    def _clamp_time_limit(requested: Optional[float]) -> float:
        """Keep a caller's budget inside what the service will spend."""
        if requested is None:
            return DEFAULT_TIME_LIMIT_S
        try:
            value = float(requested)
        except (TypeError, ValueError):
            return DEFAULT_TIME_LIMIT_S
        if value <= 0:
            return DEFAULT_TIME_LIMIT_S
        return min(value, MAX_TIME_LIMIT_S)


_planner: Optional[RetrosynthesisPlanner] = None


def get_planner() -> RetrosynthesisPlanner:
    """Process-wide planner, built on first use."""
    global _planner
    if _planner is None:
        _planner = RetrosynthesisPlanner()
    return _planner
