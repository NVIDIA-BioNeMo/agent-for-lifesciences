# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in deployment defaults for the Compose-managed local NIMs.

Discovery runs independently of sessions. Session reads merge these defaults
with manual registrations, so a slow model never blocks app/session startup.
Only the fixed Compose service names below can be automatically trusted.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import logging
import os
import json
from pathlib import Path
import time

from .adapters import get_adapter
from .client import NIMClient, NIMInfo

logger = logging.getLogger(__name__)
LOCAL_NIMS = {
    'rfd4': ('RFD4-Proteina', 'http://rfd4-proteina:8000', 'BakerLab/rfd4-proteina'),
    'boltz2': ('Boltz-2', 'http://boltz2:8000', 'boltz2'),
    'openfold3': ('OpenFold3', 'http://openfold3:8000', 'openfold3'),
    'msa-search': ('MSA Search', 'http://msa-search:8000', 'colabfold/msa-search'),
}


# Only fixed phases are displayed: the host reporter never exposes raw logs.
_STATUS_MESSAGES = {
    "waiting": "Starting — waiting for container",
    "starting": "Starting container…",
    "model": "Preparing or downloading model files…",
    "download": "Downloading model files…",
    "loading": "Loading model and starting server…",
    "health": "Waiting for the NIM to report ready…",
    "unhealthy": "Health check failed; still waiting for readiness",
    "failed": "Startup failed — check container logs",
    "timeout": "Startup timed out — check container logs",
}


def selected_local_nims() -> dict:
    """Deployment-selected services, in the same order as the Compose flags."""
    flags = os.getenv("AEVOM_SELECTED_LOCAL_NIMS", "").split(",")
    return {key: config for (key, config), flag in zip(LOCAL_NIMS.items(), flags) if flag == "1"}


def selected_local_tools() -> set[str]:
    """Built-in tools backed by deployment-selected local NIMs."""
    tools = set()
    for _, _, model in selected_local_nims().values():
        adapter = get_adapter(model)
        if adapter:
            tools.update(name for name, _ in adapter.serves_builtin_tools)
    return tools


def _startup_status(server_id: str) -> str:
    directory = os.getenv("AEVOM_NIM_STATUS_DIR", "")
    if not directory:
        return "Starting — waiting for service"
    try:
        record = json.loads((Path(directory) / (server_id.removeprefix("local-") + ".json")).read_text())
        age = time.time() - float(record["updated"])
        if -30 <= age <= 6 * 60 * 60:
            return _STATUS_MESSAGES.get(record["phase"], "Starting — waiting for service")
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return "Starting — waiting for service"


class LocalNIMConnections:
    def __init__(self):
        self.servers = {}
        self._tasks: list[asyncio.Task] = []

    def start(self):
        from .session_store import NIMServerConfig

        if self._tasks:
            return
        for key, (name, url, model) in selected_local_nims().items():
            server_id = 'local-' + key
            # The configured model supplies the built-in route while warming
            # up. Calls remain local rather than silently using the hosted API.
            self.servers[server_id] = NIMServerConfig(
                id=server_id, name=name, url=url,
                info=NIMInfo(model_id=model, ready=False), confirmed=True,
                auto_connected=True, connection_status='Waiting for service',
            )
            self._tasks.append(asyncio.create_task(self._watch(server_id, model)))

    async def refresh(self, server_id, expected_model):
        config = self.servers[server_id]
        try:
            info = await NIMClient(config.url, timeout=3.0, strict_health=True).probe()
            adapter = get_adapter(info.model_id)
            if adapter is None or adapter != get_adapter(expected_model):
                raise ValueError('Configured service reported an unexpected model')
            status = 'Connected automatically' if info.ready else _startup_status(server_id)
        except Exception:
            # Preserve verified metadata across an outage but mark it unready.
            # Do not expose exception text (which may contain response data).
            info = replace(config.info, ready=False)
            status = _startup_status(server_id)
        self.servers[server_id] = replace(config, info=info, connection_status=status)

    async def _watch(self, server_id, expected_model):
        while True:
            await self.refresh(server_id, expected_model)
            await asyncio.sleep(15)

    async def stop(self):
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        self.servers.clear()


local_nims = LocalNIMConnections()
