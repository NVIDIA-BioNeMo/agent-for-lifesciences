# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deployment defaults are opt-in, non-blocking and scoped by session removal."""
import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from api.nim.autoconnect import LocalNIMConnections, local_nims
from api.nim.client import NIMInfo
from api.nim.overrides import clear_session, get_endpoint_override
from api.nim.session_store import NIMServerConfig, NIMSessionStore


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv('AEVOM_SELECTED_LOCAL_NIMS', '1,1,1')


@pytest.mark.asyncio
async def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv('AEVOM_SELECTED_LOCAL_NIMS', raising=False)
    manager = LocalNIMConnections()
    with patch('api.nim.autoconnect.NIMClient') as client:
        manager.start()
        await asyncio.sleep(0)
        assert not manager.servers
        client.assert_not_called()
    await manager.stop()


@pytest.mark.asyncio
async def test_only_selected_known_services_start_without_waiting(enabled, monkeypatch):
    monkeypatch.setenv('AEVOM_SELECTED_LOCAL_NIMS', '0,1,0')
    manager = LocalNIMConnections()
    block = asyncio.Event()
    with patch.object(manager, '_watch', side_effect=lambda *args: block.wait()):
        manager.start()
        manager.start()  # no duplicate workers
        assert list(manager.servers) == ['local-boltz2']
        assert len(manager._tasks) == 1
        assert not manager.servers['local-boltz2'].info.ready
        await manager.stop()
        assert not manager.servers and not manager._tasks


@pytest.mark.asyncio
async def test_msa_selection_installs_session_override(monkeypatch, store):
    monkeypatch.setenv('AEVOM_SELECTED_LOCAL_NIMS', '0,0,0,1')
    manager = LocalNIMConnections()
    block = asyncio.Event()
    with patch.object(manager, '_watch', side_effect=lambda *args: block.wait()):
        manager.start()
        monkeypatch.setattr(local_nims, 'servers', manager.servers)
        await store.get_servers('s1')
        override = get_endpoint_override('s1', 'msa_search')
        assert override.url == 'http://msa-search:8000/biology/colabfold/msa-search/predict'
        await manager.stop()


@pytest.mark.asyncio
async def test_direct_msa_call_refreshes_and_respects_readiness(monkeypatch, store):
    from api.tools.base import NvidiaApiTool, ToolResult
    from api.tools.registry import ToolRegistry
    class Search(NvidiaApiTool):
        name = 'msa_search'
        api_endpoint = 'https://hosted.invalid/predict'
        def get_schema(self): return {'type': 'function', 'function': {'name': self.name, 'parameters': {'type': 'object'}}}
        async def execute(self, arguments): return ToolResult.text(self._resolve_endpoint()[0])
    local_nims.servers['local-msa-search'] = NIMServerConfig(
        'local-msa-search', 'MSA Search', 'http://msa-search:8000',
        info=NIMInfo('colabfold/msa-search', ready=False), confirmed=True, auto_connected=True)
    monkeypatch.setattr('api.nim.get_nim_session_store', lambda: store)
    registry = ToolRegistry(); registry.register(Search())
    result = await registry.execute('msa_search', {}, session_id='s1')
    assert 'not ready' in str(result.data)
    local_nims.servers['local-msa-search'].info.ready = True
    result = await registry.execute('msa_search', {}, session_id='s1')
    assert result.data.startswith('http://msa-search:8000/')


@pytest.mark.asyncio
async def test_retry_recovers_and_rejects_wrong_model(enabled):
    manager = LocalNIMConnections()
    block = asyncio.Event()
    with patch.object(manager, '_watch', side_effect=lambda *args: block.wait()):
        manager.start()
        with patch('api.nim.autoconnect.NIMClient') as client:
            client.return_value.probe = AsyncMock(side_effect=[
                OSError('unreachable'), NIMInfo('boltz2', ready=False),
                NIMInfo('boltz2', ready=True), NIMInfo('unrelated', ready=True),
                NIMInfo('boltz2', ready=True),
            ])
            for ready in (False, False, True, False, True):
                await manager.refresh('local-boltz2', 'boltz2')
                config = manager.servers['local-boltz2']
                assert config.info.ready is ready
                assert config.info.model_id == 'boltz2'
                assert config.confirmed
        await manager.stop()


@pytest.fixture
def store(monkeypatch):
    redis_data = {}
    redis = AsyncMock()
    async def get(key): return redis_data.get(key)
    async def set_value(key, value, **kwargs): redis_data[key] = value
    async def delete(key): redis_data.pop(key, None)
    redis.get.side_effect = get
    redis.set.side_effect = set_value
    redis.delete.side_effect = delete
    store = NIMSessionStore()
    monkeypatch.setattr(store, '_get_redis', AsyncMock(return_value=redis))
    defaults = {
        'local-boltz2': NIMServerConfig(
            'local-boltz2', 'Boltz-2', 'http://boltz2:8000',
            info=NIMInfo('boltz2', ready=True), confirmed=True, auto_connected=True),
        'local-rfd4': NIMServerConfig(
            'local-rfd4', 'RFD4', 'http://rfd4-proteina:8000',
            info=NIMInfo('BakerLab/rfd4-proteina', ready=False), confirmed=True, auto_connected=True),
    }
    monkeypatch.setattr(local_nims, 'servers', defaults)
    yield store
    for session in ('s1', 's2'):
        clear_session(session)


@pytest.mark.asyncio
async def test_defaults_in_new_sessions_and_removal_is_not_readded(store):
    assert len(await store.get_servers('s1')) == 2
    assert get_endpoint_override('s1', 'boltz2').url.startswith('http://boltz2:8000/')
    assert await store.remove_server('s1', 'local-boltz2')
    for _ in range(2):
        assert [s.id for s in await store.get_servers('s1')] == ['local-rfd4']
        assert get_endpoint_override('s1', 'boltz2') is None
    assert len(await store.get_servers('s2')) == 2
    assert len(local_nims.servers) == 2
    # Dismissal persists for another process reading this session's Redis data.
    second_store = NIMSessionStore()
    second_store._get_redis = store._get_redis
    assert len(await second_store.get_servers('s1')) == 1


@pytest.mark.asyncio
async def test_warming_rfd4_withheld_but_local_predictor_never_falls_back(store):
    local_nims.servers['local-boltz2'].info.ready = False
    assert await store.get_tools('s1') == []
    assert get_endpoint_override('s1', 'boltz2').url.startswith('http://boltz2:8000/')
    local_nims.servers['local-rfd4'].info.ready = True
    assert len(await store.get_tools('s1')) == 2


@pytest.mark.asyncio
async def test_manual_registration_still_requires_confirmation(store):
    manual = NIMServerConfig('manual', 'Manual Boltz', 'http://boltz2:8000', info=NIMInfo('boltz2', ready=True))
    await store._save('s1', {'manual': manual})
    configs = await store.get_servers('s1')
    assert not any(s.id == 'local-boltz2' for s in configs)
    assert get_endpoint_override('s1', 'boltz2') is None
    assert await store.confirm_server('s1', 'manual')
    assert get_endpoint_override('s1', 'boltz2') is not None
    assert await store.remove_server('s1', 'manual')
    assert all(s.url != manual.url for s in await store.get_servers('s1'))


@pytest.mark.asyncio
async def test_saving_manual_endpoint_keeps_other_default_routes(store):
    manual = NIMServerConfig('manual', 'Other', 'http://other:8000')
    await store._save('s1', {'manual': manual})
    assert get_endpoint_override('s1', 'boltz2') is not None


@pytest.mark.asyncio
async def test_direct_tool_call_refreshes_routes_without_listing_first(store, monkeypatch):
    from api.tools.base import NvidiaApiTool, ToolResult
    from api.tools.registry import ToolRegistry
    class Predictor(NvidiaApiTool):
        name = 'boltz2'
        api_endpoint = 'https://hosted.invalid/predict'
        def get_schema(self):
            return {'type': 'function', 'function': {'name': self.name, 'parameters': {'type': 'object'}}}
        async def execute(self, arguments):
            return ToolResult.text(self._resolve_endpoint()[0])
    monkeypatch.setattr('api.nim.get_nim_session_store', lambda: store)
    registry = ToolRegistry()
    registry.register(Predictor())
    assert get_endpoint_override('s1', 'boltz2') is None
    result = await registry.execute('boltz2', {}, session_id='s1')
    assert result.data.startswith('http://boltz2:8000/')


@pytest.mark.asyncio
async def test_unready_predictor_direct_call_fails_before_execution(store, monkeypatch):
    from api.tools.base import NvidiaApiTool, ToolResult
    from api.tools.registry import ToolRegistry

    class Predictor(NvidiaApiTool):
        name = "boltz2"
        api_endpoint = "https://hosted.invalid/predict"

        def get_schema(self):
            return {"type": "function", "function": {"name": self.name, "parameters": {"type": "object"}}}

        async def execute(self, arguments):
            raise AssertionError("An unready local predictor must not be called")

    local_nims.servers["local-boltz2"].info.ready = False
    monkeypatch.setattr("api.nim.get_nim_session_store", lambda: store)
    registry = ToolRegistry()
    registry.register(Predictor())
    result = await registry.execute("boltz2", {}, session_id="s1")
    assert "not ready" in str(result.data)


def test_startup_status_accepts_only_known_recent_phases(tmp_path, monkeypatch):
    import json
    import time
    from api.nim.autoconnect import _startup_status

    monkeypatch.setenv('AEVOM_NIM_STATUS_DIR', str(tmp_path))
    status = tmp_path / 'openfold3.json'
    status.write_text(json.dumps({'phase': 'download', 'updated': time.time()}))
    assert _startup_status('local-openfold3') == 'Downloading model files…'
    status.write_text(json.dumps({'phase': 'secret from log', 'updated': time.time()}))
    assert 'secret' not in _startup_status('local-openfold3')
    status.write_text(json.dumps({'phase': 'download', 'updated': time.time() - 22000}))
    assert 'Downloading' not in _startup_status('local-openfold3')


@pytest.mark.asyncio
async def test_not_ready_nim_displays_host_startup_phase(enabled, tmp_path, monkeypatch):
    import json
    import time
    monkeypatch.setenv('AEVOM_NIM_STATUS_DIR', str(tmp_path))
    (tmp_path / 'boltz2.json').write_text(json.dumps({'phase': 'loading', 'updated': time.time()}))
    manager = LocalNIMConnections()
    block = asyncio.Event()
    with patch.object(manager, '_watch', side_effect=lambda *args: block.wait()):
        manager.start()
        with patch('api.nim.autoconnect.NIMClient') as client:
            client.return_value.probe = AsyncMock(side_effect=OSError('not ready'))
            await manager.refresh('local-boltz2', 'boltz2')
            assert manager.servers['local-boltz2'].connection_status == 'Loading model and starting server…'
            assert not manager.servers['local-boltz2'].info.ready
        await manager.stop()
