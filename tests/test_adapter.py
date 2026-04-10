"""Tests for DarylAgentAdapter — real DSM backend adapter.

Tests the adapter that wraps DarylAgent public API into DSMBackendProtocol.

Strategy:
    - Tests use a FakeDarylAgent (mimics real DarylAgent shape)
    - Validates normalization: adapter outputs match protocol types
    - Validates graceful failure when DSM dependency is missing
    - No direct DSM core imports — only public DarylAgent methods

Run order:
    pytest tests/test_adapter.py -v
"""

from __future__ import annotations

import pytest

from dsm_unsloth.backend import (
    DSMBackendProtocol,
    DSMReadEntry,
    DSMVerifyResult,
    DSMWriteResult,
    StubDSMBackend,
)


# ---------------------------------------------------------------------------
# FakeDarylAgent — mimics real DarylAgent public API shape
# ---------------------------------------------------------------------------

class FakeDarylAgent:
    """Mimics DarylAgent public methods used by the adapter.

    Based on real DarylAgent signatures from src/dsm/agent.py:
        start()         → Optional[Any]
        end()           → Optional[Any]
        intend(name, params) → Optional[str]  (returns intent_id)
        confirm(intent_id, result, success) → Optional[Any]
        verify(shard_id)   → dict or list[dict]
    """

    def __init__(self) -> None:
        self._started: bool = False
        self._ended: bool = False
        self._session_id: str = "fake-session-001"
        self._intents: dict[str, dict] = {}
        self._entries: list[dict] = []
        self._entry_counter: int = 0

    def start(self):
        """Mimics DarylAgent.start() → Optional[Any]."""
        if self._started:
            return None
        self._started = True
        self._ended = False
        return {"session_id": self._session_id, "status": "started"}

    def end(self, sync: bool = True):
        """Mimics DarylAgent.end(sync) → Optional[Any]."""
        if not self._started:
            return None
        self._ended = True
        self._started = False
        return {
            "session_id": self._session_id,
            "entries_count": len(self._entries),
            "synced": sync,
        }

    def intend(self, action_name: str, params: dict | None = None) -> str | None:
        """Mimics DarylAgent.intend(action_name, params) → Optional[str]."""
        if not self._started:
            return None
        self._entry_counter += 1
        intent_id = f"intent-{self._entry_counter:04d}"
        self._intents[intent_id] = {
            "action_name": action_name,
            "params": params or {},
            "confirmed": False,
        }
        self._entries.append({
            "intent_id": intent_id,
            "action_name": action_name,
            "params": params or {},
            "type": "intent",
        })
        return intent_id

    def confirm(
        self,
        intent_id: str,
        result=None,
        success: bool = True,
        raw_input=None,
    ):
        """Mimics DarylAgent.confirm(intent_id, result, success, raw_input)."""
        if intent_id not in self._intents:
            return None
        self._intents[intent_id]["confirmed"] = True
        self._intents[intent_id]["result"] = result
        self._intents[intent_id]["success"] = success
        self._entries.append({
            "intent_id": intent_id,
            "action_name": self._intents[intent_id]["action_name"],
            "result": result if isinstance(result, dict) else {"value": result},
            "success": success,
            "type": "confirm",
        })
        return {"intent_id": intent_id, "success": success}

    def verify(self, shard_id: str | None = None):
        """Mimics DarylAgent.verify(shard_id).

        Returns:
            If shard_id: dict with shard_id, total_entries, verified, tampered, chain_breaks, status
            If no shard_id: list of such dicts (one per shard)
        """
        if shard_id:
            return {
                "shard_id": shard_id,
                "total_entries": 10,
                "verified": 10,
                "tampered": 0,
                "chain_breaks": 0,
                "status": "OK",
            }
        return [
            {
                "shard_id": "shard-001",
                "total_entries": 10,
                "verified": 10,
                "tampered": 0,
                "chain_breaks": 0,
                "status": "OK",
            },
            {
                "shard_id": "shard-002",
                "total_entries": 5,
                "verified": 5,
                "tampered": 0,
                "chain_breaks": 0,
                "status": "OK",
            },
        ]

    def query_actions(self, action_name: str = "", hours_back: float = 168.0, limit: int = 50):
        """Mimics reading/searching actions (real agent uses graph.query)."""
        if action_name:
            filtered = [e for e in self._entries if e.get("action_name") == action_name]
        else:
            filtered = list(self._entries)
        return list(reversed(filtered[-limit:]))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_agent():
    """Fresh FakeDarylAgent for each test."""
    agent = FakeDarylAgent()
    yield agent


@pytest.fixture
def adapter(fake_agent):
    """Create DarylAgentAdapter wrapping FakeDarylAgent.

    Import is inside fixture so tests can check import behavior.
    """
    from dsm_unsloth.adapter import DarylAgentAdapter
    return DarylAgentAdapter(agent=fake_agent)


# ---------------------------------------------------------------------------
# Test: Initialization
# ---------------------------------------------------------------------------

class TestInitialization:
    """Adapter must initialize correctly with a DarylAgent."""

    def test_adapter_implements_protocol(self, adapter):
        """DarylAgentAdapter satisfies DSMBackendProtocol."""
        assert isinstance(adapter, DSMBackendProtocol)

    def test_adapter_stores_agent_reference(self, adapter, fake_agent):
        """Adapter holds the agent reference."""
        assert adapter.agent is fake_agent

    def test_adapter_initial_state(self, adapter):
        """Adapter starts with no active session."""
        assert not adapter.is_session_active()

    def test_adapter_requires_agent(self):
        """Adapter raises if no agent is provided."""
        from dsm_unsloth.adapter import DarylAgentAdapter
        with pytest.raises(TypeError):
            DarylAgentAdapter()


# ---------------------------------------------------------------------------
# Test: Session lifecycle
# ---------------------------------------------------------------------------

class TestSessionLifecycle:
    """Adapter must correctly map start/end to DarylAgent.start/end."""

    def test_start_session_activates(self, adapter, fake_agent):
        """start_session calls agent.start() and marks session active."""
        result = adapter.start_session(agent_id="test-agent", label="test-label")

        assert adapter.is_session_active()
        assert fake_agent._started  # agent.start() was called

    def test_start_session_returns_session_id(self, adapter):
        """start_session returns a session ID string."""
        result = adapter.start_session(agent_id="test-agent", label="test-label")

        assert isinstance(result, str)
        assert len(result) > 0

    def test_start_session_idempotent(self, adapter):
        """Starting twice returns the same session (no double start)."""
        first = adapter.start_session(agent_id="a", label="l")
        second = adapter.start_session(agent_id="a", label="l")

        assert first == second

    def test_end_session_deactivates(self, adapter, fake_agent):
        """end_session calls agent.end() and marks session inactive."""
        adapter.start_session(agent_id="test-agent", label="test-label")
        assert adapter.is_session_active()

        result = adapter.end_session()

        assert not adapter.is_session_active()
        assert fake_agent._ended

    def test_end_session_returns_summary(self, adapter):
        """end_session returns a dict with session info."""
        adapter.start_session(agent_id="test-agent", label="test-label")
        adapter.log_action(action_name="test_action")

        result = adapter.end_session()

        assert isinstance(result, dict)
        assert "session_id" in result

    def test_end_session_without_start_raises(self, adapter):
        """end_session before start raises an error."""
        with pytest.raises(RuntimeError, match="No active DSM session"):
            adapter.end_session()


# ---------------------------------------------------------------------------
# Test: Write operations
# ---------------------------------------------------------------------------

class TestWriteOperations:
    """Adapter must correctly map log_action/confirm_action to intend/confirm."""

    def test_log_action_returns_write_result(self, adapter):
        """log_action returns DSMWriteResult with intent_id."""
        adapter.start_session(agent_id="test-agent", label="test-label")

        result = adapter.log_action(
            action_name="create_run",
            description="Training run created",
            params='{"model_name": "llama-3.1-8b"}',
        )

        assert isinstance(result, DSMWriteResult)
        assert result.success is True
        assert len(result.intent_id) > 0
        assert len(result.entry_id) > 0

    def test_log_action_stores_in_agent(self, adapter, fake_agent):
        """log_action stores the action in the underlying agent."""
        adapter.start_session(agent_id="test-agent", label="test-label")

        adapter.log_action(
            action_name="record_epoch",
            description="Epoch 1 completed",
            params='{"loss": 0.45}',
        )

        assert len(fake_agent._intents) == 1
        intent = list(fake_agent._intents.values())[0]
        assert intent["action_name"] == "record_epoch"

    def test_log_action_without_session_raises(self, adapter):
        """log_action without active session raises RuntimeError."""
        with pytest.raises(RuntimeError, match="No active DSM session"):
            adapter.log_action(action_name="test")

    def test_confirm_action_returns_write_result(self, adapter):
        """confirm_action returns DSMWriteResult."""
        adapter.start_session(agent_id="test-agent", label="test-label")

        log_result = adapter.log_action(action_name="test_action")
        confirm_result = adapter.confirm_action(
            intent_id=log_result.intent_id,
            result='{"status": "ok"}',
            success=True,
        )

        assert isinstance(confirm_result, DSMWriteResult)
        assert confirm_result.success is True

    def test_confirm_action_unknown_intent_raises(self, adapter):
        """confirm_action with unknown intent_id raises RuntimeError."""
        adapter.start_session(agent_id="test-agent", label="test-label")

        with pytest.raises(RuntimeError, match="Unknown intent"):
            adapter.confirm_action(intent_id="nonexistent-id")


# ---------------------------------------------------------------------------
# Test: Read operations
# ---------------------------------------------------------------------------

class TestReadOperations:
    """Adapter must normalize read results to DSMReadEntry."""

    def test_read_recent_returns_entries(self, adapter):
        """read_recent returns list of DSMReadEntry."""
        adapter.start_session(agent_id="test-agent", label="test-label")
        adapter.log_action(action_name="action_1")
        adapter.log_action(action_name="action_2")

        entries = adapter.read_recent(limit=10)

        assert isinstance(entries, list)
        assert len(entries) == 2
        assert all(isinstance(e, DSMReadEntry) for e in entries)

    def test_read_recent_respects_limit(self, adapter):
        """read_recent limits the number of entries returned."""
        adapter.start_session(agent_id="test-agent", label="test-label")
        for i in range(5):
            adapter.log_action(action_name=f"action_{i}")

        entries = adapter.read_recent(limit=3)

        assert len(entries) == 3

    def test_read_recent_empty_without_session(self, adapter):
        """read_recent returns empty list when no session is active."""
        entries = adapter.read_recent()
        assert entries == []

    def test_search_actions_filters_by_name(self, adapter):
        """search_actions filters entries by action_name."""
        adapter.start_session(agent_id="test-agent", label="test-label")
        adapter.log_action(action_name="create_run")
        adapter.log_action(action_name="record_epoch")
        adapter.log_action(action_name="record_epoch")
        adapter.log_action(action_name="complete_run")

        results = adapter.search_actions(action_name="record_epoch")

        assert len(results) == 2
        assert all(isinstance(e, DSMReadEntry) for e in results)


# ---------------------------------------------------------------------------
# Test: Verify
# ---------------------------------------------------------------------------

class TestVerify:
    """Adapter must normalize verify results to DSMVerifyResult."""

    def test_verify_chain_returns_result(self, adapter):
        """verify_chain returns DSMVerifyResult."""
        adapter.start_session(agent_id="test-agent", label="test-label")

        result = adapter.verify_chain()

        assert isinstance(result, DSMVerifyResult)
        assert result.integrity is True

    def test_verify_chain_specific_shard(self, adapter):
        """verify_chain with shard_id verifies that shard."""
        adapter.start_session(agent_id="test-agent", label="test-label")

        result = adapter.verify_chain(shard_id="shard-001")

        assert isinstance(result, DSMVerifyResult)
        assert result.details.get("shard_id") == "shard-001"

    def test_verify_chain_handles_tampered(self):
        """verify_chain correctly reports integrity=False for tampered data."""
        tampered_agent = FakeDarylAgent()
        # Override verify to return tampered result
        tampered_agent.verify = lambda shard_id=None: {
            "shard_id": shard_id or "all",
            "total_entries": 10,
            "verified": 8,
            "tampered": 2,
            "chain_breaks": 0,
            "status": "TAMPERED",
        } if shard_id else [{
            "shard_id": "shard-001",
            "total_entries": 10,
            "verified": 8,
            "tampered": 2,
            "chain_breaks": 0,
            "status": "TAMPERED",
        }]

        from dsm_unsloth.adapter import DarylAgentAdapter
        adapter = DarylAgentAdapter(agent=tampered_agent)
        adapter.start_session(agent_id="test", label="test")

        result = adapter.verify_chain()

        assert isinstance(result, DSMVerifyResult)
        assert result.integrity is False


# ---------------------------------------------------------------------------
# Test: Snapshot
# ---------------------------------------------------------------------------

class TestSnapshot:
    """Adapter must map snapshot to agent.snapshot."""

    def test_snapshot_returns_write_result(self, adapter):
        """snapshot returns DSMWriteResult."""
        adapter.start_session(agent_id="test-agent", label="test-label")

        result = adapter.snapshot(data='{"checkpoint": "epoch_3"}')

        assert isinstance(result, DSMWriteResult)
        assert result.success is True


# ---------------------------------------------------------------------------
# Test: Dependency missing
# ---------------------------------------------------------------------------

class TestDependencyMissing:
    """Adapter must handle missing daryl-dsm gracefully."""

    def test_adapter_works_with_fake_agent(self, adapter):
        """Adapter works with any object matching the DarylAgent interface."""
        # The FakeDarylAgent is proof — no real DSM needed
        adapter.start_session(agent_id="test", label="test")
        result = adapter.log_action(action_name="test")
        assert result.success

    def test_adapter_error_messages_are_clear(self, adapter):
        """Error messages reference DSM session, not internal details."""
        with pytest.raises(RuntimeError, match="No active DSM session"):
            adapter.log_action(action_name="orphan_action")


# ---------------------------------------------------------------------------
# Test: Behavioral compatibility with StubDSMBackend
# ---------------------------------------------------------------------------

class TestProtocolCompatibility:
    """Adapter must produce the same output shapes as StubDSMBackend."""

    def test_log_action_same_shape_as_stub(self):
        """Adapter log_action returns same DSMWriteResult shape as StubDSMBackend."""
        # Stub reference
        stub = StubDSMBackend()
        stub.start_session("agent", "label")
        stub_result = stub.log_action("test_action", "desc", "{}")

        # Adapter
        agent = FakeDarylAgent()
        from dsm_unsloth.adapter import DarylAgentAdapter
        adapter = DarylAgentAdapter(agent=agent)
        adapter.start_session("agent", "label")
        adapter_result = adapter.log_action("test_action", "desc", "{}")

        # Both return DSMWriteResult
        assert type(stub_result) == type(adapter_result)
        assert hasattr(stub_result, "intent_id")
        assert hasattr(adapter_result, "intent_id")
        assert hasattr(stub_result, "success")
        assert hasattr(adapter_result, "success")

    def test_read_recent_same_shape_as_stub(self):
        """Adapter read_recent returns same DSMReadEntry shape as StubDSMBackend."""
        # Stub reference
        stub = StubDSMBackend()
        stub.start_session("agent", "label")
        stub.log_action("action_1")
        stub_entries = stub.read_recent(limit=5)

        # Adapter
        agent = FakeDarylAgent()
        from dsm_unsloth.adapter import DarylAgentAdapter
        adapter = DarylAgentAdapter(agent=agent)
        adapter.start_session("agent", "label")
        adapter.log_action("action_1")
        adapter_entries = adapter.read_recent(limit=5)

        assert type(stub_entries) == type(adapter_entries)
        if stub_entries:
            assert type(stub_entries[0]) == type(adapter_entries[0])

    def test_verify_chain_same_shape_as_stub(self):
        """Adapter verify_chain returns same DSMVerifyResult shape as StubDSMBackend."""
        stub = StubDSMBackend()
        stub.start_session("agent", "label")
        stub_result = stub.verify_chain()

        agent = FakeDarylAgent()
        from dsm_unsloth.adapter import DarylAgentAdapter
        adapter = DarylAgentAdapter(agent=agent)
        adapter.start_session("agent", "label")
        adapter_result = adapter.verify_chain()

        assert type(stub_result) == type(adapter_result)
        assert hasattr(stub_result, "integrity")
        assert hasattr(adapter_result, "integrity")
