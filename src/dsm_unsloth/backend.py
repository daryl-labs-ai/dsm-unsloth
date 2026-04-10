"""DSM backend protocol and stub implementations for testing.

This module defines the contract that tracker.py and bridge.py depend on.
Real DSM adapter (DarylAgentAdapter) comes after contract stabilization.

Design:
    - DSMBackendProtocol: the interface that tracker/bridge code against
    - StubDSMBackend: in-memory fake for tests (deterministic, no deps)
    - DarylAgentAdapter: (V0.2) wraps real DarylAgent
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Data transfer objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DSMWriteResult:
    """Result of a DSM write operation."""

    intent_id: str  # hash chain reference
    entry_id: str
    success: bool
    timestamp: str = ""


@dataclass(frozen=True)
class DSMReadEntry:
    """A single entry read from DSM."""

    entry_id: str
    content: dict[str, Any]
    timestamp: str
    action_name: str = ""


@dataclass(frozen=True)
class DSMVerifyResult:
    """Result of a chain integrity verification."""

    integrity: bool
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DSMSessionInfo:
    """Info about the current DSM session."""

    session_id: str
    agent_id: str
    label: str
    entries_count: int = 0


# ---------------------------------------------------------------------------
# Protocol — the contract
# ---------------------------------------------------------------------------

@runtime_checkable
class DSMBackendProtocol(Protocol):
    """Protocol that DSM backends must implement.

    This is the ONLY interface that tracker.py and bridge.py depend on.
    StubDSMBackend for tests, DarylAgentAdapter for production.
    """

    def start_session(self, agent_id: str, label: str) -> str:
        """Start a new DSM session. Returns session_id."""
        ...

    def end_session(self) -> dict:
        """End the current DSM session. Returns summary dict."""
        ...

    def log_action(
        self,
        action_name: str,
        description: str = "",
        params: str = "{}",
    ) -> DSMWriteResult:
        """Log an action intent. Returns write result with intent_id."""
        ...

    def confirm_action(
        self,
        intent_id: str,
        result: str = "{}",
        success: bool = True,
    ) -> DSMWriteResult:
        """Confirm a previously logged action. Returns write result."""
        ...

    def read_recent(self, limit: int = 20) -> list[DSMReadEntry]:
        """Read recent entries from current session."""
        ...

    def search_actions(
        self,
        action_name: str = "",
        hours_back: float = 168.0,
        limit: int = 50,
    ) -> list[DSMReadEntry]:
        """Search for actions by name and time window."""
        ...

    def verify_chain(self, shard_id: str = "") -> DSMVerifyResult:
        """Verify hash chain integrity. Returns verify result."""
        ...

    def snapshot(self, data: str = "{}") -> DSMWriteResult:
        """Record a state snapshot. Returns write result."""
        ...

    def is_session_active(self) -> bool:
        """Check if a session is currently active."""
        ...


# ---------------------------------------------------------------------------
# Stub implementation — for tests only
# ---------------------------------------------------------------------------

class StubDSMBackend:
    """In-memory DSM backend stub for testing.

    Simulates the full DSMBackendProtocol without any real dependencies.
    All data is stored in-memory and lost when the instance is garbage collected.
    Deterministic and fast — perfect for unit tests.
    """

    def __init__(self) -> None:
        self._session_active: bool = False
        self._session_id: str = ""
        self._agent_id: str = ""
        self._label: str = ""
        self._entries: list[DSMReadEntry] = []
        self._intent_log: dict[str, dict[str, Any]] = {}
        self._entry_counter: int = 0

    # --- Session lifecycle ---

    def start_session(self, agent_id: str, label: str) -> str:
        self._session_active = True
        self._session_id = uuid.uuid4().hex[:12]
        self._agent_id = agent_id
        self._label = label
        return self._session_id

    def end_session(self) -> dict:
        self._session_active = False
        return {
            "session_id": self._session_id,
            "entries_count": len(self._entries),
            "agent_id": self._agent_id,
            "label": self._label,
        }

    def is_session_active(self) -> bool:
        return self._session_active

    # --- Write operations ---

    def log_action(
        self,
        action_name: str,
        description: str = "",
        params: str = "{}",
    ) -> DSMWriteResult:
        if not self._session_active:
            raise RuntimeError("No active DSM session")

        self._entry_counter += 1
        entry_id = uuid.uuid4().hex[:12]
        intent_id = uuid.uuid4().hex[:16]
        now = datetime.now(timezone.utc).isoformat()

        self._intent_log[intent_id] = {
            "entry_id": entry_id,
            "action_name": action_name,
            "description": description,
            "params": params,
            "confirmed": False,
            "timestamp": now,
        }

        self._entries.append(DSMReadEntry(
            entry_id=entry_id,
            content={
                "action_name": action_name,
                "description": description,
                "params": json.loads(params) if params else {},
            },
            timestamp=now,
            action_name=action_name,
        ))

        return DSMWriteResult(
            intent_id=intent_id,
            entry_id=entry_id,
            success=True,
            timestamp=now,
        )

    def confirm_action(
        self,
        intent_id: str,
        result: str = "{}",
        success: bool = True,
    ) -> DSMWriteResult:
        if intent_id not in self._intent_log:
            raise RuntimeError(f"Unknown intent_id: {intent_id}")

        self._intent_log[intent_id]["confirmed"] = True
        self._intent_log[intent_id]["result"] = result
        self._intent_log[intent_id]["success"] = success

        return DSMWriteResult(
            intent_id=intent_id,
            entry_id=self._intent_log[intent_id]["entry_id"],
            success=success,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def snapshot(self, data: str = "{}") -> DSMWriteResult:
        return self.log_action(
            action_name="snapshot",
            description="State snapshot",
            params=data,
        )

    # --- Read operations ---

    def read_recent(self, limit: int = 20) -> list[DSMReadEntry]:
        return list(reversed(self._entries[-limit:]))

    def search_actions(
        self,
        action_name: str = "",
        hours_back: float = 168.0,
        limit: int = 50,
    ) -> list[DSMReadEntry]:
        if action_name:
            filtered = [e for e in self._entries if e.action_name == action_name]
        else:
            filtered = list(self._entries)
        return list(reversed(filtered[-limit:]))

    # --- Verify ---

    def verify_chain(self, shard_id: str = "") -> DSMVerifyResult:
        # Stub always returns valid
        return DSMVerifyResult(
            integrity=True,
            details={"entries_checked": len(self._entries), "shard_id": shard_id or "all"},
        )

    # --- Test helpers ---

    @property
    def entries(self) -> list[DSMReadEntry]:
        """Direct access to entries (for test assertions)."""
        return list(self._entries)

    @property
    def intent_log(self) -> dict[str, dict[str, Any]]:
        """Direct access to intent log (for test assertions)."""
        return dict(self._intent_log)

    def reset(self) -> None:
        """Clear all state. Useful between tests."""
        self._session_active = False
        self._session_id = ""
        self._agent_id = ""
        self._label = ""
        self._entries.clear()
        self._intent_log.clear()
        self._entry_counter = 0
