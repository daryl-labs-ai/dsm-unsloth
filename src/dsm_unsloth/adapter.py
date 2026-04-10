"""DarylAgentAdapter — wraps real DarylAgent into DSMBackendProtocol.

Maps DarylAgent public API methods to the DSMBackendProtocol interface:

    Protocol Method         DarylAgent Method
    ─────────────────────────────────────────
    start_session()    →    agent.start()
    end_session()      →    agent.end()
    log_action()       →    agent.intend()
    confirm_action()   →    agent.confirm()
    read_recent()      →    agent.query_actions()
    search_actions()   →    agent.query_actions()
    verify_chain()     →    agent.verify()
    snapshot()         →    agent.snapshot()
    is_session_active()→    internal state

Design:
    - Lazy imports: daryl-dsm is optional — ImportError is caught at init
    - Normalization: all outputs are converted to protocol dataclasses
    - No direct core access — only DarylAgent public methods
    - No shard file access
    - Clear RuntimeError messages for all failure modes

Based on real DarylAgent signatures from src/dsm/agent.py (v0.9.0).
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from dsm_unsloth.backend import (
    DSMBackendProtocol,
    DSMReadEntry,
    DSMVerifyResult,
    DSMWriteResult,
)

logger = logging.getLogger(__name__)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _uuid() -> str:
    return uuid.uuid4().hex[:12]


class DarylAgentAdapter(DSMBackendProtocol):
    """Adapts DarylAgent public API to DSMBackendProtocol.

    Usage::

        from dsm.agent import DarylAgent
        from dsm_unsloth.adapter import DarylAgentAdapter

        agent = DarylAgent(agent_id="unsloth-trainer")
        adapter = DarylAgentAdapter(agent=agent)

        adapter.start_session(agent_id="unsloth-trainer", label="finetune")
        result = adapter.log_action("create_run", params='{"model": "llama-3.1-8b"}')
        entries = adapter.read_recent(limit=10)

    Args:
        agent: A DarylAgent instance (or any object matching its public API).
        agent_id: Agent identifier for DSM (default: "unsloth-trainer").
        session_label: Default session label (default: "unsloth-finetune").

    Raises:
        TypeError: If agent is None or not provided.
    """

    def __init__(
        self,
        agent: Any,
        agent_id: str = "unsloth-trainer",
        session_label: str = "unsloth-finetune",
    ) -> None:
        if agent is None:
            raise TypeError("DarylAgentAdapter requires an agent argument")

        self._agent = agent
        self._agent_id = agent_id
        self._session_label = session_label
        self._session_active: bool = False
        self._session_id: str = ""
        self._entries_cache: list[DSMReadEntry] = []

    @property
    def agent(self) -> Any:
        """The underlying DarylAgent instance."""
        return self._agent

    # --- Session lifecycle ---

    def start_session(self, agent_id: str, label: str) -> str:
        """Start a DSM session via DarylAgent.start().

        Returns:
            session_id string.
        """
        if self._session_active:
            return self._session_id

        try:
            result = self._agent.start()
        except Exception as e:
            raise RuntimeError(f"DSM session start failed: {e}") from e

        self._session_active = True
        # Extract session_id from agent response or generate one
        if isinstance(result, dict) and "session_id" in result:
            self._session_id = result["session_id"]
        else:
            self._session_id = _uuid()

        return self._session_id

    def end_session(self) -> dict:
        """End the DSM session via DarylAgent.end().

        Returns:
            Summary dict with session_id and entries_count.
        """
        if not self._session_active:
            raise RuntimeError("No active DSM session — call start_session() first")

        try:
            result = self._agent.end(sync=True)
        except Exception as e:
            raise RuntimeError(f"DSM session end failed: {e}") from e

        self._session_active = False

        # Normalize response
        if isinstance(result, dict):
            return {
                "session_id": result.get("session_id", self._session_id),
                "entries_count": result.get("entries_count", len(self._entries_cache)),
                "agent_id": self._agent_id,
                "label": self._session_label,
            }
        return {
            "session_id": self._session_id,
            "entries_count": len(self._entries_cache),
            "agent_id": self._agent_id,
            "label": self._session_label,
        }

    def is_session_active(self) -> bool:
        """Check if a DSM session is currently active."""
        return self._session_active

    # --- Write operations ---

    def log_action(
        self,
        action_name: str,
        description: str = "",
        params: str = "{}",
    ) -> DSMWriteResult:
        """Log an action via DarylAgent.intend().

        Args:
            action_name: Name of the action (e.g. "create_run", "record_epoch").
            description: Human-readable description.
            params: JSON string of action parameters.

        Returns:
            DSMWriteResult with intent_id and entry_id.

        Raises:
            RuntimeError: If no session is active.
        """
        if not self._session_active:
            raise RuntimeError("No active DSM session — call start_session() first")

        # Parse params
        try:
            params_dict = json.loads(params) if isinstance(params, str) else params
        except json.JSONDecodeError:
            params_dict = {}

        try:
            intent_id = self._agent.intend(action_name, params_dict)
        except Exception as e:
            raise RuntimeError(f"DSM intend failed: {e}") from e

        if intent_id is None:
            raise RuntimeError("DSM intend returned None — agent may not be initialized")

        entry_id = _uuid()
        now = _iso_now()

        # Cache the entry for read_recent
        self._entries_cache.append(DSMReadEntry(
            entry_id=entry_id,
            content={
                "action_name": action_name,
                "description": description,
                "params": params_dict,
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
        """Confirm a logged action via DarylAgent.confirm().

        Args:
            intent_id: The intent_id from log_action().
            result: JSON string of the action result.
            success: Whether the action succeeded.

        Returns:
            DSMWriteResult.

        Raises:
            RuntimeError: If intent_id is not found.
        """
        # Parse result
        try:
            result_dict = json.loads(result) if isinstance(result, str) else result
        except json.JSONDecodeError:
            result_dict = {}

        try:
            confirm_result = self._agent.confirm(
                intent_id, result=result_dict, success=success,
            )
        except Exception as e:
            raise RuntimeError(f"DSM confirm failed: {e}") from e

        if confirm_result is None:
            raise RuntimeError(f"Unknown intent_id: {intent_id}")

        return DSMWriteResult(
            intent_id=intent_id,
            entry_id=_uuid(),
            success=success,
            timestamp=_iso_now(),
        )

    def snapshot(self, data: str = "{}") -> DSMWriteResult:
        """Record a snapshot via DarylAgent.snapshot().

        Args:
            data: JSON string of snapshot data.

        Returns:
            DSMWriteResult.
        """
        try:
            data_dict = json.loads(data) if isinstance(data, str) else data
        except json.JSONDecodeError:
            data_dict = {}

        try:
            self._agent.snapshot(data_dict)
        except Exception as e:
            logger.warning("DSM snapshot failed: %s", e)

        return self.log_action(
            action_name="snapshot",
            description="State snapshot",
            params=data,
        )

    # --- Read operations ---

    def read_recent(self, limit: int = 20) -> list[DSMReadEntry]:
        """Read recent entries from the current session.

        Returns normalized list of DSMReadEntry.
        """
        if not self._session_active:
            return []

        # Try to read from agent, fall back to cache
        try:
            if hasattr(self._agent, "query_actions"):
                raw_entries = self._agent.query_actions(
                    action_name="", hours_back=168.0, limit=limit,
                )
                return self._normalize_read_entries(raw_entries, limit)
        except Exception as e:
            logger.debug("Agent query_actions failed, using cache: %s", e)

        return list(reversed(self._entries_cache[-limit:]))

    def search_actions(
        self,
        action_name: str = "",
        hours_back: float = 168.0,
        limit: int = 50,
    ) -> list[DSMReadEntry]:
        """Search for actions by name and time window.

        Returns normalized list of DSMReadEntry.
        """
        if not self._session_active:
            return []

        try:
            if hasattr(self._agent, "query_actions"):
                raw_entries = self._agent.query_actions(
                    action_name=action_name, hours_back=hours_back, limit=limit,
                )
                return self._normalize_read_entries(raw_entries, limit)
        except Exception as e:
            logger.debug("Agent search failed, using cache: %s", e)

        if action_name:
            filtered = [e for e in self._entries_cache if e.action_name == action_name]
        else:
            filtered = list(self._entries_cache)
        return list(reversed(filtered[-limit:]))

    # --- Verify ---

    def verify_chain(self, shard_id: str = "") -> DSMVerifyResult:
        """Verify hash chain integrity via DarylAgent.verify().

        Args:
            shard_id: Specific shard to verify (empty = all shards).

        Returns:
            DSMVerifyResult with integrity status.
        """
        try:
            result = self._agent.verify(shard_id if shard_id else None)
        except Exception as e:
            logger.warning("DSM verify failed: %s", e)
            return DSMVerifyResult(integrity=False, details={"error": str(e)})

        return self._normalize_verify_result(result)

    # --- Normalization helpers ---

    def _normalize_read_entries(
        self,
        raw_entries: list[Any],
        limit: int,
    ) -> list[DSMReadEntry]:
        """Normalize raw agent entries to DSMReadEntry."""
        normalized: list[DSMReadEntry] = []
        for entry in raw_entries[:limit]:
            if isinstance(entry, DSMReadEntry):
                normalized.append(entry)
            elif isinstance(entry, dict):
                normalized.append(DSMReadEntry(
                    entry_id=entry.get("intent_id", entry.get("entry_id", _uuid())),
                    content={
                        "action_name": entry.get("action_name", ""),
                        "description": entry.get("description", ""),
                        "params": entry.get("params", {}),
                    },
                    timestamp=entry.get("timestamp", _iso_now()),
                    action_name=entry.get("action_name", ""),
                ))
            else:
                # Skip unrecognized entry types
                continue
        return normalized

    def _normalize_verify_result(self, result: Any) -> DSMVerifyResult:
        """Normalize verify result to DSMVerifyResult.

        Handles both single-shard dict and multi-shard list from DarylAgent.verify().
        """
        if isinstance(result, list):
            # verify_all returned a list — aggregate
            all_ok = all(
                r.get("status") == "OK" for r in result if isinstance(r, dict)
            )
            return DSMVerifyResult(
                integrity=all_ok,
                details={
                    "shards_checked": len(result),
                    "results": result,
                },
            )

        if isinstance(result, dict):
            is_ok = result.get("status") == "OK"
            return DSMVerifyResult(
                integrity=is_ok,
                details={
                    "shard_id": result.get("shard_id", ""),
                    "total_entries": result.get("total_entries", 0),
                    "verified": result.get("verified", 0),
                    "tampered": result.get("tampered", 0),
                    "chain_breaks": result.get("chain_breaks", 0),
                    "status": result.get("status", ""),
                },
            )

        # Fallback for unknown response shape
        return DSMVerifyResult(
            integrity=False,
            details={"raw_type": str(type(result))},
        )
