"""Tests for dsm_unsloth.artifacts — ArtifactRegistry with DI stub.

Tests cover:
    1. register() creates artifact + logs to backend
    2. get() retrieves artifact by ID
    3. list_for_run() filters by run_id
    4. list_all() with optional kind filter
    5. trace_lineage() single level
    6. trace_lineage() deep chain (3 levels)
    7. trace_lineage() orphan (no parent)
    8. trace_lineage() broken chain (missing parent)
    9. verify_integrity() file exists + hash match
    10. verify_integrity() file missing
    11. verify_integrity() hash mismatch
    12. register() unknown run_id still works (registry is decoupled from tracker)
    13. Empty state returns empty lists
    14. No direct DSM imports
"""

from __future__ import annotations

import hashlib
import os
import pytest

from dsm_unsloth.artifacts import ArtifactRegistry
from dsm_unsloth.backend import StubDSMBackend
from dsm_unsloth.config import UnslothDSMConfig
from dsm_unsloth.exceptions import ArtifactRegistrationError
from dsm_unsloth.schemas import ArtifactKind, ExportArtifact


# ===================================================================
# Helpers
# ===================================================================

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ===================================================================
# Fixtures
# ===================================================================

@pytest.fixture
def stub_backend() -> StubDSMBackend:
    backend = StubDSMBackend()
    backend.start_session(agent_id="test", label="test")
    return backend


@pytest.fixture
def config() -> UnslothDSMConfig:
    return UnslothDSMConfig()


@pytest.fixture
def registry(stub_backend: StubDSMBackend, config: UnslothDSMConfig) -> ArtifactRegistry:
    return ArtifactRegistry(backend=stub_backend, config=config)


@pytest.fixture
def seeded_registry(registry: ArtifactRegistry) -> ArtifactRegistry:
    """Registry with 3 artifacts from 2 runs, including a lineage chain."""
    # Run 1 — base model
    base = registry.register(
        run_id="run-001",
        kind=ArtifactKind.MODEL_WEIGHTS.value,
        name="llama-3.1-8b-base",
        file_path="/models/base/model.safetensors",
        file_hash="sha256:aaa111",
        file_size_bytes=2_000_000_000,
    )
    # Run 1 — LoRA adapter (child of base) — uses REAL parent artifact_id
    registry.register(
        run_id="run-001",
        kind=ArtifactKind.LORA_ADAPTER.value,
        name="llama-3.1-8b-lora-r16",
        file_path="/models/lora/adapter.safetensors",
        file_hash="sha256:bbb222",
        file_size_bytes=128_000_000,
        parent_artifact_id=base.artifact_id,
        metadata={"r": 16, "lora_alpha": 32},
    )
    # Run 2 — GGUF export (independent)
    registry.register(
        run_id="run-002",
        kind=ArtifactKind.EXPORT_GGUF.value,
        name="llama-3.1-8b-gguf-q4",
        file_path="/exports/llama-q4.gguf",
        file_hash="sha256:ccc333",
        file_size_bytes=4_500_000_000,
    )
    return registry


# ===================================================================
# 1. register()
# ===================================================================

class TestRegister:
    def test_register_returns_export_artifact(self, registry: ArtifactRegistry):
        art = registry.register(
            run_id="run-001",
            kind=ArtifactKind.LORA_ADAPTER.value,
            name="test-lora",
            file_path="/tmp/lora.bin",
            file_hash="sha256:abc123",
            file_size_bytes=128_000,
        )
        assert isinstance(art, ExportArtifact)
        assert art.artifact_id  # non-empty
        assert art.run_id == "run-001"
        assert art.kind == "lora_adapter"
        assert art.file_hash == "sha256:abc123"

    def test_register_generates_id(self, registry: ArtifactRegistry):
        art = registry.register(
            run_id="r1", kind="model_weights", name="m",
            file_path="/p", file_hash="sha256:x",
        )
        assert art.artifact_id
        assert len(art.artifact_id) > 0

    def test_register_sets_timestamp(self, registry: ArtifactRegistry):
        art = registry.register(
            run_id="r1", kind="model_weights", name="m",
            file_path="/p", file_hash="sha256:x",
        )
        assert art.timestamp  # non-empty ISO string

    def test_register_logs_to_backend(self, registry: ArtifactRegistry, stub_backend: StubDSMBackend):
        registry.register(
            run_id="r1", kind="model_weights", name="m",
            file_path="/p", file_hash="sha256:x",
        )
        entries = stub_backend.entries
        assert any(e.action_name == "register_artifact" for e in entries)

    def test_register_with_metadata(self, registry: ArtifactRegistry):
        art = registry.register(
            run_id="r1", kind="lora_adapter", name="lora",
            file_path="/p", file_hash="sha256:x",
            metadata={"r": 16, "target_modules": ["q_proj", "v_proj"]},
        )
        assert art.metadata["r"] == 16
        assert art.metadata["target_modules"] == ["q_proj", "v_proj"]

    def test_register_unknown_run_id_still_works(self, registry: ArtifactRegistry):
        """Registry is decoupled from tracker — any run_id is accepted."""
        art = registry.register(
            run_id="nonexistent-run",
            kind="config", name="test",
            file_path="/p", file_hash="sha256:x",
        )
        assert art.run_id == "nonexistent-run"


# ===================================================================
# 2. get()
# ===================================================================

class TestGet:
    def test_get_existing(self, seeded_registry: ArtifactRegistry):
        # Get the first artifact (list all to find its ID)
        all_arts = seeded_registry.list_all()
        art = seeded_registry.get(all_arts[0].artifact_id)
        assert art is not None
        assert art.artifact_id == all_arts[0].artifact_id

    def test_get_nonexistent(self, registry: ArtifactRegistry):
        art = registry.get("nonexistent-id")
        assert art is None


# ===================================================================
# 3. list_for_run()
# ===================================================================

class TestListForRun:
    def test_filters_by_run_id(self, seeded_registry: ArtifactRegistry):
        run1_arts = seeded_registry.list_for_run("run-001")
        assert len(run1_arts) == 2

    def test_different_run(self, seeded_registry: ArtifactRegistry):
        run2_arts = seeded_registry.list_for_run("run-002")
        assert len(run2_arts) == 1
        assert run2_arts[0].kind == "export_gguf"

    def test_empty_run(self, registry: ArtifactRegistry):
        arts = registry.list_for_run("nonexistent")
        assert arts == []

    def test_respects_limit(self, seeded_registry: ArtifactRegistry):
        arts = seeded_registry.list_for_run("run-001", limit=1)
        assert len(arts) == 1


# ===================================================================
# 4. list_all() with optional kind filter
# ===================================================================

class TestListAll:
    def test_all_artifacts(self, seeded_registry: ArtifactRegistry):
        all_arts = seeded_registry.list_all()
        assert len(all_arts) == 3

    def test_filter_by_kind(self, seeded_registry: ArtifactRegistry):
        lora_arts = seeded_registry.list_all(kind=ArtifactKind.LORA_ADAPTER)
        assert len(lora_arts) == 1
        assert lora_arts[0].name == "llama-3.1-8b-lora-r16"

    def test_filter_no_match(self, seeded_registry: ArtifactRegistry):
        arts = seeded_registry.list_all(kind=ArtifactKind.TOKENIZER)
        assert arts == []

    def test_respects_limit(self, seeded_registry: ArtifactRegistry):
        arts = seeded_registry.list_all(limit=2)
        assert len(arts) == 2

    def test_empty_registry(self, registry: ArtifactRegistry):
        assert registry.list_all() == []


# ===================================================================
# 5. trace_lineage() single level
# ===================================================================

class TestTraceLineage:
    def test_single_parent(self, seeded_registry: ArtifactRegistry):
        all_arts = seeded_registry.list_all()
        # Find the LoRA (has parent_artifact_id)
        lora = [a for a in all_arts if a.kind == "lora_adapter"][0]
        lineage = seeded_registry.trace_lineage(lora.artifact_id)
        # Should return at least the LoRA itself + its parent
        assert len(lineage) >= 2
        assert lineage[0].artifact_id == lora.artifact_id  # most recent first


# ===================================================================
# 6. trace_lineage() deep chain (3 levels)
# ===================================================================

class TestTraceLineageDeep:
    def test_three_level_chain(self, registry: ArtifactRegistry):
        # Build: base → lora → gguf
        base = registry.register(
            run_id="r1", kind="model_weights", name="base",
            file_path="/base.bin", file_hash="sha256:l1",
        )
        lora = registry.register(
            run_id="r1", kind="lora_adapter", name="lora",
            file_path="/lora.bin", file_hash="sha256:l2",
            parent_artifact_id=base.artifact_id,
        )
        gguf = registry.register(
            run_id="r1", kind="export_gguf", name="gguf",
            file_path="/out.gguf", file_hash="sha256:l3",
            parent_artifact_id=lora.artifact_id,
        )
        lineage = registry.trace_lineage(gguf.artifact_id)
        assert len(lineage) == 3
        assert lineage[0].artifact_id == gguf.artifact_id
        assert lineage[1].artifact_id == lora.artifact_id
        assert lineage[2].artifact_id == base.artifact_id


# ===================================================================
# 7. trace_lineage() orphan
# ===================================================================

class TestTraceLineageOrphan:
    def test_orphan_returns_self_only(self, registry: ArtifactRegistry):
        art = registry.register(
            run_id="r1", kind="config", name="config",
            file_path="/cfg.json", file_hash="sha256:x",
        )
        lineage = registry.trace_lineage(art.artifact_id)
        assert len(lineage) == 1
        assert lineage[0].artifact_id == art.artifact_id


# ===================================================================
# 8. trace_lineage() broken chain
# ===================================================================

class TestTraceLineageBroken:
    def test_missing_parent_stops_chain(self, registry: ArtifactRegistry):
        child = registry.register(
            run_id="r1", kind="lora_adapter", name="orphan-lora",
            file_path="/lora.bin", file_hash="sha256:x",
            parent_artifact_id="nonexistent-parent-id",
        )
        lineage = registry.trace_lineage(child.artifact_id)
        # Should return only the child — parent not found
        assert len(lineage) == 1
        assert lineage[0].artifact_id == child.artifact_id


# ===================================================================
# 9. verify_integrity() file exists + hash match
# ===================================================================

class TestVerifyIntegrity:
    def test_match(self, registry: ArtifactRegistry, tmp_path):
        # Create a real file
        f = tmp_path / "model.bin"
        content = b"fake model weights"
        f.write_bytes(content)
        real_hash = "sha256:" + hashlib.sha256(content).hexdigest()

        art = registry.register(
            run_id="r1", kind="model_weights", name="m",
            file_path=str(f), file_hash=real_hash,
        )
        result = registry.verify_integrity(art.artifact_id)
        assert result["match"] is True
        assert result["file_exists"] is True

    def test_file_missing(self, registry: ArtifactRegistry):
        art = registry.register(
            run_id="r1", kind="model_weights", name="m",
            file_path="/nonexistent/file.bin", file_hash="sha256:abc",
        )
        result = registry.verify_integrity(art.artifact_id)
        assert result["match"] is False
        assert result["file_exists"] is False

    def test_hash_mismatch(self, registry: ArtifactRegistry, tmp_path):
        f = tmp_path / "model.bin"
        f.write_bytes(b"actual content")
        # Register with WRONG hash
        art = registry.register(
            run_id="r1", kind="model_weights", name="m",
            file_path=str(f), file_hash="sha256:wrong_hash_value",
        )
        result = registry.verify_integrity(art.artifact_id)
        assert result["match"] is False
        assert result["file_exists"] is True

    def test_nonexistent_artifact(self, registry: ArtifactRegistry):
        result = registry.verify_integrity("nonexistent-id")
        assert result["match"] is False
        assert result["error"] == "artifact_not_found"


# ===================================================================
# 10. verify_integrity() file missing (covered above)
# ===================================================================

# ===================================================================
# 11. verify_integrity() hash mismatch (covered above)
# ===================================================================

# ===================================================================
# 12. register() unknown run_id (covered in TestRegister)
# ===================================================================

# ===================================================================
# 13. Empty state
# ===================================================================

class TestEmptyState:
    def test_empty_get(self, registry: ArtifactRegistry):
        assert registry.get("any") is None

    def test_empty_list_for_run(self, registry: ArtifactRegistry):
        assert registry.list_for_run("any") == []

    def test_empty_list_all(self, registry: ArtifactRegistry):
        assert registry.list_all() == []

    def test_empty_trace(self, registry: ArtifactRegistry):
        # trace_lineage for nonexistent artifact
        lineage = registry.trace_lineage("nonexistent")
        assert lineage == []


# ===================================================================
# 14. No direct DSM imports
# ===================================================================

class TestNoDirectImports:
    def test_artifacts_has_no_dsm_core_imports(self):
        import dsm_unsloth.artifacts as mod
        source = open(mod.__file__).read()
        import_lines = [
            line for line in source.splitlines()
            if line.strip().startswith("import ") or line.strip().startswith("from ")
        ]
        for line in import_lines:
            assert "dsm.core" not in line, f"Forbidden import: {line}"
            assert "dsm.agent" not in line, f"Forbidden import: {line}"
            assert "dsm.rr" not in line, f"Forbidden import: {line}"
