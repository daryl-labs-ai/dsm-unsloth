# ADR-002: DSM Boundary — Public API Perimeter

| Field | Value |
|-------|-------|
| **Status** | Accepted |
| **Date** | 2026-04-10 |
| **Deciders** | DSM × Unsloth integration team |
| **Scope** | dsm-unsloth V0.1 |
| **Supersedes** | — |
| **Related** | ADR-001 (Architecture) |

---

## Context

DSM (within daryl) exposes a layered architecture:

```
┌─────────────────────────────────────┐
│  Upper layers (integrations,        │
│  analytics, identity, lanes,        │
│  sovereignty, orchestrator,         │
│  collective, lifecycle)             │  ← extensible, may evolve
├─────────────────────────────────────┤
│  Public SDK Facade                  │
│  DarylAgent                         │  ← official API for external consumers
│  DSMReadRelay                       │
│  verify_shard / verify_all          │
├─────────────────────────────────────┤
│  Core (FROZEN since March 2026)     │
│  src/dsm/core/models.py             │  ← DO NOT IMPORT directly
│  src/dsm/core/storage.py            │  ← DO NOT IMPORT directly
│  src/dsm/core/shard_segments.py     │  ← DO NOT IMPORT directly
│  src/dsm/core/session.py            │  ← DO NOT IMPORT directly
│  src/dsm/core/security.py           │  ← DO NOT IMPORT directly
│  src/dsm/core/runtime.py            │  ← DO NOT IMPORT directly
│  src/dsm/core/signing.py            │  ← DO NOT IMPORT directly
└─────────────────────────────────────┘
```

dsm-unsloth must interact with DSM exclusively through the public SDK facade. This ADR defines the exact boundary.

---

## Decision

### ✅ ALLOWED imports from `daryl-dsm`

```python
# SDK Facade — primary interaction point
from dsm.agent import DarylAgent

# Read/Query layer — for recall and history
from dsm.rr.relay import DSMReadRelay

# Integrity verification
from dsm.verify import verify_shard, verify_all

# Data models (dataclasses only — for constructing instances, NOT for storage logic)
from dsm.core.models import Entry
```

### ❌ FORBIDDEN imports

```python
# Core storage — append-only engine, hash chain implementation
from dsm.core.storage import Storage           # ❌ FORBIDDEN

# Shard segmentation — internal file layout
from dsm.core.shard_segments import ShardSegmentManager  # ❌ FORBIDDEN

# Session internals — lifecycle state machine
from dsm.core.session import Session, SessionTracker  # ❌ FORBIDDEN

# Security internals — rate limiting, auditing engine
from dsm.core.security import SecurityLayer     # ❌ FORBIDDEN

# Runtime internals — shutdown handlers
from dsm.core.runtime import ShutdownState      # ❌ FORBIDDEN

# Signing internals — key management
from dsm.core.signing import *                   # ❌ FORBIDDEN

# Any other core submodule
from dsm.core.*                                  # ❌ FORBIDDEN (except models.Entry)
```

### Interaction Pattern

All DSM interactions in dsm-unsloth MUST follow this pattern:

```python
# ✅ CORRECT: through DarylAgent public methods
agent = DarylAgent(data_dir=config.dsm_data_dir, agent_id=config.dsm_agent_id)
agent.start(session_label=config.dsm_session_label)
intent_id = agent.intend(action_name="training_event", params={"epoch": 3})
agent.confirm(intent_id=intent_id, result=result, success=True)
agent.end()

# ✅ CORRECT: through DSMReadRelay for reads
relay = DSMReadRelay(data_dir=config.dsm_data_dir)
entries = relay.read_recent(shard_id=shard_id, limit=100)
summary = relay.summary(shard_id=shard_id, max_tokens=4000)

# ✅ CORRECT: through verify functions
result = verify_shard(storage, shard_id)  # via agent.storage()
all_results = verify_all(storage)          # via agent.storage()

# ❌ WRONG: direct storage access
storage = Storage(data_dir="...")          # FORBIDDEN
storage.append(entry)                      # FORBIDDEN
```

---

## Rationale

1. **Frozen core contract**: DSM core is explicitly frozen. Any direct dependency on internals creates fragility.
2. **API stability**: DarylAgent and DSMReadRelay are the documented public interfaces. They are more likely to remain stable across DSM versions.
3. **Testability**: By restricting to public API, we can mock DarylAgent in tests without importing the entire DSM core.
4. **License clarity**: dsm-unsloth only depends on the public contract, reducing surface area for license concerns.

---

## Validation

This boundary is enforced by:

1. **Static analysis**: A CI check (grep or AST-based) that scans dsm-unsloth source for forbidden imports.
2. **Test isolation**: All dsm-unsloth tests mock DarylAgent — they never instantiate real Storage.
3. **Code review**: Any PR touching import statements must pass ADR-002 checklist.

### CI check (to be implemented)

```bash
# Fail if any forbidden import is found
#!/bin/bash
FORBIDDEN=("dsm.core.storage" "dsm.core.shard_segments" "dsm.core.session"
           "dsm.core.security" "dsm.core.runtime" "dsm.core.signing")
for pattern in "${FORBIDDEN[@]}"; do
    if grep -rq "$pattern" src/dsm_unsloth/; then
        echo "❌ FORBIDDEN import found: $pattern"
        exit 1
    fi
done
echo "✅ ADR-002 boundary check passed"
```

---

## Consequences

### Positive
- dsm-unsloth is insulated from DSM core changes.
- Tests are fast (no real storage needed).
- Clear contract — easy to understand and enforce.

### Negative
- Some DSM features may only be accessible through internals (e.g., segmented reading, reconciliation). If needed, request upstream API exposure.
- `DarylAgent.__init__` takes many parameters — we must understand which are required for our use case.

### Risks
- DarylAgent API may change between DSM versions → pin `daryl-dsm>=0.9.0,<1.0` in pyproject.toml.
- Entry dataclass fields may evolve → treat as opaque when reading, explicit when writing.
