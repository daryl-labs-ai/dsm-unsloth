"""Configuration management for dsm-unsloth.

Immutable configuration dataclass with YAML/TOML file loading support.
No external dependencies — uses stdlib only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class UnslothDSMConfig:
    """Immutable configuration for the DSM × Unsloth bridge.

    All fields have sensible defaults. Override via:
    - Constructor: UnslothDSMConfig(dsm_agent_id="my-agent")
    - File: load_config("path/to/config.yaml")
    """

    dsm_data_dir: str = "~/.dsm-unsloth-data"
    dsm_agent_id: str = "unsloth-trainer"
    dsm_session_label: str = "unsloth-finetune"
    verify_on_start: bool = True
    verify_on_stop: bool = True
    auto_register_artifacts: bool = True


def validate_config(config: UnslothDSMConfig) -> list[str]:
    """Validate a config, returning a list of error messages.

    Returns an empty list if the config is valid.
    """
    errors: list[str] = []

    if not config.dsm_agent_id or not config.dsm_agent_id.strip():
        errors.append("dsm_agent_id must be a non-empty string")

    if not config.dsm_data_dir or not config.dsm_data_dir.strip():
        errors.append("dsm_data_dir must be a non-empty string")

    return errors


def load_config(config_path: Optional[str] = None) -> UnslothDSMConfig:
    """Load configuration from a YAML or TOML file.

    Supported formats:
    - .yaml / .yml — parsed as flat key-value pairs
    - .toml — parsed with tomllib (Python 3.11+) or toml (fallback)

    If the file doesn't exist or config_path is None, returns defaults.

    Args:
        config_path: Path to config file. None = use defaults.

    Returns:
        UnslothDSMConfig with values from file (defaults for missing keys).
    """
    if config_path is None:
        return UnslothDSMConfig()

    path = Path(config_path)
    if not path.exists():
        return UnslothDSMConfig()

    # Read raw content
    content = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()

    # Parse based on format
    if suffix in (".yaml", ".yml"):
        data = _parse_yaml(content)
    elif suffix == ".toml":
        data = _parse_toml(content)
    else:
        # Unknown format — return defaults
        return UnslothDSMConfig()

    # Build config, using defaults for any missing keys
    known_fields = {f.name for f in UnslothDSMConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in known_fields}

    return UnslothDSMConfig(**filtered)


# ---------------------------------------------------------------------------
# Private parsers — stdlib only
# ---------------------------------------------------------------------------

def _parse_yaml(content: str) -> dict:
    """Parse a simple flat YAML file (no nested structures).

    Uses stdlib only — no PyYAML dependency.
    Handles: key: value pairs, booleans, numbers, quoted strings.

    WARNING: This is a minimal parser for flat key-value YAML only.
    It does NOT support nested objects, lists, anchors, or multi-doc YAML.
    For advanced YAML, install PyYAML and use yaml.safe_load() directly.
    """
    result: dict = {}
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()

        # Parse value types
        if value.lower() in ("true", "yes", "on"):
            result[key] = True
        elif value.lower() in ("false", "no", "off"):
            result[key] = False
        elif value.startswith('"') and value.endswith('"'):
            result[key] = value[1:-1]
        elif value.startswith("'") and value.endswith("'"):
            result[key] = value[1:-1]
        else:
            # Try int, then float, then keep as string
            try:
                result[key] = int(value)
            except ValueError:
                try:
                    result[key] = float(value)
                except ValueError:
                    result[key] = value

    return result


def _parse_toml(content: str) -> dict:
    """Parse a simple flat TOML file (no sections).

    Uses tomllib (Python 3.11+) if available, otherwise a simple parser.
    """
    try:
        import tomllib  # Python 3.11+
        return tomllib.loads(content)
    except ImportError:
        pass

    try:
        import tomli as tomllib  # type: ignore[no-redef]
        return tomllib.loads(content)
    except ImportError:
        pass

    # Fallback: simple parser for flat TOML
    return _parse_yaml(content)  # Good enough for flat key = "value" pairs
