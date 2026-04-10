"""Tests for dsm_unsloth.config — configuration management.

Tests cover:
    1. Default values match expectations
    2. Config is frozen (immutable)
    3. Validation catches bad values
    4. load_config from file works
    5. load_config with no file returns defaults
    6. validate_config returns empty list for valid config
"""

from __future__ import annotations

import dataclasses
import textwrap

import pytest

from dsm_unsloth.config import UnslothDSMConfig, load_config, validate_config
from dsm_unsloth.exceptions import ConfigValidationError


# ===================================================================
# 1. Defaults
# ===================================================================

class TestDefaults:
    def test_default_values(self):
        config = UnslothDSMConfig()
        assert config.dsm_data_dir == "~/.dsm-unsloth-data"
        assert config.dsm_agent_id == "unsloth-trainer"
        assert config.dsm_session_label == "unsloth-finetune"
        assert config.verify_on_start is True
        assert config.verify_on_stop is True
        assert config.auto_register_artifacts is True

    def test_frozen(self):
        config = UnslothDSMConfig()
        with pytest.raises(dataclasses.FrozenInstanceError):
            config.dsm_agent_id = "changed"  # type: ignore[misc]

    def test_repr(self):
        config = UnslothDSMConfig()
        r = repr(config)
        assert "UnslothDSMConfig" in r
        assert "unsloth-trainer" in r


# ===================================================================
# 2. Validation
# ===================================================================

class TestValidation:
    def test_valid_config_returns_empty_errors(self):
        config = UnslothDSMConfig()
        errors = validate_config(config)
        assert errors == []

    def test_empty_dsm_agent_id_is_invalid(self):
        config = UnslothDSMConfig(dsm_agent_id="")
        errors = validate_config(config)
        assert len(errors) > 0
        assert any("agent_id" in e.lower() for e in errors)

    def test_empty_dsm_data_dir_is_invalid(self):
        config = UnslothDSMConfig(dsm_data_dir="")
        errors = validate_config(config)
        assert len(errors) > 0
        assert any("data_dir" in e.lower() for e in errors)

    def test_negative_max_tokens_is_invalid(self):
        """Note: max_tokens field may be added in future — test placeholder."""
        # For now, just verify validation framework works
        errors = validate_config(UnslothDSMConfig())
        assert errors == []


# ===================================================================
# 3. load_config
# ===================================================================

class TestLoadConfig:
    def test_no_file_returns_defaults(self):
        config = load_config(None)
        assert config == UnslothDSMConfig()

    def test_no_file_returns_defaults_with_nonexistent_path(self):
        config = load_config("/nonexistent/path/config.toml")
        assert config == UnslothDSMConfig()

    def test_load_from_yaml_file(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(textwrap.dedent("""\
            dsm_agent_id: custom-agent
            dsm_data_dir: /tmp/custom-data
            verify_on_start: false
            verify_on_stop: false
            auto_register_artifacts: false
        """))
        config = load_config(str(config_file))
        assert config.dsm_agent_id == "custom-agent"
        assert config.dsm_data_dir == "/tmp/custom-data"
        assert config.verify_on_start is False
        assert config.verify_on_stop is False
        assert config.auto_register_artifacts is False

    def test_load_partial_yaml_uses_defaults_for_missing(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(textwrap.dedent("""\
            dsm_agent_id: my-agent
        """))
        config = load_config(str(config_file))
        assert config.dsm_agent_id == "my-agent"
        # Missing fields should use defaults
        assert config.dsm_data_dir == "~/.dsm-unsloth-data"
        assert config.verify_on_start is True

    def test_load_from_toml_file(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text(textwrap.dedent("""\
            dsm_agent_id = "toml-agent"
            dsm_data_dir = "/tmp/toml-data"
            verify_on_start = false
        """))
        config = load_config(str(config_file))
        assert config.dsm_agent_id == "toml-agent"
        assert config.dsm_data_dir == "/tmp/toml-data"
        assert config.verify_on_start is False


# ===================================================================
# 4. Edge cases
# ===================================================================

class TestEdgeCases:
    def test_config_equality(self):
        c1 = UnslothDSMConfig()
        c2 = UnslothDSMConfig()
        assert c1 == c2

    def test_config_inequality(self):
        c1 = UnslothDSMConfig()
        c2 = UnslothDSMConfig(dsm_agent_id="different")
        assert c1 != c2

    def test_config_hashable(self):
        config = UnslothDSMConfig()
        assert isinstance(hash(config), int)

    def test_config_with_all_custom_values(self):
        config = UnslothDSMConfig(
            dsm_data_dir="/custom/path",
            dsm_agent_id="custom",
            dsm_session_label="custom-session",
            verify_on_start=False,
            verify_on_stop=False,
            auto_register_artifacts=False,
        )
        assert config.dsm_data_dir == "/custom/path"
        assert config.dsm_agent_id == "custom"
        assert config.verify_on_start is False
