"""Unsloth integration package — HF TrainerCallback for DSM.

This package provides the bridge between HuggingFace training callbacks
and DSM memory. The core component is DSMCallback(TrainerCallback).

Design:
    - DSMCallback receives HF trainer events
    - Translates them to DSM actions via TrainingTracker + UnslothDSMBridge
    - No Unsloth imports — only HF TrainerCallback interface
    - No direct DSM imports — only via DSMBackendProtocol
"""

from dsm_unsloth.integrations.dsm_callback import DSMCallback

__all__ = ["DSMCallback"]
