"""Standalone ICVP visual perception.

The package is intentionally not imported by the navigation runtime.  The
offline batch entry point lives in :mod:`lightnav.perception.icvp_batch`.
"""

from lightnav.perception.icvp import (
    ICVP_PROMPT,
    ICVP_PROMPT_VERSION,
    ICVP_SCHEMA_VERSION,
    ICVPVLM,
    MAX_TARGETS,
    OUTPUT_CONTRACT,
    OUTPUT_CONTRACT_SHA256,
    PROMPT_SHA256,
    SYSTEM_PROMPT_SHA256,
    TARGET_KEYS,
    TARGET_STATUSES,
    VISIBLE_STATUSES,
    ICVPModelOutput,
    ICVPParseError,
    ICVPTarget,
    ParsedICVP,
    Qwen3VLBackend,
    build_messages,
    load_local_qwen3vl,
    parse_icvp_output,
)

__all__ = [
    "ICVPModelOutput",
    "ICVPParseError",
    "ICVP_PROMPT",
    "ICVP_PROMPT_VERSION",
    "ICVP_SCHEMA_VERSION",
    "ICVPTarget",
    "ICVPVLM",
    "MAX_TARGETS",
    "OUTPUT_CONTRACT",
    "OUTPUT_CONTRACT_SHA256",
    "PROMPT_SHA256",
    "SYSTEM_PROMPT_SHA256",
    "TARGET_KEYS",
    "TARGET_STATUSES",
    "VISIBLE_STATUSES",
    "ParsedICVP",
    "Qwen3VLBackend",
    "build_messages",
    "load_local_qwen3vl",
    "parse_icvp_output",
]
