"""Span-Grounded Landmark Decomposition (SGLD).

An offline instruction-parsing layer that sits *upstream* of the LightNav C-arm
memory admission.  It converts one navigation instruction into a validated,
span-grounded landmark plan and a set of perception queries.  It does not import
the navigation runtime, does not modify the C-arm memory admission, does not
inject anything into the LightNav prompt and does not execute an action.

See ``docs/INSTRUCTION_DECOMPOSITION.md`` for the design and the four-Episode
validation report.
"""

from lightnav.instruction.landmark_decomposer import (
    BackendOutputError,
    CallableBackend,
    DecompositionBackend,
    InstructionParseCache,
    LandmarkDecomposer,
    RuleBasedProposer,
    decompose_instruction,
    parse_backend_json,
)
from lightnav.instruction.query_compiler import (
    CompiledQueries,
    PerceptionTask,
    QueryCompiler,
    compile_queries,
    invalid_object_query_count,
)
from lightnav.instruction.schema import (
    SCHEMA_VERSION,
    Action,
    Attribute,
    Constraint,
    EntityRef,
    InstructionParse,
    Landmark,
    Mention,
    Normalization,
    OcrText,
    RejectedCandidate,
    Relation,
    SchemaError,
    Segment,
    StopCondition,
    validate_parse,
)

__all__ = [
    "SCHEMA_VERSION",
    "Action",
    "Attribute",
    "BackendOutputError",
    "CallableBackend",
    "CompiledQueries",
    "Constraint",
    "DecompositionBackend",
    "EntityRef",
    "InstructionParse",
    "InstructionParseCache",
    "Landmark",
    "LandmarkDecomposer",
    "Mention",
    "Normalization",
    "OcrText",
    "PerceptionTask",
    "QueryCompiler",
    "RejectedCandidate",
    "Relation",
    "RuleBasedProposer",
    "SchemaError",
    "Segment",
    "StopCondition",
    "compile_queries",
    "decompose_instruction",
    "invalid_object_query_count",
    "parse_backend_json",
    "validate_parse",
]
