"""run_agent — scripted-only MCP tool for spawning a one-shot LLM agent."""

from __future__ import annotations

import functools
import json
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Annotated, Any, cast

import jsonschema  # type: ignore[import-untyped]
import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import BaseModel, ConfigDict, Field, RootModel

from printer.agents.role_run import RoleRunSpec, RoleTools, run_role_agent
from printer.core.readiness import sign_ins, system_harness
from printer.mcp.auth import (
    LOCAL_NONIDEMPOTENT,
    SCRIPTED_ONLY_TAG,
    compute_run_context_tools,
    resolve_run_context_from_request,
    tool_spec,
)
from printer.mcp.run_context import NO_TOOLS, AgentRunContext
from printer.mcp.state import UnifiedResources, get_lifespan_resources
from printer.support.model_config import DEFAULT_CLAUDE_HARNESS, resolve_model
from printer.support.types import AgentHarnessType, AgentRole
from printer.support.utils import generate_id

logger = structlog.get_logger().bind(component="scripted_run_agent")

_MAX_SUBAGENT_DEPTH = 1
_DEFAULT_TIMEOUT_S = 120.0
_MAX_TIMEOUT_S = 600.0


class RunAgentResult(BaseModel):
    """Result of a single ``run_agent`` invocation."""

    model_config = ConfigDict(extra="forbid")

    output_text: str = Field(description="The sub-agent's final text output.")
    structured: dict[str, Any] | None = Field(
        default=None,
        description="Validated payload when output_schema was supplied; otherwise None.",
    )
    model: str = Field(description="The model the sub-agent ran with.")
    duration_ms: int = Field(description="Wall-clock duration of the sub-agent run.")
    success: bool = Field(description="Whether the sub-agent completed without error.")
    error: str = Field(default="", description="Error message if success is False.")


def _model_for_schema(schema: dict[str, Any]) -> type[BaseModel]:
    """JSON Schema → Pydantic class whose schema/validation are the user's schema."""
    return _model_for_schema_cached(json.dumps(schema, sort_keys=True))


@functools.lru_cache(maxsize=64)
def _model_for_schema_cached(schema_json: str) -> type[BaseModel]:
    schema = json.loads(schema_json)

    class _SchemaRoot(RootModel[Any]):
        @classmethod
        def model_json_schema(cls, *_args: Any, **_kw: Any) -> dict[str, Any]:
            return cast(dict[str, Any], schema)

        @classmethod
        def model_validate(cls, obj: Any, *args: Any, **kw: Any) -> _SchemaRoot:
            jsonschema.validate(obj, schema)
            return super().model_validate(obj, *args, **kw)

    return _SchemaRoot


def _child_harness(lifespan: UnifiedResources) -> AgentHarnessType:
    """The harness ``run_agent``'s child runs on. The script's own is scripted, so not
    that: ``MODELS__AGENT__HARNESS`` when it names a model harness, else the one a run no
    strategy decides takes (``system_harness``), else Claude. The machine's own Claude
    Code login isn't asked about: it counts only as that last fallback."""
    configured = lifespan.settings.models.agent.harness
    if configured is not None and configured is not AgentHarnessType.SCRIPTED:
        return configured
    if lifespan.openai_auth is None:
        raise ValueError("run_agent needs the process's OpenAI auth")
    signed_in = sign_ins(
        lifespan.settings, lifespan.credentials, lifespan.openai_auth, claude_code_login=None
    )
    return system_harness(signed_in) or DEFAULT_CLAUDE_HARNESS


@tool_spec(LOCAL_NONIDEMPOTENT, tags=frozenset({SCRIPTED_ONLY_TAG}))
async def run_agent(
    prompt: Annotated[
        str,
        Field(
            description="The task for the sub-agent. Be specific — what to research, "
            "estimate, summarize, or extract.",
            max_length=20_000,
        ),
    ],
    ctx: Context,
    system_prompt: Annotated[
        str,
        Field(
            default="",
            description="Optional system instructions for the sub-agent (style, "
            "format, constraints).",
            max_length=10_000,
        ),
    ] = "",
    tools: Annotated[
        list[str] | None,
        Field(
            default=None,
            description="MCP tool names to grant the sub-agent. Default (None) inherits "
            "the parent script's full toolset. Pass `[]` to grant none of Printer's tools "
            "(the harness's built-in ones stay). A name outside the parent's allowed set "
            "is an error.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        Field(
            default=None,
            description="Override the default sub-agent model. None uses the agent-role "
            "default for the chosen harness.",
        ),
    ] = None,
    timeout_seconds: Annotated[
        float,
        Field(
            default=_DEFAULT_TIMEOUT_S,
            gt=0,
            le=_MAX_TIMEOUT_S,
            description="Per-call timeout for the sub-agent.",
        ),
    ] = _DEFAULT_TIMEOUT_S,
    output_schema: Annotated[
        dict[str, Any] | None,
        Field(
            default=None,
            description="JSON Schema (top-level type=object) the sub-agent must conform "
            "to. When set, the validated payload is returned in RunAgentResult.structured.",
        ),
    ] = None,
) -> RunAgentResult:
    """Spawn a single-shot LLM agent. Returns its text output.

    Use for discrete reasoning tasks: probability estimates, summarization,
    structured extraction, light research.
    """
    lifespan = get_lifespan_resources(ctx)
    parent = resolve_run_context_from_request(lifespan.registry)
    if parent is None:
        raise ToolError("missing or invalid session context")

    if parent.subagent_depth >= _MAX_SUBAGENT_DEPTH:
        raise ToolError(
            f"run_agent already nested at depth {parent.subagent_depth} "
            f"(max {_MAX_SUBAGENT_DEPTH}); sub-agents cannot recursively spawn sub-agents"
        )

    if model is not None and not model.strip():
        raise ToolError("model, if provided, must be a non-empty string")

    if output_schema is not None:
        if output_schema.get("type") != "object":
            raise ToolError("output_schema must have top-level type='object'")
        try:
            jsonschema.Draft202012Validator.check_schema(output_schema)
        except jsonschema.SchemaError as e:
            raise ToolError(f"output_schema is not a valid JSON Schema: {e.message}") from e

    permitted = _resolve_permitted_tools(lifespan, parent, tools)

    output_model = _model_for_schema(output_schema) if output_schema is not None else None

    sub_harness_type = _child_harness(lifespan)
    resolved_model, sub_effort = resolve_model(
        AgentRole.AGENT, sub_harness_type, defaults=lifespan.settings.models
    )
    sub_model = model or resolved_model
    harness = lifespan.get_harness(sub_harness_type, sub_model, sub_effort)

    # Pre-allocate so subagent_name can embed it before the agent_run row opens.
    run_id = generate_id()
    sub_context = replace(
        parent,
        only_these_tools=tuple(permitted) or NO_TOOLS,
        additional_enabled_tools=(),
        additional_disabled_tools=(),
        subagent_name=f"{run_agent.__name__}[{run_id[:8]}]",
        subagent_depth=parent.subagent_depth + 1,
        # Spends from the delegate share of the script's shared ledger. The
        # scripted parent itself is exempt from budget enforcement; this child
        # runs on an LLM harness and is not.
        delegated=True,
        harness=sub_harness_type,
        model=sub_model,
        effort=sub_effort,
    )
    started = time.monotonic()
    result = await run_role_agent(
        spec=RoleRunSpec(
            role=AgentRole.SCRIPT_AGENT,
            harness=harness,
            user_prompt=prompt,
            system_prompt=system_prompt,
            output_model=output_model,
            timeout=timeout_seconds,
        ),
        session_id=parent.session_id,
        cycle_id=parent.cycle_id,
        settings=lifespan.settings,
        store=lifespan.tracker,
        log=logger,
        tools=RoleTools(
            run_context=sub_context,
            registry=lifespan.registry,
            mcp_http_url=lifespan.mcp_http_url,
        ),
        subagents=(),
        run_id=run_id,
        parent_run_id=parent.run_id,
    )
    duration_ms = int((time.monotonic() - started) * 1000)
    structured: dict[str, Any] | None = None
    if output_schema is not None and isinstance(result.parsed, BaseModel):
        structured = result.parsed.model_dump(mode="json")
    run_result = RunAgentResult(
        output_text=result.output,
        structured=structured,
        model=harness.model,
        duration_ms=duration_ms,
        success=result.success,
        error=result.error or "",
    )
    # Unconditionally persist the envelope (success/error/duration/model) so
    # /runs/{id} shows wrapped output regardless of schema.
    await lifespan.tracker.update_agent_run(result.run_id, result_json=run_result.model_dump_json())
    return run_result


def _resolve_permitted_tools(
    lifespan: UnifiedResources,
    parent: AgentRunContext,
    tools: list[str] | None,
) -> list[str]:
    """None → inherit; ``[]`` → none; list → each must be visible to the parent.

    ``run_agent`` is always stripped (no recursion via the allowlist).
    """
    self_name = run_agent.__name__
    visible = [
        name
        for name in compute_run_context_tools(lifespan.registry, parent, lifespan.settings)
        if name != self_name
    ]
    if tools is None:
        return visible
    requested = [name for name in tools if name != self_name]
    unknown = [name for name in requested if name not in lifespan.registry.tool_catalog]
    if unknown:
        raise ToolError(f"unknown tools: {unknown}")
    allowed = set(visible)
    rejected = [name for name in requested if name not in allowed]
    if rejected:
        raise ToolError(f"requested tools not allowed by parent strategy's permissions: {rejected}")
    return requested


SCRIPTED_TOOLS: tuple[Callable[..., Any], ...] = (run_agent,)
