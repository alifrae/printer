"""Per-caller schema for ``submit_output``.

``submit_output`` advertises a generic ``output: dict`` input — its real shape
(``CycleReport`` etc.) is chosen per session and only reaches the model via the
system prompt, so the API's structured tool-use isn't constrained to the right
object and the model occasionally stringifies it. This middleware rewrites the
*advertised* ``inputSchema`` per request from the caller's ``output_model``
(``report_schema``) so the schema the model sees on the tool matches the
session's actual model. Call-time validation in the tool impl is
unchanged — this only changes the ``tools/list`` response.

The tool set MAY vary by the authorization on the request (per the MCP spec), so
keying on the bearer token's run context is spec-compliant.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mcp.types as mt
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext

from printer.agents.sleep.watcher_spec import WATCH_SCRIPT_FIELDS, WatcherSpec
from printer.mcp.auth import resolve_run_context_from_request
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastmcp.tools import Tool
    from pydantic import BaseModel

    from printer.mcp.run_context import RunContextRegistry


def report_schema(output_model: type[BaseModel], *, unrestricted: bool) -> dict[str, Any]:
    """*output_model*'s JSON schema as an agent is shown it. A deployment without
    code execution runs no watch script, so its agents aren't shown the fields."""
    schema = output_model.model_json_schema()
    watcher = schema.get("$defs", {}).get(WatcherSpec.__name__)
    if not unrestricted and watcher is not None:
        for name in WATCH_SCRIPT_FIELDS:
            del watcher["properties"][name]
    return schema


def wrap_output(schema: dict[str, Any]) -> dict[str, Any]:
    """Wrap a model's JSON schema as the ``submit_output(output=...)`` input.

    Keeps the ``output`` wrapper (so the tool's ``output: dict`` signature is
    unchanged) but types it to the real model. ``$defs`` move to the wrapper
    root — ``$ref``s are root-relative (``#/$defs/...``), so they must resolve
    against the advertised schema's root, not the nested ``output`` object.
    """
    inner = {k: v for k, v in schema.items() if k != "$defs"}
    wrapped: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["output"],
        "properties": {"output": inner},
    }
    if "$defs" in schema:
        wrapped["$defs"] = schema["$defs"]
    return wrapped


class SubmitOutputSchemaMiddleware(Middleware):
    """Rewrites ``submit_output``'s advertised input schema to the caller's model."""

    def __init__(self, registry: RunContextRegistry) -> None:
        self._registry = registry

    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        tools = await call_next(context)
        run_context = resolve_run_context_from_request(self._registry)
        if run_context is None or run_context.output_model is None:
            return tools
        schema = wrap_output(
            report_schema(run_context.output_model, unrestricted=run_context.unrestricted)
        )
        return [
            tool.model_copy(update={"parameters": schema}) if tool.name == SUBMIT_FN_NAME else tool
            for tool in tools
        ]
