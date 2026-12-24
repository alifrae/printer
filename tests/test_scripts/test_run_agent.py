"""A scripted cycle that starts a model run through run_agent, end to end: the script's
typed call, the real MCP server, a fake child harness, and the child's own tool calls."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from printer.config import RiskLimits
from printer.core.virtual_book import VirtualBook
from printer.harnesses.base import AgentResult
from printer.harnesses.custom.mcp_client import MCPClient
from printer.harnesses.models import CycleReport
from printer.harnesses.scripted import ScriptedHarness
from printer.mcp.host import build_tool_catalog
from printer.mcp.run_context import (
    AgentRunContext,
    McpConfig,
    RunContextRegistry,
    StrategyToolFilters,
)
from printer.mcp.server import create_unified_mcp
from printer.mcp.state import UnifiedResources
from printer.scripted.base import Script, ScriptContext
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from printer.tracking.store import TrackingStore
from printer.trading.models import Order, OrderSide, OrderStatus, OrderType, Quote, TimeInForce
from tests.agent_fakes import FakeOpenAIAuth
from tests.helpers import (
    UNCONFINED,
    BlockCaptureSink,
    loopback_socket,
    make_settings,
    mock_alpaca_client,
    running_mcp_server,
)

_SCHEMA = {
    "type": "object",
    "properties": {"probability": {"type": "number"}},
    "required": ["probability"],
}


class _AskTheModel(Script):
    def __init__(self, config: dict[str, Any]) -> None:
        pass

    async def cycle(self, ctx: ScriptContext) -> CycleReport:
        result = await ctx.tools.run_agent(
            prompt="Estimate it, then size it.", output_schema=_SCHEMA
        )
        return CycleReport(summary=f"{result.structured}", next_cycle_plan="", wait_seconds=600)


class _ChildModel:
    """Stands in for the model run_agent starts: buys twice with its own bearer, once
    within the session's max order value and once over it, then reports."""

    harness_type = AgentHarnessType.CLAUDE_AGENT_SDK
    model = "fake-model"
    effort = "low"
    credentials = None

    def __init__(self) -> None:
        self.tools: set[str] = set()
        self.orders: list[Any] = []

    async def run(
        self, *, mcp_config: McpConfig, output_model: type[BaseModel], **_: Any
    ) -> AgentResult:
        async with MCPClient(
            url=mcp_config.trading_url, bearer_token=mcp_config.bearer_token
        ) as mcp:
            self.tools = {d.name for d in mcp.list_descriptors()}
            for notional in (150, 500):
                args = {"symbol": "SPY", "side": "buy", "notional": notional}
                self.orders.append(await mcp.call_tool("place_stock_order", args))
        return AgentResult(
            output="",
            exit_code=0,
            structured_output=output_model.model_validate({"probability": 0.6}),
        )


async def test_a_scripted_cycle_gets_its_model_runs_answer(
    tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    child = _ChildModel()
    monkeypatch.setattr("printer.harnesses.base.create_harness", lambda *_a, **_kw: child)
    broker = mock_alpaca_client()
    broker.estimate_fee = Mock(return_value=Decimal("0"))  # sync on the real broker
    broker.submit_order.return_value = Order(
        id="ord-1",
        symbol="SPY",
        qty=Decimal("0.25"),
        filled_qty=Decimal("0"),
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.DAY,
        status=OrderStatus.ACCEPTED,
        submitted_at=datetime.now(UTC),
    )
    market_data = AsyncMock()
    market_data.get_latest_quote.return_value = Quote(
        symbol="SPY",
        bid_price=Decimal("600"),
        ask_price=Decimal("600"),
        bid_size=Decimal("100"),
        ask_size=Decimal("100"),
    )
    sock, port = loopback_socket()
    url = f"http://127.0.0.1:{port}/mcp"
    settings = make_settings()
    registry = RunContextRegistry()
    mcp = create_unified_mcp(
        UnifiedResources(
            settings=settings,
            tracker=tracking_store,
            virtual_book=VirtualBook(store=tracking_store),
            registry=registry,
            mcp_http_url=url,
            brokers={MarketType.STOCKS: broker},
            market_data={MarketType.STOCKS: market_data},
            openai_auth=FakeOpenAIAuth(),
        )
    )
    registry.set_tool_catalog(await build_tool_catalog(mcp))
    await tracking_store.create_session("sess-1", "script-llm", "scripted", "rules")
    script = AgentRunContext(
        cycle_id="cyc-1",
        session_id="sess-1",
        strategy_name="script-llm",
        read_only=False,
        risk_overrides=RiskLimits(max_order_value=Decimal("200")),
        unrestricted=False,
        capital_allocation=Decimal("1000"),
        harness=AgentHarnessType.SCRIPTED,
        model="rules",
        effort="n/a",
        market_types=frozenset({MarketType.STOCKS}),
        role=AgentRole.AGENT,
        run_id="cyc-1",
        strategy_tools=StrategyToolFilters(),
    )
    token = registry.register(script, settings)

    async with running_mcp_server(mcp, sock):
        result = await ScriptedHarness(script_class=_AskTheModel, config={}).run(
            "",
            McpConfig.for_trading(url, token),
            "sess-1",
            spawn=UNCONFINED,
            output=BlockCaptureSink(),
        )

    assert result.structured_output == CycleReport(
        summary="{'probability': 0.6}", next_cycle_plan="", wait_seconds=600
    )
    assert "place_stock_order" in child.tools
    assert "run_agent" not in child.tools
    within, over = child.orders
    assert not within.is_error
    assert over.is_error and "max_order_value" in over.text
    broker.submit_order.assert_awaited_once()
