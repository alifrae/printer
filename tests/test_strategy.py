"""Strategy loading tests."""

from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import structlog
import yaml

from printer.config import RiskLimits
from printer.core.strategy import (
    SkippedStrategy,
    Strategy,
    StrategyFileError,
    StrategyNotFoundError,
    StrategyOverrides,
    list_strategies,
    load_strategy,
    strategy_catalog,
)
from printer.support.model_config import RoleConfig, resolved_agent_model
from printer.support.paths import PROJECT_ROOT
from printer.support.types import AgentHarnessType, MarketType, TradingMode
from printer.trading.models import OrderSide, Position, build_strategy_account
from tests.helpers import make_strategy

_MODEL_PREFIX = {
    AgentHarnessType.CLAUDE_AGENT_SDK: "claude-",
    AgentHarnessType.CODEX: "gpt-",
    AgentHarnessType.CUSTOM_OPENAI: "gpt-",
}


class TestLoadStrategy:
    def test_test_dir_holds_only_test_strategies(self) -> None:
        """A test strategy's run context is read-only, so nothing in strategies/_test
        (dry runs, validations) can place orders."""
        names = [path.stem for path in (PROJECT_ROOT / "strategies" / "_test").glob("*.yml")]
        assert names
        assert all(load_strategy(name).test for name in names)

    def test_loads_noop_strategy(self) -> None:
        strategy = load_strategy("noop")
        assert strategy.name == "noop"
        assert strategy.harness == AgentHarnessType.NOOP
        assert strategy.model == ""  # resolved at run creation, not load
        assert len(strategy.strategy) > 0

    def test_loads_example_strategy(self) -> None:
        strategy = load_strategy("example-stock-trader")
        assert strategy.name == "example-stock-trader"

    @pytest.mark.parametrize("name", list_strategies())
    def test_all_strategies_load(self, name: str) -> None:
        """Every strategy YAML in strategies/ must parse and pass Pydantic validation."""
        strategy = load_strategy(name)
        assert strategy.name == name
        # SCRIPTED strategies don't carry a thesis prompt — the script class is the strategy.
        if strategy.harness != AgentHarnessType.SCRIPTED:
            assert len(strategy.strategy) > 0

    @pytest.mark.parametrize("name", list_strategies())
    def test_agent_model_fits_its_harness(self, name: str) -> None:
        """An `extends` variant inherits `model:` with everything else, so a base
        that pins a Claude model hands that id to a variant on a GPT harness."""
        strategy = load_strategy(name)
        prefix = _MODEL_PREFIX.get(strategy.harness)
        if prefix is None:  # noop and scripted strategies run no model
            return
        model = resolved_agent_model(strategy.model, strategy.harness, None)
        assert model.startswith(prefix)

    def test_missing_strategy_raises(self) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            load_strategy("nonexistent-strategy")

    def test_missing_strategy_lists_available(self) -> None:
        with pytest.raises(FileNotFoundError, match="noop"):
            load_strategy("nonexistent-strategy")


class TestListStrategies:
    def test_lists_available_strategies(self) -> None:
        strategies = list_strategies()
        assert "noop" in strategies
        assert "example-stock-trader" in strategies

    def test_returns_sorted(self) -> None:
        strategies = list_strategies()
        assert strategies == sorted(strategies)


class TestStrategyCatalog:
    def test_returns_strategy_objects(self) -> None:
        catalog = strategy_catalog()
        assert len(catalog.strategies) > 0
        assert catalog.skipped == []
        for s in catalog.strategies:
            assert isinstance(s, Strategy)
            assert s.name
            if s.harness != AgentHarnessType.SCRIPTED:
                assert s.strategy

    def test_skips_malformed_strategies(self, tmp_path: Path) -> None:
        """A malformed YAML file should not crash the entire listing."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()

        # Valid strategy
        (strategies_dir / "good.yml").write_text(
            "name: good\nharness: claude_agent_sdk\nmodel: opus\nstrategy: do stuff\n"
        )
        # Malformed strategy (missing its required harness)
        (strategies_dir / "bad.yml").write_text("name: bad\n")

        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            catalog = strategy_catalog()
        assert [s.name for s in catalog.strategies] == ["good"]
        assert catalog.skipped == [
            SkippedStrategy("bad.yml", "It has no harness, which is required")
        ]

    def test_a_skipped_file_is_named_under_the_directory_and_its_reason_has_no_path(
        self, tmp_path: Path
    ) -> None:
        """The start dialog shows these: on a phone a full path ran to six lines."""
        strategies_dir = tmp_path / "strategies"
        (strategies_dir / "examples").mkdir(parents=True)
        files = {
            "example-bad.yml": "name: example-bad\n",
            "example-broken.yml": "name: [unclosed\n",
            "example-child.yml": "name: example-child\nextends: example-gone\n",
            "examples/example-copy.v2.yml": "name: example-copy.v2\nharness: noop\n",
            "examples/example-renamed.yml": "name: example-original\nharness: noop\n",
        }
        for rel, text in files.items():
            (strategies_dir / rel).write_text(text)

        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            skipped = strategy_catalog().skipped

        assert [s.file for s in skipped] == list(files)
        reasons = dict(skipped)
        assert reasons["example-bad.yml"] == "It has no harness, which is required"
        assert reasons["example-broken.yml"].startswith("It has invalid YAML at line ")
        assert reasons["example-child.yml"] == "It extends 'example-gone', which wasn't found"
        assert reasons["examples/example-copy.v2.yml"] == (
            "Invalid strategy name: 'example-copy.v2'. A name starts with a letter or digit "
            "and has only letters, digits, '-' and '_'."
        )
        assert reasons["examples/example-renamed.yml"] == (
            "It has name 'example-original', but a strategy's name must match its "
            "filename. Set its name line to: name: example-renamed"
        )
        assert not [s for s in skipped if str(tmp_path) in s.reason]

    @pytest.mark.parametrize(
        ("files", "lead"),
        [
            (
                {"example-child.yml": 'name: example-child\nextends: "../example-evil"\n'},
                "It extends '../example-evil', which",
            ),
            (
                {
                    "example-child.yml": "name: example-child\nextends: example-base\n",
                    "example-base.yml": 'name: example-base\nextends: "../example-evil"\n',
                },
                "It extends 'example-base', which extends '../example-evil', which",
            ),
        ],
        ids=["its-base", "further-down"],
    )
    def test_an_invalid_name_its_chain_names_isnt_called_its_own(
        self, tmp_path: Path, files: dict[str, str], lead: str
    ) -> None:
        """Its own name is fine; the one its extends: chain names isn't."""
        for name, text in files.items():
            (tmp_path / name).write_text(text)
        with patch("printer.core.strategy._strategies_dir", return_value=tmp_path):
            skipped = dict(strategy_catalog().skipped)
        rule = "a name starts with a letter or digit and has only letters, digits, '-' and '_'."
        assert skipped["example-child.yml"] == f"{lead} isn't a valid strategy name: {rule}"

    @pytest.mark.parametrize(
        ("kind", "text"),
        [
            ("ReaderError", "name: example-reader\x07\n"),
            ("ScannerError", "name: @example-scanner\n"),
            ("ParserError", "name: [example-parser\n"),
            ("ComposerError", "name: *example-composer\n"),
            ("ConstructorError", "name: !!python/object:os.system example-constructor\n"),
        ],
    )
    def test_no_yaml_error_puts_a_path_in_the_reason_or_spans_lines(
        self, tmp_path: Path, kind: str, text: str
    ) -> None:
        """PyYAML's own text, read from a file, names it by its absolute path, over
        several lines: the dialog's reason and the message say it on one line."""
        with pytest.raises(yaml.YAMLError) as raised:
            yaml.safe_load(text)
        assert type(raised.value).__name__ == kind
        (tmp_path / "example-yaml.yml").write_text(text)
        with (
            patch("printer.core.strategy._strategies_dir", return_value=tmp_path),
            structlog.testing.capture_logs() as logs,
        ):
            [(_, reason)] = strategy_catalog().skipped
        [message] = [e["error"] for e in logs if e["event"] == "failed_to_load_strategy"]
        assert reason.startswith("It has invalid YAML")
        assert "example-yaml.yml" not in reason
        assert message == f"Strategy file 'example-yaml.yml' {reason.removeprefix('It ')}"
        assert str(tmp_path) not in message
        assert "\n" not in message

    def test_a_yaml_error_says_where_what_it_was_reading_began(self, tmp_path: Path) -> None:
        """A quote never closed fails at the end of the file: the line that opened it
        is the one to fix."""
        (tmp_path / "example-quote.yml").write_text(
            'name: example-quote\nstrategy: "Example mandate\nharness: noop\n'
        )
        with patch("printer.core.strategy._strategies_dir", return_value=tmp_path):
            [(_, reason)] = strategy_catalog().skipped
        assert reason == (
            "It has invalid YAML at line 4, column 1: found unexpected end of stream "
            "(while scanning a quoted scalar at line 2, column 11)"
        )


class TestLoadStrategyEdgeCases:
    def test_path_traversal_rejected(self, tmp_path: Path) -> None:
        """Strategy names with path traversal components are rejected."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="Invalid strategy name"),
        ):
            load_strategy("../../../etc/passwd")

    def test_unknown_harness_raises(self, tmp_path: Path) -> None:
        """A strategy naming a harness that doesn't exist fails to load, naming the file,
        the field and the harnesses that exist."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "old.yml").write_text(
            "name: old\nharness: no_such_harness\nstrategy: do stuff\n"
        )
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(StrategyFileError) as raised,
        ):
            load_strategy("old")
        assert str(raised.value) == (
            "Strategy file 'old.yml' has an invalid harness: Input should be "
            "'claude_agent_sdk', 'codex', 'noop', 'custom_openai' or 'scripted'"
        )

    def test_a_misspelled_field_names_the_file_the_field_and_the_likely_one(
        self, tmp_path: Path
    ) -> None:
        """Each field the schema refuses is a clause, in place of pydantic's dump; a guess
        only for a top-level field, the one place the candidates are known."""
        strategies_dir = tmp_path / "strategies"
        (strategies_dir / "mine").mkdir(parents=True)
        (strategies_dir / "mine" / "typo.yml").write_text(
            "name: typo\nharness: noop\nstrategy: do stuff\ncapitol_allocation: 1000\n"
            "default_interval_seconds: soon\nrisk:\n  max_exposur: 10\n"
        )
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(StrategyFileError) as raised,
        ):
            load_strategy("typo", trading_mode=TradingMode.PAPER)
        assert str(raised.value) == (
            "Strategy file 'mine/typo.yml' sets risk.max_exposur, but the strategy schema has "
            "no such field; has an invalid default_interval_seconds: Input should be a valid "
            "integer, unable to parse string as an integer; sets capitol_allocation, but the "
            "strategy schema has no such field (did you mean capital_allocation?)"
        )

    def test_invalid_yaml_raises(self, tmp_path: Path) -> None:
        """A strategy file with unparseable YAML raises ValueError."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "broken.yml").write_text("{{{not valid yaml")
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="invalid YAML"),
        ):
            load_strategy("broken")

    def test_non_dict_yaml_raises(self, tmp_path: Path) -> None:
        """A YAML file containing a scalar or list (not a mapping) raises ValueError."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "scalar.yml").write_text('"just a string"')
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="empty or invalid"),
        ):
            load_strategy("scalar")

    def test_empty_yaml_raises(self, tmp_path: Path) -> None:
        """An empty YAML file raises ValueError."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "empty.yml").write_text("")
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="empty or invalid"),
        ):
            load_strategy("empty")

    def test_list_strategies_missing_dir(self, tmp_path: Path) -> None:
        """list_strategies returns empty list when strategies dir doesn't exist."""
        nonexistent = tmp_path / "no-such-dir"
        with patch("printer.core.strategy._strategies_dir", return_value=nonexistent):
            assert list_strategies() == []

    def test_loader_finds_strategies_in_subdirs(self, tmp_path: Path) -> None:
        """Strategies are found recursively across market-type subdirectories."""
        strategies_dir = tmp_path / "strategies"
        (strategies_dir / "stocks").mkdir(parents=True)
        (strategies_dir / "crypto").mkdir(parents=True)
        (strategies_dir / "stocks/foo.yml").write_text(
            "name: foo\nharness: noop\nstrategy: x\nmarkets: [stocks]\n"
        )
        (strategies_dir / "crypto/bar.yml").write_text(
            "name: bar\nharness: noop\nstrategy: x\nmarkets: [crypto]\n"
        )
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            assert sorted(list_strategies()) == ["bar", "foo"]
            assert load_strategy("foo").name == "foo"
            assert load_strategy("bar").name == "bar"

    @pytest.mark.parametrize(
        ("name_line", "found"), [("name: original\n", "has name 'original'"), ("", "has no name")]
    )
    def test_name_must_match_filename(self, tmp_path: Path, name_line: str, found: str) -> None:
        """A session starts from the file and resumes by its `name:`, so a copy that
        kept the original's name would resume on the original's mandate and limits."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "copy.yml").write_text(f"{name_line}harness: noop\nstrategy: x\n")
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="must match its filename") as refused,
        ):
            load_strategy("copy")
        message = str(refused.value)
        assert message.startswith("Strategy file 'copy.yml' ")
        assert found in message
        assert message.endswith("name: copy")

    def test_lookup_matches_the_name_case_and_all(self, tmp_path: Path) -> None:
        """A case-insensitive filesystem (macOS) would find noop.yml for NOOP, and the
        name check would then advise changing its name line to NOOP."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "noop.yml").write_text("name: noop\nharness: noop\nstrategy: x\n")
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(FileNotFoundError, match=r"'NOOP' not found\. Available: \['noop'\]"),
        ):
            load_strategy("NOOP")

    @pytest.mark.parametrize("name", ["no?p", "noo[p]", "no*", "noo[p", "no p", "noop.v2"])
    def test_a_name_outside_letters_digits_dash_and_underscore_is_refused(
        self, tmp_path: Path, name: str
    ) -> None:
        """The lookup is a glob, so "no?p" or "noo[p]" would load noop.yml under another
        name, and the "already running" guard keys on the name asked for."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "noop.yml").write_text("name: noop\nharness: noop\nstrategy: x\n")
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="Invalid strategy name"),
        ):
            load_strategy(name)

    def test_basename_collision_across_subdirs_rejected(self, tmp_path: Path) -> None:
        """Two YAMLs sharing a stem across subdirs raise a clear error."""
        strategies_dir = tmp_path / "strategies"
        (strategies_dir / "stocks").mkdir(parents=True)
        (strategies_dir / "crypto").mkdir(parents=True)
        (strategies_dir / "stocks/dup.yml").write_text(
            "name: dup\nharness: noop\nstrategy: x\nmarkets: [stocks]\n"
        )
        (strategies_dir / "crypto/dup.yml").write_text(
            "name: dup\nharness: noop\nstrategy: x\nmarkets: [crypto]\n"
        )
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="ambiguous"),
        ):
            load_strategy("dup")


class TestStrategyExtends:
    @staticmethod
    def _base(strategies_dir: Path) -> None:
        (strategies_dir / "base.yml").write_text(
            "name: base\n"
            "harness: claude_agent_sdk\n"
            "model: opus\n"
            "markets: [stocks]\n"
            "capital_allocation: 15000\n"
            "strategy: trade the dip\n"
        )

    def test_variant_inherits_base_fields(self, tmp_path: Path) -> None:
        """A variant overriding only name/harness/model inherits the rest of the base."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        self._base(strategies_dir)
        (strategies_dir / "variant.yml").write_text(
            "name: variant\nextends: base\nharness: codex\nmodel: gpt-5.5\n"
        )
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            variant = load_strategy("variant")
        assert variant.name == "variant"
        assert variant.harness == AgentHarnessType.CODEX
        assert variant.model == "gpt-5.5"
        # Inherited verbatim from base.
        assert variant.strategy == "trade the dip"
        assert variant.capital_allocation == Decimal("15000")
        assert variant.markets == [MarketType.STOCKS]

    def test_loads_from_a_given_strategies_tree(self, tmp_path: Path) -> None:
        """A frozen tree resolves its own `extends` chain, independent of the project's."""
        then, now = tmp_path / "then", tmp_path / "now"
        for tree, text in ((then, "trade the dip"), (now, "buy the index")):
            tree.mkdir()
            (tree / "base.yml").write_text(
                f"name: base\nharness: claude_agent_sdk\nmodel: opus\nstrategy: {text}\n"
            )
            (tree / "variant.yml").write_text("name: variant\nextends: base\nmodel: sonnet\n")

        assert load_strategy("variant", strategies_dir=then).strategy == "trade the dip"
        assert load_strategy("variant", strategies_dir=now).strategy == "buy the index"

    def test_child_scalar_replaces_base_key(self, tmp_path: Path) -> None:
        """A child scalar overrides the base value; other base keys are untouched."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        self._base(strategies_dir)
        (strategies_dir / "variant.yml").write_text(
            "name: variant\nextends: base\ncapital_allocation: 500\n"
        )
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            variant = load_strategy("variant")
        assert variant.capital_allocation == Decimal("500")
        assert variant.harness == AgentHarnessType.CLAUDE_AGENT_SDK  # untouched

    def test_variant_risk_deep_merges(self, tmp_path: Path) -> None:
        """A nested `risk:` block merges key-by-key — overriding one limit keeps the rest."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "base.yml").write_text(
            "name: base\n"
            "harness: claude_agent_sdk\n"
            "model: opus\n"
            "markets: [stocks]\n"
            "strategy: trade the dip\n"
            "risk:\n"
            "  max_exposure: 15000\n"
            "  max_positions: 5\n"
        )
        (strategies_dir / "variant.yml").write_text(
            "name: variant\nextends: base\nrisk:\n  max_positions: 2\n"
        )
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            variant = load_strategy("variant")
        assert variant.risk is not None
        assert variant.risk.max_positions == 2  # overridden
        assert variant.risk.max_exposure == Decimal("15000")  # inherited, not dropped

    def test_variant_clearing_model_resolves_harness_default(self, tmp_path: Path) -> None:
        """Setting model: '' in a variant stays empty at load; run creation resolves it."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        self._base(strategies_dir)
        (strategies_dir / "variant.yml").write_text(
            'name: variant\nextends: base\nharness: codex\nmodel: ""\n'
        )
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            variant = load_strategy("variant")
        from printer.support.model_config import DEFAULTS, resolved_agent_model
        from printer.support.types import AgentRole

        assert variant.model == ""
        resolved = resolved_agent_model(variant.model, variant.harness, None)
        assert resolved == DEFAULTS[AgentRole.AGENT][AgentHarnessType.CODEX][0]

    def test_a_missing_file_of_its_own_is_not_found(self, tmp_path: Path) -> None:
        with (
            patch("printer.core.strategy._strategies_dir", return_value=tmp_path),
            pytest.raises(StrategyNotFoundError),
        ):
            load_strategy("gone")

    @pytest.mark.parametrize(
        ("load", "reason"),
        [
            ("variant", "extends 'gone-base', which wasn't found"),
            (
                "example-grandchild",
                "extends 'variant', which extends 'gone-base', which wasn't found",
            ),
            (
                "example-broken-child",
                (
                    "extends 'example-broken', which has invalid YAML at line 1, column 7: "
                    "found character '@' that cannot start any token"
                ),
            ),
        ],
    )
    def test_a_base_that_doesnt_load_is_named_by_the_file_that_extends_it(
        self, tmp_path: Path, load: str, reason: str
    ) -> None:
        """Its own file is there, so not "not found": it says what it extends, down the
        chain to the one at fault."""
        files = {
            "variant": "name: variant\nextends: gone-base\n",
            "example-grandchild": "name: example-grandchild\nextends: variant\n",
            "example-broken": "name: @example-broken\n",
            "example-broken-child": "name: example-broken-child\nextends: example-broken\n",
        }
        for name, text in files.items():
            (tmp_path / f"{name}.yml").write_text(text)
        with (
            patch("printer.core.strategy._strategies_dir", return_value=tmp_path),
            pytest.raises(StrategyFileError) as raised,
        ):
            load_strategy(load)
        assert raised.value.reason == reason
        assert str(raised.value) == f"Strategy file '{load}.yml' {reason}"

    def test_global_agent_model_override_applies_when_yaml_omits_model(self) -> None:
        """MODELS_AGENT_MODEL reaches strategies that don't pin model: in YAML."""
        from printer.support.model_config import RoleDefaults, resolved_agent_model

        defaults = RoleDefaults(agent=RoleConfig(model="my-global-model"))
        assert resolved_agent_model("", AgentHarnessType.CODEX, defaults) == "my-global-model"
        # An explicit YAML model always wins over the global override.
        assert resolved_agent_model("gpt-5.5", AgentHarnessType.CODEX, defaults) == "gpt-5.5"

    def test_self_extends_raises(self, tmp_path: Path) -> None:
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "loop.yml").write_text(
            "name: loop\nextends: loop\nharness: codex\nmodel: gpt-5.5\n"
        )
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="circular"),
        ):
            load_strategy("loop")

    def test_circular_chain_raises(self, tmp_path: Path) -> None:
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "a.yml").write_text(
            "name: a\nextends: b\nharness: codex\nmodel: gpt-5.5\n"
        )
        (strategies_dir / "b.yml").write_text(
            "name: b\nextends: a\nharness: codex\nmodel: gpt-5.5\n"
        )
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="circular"),
        ):
            load_strategy("a")

    def test_extends_without_own_name_raises(self, tmp_path: Path) -> None:
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        self._base(strategies_dir)
        (strategies_dir / "variant.yml").write_text(
            "extends: base\nharness: codex\nmodel: gpt-5.5\n"
        )
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="must match its filename"),
        ):
            load_strategy("variant")

    def test_extends_name_must_match_filename(self, tmp_path: Path) -> None:
        """A variant whose 'name' diverges from its filename is rejected (would break resume)."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        self._base(strategies_dir)
        (strategies_dir / "variant.yml").write_text(
            "name: something-else\nextends: base\nharness: codex\nmodel: gpt-5.5\n"
        )
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="must match its filename"),
        ):
            load_strategy("variant")


class TestStrategyModel:
    def test_defaults(self) -> None:
        s = Strategy(name="test", harness="claude_agent_sdk", model="opus", strategy="do stuff")
        assert s.markets == [MarketType.STOCKS]
        assert s.harness == "claude_agent_sdk"
        assert s.model == "opus"
        assert s.description == ""
        assert s.risk is None
        assert s.default_interval_seconds is None

    def test_market_events(self) -> None:
        s = Strategy(
            name="test",
            harness="claude_agent_sdk",
            model="opus",
            strategy="do stuff",
            markets=["prediction"],
        )
        assert s.market_types == frozenset({MarketType.PREDICTION})

    def test_with_risk_overrides(self) -> None:
        from printer.config import RiskLimits

        limits = RiskLimits(blocked_symbols=["GME"])
        s = Strategy(
            name="test", harness="claude_agent_sdk", model="opus", strategy="do stuff", risk=limits
        )
        assert s.risk is not None
        assert s.risk.blocked_symbols == ["GME"]

    def test_unrestricted_field_rejected(self) -> None:
        """unrestricted moved to CLI flag — YAML field should be rejected."""
        with pytest.raises(ValueError, match="extra"):
            Strategy(
                name="test",
                harness="claude_agent_sdk",
                model="opus",
                strategy="do stuff",
                unrestricted=True,
            )  # type: ignore[call-arg]

    def test_test_defaults_false(self) -> None:
        s = Strategy(name="test", harness="claude_agent_sdk", model="opus", strategy="do stuff")
        assert s.test is False

    def test_test_can_be_enabled(self) -> None:
        s = Strategy(
            name="test", harness="claude_agent_sdk", model="opus", strategy="do stuff", test=True
        )
        assert s.test is True

    def test_unknown_fields_rejected(self) -> None:
        """Typos in YAML field names should be caught, not silently ignored."""
        with pytest.raises(ValueError, match="extra"):
            Strategy(
                name="test",
                harness="claude_agent_sdk",
                model="opus",
                strategy="do stuff",
                bakend="codex",
            )  # type: ignore[call-arg]


class TestMarketScopedLimits:
    """Market-scoped risk limits must match the strategy's declared markets."""

    @pytest.mark.parametrize(
        ("markets", "risk", "match"),
        [
            (["prediction"], {"max_dte_days": 30}, "max_dte_days only applies to options"),
            # 0 is an active value, not a clear — must not be mistaken for False.
            (["crypto"], {"min_dte_days": 0}, "min_dte_days only applies to options"),
            (
                ["stocks"],
                {"allowed_series": ["KXBTC"]},
                "allowed_series only applies to prediction",
            ),
            (
                ["stocks"],
                {"max_event_exposure_pct": 25},
                "max_event_exposure_pct only applies to prediction",
            ),
            (["prediction"], {"allow_short": True}, "allow_short only applies to stocks"),
        ],
    )
    def test_scoped_limit_without_market_rejected(
        self, markets: list[str], risk: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            make_strategy(markets=markets, risk=risk)

    def test_scoped_limits_with_matching_market_ok(self) -> None:
        s = make_strategy(
            markets=["stocks", "options"], risk={"max_dte_days": 1, "allow_short": True}
        )
        assert s.risk is not None
        assert s.risk.max_dte_days == 1

    def test_explicit_clears_ok(self) -> None:
        """Explicitly disabling a limit (its field default) is an honest no-op."""
        s = make_strategy(markets=["prediction"], risk={"max_dte_days": None, "allow_short": False})
        assert s.risk is not None
        s = make_strategy(
            markets=["stocks"], risk={"allowed_series": [], "max_event_exposure": None}
        )
        assert s.risk is not None

    def test_override_block_checked(self) -> None:
        with pytest.raises(ValueError, match=r"overrides\.live\.risk\.max_dte_days"):
            make_strategy(
                markets=["prediction"],
                overrides={"live": StrategyOverrides(risk=RiskLimits(max_dte_days=30))},
            )

    def test_extends_variant_clears_inherited_limit(self, tmp_path: Path) -> None:
        """A variant narrowing markets can only drop an inherited scoped limit by
        clearing it to the field default — _deep_merge has no key-deletion syntax."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "scoped-base.yml").write_text(
            "name: scoped-base\n"
            "harness: claude_agent_sdk\n"
            "model: opus\n"
            "markets: [stocks, options]\n"
            "strategy: trade options\n"
            "risk:\n"
            "  max_dte_days: 7\n"
        )
        (strategies_dir / "scoped-variant.yml").write_text(
            "name: scoped-variant\n"
            "extends: scoped-base\n"
            "markets: [stocks]\n"
            "risk:\n"
            "  max_dte_days: null\n"
        )
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            variant = load_strategy("scoped-variant")
        assert variant.risk is not None
        assert variant.risk.max_dte_days is None
        # Without the clear, the inherited limit must be rejected.
        (strategies_dir / "scoped-bad.yml").write_text(
            "name: scoped-bad\nextends: scoped-base\nmarkets: [stocks]\n"
        )
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            pytest.raises(ValueError, match="max_dte_days only applies to options"),
        ):
            load_strategy("scoped-bad")


class TestRoles:
    def _base(self, **kwargs: object) -> Strategy:
        return Strategy(
            name="test", harness="claude_agent_sdk", model="opus", strategy="do stuff", **kwargs
        )

    def test_default_none(self) -> None:
        s = self._base()
        assert s.roles is None

    def test_valid_role_override(self) -> None:

        s = self._base(roles={"watcher": {"harness": "codex"}, "light": {"model": "haiku"}})
        assert s.roles is not None
        assert s.roles["watcher"].harness == "codex"
        assert s.roles["light"].model == "haiku"

    def test_agent_key_rejected(self) -> None:
        with pytest.raises(ValueError, match="roles cannot override"):
            self._base(roles={"agent": {"model": "sonnet"}})

    def test_ops_key_rejected(self) -> None:
        with pytest.raises(ValueError, match="roles cannot override"):
            self._base(roles={"ops": {"harness": "codex"}})

    def test_the_fallback_replaces_only_what_the_strategy_runs_on(self) -> None:
        s = self._base(
            roles={"watcher": {"model": "haiku"}},
            capital_allocation=Decimal(100),
            fallback={"harness": "codex", "effort": "low"},
        )
        other = s.on_fallback()
        assert other is not None
        assert (other.harness, other.model, other.effort, other.roles) == ("codex", "", "low", None)
        assert other.fallback is None
        own = {"harness", "model", "effort", "roles", "fallback"}
        assert other.model_dump(exclude=own) == s.model_dump(exclude=own)
        assert self._base().on_fallback() is None

    @pytest.mark.parametrize(
        "fallback",
        [
            {"harness": "claude_agent_sdk"},
            {"harness": "noop"},
            {"harness": "codex", "effort": "none"},
            {"harness": "codex", "roles": {"ops": {"model": "x"}}},
        ],
    )
    def test_a_fallback_that_could_not_run_is_refused(self, fallback: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match=r"fallback|effort|roles"):
            self._base(fallback=fallback)

    def test_advisor_and_optimizer_can_be_overridden(self) -> None:
        """Advisor and optimizer were previously locked at the system level;
        verify they are now per-strategy tunable."""
        s = self._base(
            roles={"advisor": {"model": "opus"}, "optimizer": {"effort": "high"}},
        )
        assert s.roles is not None
        assert s.roles["advisor"].model == "opus"
        assert s.roles["optimizer"].effort == "high"

    def test_web_probe_can_be_overridden(self) -> None:
        """Web probe role should be per-strategy tunable."""
        s = self._base(roles={"webprobe": {"model": "sonnet"}})
        assert s.roles is not None
        assert s.roles["webprobe"].model == "sonnet"

    def test_unknown_key_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown role keys"):
            self._base(roles={"nonexistent": {"model": "haiku"}})

    def test_empty_dict_is_valid(self) -> None:
        s = self._base(roles={})
        assert s.roles == {}

    def test_full_role_config(self) -> None:
        s = self._base(roles={"watcher": {"harness": "noop", "model": "noop", "effort": "low"}})
        assert s.roles is not None
        cfg = s.roles["watcher"]
        assert isinstance(cfg, RoleConfig)
        assert cfg.harness == "noop"
        assert cfg.model == "noop"
        assert cfg.effort == "low"


class TestMultiMarket:
    def test_multi_market_list(self) -> None:
        s = Strategy(
            name="test",
            harness="claude_agent_sdk",
            model="opus",
            strategy="do stuff",
            markets=["stocks", "crypto"],
        )
        assert s.market_types == frozenset({MarketType.STOCKS, MarketType.CRYPTO})

    def test_all_three_markets_rejected(self) -> None:
        with pytest.raises(ValueError, match="multiple brokers"):
            Strategy(
                name="test",
                harness="claude_agent_sdk",
                model="opus",
                strategy="do stuff",
                markets=["stocks", "crypto", "prediction"],
            )

    def test_empty_markets_rejected(self) -> None:
        with pytest.raises(ValueError, match="At least one market type"):
            Strategy(
                name="test",
                harness="claude_agent_sdk",
                model="opus",
                strategy="do stuff",
                markets=[],
            )

    def test_duplicate_markets_rejected(self) -> None:
        with pytest.raises(ValueError, match="Duplicate"):
            Strategy(
                name="test",
                harness="claude_agent_sdk",
                model="opus",
                strategy="do stuff",
                markets=["stocks", "stocks"],
            )

    def test_multi_market_yaml_loads(self, tmp_path: Path) -> None:
        """A multi-market YAML strategy loads correctly."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "multi.yml").write_text(
            "name: multi\nharness: claude_agent_sdk\nmodel: opus\n"
            "markets: [stocks, crypto]\nstrategy: cross-market\n"
        )
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            s = load_strategy("multi")
            assert s.market_types == frozenset({MarketType.STOCKS, MarketType.CRYPTO})

    @pytest.mark.parametrize("markets", [["stocks", "prediction"], ["crypto", "prediction"]])
    def test_cross_broker_markets_rejected(self, markets: list[str]) -> None:
        """Combining Alpaca markets with Kalshi markets is rejected."""
        with pytest.raises(ValueError, match="multiple brokers"):
            Strategy(
                name="test",
                harness="claude_agent_sdk",
                model="opus",
                strategy="do stuff",
                markets=markets,
            )

    def test_single_market_property_matches(self) -> None:
        s = Strategy(
            name="test",
            harness="claude_agent_sdk",
            model="opus",
            strategy="do stuff",
            markets=["crypto"],
        )
        assert s.market_types == frozenset({MarketType.CRYPTO})
        assert len(s.markets) == 1


class TestStrategyOverrides:
    def _base(self, **kwargs: object) -> Strategy:
        defaults: dict[str, object] = {
            "name": "test",
            "harness": "claude_agent_sdk",
            "model": "opus",
            "strategy": "do stuff",
            "capital_allocation": Decimal("15000"),
        }
        defaults.update(kwargs)
        return Strategy(**defaults)  # type: ignore[arg-type]

    def test_resolve_applies_override(self) -> None:
        s = self._base(
            overrides={TradingMode.LIVE: StrategyOverrides(capital_allocation=Decimal("500"))}
        )
        resolved = s.resolve(TradingMode.LIVE)
        assert resolved.capital_allocation == Decimal("500")

    def test_resolve_no_matching_mode(self) -> None:
        s = self._base(
            overrides={TradingMode.LIVE: StrategyOverrides(capital_allocation=Decimal("500"))}
        )
        resolved = s.resolve(TradingMode.PAPER)
        assert resolved.capital_allocation == Decimal("15000")

    def test_resolve_no_overrides(self) -> None:
        s = self._base()
        resolved = s.resolve(TradingMode.LIVE)
        assert resolved.capital_allocation == Decimal("15000")

    def test_resolve_strips_overrides(self) -> None:
        s = self._base(
            overrides={TradingMode.LIVE: StrategyOverrides(capital_allocation=Decimal("500"))}
        )
        resolved = s.resolve(TradingMode.LIVE)
        assert resolved.overrides is None

    def test_resolve_risk_merges(self) -> None:
        """Risk override merges with base risk, not replaces."""
        s = self._base(
            risk=RiskLimits(max_positions=5, max_exposure=Decimal("15000")),
            overrides={
                TradingMode.LIVE: StrategyOverrides(risk=RiskLimits(max_exposure=Decimal("500")))
            },
        )
        resolved = s.resolve(TradingMode.LIVE)
        assert resolved.risk is not None
        assert resolved.risk.max_exposure == Decimal("500")
        assert resolved.risk.max_positions == 5  # preserved from base

    def test_resolve_risk_no_base(self) -> None:
        """Override risk when base risk is None creates new RiskLimits."""
        s = self._base(
            overrides={
                TradingMode.LIVE: StrategyOverrides(risk=RiskLimits(max_exposure=Decimal("500")))
            },
        )
        assert s.risk is None
        resolved = s.resolve(TradingMode.LIVE)
        assert resolved.risk is not None
        assert resolved.risk.max_exposure == Decimal("500")

    def test_invalid_override_field_rejected(self) -> None:
        """extra='forbid' catches typos in override blocks."""
        with pytest.raises(ValueError, match="extra"):
            StrategyOverrides(capitl_allocation=Decimal("500"))  # type: ignore[call-arg]

    def test_only_set_fields_override(self) -> None:
        """Unset override fields don't affect the base strategy."""
        s = self._base(
            default_interval_seconds=300,
            overrides={TradingMode.LIVE: StrategyOverrides(capital_allocation=Decimal("500"))},
        )
        resolved = s.resolve(TradingMode.LIVE)
        assert resolved.capital_allocation == Decimal("500")
        assert resolved.default_interval_seconds == 300  # unchanged

    def test_load_strategy_with_trading_mode(self, tmp_path: Path) -> None:
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "test.yml").write_text(
            "name: test\n"
            "harness: claude_agent_sdk\n"
            "model: opus\n"
            "strategy: do stuff\n"
            "capital_allocation: 15000\n"
            "overrides:\n"
            "  live:\n"
            "    capital_allocation: 500\n"
        )
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            paper = load_strategy("test", trading_mode=TradingMode.PAPER)
            assert paper.capital_allocation == Decimal("15000")
            assert paper.overrides is None

            live = load_strategy("test", trading_mode=TradingMode.LIVE)
            assert live.capital_allocation == Decimal("500")
            assert live.overrides is None


class TestStrategyCache:
    def test_repeat_load_returns_same_instance(self) -> None:
        a = load_strategy("noop")
        b = load_strategy("noop")
        assert a is b

    def test_trading_mode_keys_separately(self, tmp_path: Path) -> None:
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "test.yml").write_text(
            "name: test\n"
            "harness: claude_agent_sdk\n"
            "model: opus\n"
            "strategy: do stuff\n"
            "capital_allocation: 15000\n"
            "overrides:\n"
            "  live:\n"
            "    capital_allocation: 500\n"
        )
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            paper = load_strategy("test", trading_mode=TradingMode.PAPER)
            live = load_strategy("test", trading_mode=TradingMode.LIVE)
            assert paper is not live
            assert paper.capital_allocation == Decimal("15000")
            assert live.capital_allocation == Decimal("500")
            assert load_strategy("test", trading_mode=TradingMode.PAPER) is paper
            assert load_strategy("test", trading_mode=TradingMode.LIVE) is live

    def test_cache_clear_forces_reload(self) -> None:
        a = load_strategy("noop")
        load_strategy.cache_clear()
        b = load_strategy("noop")
        assert a is not b

    def test_failed_load_not_cached(self, tmp_path: Path) -> None:
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        target = strategies_dir / "drifty.yml"
        target.write_text("name: drifty\nharness: not_a_real_harness\n")
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            with pytest.raises(Exception):  # noqa: B017 — Pydantic ValidationError
                load_strategy("drifty")
            target.write_text("name: drifty\nharness: noop\nmodel: noop\nstrategy: ok\n")
            strategy = load_strategy("drifty")
            assert strategy.harness == AgentHarnessType.NOOP


class TestBuyingPowerClamp:
    @staticmethod
    def _pos(cost_basis: Decimal) -> Position:
        return Position(
            symbol="AAPL",
            qty=Decimal("10"),
            avg_entry_price=cost_basis / Decimal("10"),
            cost_basis=cost_basis,
            realized_pnl=Decimal("0"),
            side=OrderSide.BUY,
            current_price=cost_basis / Decimal("10"),
            market_value=cost_basis,
            unrealized_pnl=Decimal("0"),
        )

    def test_buying_power_clamped_to_zero(self) -> None:
        """Lowering allocation below invested amount produces buying_power=0, not negative."""
        acct = build_strategy_account(
            "test",
            positions=[self._pos(Decimal("5000"))],
            realized_pnl=Decimal("0"),
            allocation=Decimal("1000"),  # less than $5000 invested
        )
        assert acct.buying_power == Decimal("0")

    def test_buying_power_positive_when_allocation_exceeds_invested(self) -> None:
        acct = build_strategy_account(
            "test",
            positions=[self._pos(Decimal("1000"))],
            realized_pnl=Decimal("0"),
            allocation=Decimal("5000"),
        )
        assert acct.buying_power == Decimal("4000")


class TestAccountEquityEnrichment:
    """Equity carries unrealized P&L only when positions are price-enriched.

    The orchestrator builds the prompt header account from enriched positions
    (display) while pct risk limits resolve against the unenriched
    alloc+realized base — these tests pin both sides of that split.
    """

    @staticmethod
    def _pos(unrealized: Decimal | None) -> Position:
        return Position(
            symbol="NVDA",
            qty=Decimal("10"),
            avg_entry_price=Decimal("100"),
            cost_basis=Decimal("1000"),
            realized_pnl=Decimal("0"),
            side=OrderSide.BUY,
            unrealized_pnl=unrealized,
        )

    def test_enriched_positions_add_unrealized_to_equity(self) -> None:
        acct = build_strategy_account(
            "test",
            positions=[self._pos(Decimal("-250"))],
            realized_pnl=Decimal("-100"),
            allocation=Decimal("10000"),
        )
        assert acct.equity == Decimal("9650")
        assert acct.total_pnl == Decimal("-350")

    def test_unenriched_positions_fall_back_to_alloc_plus_realized(self) -> None:
        acct = build_strategy_account(
            "test",
            positions=[self._pos(None)],
            realized_pnl=Decimal("-100"),
            allocation=Decimal("10000"),
        )
        assert acct.equity == Decimal("9900")

    def test_enrichment_does_not_change_buying_power(self) -> None:
        """Buying power is cost-basis-derived — identical either way, so the
        display rebuild can't loosen or tighten spendable capital."""
        enriched = build_strategy_account(
            "test",
            positions=[self._pos(Decimal("500"))],
            realized_pnl=Decimal("0"),
            allocation=Decimal("10000"),
        )
        unenriched = build_strategy_account(
            "test",
            positions=[self._pos(None)],
            realized_pnl=Decimal("0"),
            allocation=Decimal("10000"),
        )
        assert enriched.buying_power == unenriched.buying_power == Decimal("9000")


class TestScriptedStrategy:
    """Validator behavior for the SCRIPTED harness."""

    def _scripted_kwargs(self, **overrides: object) -> dict[str, object]:
        base: dict[str, object] = {
            "name": "scripted-test",
            "harness": "scripted",
            "script_class": "printer.scripted.dollar_cost_average:DollarCostAverage",
            "markets": ["stocks"],
            "config": {"symbol": "SPY", "amount": 100, "interval_days": 7},
        }
        base.update(overrides)
        return base

    def test_loads_with_required_fields(self) -> None:
        strategy = Strategy(**self._scripted_kwargs())  # type: ignore[arg-type]
        assert strategy.harness == "scripted"
        assert strategy.resolved_script_class is not None
        assert strategy.resolved_script_class.__name__ == "DollarCostAverage"

    def test_missing_script_class_rejected(self) -> None:
        kwargs = self._scripted_kwargs()
        kwargs.pop("script_class")
        with pytest.raises(ValueError, match="requires 'script_class'"):
            Strategy(**kwargs)  # type: ignore[arg-type]

    def test_validator_does_not_mutate_roles(self) -> None:
        # Validator is pure: roles stays None when user didn't set it.
        strategy = Strategy(**self._scripted_kwargs())  # type: ignore[arg-type]
        assert strategy.roles is None

    def test_explicit_roles_preserved(self) -> None:
        kwargs = self._scripted_kwargs(roles={"watcher": {"harness": "claude_agent_sdk"}})
        strategy = Strategy(**kwargs)  # type: ignore[arg-type]
        assert strategy.roles == {"watcher": RoleConfig(harness=AgentHarnessType.CLAUDE_AGENT_SDK)}

    def test_role_with_scripted_harness_rejected(self) -> None:
        kwargs = self._scripted_kwargs(roles={"watcher": {"harness": "scripted"}})
        with pytest.raises(ValueError, match="cannot be 'scripted'"):
            Strategy(**kwargs)  # type: ignore[arg-type]

    def test_bad_import_path_rejected(self) -> None:
        kwargs = self._scripted_kwargs(script_class="printer.scripted.does_not_exist:Nope")
        with pytest.raises(ValueError, match="could not be imported"):
            Strategy(**kwargs)  # type: ignore[arg-type]

    def test_bad_class_name_rejected(self) -> None:
        kwargs = self._scripted_kwargs(
            script_class="printer.scripted.dollar_cost_average:NotAClass"
        )
        with pytest.raises(ValueError, match="not found in module"):
            Strategy(**kwargs)  # type: ignore[arg-type]

    def test_script_class_format_rejected(self) -> None:
        kwargs = self._scripted_kwargs(script_class="not.a.valid.path")
        with pytest.raises(ValueError, match=r"must be 'module\.path:ClassName'"):
            Strategy(**kwargs)  # type: ignore[arg-type]

    def test_non_async_cycle_rejected(self) -> None:
        """A script with a synchronous cycle method must be rejected at YAML load."""
        import sys
        import types

        mod = types.ModuleType("_test_sync_cycle_mod")

        class _SyncCycleScript:
            def __init__(self, config: Any) -> None:
                pass

            def cycle(self, ctx: Any) -> None:  # not async!
                return None

        mod._SyncCycleScript = _SyncCycleScript  # type: ignore[attr-defined]
        sys.modules["_test_sync_cycle_mod"] = mod
        try:
            kwargs = self._scripted_kwargs(script_class="_test_sync_cycle_mod:_SyncCycleScript")
            with pytest.raises(ValueError, match="must define an async 'cycle'"):
                Strategy(**kwargs)  # type: ignore[arg-type]
        finally:
            del sys.modules["_test_sync_cycle_mod"]

    def test_script_module_with_top_level_error_wraps_as_value_error(self) -> None:
        """A script module that raises during import is reported cleanly, not crashed-on."""
        import importlib
        import sys

        original = importlib.import_module

        def fail_import(name: str, package: str | None = None) -> Any:
            if name == "_test_broken_script_mod":
                raise SyntaxError("intentional test failure")
            return original(name, package)

        sys.modules.pop("_test_broken_script_mod", None)
        importlib.import_module = fail_import  # type: ignore[assignment]
        try:
            kwargs = self._scripted_kwargs(script_class="_test_broken_script_mod:Foo")
            with pytest.raises(ValueError, match="could not be imported"):
                Strategy(**kwargs)  # type: ignore[arg-type]
        finally:
            importlib.import_module = original  # type: ignore[assignment]

    def test_llm_strategy_rejects_script_class(self) -> None:
        with pytest.raises(ValueError, match="only valid for harness: scripted"):
            Strategy(  # type: ignore[arg-type]
                name="llm",
                harness="claude_agent_sdk",
                strategy="do stuff",
                script_class="printer.scripted.foo:Bar",
            )

    def test_llm_strategy_rejects_config(self) -> None:
        with pytest.raises(ValueError, match="only valid for harness: scripted"):
            Strategy(  # type: ignore[arg-type]
                name="llm",
                harness="claude_agent_sdk",
                strategy="do stuff",
                config={"foo": "bar"},
            )

    def test_llm_strategy_requires_strategy_text(self) -> None:
        with pytest.raises(ValueError, match="non-empty 'strategy' field"):
            Strategy(name="llm", harness="claude_agent_sdk", strategy="")  # type: ignore[arg-type]

    def test_scripted_allows_empty_strategy(self) -> None:
        # No exception — strategy field may be empty for SCRIPTED.
        Strategy(**self._scripted_kwargs(strategy=""))  # type: ignore[arg-type]

    def test_typed_config_rejects_bad_type_at_load(self) -> None:
        kwargs = self._scripted_kwargs(
            config={"symbol": "SPY", "amount": "not a number", "interval_days": 7}
        )
        with pytest.raises(ValueError, match="script config invalid"):
            Strategy(**kwargs)  # type: ignore[arg-type]

    def test_typed_config_rejects_extra_field_at_load(self) -> None:
        # DollarCostAverageConfig has model_config = ConfigDict(extra="forbid").
        kwargs = self._scripted_kwargs(
            config={"symbol": "SPY", "amount": 100, "interval_days": 7, "unknown_knob": 42}
        )
        with pytest.raises(ValueError, match="script config invalid"):
            Strategy(**kwargs)  # type: ignore[arg-type]

    def test_typed_config_accepts_valid_config(self) -> None:
        kwargs = self._scripted_kwargs(config={"symbol": "QQQ", "amount": 50, "interval_days": 1})
        strategy = Strategy(**kwargs)  # type: ignore[arg-type]
        assert strategy.config == {"symbol": "QQQ", "amount": 50, "interval_days": 1}


class TestBenchmark:
    """Per-strategy alpha benchmark: validated offline at load."""

    @pytest.mark.parametrize(
        ("markets", "benchmark"),
        [
            ([MarketType.STOCKS], "QQQ"),
            ([MarketType.CRYPTO], "ETH/USD"),
            ([MarketType.STOCKS, MarketType.OPTIONS], "SPY"),
        ],
    )
    def test_accepts_priceable_symbol_in_markets(
        self, markets: list[MarketType], benchmark: str
    ) -> None:
        assert make_strategy(markets=markets, benchmark=benchmark).benchmark == benchmark

    @pytest.mark.parametrize(
        ("markets", "benchmark", "match"),
        [
            ([MarketType.PREDICTION], "SPY", "markets"),
            ([MarketType.STOCKS, MarketType.OPTIONS], "AAPL260116C00200000", "stock or crypto"),
            ([MarketType.STOCKS], "qqq", "uppercase"),
            ([MarketType.CRYPTO], "BTCUSD", "markets"),
            ([MarketType.STOCKS], "", "at least 1"),
        ],
    )
    def test_rejects_unpriceable_or_foreign_symbol(
        self, markets: list[MarketType], benchmark: str, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            make_strategy(markets=markets, benchmark=benchmark)

    def test_not_overridable_per_mode(self) -> None:
        """Paper and live alpha stay comparable — overrides reject a benchmark."""
        with pytest.raises(ValueError, match="extra"):
            make_strategy(overrides={"live": {"benchmark": "QQQ"}})
