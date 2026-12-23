"""Refuse to start the server unless it is paper-only, subscription-only and capped.

Runs as root before docker/entrypoint.py, on the values the server will see: the
mounted env file wins over the container's environment. Imports nothing from printer.
"""

import os
import sys
from decimal import Decimal, InvalidOperation

from dotenv import dotenv_values

ENV_FILE = "/etc/printer/env"
# EUR 2,000 at the fixed rate 1 EUR = 1.0707 USD.
CAPITAL_CEILING_USD = Decimal("2141.40")
# Each would bill per token, or reshape the settings this guard checks.
FORBIDDEN = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "CUSTOM_OPENAI__API_KEY",
    "CUSTOM_OPENAI",
    "PORTFOLIO_RISK",
)


def refusal(env: dict[str, str]) -> str | None:
    """Why this environment may not start, or None."""
    if env.get("TRADING_MODE") != "paper":
        return "TRADING_MODE must be paper."
    if billed := [name for name in FORBIDDEN if env.get(name, "").strip()]:
        return f"Subscription sign-ins only: unset {', '.join(billed)}."
    if env.get("CUSTOM_OPENAI__AUTH_MODE", "chatgpt").strip().lower() != "chatgpt":
        return "CUSTOM_OPENAI__AUTH_MODE must be chatgpt."
    try:
        cap = Decimal(env.get("PORTFOLIO_RISK__MAX_TOTAL_EXPOSURE", ""))
    except InvalidOperation:
        cap = Decimal(0)
    if not (cap.is_finite() and 0 < cap <= CAPITAL_CEILING_USD):
        return f"PORTFOLIO_RISK__MAX_TOTAL_EXPOSURE must be in (0, {CAPITAL_CEILING_USD}]."
    return None


def main() -> None:
    from_file = {k: v for k, v in dotenv_values(ENV_FILE).items() if v is not None}
    # Printer reads settings names in any case, so compare them in one.
    env = {k.upper(): v for k, v in {**os.environ, **from_file}.items()}
    if reason := refusal(env):
        sys.exit(f"Paper-only deployment: {reason}")
    os.execv(
        sys.executable,
        [sys.executable, "-I", "/usr/local/libexec/printer/entrypoint.py", *sys.argv[1:]],
    )


if __name__ == "__main__":
    main()
