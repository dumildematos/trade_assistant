import argparse
import json

from .engine import build_trade_plan, trade_plan_to_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Educational Forex Trading Assistant")
    parser.add_argument("--symbol", default="EURUSD=X", help="Yahoo Finance symbol")
    parser.add_argument("--balance", type=float, default=10000.0, help="Account balance")
    parser.add_argument("--risk", type=float, default=0.5, help="Risk percentage per trade")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = build_trade_plan(symbol=args.symbol, account_balance=args.balance, risk_pct=args.risk)
    print(json.dumps(trade_plan_to_dict(plan), indent=2))


if __name__ == "__main__":
    main()
