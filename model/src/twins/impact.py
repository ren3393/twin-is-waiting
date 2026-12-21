"""Expected gifts and cost per 1,000 visitors, with the assumptions in one place so that they can be argued about."""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

# Same demo prices as site/src/funding.ts, in Malaysian ringgit.
FOOD_PER_DAY = {"dog": 6, "cat": 4}


@dataclass(frozen=True)
class Assumptions:
    """Only the share of givers has a published reference: 1.6% of nonprofit website visitors (M+R Benchmarks 2026, mostly US)."""

    uploads: float = 0.35
    givers_per_upload: float = 0.03
    week: float = 0.35
    treatment: float = 0.10
    treatment_price: float = 60
    tips: float = 0.25
    tip_share: float = 0.10

    @property
    def day(self) -> float:
        return 1 - self.week - self.treatment


def bank_transfer(amount: float) -> float:
    """FPX on a free gateway plan, about RM 1.25 per payment."""
    return min(amount, 1.25)


def wallet(amount: float) -> float:
    """QR and e-wallet payments, about 1.5%."""
    return amount * 0.015


def per_thousand(given: Assumptions, fee: Callable[[float], float]) -> dict[str, float]:
    food = sum(FOOD_PER_DAY.values()) / len(FOOD_PER_DAY)
    gifts = 1000 * given.uploads * given.givers_per_upload
    amounts = ((given.day, food), (given.week, food * 7), (given.treatment, given.treatment_price))
    gross = gifts * sum(share * amount for share, amount in amounts)
    fees = gifts * sum(share * fee(amount) for share, amount in amounts)
    return {"gifts": gifts, "gross": gross, "fees": fees, "animals": gross - fees, "platform": gross * given.tips * given.tip_share, "food days": (gross - fees) / food}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dist", type=Path, help="the built site")
    dist = parser.parse_args().dist
    base = Assumptions()
    scenarios = {"low": replace(base, uploads=0.2, givers_per_upload=0.015), "base": base, "high": replace(base, uploads=0.5, givers_per_upload=0.05)}
    for name, given in scenarios.items():
        for label, fee in (("FPX", bank_transfer), ("wallet", wallet)):
            print(name, label, {key: round(value, 1) for key, value in per_thousand(given, fee).items()})
    centre = per_thousand(base, wallet)["animals"]
    print("change of the base result when one assumption is halved or raised by half:")
    for field in ("uploads", "givers_per_upload", "treatment", "week"):
        changed = [per_thousand(replace(base, **{field: getattr(base, field) * factor}), wallet)["animals"] / centre - 1 for factor in (0.5, 1.5)]
        print(f"  {field}: {changed[0]:+.0%} / {changed[1]:+.0%}")
    print(f"fee on one day of cat food: FPX {bank_transfer(4) / 4:.0%}, wallet {wallet(4) / 4:.1%}")
    # A visitor loads everything except the photos of animals that are not shown.
    shared = [path for path in dist.rglob("*") if path.is_file() and path.parent.name != "animals"]
    size = sum(path.stat().st_size for path in shared) / 1e6
    print(f"{size:.0f} MB for a first visit before compression, {size * 1000 * base.uploads / 1000:.0f} GB per 1,000 visitors; largest file {max(path.stat().st_size for path in shared) / 2**20:.1f} MiB")
    print("animals in the catalogue:", len(json.loads((dist / "catalog.json").read_text(encoding="utf-8"))["animals"]))


if __name__ == "__main__":
    main()
