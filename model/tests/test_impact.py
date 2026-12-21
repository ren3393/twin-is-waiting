from dataclasses import replace

import pytest

from twins.impact import Assumptions, bank_transfer, per_thousand, wallet


def test_money_is_neither_created_nor_lost() -> None:
    result = per_thousand(Assumptions(), wallet)
    assert result["animals"] + result["fees"] == pytest.approx(result["gross"])


def test_fixed_fees_hurt_small_gifts_and_never_exceed_them() -> None:
    small = replace(Assumptions(), week=0, treatment=0)
    assert per_thousand(small, bank_transfer)["animals"] < per_thousand(small, wallet)["animals"]
    assert bank_transfer(1) == 1


def test_no_visitors_giving_means_no_money() -> None:
    assert per_thousand(replace(Assumptions(), givers_per_upload=0), wallet)["gross"] == 0
