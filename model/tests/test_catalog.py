import pandas as pd

from twins.catalog import listed


def test_only_single_animals_with_plain_names_are_shown() -> None:
    names = ["Milo", "Call 012-3456789", "No Name", None, "Puppies", "Luna", "Rex", "Bo"]
    table = pd.DataFrame({"Name": names, "Quantity": [1, 1, 1, 1, 1, 3, 1, 1], "PhotoAmt": [1, 1, 1, 1, 1, 1, 0, 2], "Type": [1, 1, 1, 1, 1, 1, 2, 2]})
    assert sorted(listed(table, 10)["Name"]) == ["Bo", "Milo"]
