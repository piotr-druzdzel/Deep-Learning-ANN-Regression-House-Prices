"""The README quotes numbers from results/summary.json, which the notebook writes.

Each expected snippet below is built from the results file, so a rerun of the notebook that
changes a number makes this test fail until the README says the same.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS: dict[str, Any] = json.loads((ROOT / "results" / "summary.json").read_text("utf-8"))

RULE, RIDGE, BOOSTING = "Rule of thumb", "Ridge regression", "Gradient boosting"
NETWORK, BLEND = "Neural network", "Network and boosting, averaged"


def model_row(name: str) -> str:
    test = RESULTS["test"][name]
    cells = [
        f"{test['median_ape']:.1%}",
        f"{test['mean_ape']:.1%}",
        f"{test['within_10']:.1%}",
        f"${test['median_ae']:,.0f}",
        f"{test['r2']:.3f}",
    ]
    return "| " + " | ".join([name, *cells]) + " |"


def points(difference: dict[str, float]) -> tuple[str, str, str]:
    mean, low, high = (f"{100 * difference[key]:.2f}" for key in ("mean", "low", "high"))
    return mean, low, high


def snippets() -> list[str]:
    r = RESULTS
    data, test, house = r["data"], r["test"], r["same_house"]
    location = r["location"]
    nothing, everything = location["Nothing"], location["All of them"]
    level, since = r["price_level"], r["price_level_since_january"]
    rise = (1 + level["2015-05"]) / (1 + level["2015-01"]) - 1
    errors, bands, bias = r["error_map"], r["bands"], r["bias_by_month"]
    cheap, middle, dear = bands["under $300K"], bands["$450K-650K"], bands["over $2M"]
    small, split = house["small_houses_sold_in_dearest"], r["random_split"][NETWORK]
    ridge, boosting, blend = (
        points(r["differences"][key])
        for key in ("ridge_minus_network", "boosting_minus_network", "network_minus_blend")
    )
    resales = r["resales"]

    return [
        # Data
        f"The data are {data['sales']:,} homes sold",
        f"May 2014 to March 2015<br/>{data['development']:,} sales",
        f"April and May 2015<br/>{data['test']:,} sales",
        # In short
        f"off by {test[NETWORK]['median_ape']:.1%} for a typical house**, "
        f"${test[NETWORK]['median_ae']:,.0f}, and gets {test[NETWORK]['within_10']:.1%} of",
        f"times the area, is off by {test[RULE]['median_ape']:.1%}",
        f"It scores {test[BOOSTING]['median_ape']:.1%}",
        f"a small gain, to {test[BLEND]['median_ape']:.1%}",
        f"from {everything[NETWORK]:.1%} to {nothing[NETWORK]:.1%} in the validation months",
        f"costs ${house['cheapest']['value'] / 1e3:.0f}K in the cheapest zip code and "
        f"${house['dearest']['value'] / 1e3:.0f}K in the dearest",
        f"rose by {rise:.0%} between January and May 2015",
        f"come out {-test[NETWORK]['bias']:.1%} too low, in and around Seattle "
        f"{-errors['seattle']:.1%}",
        f"the typical error is {middle['median_ape']:.1%}. Above $2 million it is "
        f"{dear['median_ape']:.1%}, or ${dear['median_ae']:,.0f}",
        # Finding 1
        *[model_row(name) for name in (RULE, RIDGE, BOOSTING, NETWORK, BLEND)],
        f"rule of thumb {test[RULE]['median_ape']:.1%}, ridge regression "
        f"{test[RIDGE]['median_ape']:.1%}, gradient boosting {test[BOOSTING]['median_ape']:.1%}, "
        f"neural network {test[NETWORK]['median_ape']:.1%}, and the average of the last two "
        f"{test[BLEND]['median_ape']:.1%}",
        f"by {ridge[0]} percentage points of mean error (95% interval {ridge[1]} to {ridge[2]})",
        f"boosting is {boosting[0]} points, with an interval from {boosting[1]} to {boosting[2]}",
        f"the network alone by {blend[0]} points ({blend[1]} to {blend[2]})",
        f"between {r['seeds']['median_ape_min']:.1%} and {r['seeds']['median_ape_max']:.1%}, and "
        f"their estimates for the same house differ by {r['seeds']['median_spread']:.1%}",
        # Finding 2
        f"off by {nothing[RIDGE]:.1%}, {nothing[BOOSTING]:.1%} and {nothing[NETWORK]:.1%}; with "
        f"everything, by {everything[RIDGE]:.1%}, {everything[BOOSTING]:.1%} and "
        f"{everything[NETWORK]:.1%}",
        f"cope well ({location['Coordinates'][BOOSTING]:.1%})",
        f"plain coordinates ({location['Coordinates'][NETWORK]:.1%}), and catches up "
        f"({location['Coordinates as waves'][NETWORK]:.1%})",
        f"{house['sqft_living']:,.0f} square feet with {house['bedrooms']:.0f} bedrooms, built in "
        f"{house['yr_built']:.0f}",
        f"same {house['sqft_living']:,.0f} square foot house",
        f"The dearest zip code, {house['dearest']['zip_code']}, is Medina. The {small['n']} houses",
        f"went for ${small['lowest']:,.0f} to ${small['highest']:,.0f}, so the "
        f"${house['dearest']['value'] / 1e3:.0f}K of the network",
        # Finding 3
        f"reaches {level['2015-05']:+.1%} in May 2015",
        f"between {max(bias[m] for m in list(bias)[-4:]):.1%} and "
        f"{min(bias[m] for m in list(bias)[-4:]):.1%} from February on",
        f"too low in {errors['too_low']} of the {errors['zip_codes']} zip codes",
        f"by {-errors['seattle']:.1%} in Seattle and its nearest suburbs (zip codes 981xx) and "
        f"by {-errors['elsewhere']:.1%} in the rest",
        f"rose by {since['Zip codes 981xx']['2015-05']:.1%} in the first area and by "
        f"{since['Rest of the county']['2015-05']:.1%} in the second",
        # Finding 4
        f"from {cheap['median_ape']:.1%} and ${cheap['median_ae']:,.0f} below $300,000, down to "
        f"{middle['median_ape']:.1%} between $450,000 and $650,000, and up to "
        f"{dear['median_ape']:.1%} and ${dear['median_ae']:,.0f} above $2 million",
        f"Only {dear['n']} test sales are above $2 million",
        f"{resales['houses']} houses changed hands more than once, with a median gain of "
        f"{resales['median_gain']:.0%} within {resales['median_days']:.0f} days",
        f"On the {resales['in_test']['n']:.0f} test sales of this kind the typical error is "
        f"{resales['in_test']['median_ape']:.1%}, against "
        f"{resales['others_in_test']['median_ape']:.1%} for the others",
        # Finding 5
        f"typical error of {split['mean']:.1%} on average, and never more than "
        f"{split['highest']:.1%}. On April and May, a single network is off by "
        f"{split['later_months']:.1%}",
    ]


@pytest.mark.parametrize("snippet", snippets())
def test_the_readme_quotes_the_results_of_the_notebook(snippet: str) -> None:
    assert snippet in README


def test_the_claims_in_words_follow_from_the_results() -> None:
    low, high = (RESULTS["differences"]["boosting_minus_network"][key] for key in ("low", "high"))
    assert low < 0 < high  # "the difference between the two is within the noise"
    assert RESULTS["differences"]["network_minus_blend"]["low"] > 0  # "real, but too small"

    by_month = RESULTS["validation_by_month"]
    ahead = [by_month[NETWORK][month] < by_month[BOOSTING][month] for month in by_month[NETWORK]]
    assert (sum(ahead), len(ahead)) == (3, 6)  # "each of the two was ahead three times out of six"

    assert all(scores["bias"] < 0 for scores in RESULTS["test"].values())  # "every method ... low"
    resales = RESULTS["resales"]
    assert resales["identical_records"] == resales["houses"]  # "every one of them identically"
    location = RESULTS["location"]
    assert all(location["Zip code"][m] < location["Nothing"][m] / 2 for m in location["Nothing"])
    assert all(
        abs(level) < 0.021 for month, level in RESULTS["price_level"].items() if month < "2015-02"
    )
