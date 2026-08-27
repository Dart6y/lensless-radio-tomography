import pytest

from host.processing.link_weighting import (
    compute_link_weights,
    ordered_link_weight_values,
    validate_link_weight_epsilon,
    validate_link_weighting_mode,
)


def baseline(link_stds):
    return {
        "link_stats": {
            link_key: {"std_rssi": std}
            for link_key, std in link_stds.items()
        }
    }


def test_none_mode_returns_unit_weights():
    weights = compute_link_weights(["1->2", "2->1"], baseline({}), mode="none", epsilon=1.0)

    assert weights == {"1->2": 1.0, "2->1": 1.0}


def test_baseline_std_weights_from_baseline_std():
    weights = compute_link_weights(
        ["1->2", "2->1"],
        baseline({"1->2": 2.0, "2->1": 4.0}),
        mode="baseline_std",
        epsilon=1.0,
    )

    assert weights == {"1->2": 0.5, "2->1": 0.25}


def test_baseline_std_uses_epsilon_for_missing_zero_none_invalid_or_nonfinite_std():
    weights = compute_link_weights(
        ["1->2", "2->1", "2->3", "3->2", "3->4"],
        baseline(
            {
                "1->2": 0.0,
                "2->1": None,
                "2->3": "bad",
                "3->2": float("inf"),
            }
        ),
        mode="baseline_std",
        epsilon=2.0,
    )

    assert weights == {
        "1->2": 0.5,
        "2->1": 0.5,
        "2->3": 0.5,
        "3->2": 0.5,
        "3->4": 0.5,
    }


def test_ordered_link_weight_values_match_active_links_order():
    values = ordered_link_weight_values(
        ["2->1", "1->2"],
        {"1->2": 0.5, "2->1": 0.25},
    )

    assert values == [0.25, 0.5]


def test_invalid_link_weighting_mode_raises():
    with pytest.raises(ValueError, match="link_weighting must be one of"):
        validate_link_weighting_mode("other")


def test_invalid_link_weight_epsilon_raises():
    with pytest.raises(ValueError, match="link_weight_epsilon must be greater than 0"):
        validate_link_weight_epsilon(0.0)
