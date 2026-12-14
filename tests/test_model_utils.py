from model_utils import NUMERIC_FEATURES, validate_measurements


def test_valid_measurements_have_no_warnings():
    values = {
        "Length1": 10, "Length2": 12, "Length3": 14,
        "Height": 5, "Width": 3,
    }
    ranges = {feature: (1, 20) for feature in NUMERIC_FEATURES}
    assert validate_measurements(values, ranges) == []


def test_inconsistent_lengths_are_flagged():
    values = {
        "Length1": 15, "Length2": 12, "Length3": 14,
        "Height": 5, "Width": 3,
    }
    ranges = {feature: (1, 20) for feature in NUMERIC_FEATURES}
    assert any("Length1" in issue for issue in validate_measurements(values, ranges))


def test_out_of_range_measurement_is_flagged():
    values = {
        "Length1": 10, "Length2": 12, "Length3": 14,
        "Height": 25, "Width": 3,
    }
    ranges = {feature: (1, 20) for feature in NUMERIC_FEATURES}
    assert any("Height" in issue for issue in validate_measurements(values, ranges))
