from tfm_claim_detection.models.validation import validate_prediction


def test_validate_prediction_accepts_known_label():
    parsed = {"label": "A", "parse_valid": True}

    assert validate_prediction(parsed) == {"valid_output": True}


def test_validate_prediction_rejects_failed_parse():
    parsed = {"label": "A", "parse_valid": False}

    assert validate_prediction(parsed) == {"valid_output": False}


def test_validate_prediction_rejects_unknown_label():
    parsed = {"label": None, "parse_valid": True}

    assert validate_prediction(parsed) == {"valid_output": False}
