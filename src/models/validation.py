VALID_LABELS = {"A", "B", "C", "D"}


def validate_prediction(parsed):

    label = parsed["label"]

    return {
        "valid_output": (
            parsed["parse_valid"]
            and label in VALID_LABELS
        )
    }