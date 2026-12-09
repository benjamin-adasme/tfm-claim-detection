import pytest

from tfm_claim_detection.models.parser import parse_response


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("A", "A"),
        ("B\n", "B"),
        ('{"prediction": "C"}', "C"),
        ('{"label": "D"}', "D"),
        ("Pensando...\n{\"prediction\": \"A\"}", "A"),
        ("prediction: B", "B"),
    ],
)
def test_parse_response_extracts_label(raw, expected):
    parsed = parse_response(raw)

    assert parsed["parse_valid"] is True
    assert parsed["label"] == expected


@pytest.mark.parametrize("raw", ["", "   ", "no hay etiqueta", "X"])
def test_parse_response_rejects_invalid_output(raw):
    parsed = parse_response(raw)

    assert parsed["parse_valid"] is False
    assert parsed["label"] is None
    assert parsed["parse_error"]
