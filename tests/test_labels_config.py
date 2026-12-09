from tfm_claim_detection.config import load_config
from tfm_claim_detection.models.labels import CLASS_CODES, CODE_TO_LABEL


def test_labels_in_config_match_canonical_codes():
    configured = load_config("project.yaml")["labels"]

    assert configured == [CODE_TO_LABEL[code] for code in CLASS_CODES]
