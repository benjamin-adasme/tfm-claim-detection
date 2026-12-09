from tfm_claim_detection.prompts.instructions import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_NO_EVIDENCE,
    get_system_prompt,
)


def test_e0_and_e2_use_flexible_prompt():
    for condition in ("E0", "E2"):
        prompt = get_system_prompt(condition)
        assert prompt == SYSTEM_PROMPT_NO_EVIDENCE
        assert "do not\nrely on it exclusively" in prompt
        assert "Do not select Not Enough Evidence merely" in prompt


def test_evidence_conditions_keep_strict_prompt():
    for condition in ("E1", "E3", "E4", None, "unknown"):
        prompt = get_system_prompt(condition)
        assert prompt == SYSTEM_PROMPT
        assert "Base your decision primarily on the provided evidence." in prompt


def test_prompts_share_label_definitions_and_output_rules():
    for prompt in (SYSTEM_PROMPT, SYSTEM_PROMPT_NO_EVIDENCE):
        assert "A: Supported" in prompt
        assert "B: Refuted" in prompt
        assert "C: Not Enough Evidence" in prompt
        assert "D: Conflicting Evidence/Cherrypicking" in prompt
        assert "Output only the selected letter as the first token" in prompt
