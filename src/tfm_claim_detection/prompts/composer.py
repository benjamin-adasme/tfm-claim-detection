from tfm_claim_detection.prompts.formatter import format_evidence
from tfm_claim_detection.prompts.instructions import get_system_prompt
from tfm_claim_detection.prompts.templates import USER_TEMPLATE


def compose_prompt(experiment, evidence, examples=None):

    system_message = get_system_prompt(
        experiment.get("evidence_condition")
    )

    few_shot_examples = ""
    if experiment["adaptation"] == "few_shot":
        few_shot_examples = examples or ""

    if isinstance(few_shot_examples, (list, tuple)):
        few_shot_examples = "\n\n".join(few_shot_examples)

    evidence_text = (
        evidence if isinstance(evidence, str) else format_evidence(evidence)
    )

    user_message = USER_TEMPLATE.format(
        few_shot_examples=few_shot_examples,
        claim=experiment["claim"],
        evidence=evidence_text
    )

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]