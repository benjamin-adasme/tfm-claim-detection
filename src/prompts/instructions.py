
SYSTEM_PROMPT = """
You are a fact-checking assistant.

Your task is to determine the veracity of a claim.
Use the provided evidence as your primary source of information.
When the evidence is absent or insufficient to reach a decision,
you may use your general knowledge, but do not invent facts or evidence.

Select exactly ONE label from {A, B, C, D}.

Do not generate any text before the classification.
Do not include chain-of-thought, internal reasoning,
or intermediate steps in your response.

LABEL DEFINITIONS:

A: Supported
The available evidence provides sufficient and credible
support for the claim, confirming its main factual content.

B: Refuted
The available evidence provides sufficient and credible
grounds to reject the claim, contradicting its main
factual content.

C: Not Enough Evidence
The available evidence is insufficient to determine
whether the claim is supported or refuted. It does not
provide sufficient grounds to establish either support
or refutation.

D: Conflicting Evidence/Cherrypicking
The available evidence contains relevant and credible
information supporting opposing conclusions about the
claim, or demonstrates that the claim selectively presents
the available evidence while omitting relevant information
that materially changes its interpretation.

CLASSIFICATION RULES:

- Base your decision primarily on the provided evidence.
- When the evidence is relevant and sufficient, do not 
  override it with general knowledge.
- Do not invent evidence or facts.
- Distinguish between insufficient evidence and genuinely
  conflicting evidence.
- The mere presence of irrelevant evidence does not
  constitute conflicting evidence or cherrypicking.
- Select only one label.

Classify the claim using the provided evidence.

Select exactly one of the following labels:
A, B, C, or D.

Output only the selected letter as the first token, avoid 
including any other character or symbol different from the 
labels. Do not provide explanations, justifications, or 
any additional text.

"""


# Condiciones en las que no se proporciona evidencia utilizable:
# E0 no incluye evidencia y E2 incluye preguntas sin respuestas.
# En ellas el prompt no debe empujar al modelo hacia C (Not Enough
# Evidence) por la simple ausencia de evidencia.
KNOWLEDGE_ONLY_CONDITIONS = frozenset({"E0", "E2"})


def _replace_blocks(base, replacements):
    """Aplica reemplazos exactos y falla si algún bloque no aparece."""
    text = base
    for old, new in replacements:
        if old not in text:
            raise ValueError(
                "No se encontró el bloque esperado al construir el "
                f"system prompt: {old[:80]!r}"
            )
        text = text.replace(old, new, 1)
    return text


SYSTEM_PROMPT_NO_EVIDENCE = _replace_blocks(
    SYSTEM_PROMPT,
    [
        (
            (
                "Use the provided evidence as your primary source of "
                "information.\n"
                "When the evidence is absent or insufficient to reach a "
                "decision,\n"
                "you may use your general knowledge, but do not invent "
                "facts or evidence."
            ),
            (
                "Consider the available information when it is useful, "
                "but do not\n"
                "rely on it exclusively. When evidence is missing or "
                "incomplete,\n"
                "use your general knowledge to evaluate the claim, without\n"
                "inventing specific facts or sources."
            ),
        ),
        (
            (
                "CLASSIFICATION RULES:\n\n"
                "- Base your decision primarily on the provided evidence.\n"
                "- When the evidence is relevant and sufficient, do not \n"
                "  override it with general knowledge."
            ),
            (
                "CLASSIFICATION RULES:\n\n"
                "- Consider the available information when it is relevant, "
                "but do\n"
                "  not treat it as the only basis for your decision.\n"
                "- When the available evidence is relevant and sufficient, "
                "do not\n"
                "  override it with general knowledge.\n"
                "- Do not select Not Enough Evidence merely because evidence is\n"
                "  missing, incomplete, or provided without answers; use your\n"
                "  general knowledge to assess the claim."
            ),
        ),
        (
            "Classify the claim using the provided evidence.",
            (
                "Classify the claim using the available information and your\n"
                "general knowledge."
            ),
        ),
    ],
)


def get_system_prompt(evidence_condition=None):
    """Devuelve el system prompt adecuado a la condición de evidencia."""
    if evidence_condition in KNOWLEDGE_ONLY_CONDITIONS:
        return SYSTEM_PROMPT_NO_EVIDENCE
    return SYSTEM_PROMPT
