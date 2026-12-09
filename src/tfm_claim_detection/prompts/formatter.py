"""Formateo de evidencia estructurada y de mensajes para los modelos."""


def _extract_answers(qa):
    """Devuelve las respuestas no vacías de un par QA.

    Soporta los dos formatos que produce build_evidence:
    - E1/E3/E4: ``{"question": ..., "answers": [{"answer": ...}, ...]}``
    - E2:      ``{"question": ..., "answer": None | str}``
    """
    answers = qa.get("answers")

    if answers:
        values = []
        for answer in answers:
            value = answer.get("answer") if isinstance(answer, dict) else answer
            if value:
                values.append(str(value).strip())
        return values

    answer = qa.get("answer")
    if answer:
        return [str(answer).strip()]

    return []


def format_evidence(evidence, empty_message="No evidence was provided."):
    """Convierte la evidencia estructurada en texto para el prompt.

    Acepta el dict completo que devuelve ``build_evidence``
    (``{"condition": ..., "qa_pairs": [...], "metadata": {...}}``),
    una lista de pares QA, o ``None``.

    Para E0 devuelve ``empty_message``; para E2 los pares solo tienen
    pregunta y se omite la línea ``Answer``.
    """
    if evidence is None:
        qa_pairs = []
    elif isinstance(evidence, dict):
        qa_pairs = evidence.get("qa_pairs") or []
    else:
        qa_pairs = evidence

    lines = []

    for idx, qa in enumerate(qa_pairs, start=1):
        if not isinstance(qa, dict):
            continue

        question = str(qa.get("question") or "").strip()
        lines.append(f"Question {idx}: {question}")

        lines.extend(
            f"Answer: {answer}" for answer in _extract_answers(qa)
        )

    if not lines:
        return empty_message

    return "\n".join(lines)


def format_chat(messages, tokenizer, add_generation_prompt=True):
    """Aplica la plantilla de chat del tokenizer a una lista de mensajes."""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
