
import time

import torch
from transformers import LogitsProcessor, LogitsProcessorList

CLASS_LABELS = ["A", "B", "C", "D"]


def get_class_token_ids(tokenizer, labels=CLASS_LABELS):
    """
    Obtains the token ID associated with each classification label.

    Each label must correspond to exactly one token.
    This mapping must be verified for every model/tokenizer.
    """
    class_token_ids = {}

    for label in labels:
        token_ids = tokenizer.encode(
            label,
            add_special_tokens=False
        )

        if len(token_ids) != 1:
            raise ValueError(
                f"Label {label} is not represented by a single token: "
                f"{token_ids}"
            )

        class_token_ids[label] = token_ids[0]

    if len(set(class_token_ids.values())) != len(labels):
        raise ValueError(
            "Classification labels do not have unique token IDs."
        )

    return class_token_ids


class FirstTokenClassLogitsProcessor(LogitsProcessor):
    """
    Restricts the first generated token to the classification labels.

    Only the first generation step is masked. Once the model has emitted
    one of the allowed tokens, the processor becomes a no-op and the
    remaining response is generated normally.
    """

    def __init__(self, allowed_token_ids, prompt_length):
        self.allowed_token_ids = sorted(set(allowed_token_ids))
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores):
        # Only constrain the first token after the prompt.
        if input_ids.shape[-1] != self.prompt_length:
            return scores

        masked_scores = torch.full_like(scores, float("-inf"))
        masked_scores[:, self.allowed_token_ids] = scores[
            :, self.allowed_token_ids
        ]
        return masked_scores


def generate_response(
    model,
    tokenizer,
    messages,
    generation_config
):
    """
    Generates a model response and extracts classification scores.

    Logits are extracted from the last prompt position,
    corresponding to the first generated token.

    Returns:
        raw_response
        generated_token_ids
        class_logits
        class_probabilities_raw
        generation metadata
    """

    # --------------------------------------------------
    # 1. Classification labels and token IDs
    # --------------------------------------------------

    class_token_ids = get_class_token_ids(tokenizer)

    ordered_token_ids = [
        class_token_ids[label]
        for label in CLASS_LABELS
    ]

    token_id_to_label = {
        token_id: label
        for label, token_id in class_token_ids.items()
    }

    # --------------------------------------------------
    # 2. Tokenize input
    # --------------------------------------------------

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=False,
        thinking = False
    )

    device = model.get_input_embeddings().weight.device

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    input_tokens = inputs["input_ids"].shape[-1]

    # --------------------------------------------------
    # 3. First-token constraint
    # --------------------------------------------------

    constrain_first_token = generation_config.get(
        "constrain_first_token",
        True
    )

    logits_processor = None

    if constrain_first_token:
        logits_processor = LogitsProcessorList([
            FirstTokenClassLogitsProcessor(
                allowed_token_ids=ordered_token_ids,
                prompt_length=input_tokens,
            )
        ])

    model.eval()

    # --------------------------------------------------
    # 4. Generate response
    # --------------------------------------------------

    generation_start = time.perf_counter()

    with torch.inference_mode():

        generated_ids = model.generate(
            **inputs,
            max_new_tokens=generation_config["max_new_tokens"],
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            logits_processor=logits_processor
        )

    generation_latency = (
        time.perf_counter() - generation_start
    )

    # --------------------------------------------------
    # 5. Recover generated response
    # --------------------------------------------------

    generated_tokens = generated_ids[0][input_tokens:]

    generated_token_ids = generated_tokens.tolist()

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    # --------------------------------------------------
    # 6. Extract classification logits
    # --------------------------------------------------

    scoring_start = time.perf_counter()

    with torch.inference_mode():

        # Forward pass over the original prompt
        outputs = model(**inputs)

        # Logits predicting the first generated token
        next_token_logits = outputs.logits[0, -1, :]

        # Keep only the four classification alternatives
        class_logits = next_token_logits[
            ordered_token_ids
        ].float()

        # Normalize across the four classes
        class_probabilities = torch.softmax(
            class_logits,
            dim=-1
        )

    scoring_latency = (
        time.perf_counter() - scoring_start
    )

    # --------------------------------------------------
    # 7. Check first generated token
    # --------------------------------------------------

    first_token_id = (
        generated_token_ids[0]
        if generated_token_ids
        else None
    )

    first_token_label = token_id_to_label.get(
        first_token_id
    )

    predicted_class_from_logits = CLASS_LABELS[
        class_probabilities.argmax().item()
    ]

    first_token_matches_class = (
        first_token_label is not None
    )

    first_token_matches_logits_argmax = (
        first_token_label is not None
        and first_token_label == predicted_class_from_logits
    )

    # --------------------------------------------------
    # 8. Return results
    # --------------------------------------------------

    return {
        # Generated response
        "raw_response": response,
        "generated_token_ids": generated_token_ids,
        "first_generated_token_id": first_token_id,
        "first_generated_token_label": first_token_label,

        # Classification scores
        "class_labels": CLASS_LABELS,
        "class_token_ids": ordered_token_ids,
        "class_logits": class_logits.cpu().tolist(),
        "class_probabilities_raw": (
            class_probabilities.cpu().tolist()
        ),
        "predicted_class_from_logits": (
            predicted_class_from_logits
        ),

        # Consistency metadata
        "first_token_matches_class": first_token_matches_class,
        "first_token_matches_logits_argmax": (
            first_token_matches_logits_argmax
        ),
        "scoring_method": "first_token_class_logits",

        # First-token constraint metadata
        "constrain_first_token": constrain_first_token,
        "allowed_first_token_ids": (
            ordered_token_ids if constrain_first_token else None
        ),

        # Generation metadata
        "input_tokens": input_tokens,
        "output_tokens": len(generated_token_ids),
        "latency": generation_latency,
        "scoring_latency": scoring_latency
    }
