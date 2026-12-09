import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    Mistral3ForConditionalGeneration,
    MistralForCausalLM,
)


def load_model(model_config, device_map="auto", torch_dtype=torch.bfloat16):

    hf_id = model_config["hf_id"]

    config = AutoConfig.from_pretrained(hf_id)

    tokenizer_kwargs = {}
    if "mistral" in hf_id.lower():
        # Recomendado por transformers para los tokenizers de Mistral.
        tokenizer_kwargs["fix_mistral_regex"] = True

    tokenizer = AutoTokenizer.from_pretrained(hf_id, **tokenizer_kwargs)

    # Determinar la clase de modelo basada en el tipo
    model_type = getattr(config, "model_type", None) or ""

    if model_type in ("mistral", "mistral3"):
        # Usar la clase específica de Mistral/Ministral
        if model_type == "mistral3":
            model_class = Mistral3ForConditionalGeneration
        else:
            model_class = MistralForCausalLM
    else:
        model_class = AutoModelForCausalLM

    model = model_class.from_pretrained(
        hf_id,
        torch_dtype=torch_dtype,
        device_map=device_map
    )

    model.eval()

    return model, tokenizer
