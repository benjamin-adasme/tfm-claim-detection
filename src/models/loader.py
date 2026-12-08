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

    tokenizer = AutoTokenizer.from_pretrained(hf_id)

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
