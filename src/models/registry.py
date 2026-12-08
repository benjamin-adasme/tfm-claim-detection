import yaml


def load_model_registry(path):

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    return config["models"]


def get_model_config(registry, model_id):

    if model_id not in registry:
        raise ValueError(f"Unknown model: {model_id}")

    return registry[model_id]