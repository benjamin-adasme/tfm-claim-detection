from pathlib import Path

import yaml


def load_config(filename):
    config_path = Path('configs') / filename

    with open(config_path, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    return config
