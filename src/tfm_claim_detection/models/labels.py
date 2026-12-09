"""Correspondencia canónica entre códigos A-D y etiquetas AVeriTeC."""

CLASS_CODES = ("A", "B", "C", "D")

# Correspondencia canónica AVeriTeC -> código que se muestra al modelo.
CODE_TO_LABEL = {
    "A": "Supported",
    "B": "Refuted",
    "C": "Not Enough Evidence",
    "D": "Conflicting Evidence/Cherrypicking",
}

LABEL_TO_CODE = {
    label: code for code, label in CODE_TO_LABEL.items()
}
