import json
import re


def parse_response(raw_response):
    """Extrae JSON del output del modelo, soportando múltiples formatos.

    Soporta:
    1. JSON puro al inicio
    2. JSON después de texto explicativo
    3. JSON con "thinking" o texto previo
    4. JSON donde la primera letra es la predicción
    """

    if not raw_response or not raw_response.strip():
        return {
            "label": None,
            "parse_valid": False,
            "parse_error": "Empty response"
        }

    raw = raw_response.strip()

    # Intento 1: Buscar JSON con llaves { ... } usando regex
    # Encontrar el primer { y el último } correspondiente
    start = raw.find("{")
    while start != -1:
        # Buscar llave de cierre correspondiente
        depth = 0
        end = start
        in_string = False
        escape = False

        for i in range(start, len(raw)):
            ch = raw[i]

            if escape:
                escape = False
                continue

            if ch == '\\' and in_string:
                escape = True
                continue

            if ch == '"' and not escape:
                in_string = not in_string
                escape = False
                continue

            if not in_string:
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break

        if depth == 0 and end > start:
            json_str = raw[start:end]
            try:
                data = json.loads(json_str)
                label = data.get("prediction") or data.get("label")
                if label in ("A", "B", "C", "D"):
                    return {
                        "label": label,
                        "parse_valid": True,
                        "parse_error": None,
                        "raw_json": json_str
                    }
            except json.JSONDecodeError:
                pass

        # Buscar siguiente {
        start = raw.find("{", start + 1)

    # Intento 2: Buscar solo la letra al inicio (A, B, C, D)
    # Si el modelo emitió solo la letra al principio
    first_char = raw[0] if raw else ""
    if first_char in ("A", "B", "C", "D"):
        # Buscar JSON completo después
        # Intentar extraer el JSON completo
        json_start = raw.find("{")
        if json_start != -1:
            json_end = raw.rfind("}") + 1
            if json_end > json_start:
                json_str = raw[json_start:json_end]
                try:
                    data = json.loads(json_str)
                    label = data.get("prediction") or data.get("label")
                    if label in ("A", "B", "C", "D"):
                        return {
                            "label": label,
                            "parse_valid": True,
                            "parse_error": None,
                            "raw_json": json_str
                        }
                except json.JSONDecodeError:
                    pass

        # Si no hay JSON válido, regresar la primera letra
        return {
            "label": first_char,
            "parse_valid": True,  # Consideramos válida la primera letra
            "parse_error": None,
            "raw_json": None
        }

    # Intento 3: Buscar patrones como "prediction: A" o "Label: A" fuera de JSON
    for pattern in [r'["\']?prediction["\']?\s*:\s*["\']?([A-D])["\']?',
                    r'["\']?label["\']?\s*:\s*["\']?([A-D])["\']?']:
        match = re.search(pattern, raw, re.IGNORECASE)
        if match:
            return {
                "label": match.group(1),
                "parse_valid": True,
                "parse_error": None,
                "raw_json": None
            }

    return {
        "label": None,
        "parse_valid": False,
        "parse_error": "JSON not found in response"
    }
