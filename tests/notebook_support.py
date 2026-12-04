import json
from pathlib import Path

NOTEBOOK = Path("notebook/03_model_training_BERT.ipynb")


def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def code_cells():
    return [
        "".join(cell.get("source", []))
        for cell in notebook()["cells"]
        if cell.get("cell_type") == "code"
    ]


def output_text():
    chunks = []
    for cell in notebook()["cells"]:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                chunks.append("".join(output.get("text", [])))
            elif "text/plain" in output.get("data", {}):
                plain = output["data"]["text/plain"]
                chunks.append("".join(plain) if isinstance(plain, list) else plain)
    return "\n".join(chunks)


def extract_function(source: str, name: str) -> str:
    lines = source.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(f"def {name}"))
    end = start + 1
    while end < len(lines):
        line = lines[end]
        if line.strip() == "":
            nxt = end + 1
            while nxt < len(lines) and lines[nxt].strip() == "":
                nxt += 1
            if nxt >= len(lines) or not lines[nxt].startswith((" ", "\t")):
                break
        elif not line.startswith((" ", "\t")):
            break
        end += 1
    return "\n".join(lines[start:end]) + "\n"
