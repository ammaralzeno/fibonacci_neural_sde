"""Remove outputs and local details from the research notebooks before committing them.

    python -m experiments.research.clear_outputs
"""
import json
from pathlib import Path

FOLDER = Path(__file__).parent / "notebooks"
KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}


def cleared(text):
    """The notebook without outputs, execution counts and metadata, as text."""
    notebook = json.loads(text)
    for cell in notebook["cells"]:
        cell["metadata"] = {}
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
    notebook["metadata"] = {"kernelspec": KERNEL, "language_info": {"name": "python"}}
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def main(folder=FOLDER):
    for path in sorted(folder.glob("*.ipynb")):
        text = path.read_text(encoding="utf-8")
        if text != cleared(text):
            path.write_text(cleared(text), encoding="utf-8")
            print(f"Cleared {path.name}")


if __name__ == "__main__":
    main()
