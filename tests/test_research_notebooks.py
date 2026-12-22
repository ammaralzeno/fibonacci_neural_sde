"""Notebooks are committed without outputs, and hold no logic that belongs in a module."""
import ast
import json

import pytest

from experiments.research.clear_outputs import FOLDER, cleared, main

NOTEBOOKS = sorted(FOLDER.glob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_has_no_outputs(path):
    text = path.read_text(encoding="utf-8")
    assert text == cleared(text), "Run: python -m experiments.research.clear_outputs"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_defines_no_functions(path):
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            nodes = ast.walk(ast.parse("".join(cell["source"])))
            assert not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in nodes), "Move it to a module"


def test_clearing_keeps_the_source_and_removes_the_rest(tmp_path):
    cell = dict(cell_type="code", id="a", metadata={"collapsed": True}, source=["1 + 1"], execution_count=3,
                outputs=[dict(output_type="stream", name="stdout", text=["/home/someone"])])
    path = tmp_path / "x.ipynb"
    path.write_text(json.dumps(dict(cells=[cell], metadata={"kernelspec": {"name": "mine"}}, nbformat=4,
                                    nbformat_minor=5)))
    main(tmp_path)
    text = path.read_text()
    assert "1 + 1" in text and "/home/someone" not in text and "mine" not in text and cleared(text) == text
