"""Check notebook model wiring without launching expensive Dynesty pilots."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from nismo import Model

NOTEBOOKS = sorted(
    (Path(__file__).resolve().parents[1] / "examples/notebooks").glob("*.ipynb")
)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebooks_use_original_callbacks_and_samples(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in notebook["cells"]]
    source = "\n".join(sources)
    for removed in (
        "to_unbounded",
        "to_physical",
        "transformed_logprior",
        "training_z",
    ):
        assert removed not in source
    assert "print_progress=True" in source
    assert "samples=nis_result.samples" in source
    model_source = next(s for s in sources if "model = Model(" in s)
    tree = ast.parse(model_source)
    setup = ast.Module(
        body=[
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id in ("PARAMETER_NAMES", "model")
                for t in node.targets
            )
        ],
        type_ignores=[],
    )

    def logprior(x):
        return -10.0

    def loglikelihood(x):
        return float(x[0])

    context = dict(Model=Model, NDIM=2, logprior=logprior, loglikelihood=loglikelihood)
    exec(compile(setup, str(path), "exec"), context)
    model = context["model"]
    assert model.log_prior is logprior
    assert model.log_likelihood is loglikelihood
    assert model.parameter_names == ("x1", "x2")
    assert model.log_likelihood(np.array([2.0, 3.0])) == 2.0
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_code_compiles_and_uses_nismo(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    imports = set()
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, str(path), "exec")
            imports.update(
                node.module
                for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.ImportFrom)
            )
    assert "nismo" in imports
    assert "morphnis" not in imports
