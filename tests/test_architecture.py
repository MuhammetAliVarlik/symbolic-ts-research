"""The dependency rule of Clean Architecture, checked on the source text."""
import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "symbolic_ts_research"

ALLOWED_LAYERS = {
    "domain": {"domain"},
    "application": {"domain", "application"},
    "adapters": {"domain", "application", "adapters"},
}
# The inner layers calculate; reading, writing, plotting and tracking belong outside.
OUTER_CONCERNS = {"argparse", "json", "matplotlib", "mlflow", "pathlib", "pyarrow", "requests", "yfinance"}

# Phase 0 scripts are the unchanged record of how the Phase 0 results were made.
PHASE_0_SCRIPTS = {
    "fetch_ett.py", "fetch_finance.py", "prototype_tokenize.py", "run_acf_pacf.py",
    "run_granularity_matched_comparison.py", "run_granularity_matched_mean.py", "run_information_theory.py",
    "run_markov_baseline.py", "run_markov_equalized_n.py", "run_stationarity.py", "run_token_frequency.py",
    "run_transition_matrices.py", "run_transition_similarity.py", "run_white_noise_change_only.py",
    "run_white_noise_sanity_check.py",
}
NEW_SCRIPTS = sorted(p for p in (REPO_ROOT / "scripts").glob("*.py") if p.name not in PHASE_0_SCRIPTS)
LAYER_MODULES = [
    (layer, path) for layer in ALLOWED_LAYERS for path in sorted((REPO_ROOT / PACKAGE / layer).glob("**/*.py"))
]


def imported_modules(path: Path) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: use absolute imports, so that this test can check them"
            modules |= {f"{node.module}.{alias.name}" for alias in node.names}
    return modules


def test_the_layers_are_found():
    assert {layer for layer, _ in LAYER_MODULES} == set(ALLOWED_LAYERS)
    assert NEW_SCRIPTS


@pytest.mark.parametrize("layer, path", LAYER_MODULES, ids=lambda value: getattr(value, "name", value))
def test_layers_import_inward_only(layer, path):
    own_layers = {m.split(".")[1] for m in imported_modules(path) if m.split(".")[0] == PACKAGE}
    assert own_layers <= ALLOWED_LAYERS[layer]


@pytest.mark.parametrize(
    "path", [p for layer, p in LAYER_MODULES if layer != "adapters"], ids=lambda path: path.name
)
def test_inner_layers_have_no_outer_concerns(path):
    assert not {m.split(".")[0] for m in imported_modules(path)} & OUTER_CONCERNS


@pytest.mark.parametrize("path", NEW_SCRIPTS, ids=lambda path: path.name)
def test_scripts_do_not_import_scripts_or_change_the_path(path):
    script_names = {p.stem for p in (REPO_ROOT / "scripts").glob("*.py")}
    assert not {m.split(".")[0] for m in imported_modules(path)} & script_names
    assert "sys.path" not in path.read_text()
