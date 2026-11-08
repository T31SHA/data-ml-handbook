"""Check published numeric output for a small, stable subset of snippets."""
import math
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, "code")
OUTPUTS = {
    "n03_ipw_aipw.py",
    "n04_did.py",
    "n08_scd2.py",
    "s08_metrics.py",
}

# These outputs are intentionally not compared: timings vary, the full tuning
# run is slow, backend/device differences affect numeric details, and MLflow
# output includes environment-generated run metadata.
CASES = [pytest.param(name, id=name[:-3]) for name in sorted(OUTPUTS)] + [
    pytest.param("s01_numpy.py", marks=pytest.mark.skip(reason="wall-clock timings vary")),
    pytest.param("proj04_tune_eval.py", marks=pytest.mark.skip(reason="25-trial tuning run is slow")),
    pytest.param("s09_torch.py", marks=pytest.mark.skip(reason="backend/device numeric variation")),
    pytest.param("s09_keras.py", marks=pytest.mark.skip(reason="backend/device numeric variation")),
    pytest.param("s15_mlflow.py", marks=pytest.mark.skip(reason="environment-generated run metadata")),
]
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


@pytest.mark.parametrize("snippet", CASES)
def test_seeded_snippet_numbers_match_published_output(snippet):
    env = dict(os.environ, MPLBACKEND="Agg", KERAS_BACKEND=os.environ.get("KERAS_BACKEND", "tensorflow"))
    run = subprocess.run([sys.executable, snippet], cwd=CODE, capture_output=True, text=True, timeout=900, env=env)
    assert run.returncode == 0, f"{snippet} failed:\n{run.stderr[-3000:]}"

    published_path = os.path.join(CODE, "out", snippet[:-3] + ".txt")
    published = open(published_path).read()
    actual_numbers = [float(value) for value in NUMBER.findall(run.stdout)]
    expected_numbers = [float(value) for value in NUMBER.findall(published)]
    assert expected_numbers, f"no numeric values found in {published_path}"
    assert len(actual_numbers) == len(expected_numbers), (
        f"numeric output count changed for {snippet}: "
        f"expected {len(expected_numbers)}, got {len(actual_numbers)}"
    )
    for index, (actual, expected) in enumerate(zip(actual_numbers, expected_numbers)):
        assert math.isclose(actual, expected, rel_tol=1e-3, abs_tol=1e-12), (
            f"{snippet} numeric value {index} differs: expected {expected}, got {actual}"
        )
