"""
test_pipeline.py — End-to-end smoke test of the MEDA runner.

Drives main.py on a synthetic 2-variable Lotka–Volterra system with a tiny
GA budget (population_size=20, generations=10). The point is to catch
contract breakages — a missing field in results.json, a function signature
that diverged between caller and callee — not to verify the GA's optimization
quality. The toy system fits in a few seconds.
"""

from __future__ import annotations
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

# Path setup mirrors test_scripts.py
SCRIPTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "..", "skills", "meda", "scripts",
)
sys.path.insert(0, os.path.abspath(SCRIPTS_DIR))


def _synthesize_lv_csv(path: str, n_pts: int = 200, t_end: float = 12.0) -> None:
    """Integrate canonical LV and write to CSV with columns t, H, P."""
    from scipy.integrate import solve_ivp
    def rhs(t, y):
        H, P = y
        return [H - 0.5 * H * P, -0.8 * P + 0.3 * H * P]
    t_eval = np.linspace(0, t_end, n_pts)
    sol = solve_ivp(rhs, (0, t_end), [1.0, 0.5], t_eval=t_eval,
                    rtol=1e-6, atol=1e-9, method="RK45")
    assert sol.success
    pd.DataFrame({"t": sol.t, "H": sol.y[0], "P": sol.y[1]}).to_csv(path, index=False)


class TestEndToEndPipeline(unittest.TestCase):

    def test_data_anchored_smoke(self):
        """Full data_anchored run on synthetic LV; verify results.json schema."""
        with tempfile.TemporaryDirectory() as d:
            data_csv = os.path.join(d, "lv.csv")
            _synthesize_lv_csv(data_csv)

            setup_path = os.path.join(d, "setup.yaml")
            problem_path = os.path.join(d, "problem.json")
            results_path = os.path.join(d, "results.json")
            ckpt_path = os.path.join(d, "checkpoint.json")

            setup = {
                "mode": "data_anchored",
                "weighting_strategy": "equi_weighted",
                "variables": [
                    {"name": "H", "description": "prey"},
                    {"name": "P", "description": "predator"},
                ],
                "data_file": data_csv,
                "time_column": "t",
                "poly_max_degree": 2,
                "population_size": 20,
                "generations": 10,
                "n_workers": 1,
                "checkpoint_file": ckpt_path,
                "checkpoint_every": 50,
                "patience": 0,
                "weight_constraints": 0.4,
                "weight_data": 0.5,
                "weight_regularization": 0.1,
                "hard_constraint_min_score": 0.5,
                "regularization_min_constraint_score": 0.0,
                "candidate_soft_floor": 0.0,
                "regularization": {
                    "kind": "l0",
                    "scale": 3.0,
                    "couple_to_data": False,
                },
            }
            problem = {
                "weighting_strategy": "equi_weighted",
                "ode_variables": ["H", "P"],
                "constraints": [
                    {"id": "C1", "subject": "value", "relation": "gt",
                     "variable": "H", "target": 0, "hardness": "soft"},
                    {"id": "C2", "subject": "value", "relation": "gt",
                     "variable": "P", "target": 0, "hardness": "soft"},
                ],
                "seeds": [
                    {"dH/dt": ["H", "H*P"], "dP/dt": ["P", "H*P"]},
                ],
            }
            with open(setup_path, "w") as f:
                yaml.safe_dump(setup, f)
            with open(problem_path, "w") as f:
                json.dump(problem, f)

            # Driver invocation must use a subprocess so multiprocessing pool
            # initializers don't conflict with the test runner's import state.
            import subprocess
            cmd = [
                sys.executable,
                os.path.join(SCRIPTS_DIR, "main.py"),
                "--setup", setup_path,
                "--problem", problem_path,
                "--mode", "data_anchored",
                "--data", data_csv,
                "--output", results_path,
            ]
            cp = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=180)
            self.assertEqual(cp.returncode, 0,
                             msg=f"main.py exited {cp.returncode}\n"
                                 f"STDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")
            self.assertTrue(os.path.exists(results_path),
                            msg=f"results.json missing\nSTDOUT:\n{cp.stdout}")

            with open(results_path) as f:
                results = json.load(f)
            # Schema sanity — every key the Report agent depends on
            for key in ("mode", "best_equations", "n_nonzero_terms",
                        "best_fitness", "constraint_score",
                        "regularization_reward", "hard_constraint_score",
                        "hard_pass", "weighting_strategy"):
                self.assertIn(key, results, msg=f"missing key {key!r}")
            self.assertEqual(results["mode"], "data_anchored")
            self.assertIn("dH/dt", results["best_equations"])
            self.assertIn("dP/dt", results["best_equations"])

            # The runner's Step 3 artifact (symbolic_regression.md) is part of
            # the session contract: report.md and recapper.md read it, and the
            # manifest lists it. The GA script stage must produce it alongside
            # results.json or the audit trail silently loses the narrative.
            summary_path = os.path.join(os.path.dirname(results_path),
                                        "symbolic_regression.md")
            self.assertTrue(os.path.exists(summary_path),
                            msg=f"symbolic_regression.md missing\nSTDOUT:\n{cp.stdout}")
            with open(summary_path) as f:
                summary = f.read()
            for section in ("## Mode", "## Families tested", "## Seeds tested",
                            "## Best equation", "## Fitness"):
                self.assertIn(section, summary,
                              msg=f"summary missing section {section!r}")
            self.assertIn("dH/dt", summary)
            self.assertIn("Selection reason", summary)


if __name__ == "__main__":
    unittest.main(verbosity=2)
