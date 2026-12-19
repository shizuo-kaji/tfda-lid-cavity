import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from lid_cavity.ccm import convergence
from lid_cavity.cli import main


class CliTests(unittest.TestCase):
    def test_graph_end_to_end_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input"
            source.mkdir()
            (source / "Re_14000_snapshot_1.tsv").write_text(
                "time\tcot\tinfo\n0\tB+{c+}\t[(50,0)]\n"
                "0.01\tB+{c+.c+}\t[(50,0),(50,50)]\n0.02\terror\t[]\n"
                "0.03\tB+{c+}\t[(50,0)]\n"
            )
            out = root / "out"
            args = ["graph", str(source), "--out", str(out), "--sample-step", "0.01"]
            main(args)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["results"][0]["invalid_frames"], 1)
            self.assertEqual(manifest["results"][0]["transitions"], 2)
            self.assertEqual(len(manifest["inputs"]), 1)
            self.assertEqual(len(manifest["inputs"][0]["sha256"]), 64)
            with self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code, 2)

    @unittest.skipUnless(importlib.util.find_spec("pyEDM"), "optional CCM dependency not installed")
    def test_ccm_seed_direction_and_explicit_three_sizes(self):
        time = np.arange(160, dtype=float)
        frame = pd.DataFrame({"time": time, "x": np.sin(time / 7), "y": np.cos(time / 7)})
        kwargs = dict(
            columns="x",
            target="y",
            dimension=2,
            delay=1,
            library_sizes=[12, 19, 25],
            samples=2,
            seeds=[12],
            horizons=[-1, 0],
            exclusion_radius=2,
        )
        result = convergence(frame, **kwargs)
        repeated = convergence(frame, **kwargs)
        pd.testing.assert_frame_equal(result, repeated)
        self.assertEqual(sorted(result.library_size.unique()), [12, 19, 25])
        row = result[result.manifold == "x"].iloc[0]
        self.assertEqual(row.candidate_driver, "y")
        self.assertEqual(row.candidate_effect, "x")
        self.assertEqual(len(result), 12)


if __name__ == "__main__":
    unittest.main()
