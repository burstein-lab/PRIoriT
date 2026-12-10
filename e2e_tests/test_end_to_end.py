"""
The `priorit` command run as a user runs it, on small fixed inputs, compared with recorded results.

The runs annotate with the real tools and read the real data, so the module skips unless
`priorit check` passes. Run it from the repository root:

    python -m unittest discover -s e2e_tests

or as a script, to pass the data directory to every `priorit` command:

    python e2e_tests/test_end_to_end.py --data-dir DIR

Each run's output stays in e2e_tests/output/ until the next run. A test with no recorded result
fails and names the file to review and copy into e2e_tests/expected/.
"""

import argparse
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import pandas as pd

E2E_DIR = Path(__file__).resolve().parent
DATA_DIR = E2E_DIR / "data"
EXPECTED_DIR = E2E_DIR / "expected"
OUTPUT_DIR = E2E_DIR / "output"

PREDICT_FASTA = DATA_DIR / "predict_plasmid.fna"
TRAINING_FASTA = DATA_DIR / "training_plasmids.fna"
TRAINING_ORIT_HITS = DATA_DIR / "training_plasmids_orit_hits.parquet"

COMPARED_FILE_NAMES = ["predictions.tsv", "sequences.tsv"]
# predictions.tsv rounds scores to 3 decimals; one unit absorbs a score on a rounding boundary.
SCORE_TOLERANCE = 1e-3
RUN_TIMEOUT_SECONDS = 2 * 60 * 60
STDERR_TAIL_CHARS = 4000

# Set by --data-dir when the module runs as a script; otherwise priorit finds the data itself.
data_dir_arguments: list[str] = []


def setUpModule():
    if shutil.which("priorit") is None:
        raise unittest.SkipTest("priorit is not on PATH")
    check_result = subprocess.run(
        ["priorit", "check", *data_dir_arguments], capture_output=True, text=True, timeout=600
    )
    if check_result.returncode != 0:
        failed_checks = [
            line.strip() for line in check_result.stdout.splitlines() if "FAIL" in line
        ]
        raise unittest.SkipTest(f"'priorit check' failed: {'; '.join(failed_checks)}")


def _fresh_output_dir(name: str) -> Path:
    output_dir = OUTPUT_DIR / name
    shutil.rmtree(output_dir, ignore_errors=True)
    return output_dir


class EndToEndTestCase(unittest.TestCase):
    def run_priorit(self, *arguments: str) -> None:
        run_result = subprocess.run(
            ["priorit", *arguments, *data_dir_arguments],
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT_SECONDS,
        )
        self.assertEqual(
            run_result.returncode,
            0,
            msg=f"priorit {' '.join(arguments)} failed:\n"
            f"{run_result.stderr[-STDERR_TAIL_CHARS:]}",
        )

    def assert_matches_expected(self, output_dir: Path, expected_dir: Path) -> None:
        for file_name in COMPARED_FILE_NAMES:
            actual_path = output_dir / file_name
            expected_path = expected_dir / file_name
            with self.subTest(file=str(expected_path.relative_to(E2E_DIR))):
                if not expected_path.exists():
                    self.fail(
                        f"No recorded result. Review {actual_path} and copy it to "
                        f"{expected_path}"
                    )
                pd.testing.assert_frame_equal(
                    pd.read_csv(actual_path, sep="\t"),
                    pd.read_csv(expected_path, sep="\t"),
                    check_exact=False,
                    rtol=0,
                    atol=SCORE_TOLERANCE,
                )


class TestPredict(EndToEndTestCase):
    def test_the_published_model_gives_the_recorded_predictions(self):
        output_dir = _fresh_output_dir("predict")

        self.run_priorit("predict", str(PREDICT_FASTA), "-o", str(output_dir))

        self.assert_matches_expected(output_dir, EXPECTED_DIR / "predict")


class TestTrainThenPredict(EndToEndTestCase):
    def test_a_model_trained_on_five_plasmids_gives_the_recorded_predictions(self):
        train_output_dir = _fresh_output_dir("train")
        predict_output_dir = _fresh_output_dir("train_predict")

        self.run_priorit(
            "train",
            str(TRAINING_FASTA),
            "--orit-hits",
            str(TRAINING_ORIT_HITS),
            "-o",
            str(train_output_dir),
        )
        # Far below any operating point: a model fitted on five plasmids scores low everywhere.
        self.run_priorit(
            "predict",
            str(PREDICT_FASTA),
            "--model",
            str(train_output_dir / "main_model.pkl"),
            "--threshold",
            "0.00005",
            "-o",
            str(predict_output_dir),
        )

        self.assert_matches_expected(predict_output_dir, EXPECTED_DIR / "train_predict")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data-dir")
    script_args, unittest_args = parser.parse_known_args()
    if script_args.data_dir:
        data_dir_arguments = ["--data-dir", script_args.data_dir]
    unittest.main(argv=[sys.argv[0], *unittest_args])
