"""Small offline regression tests; never write into the evidence archive."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from agent import review, survey

ROOT = Path(__file__).resolve().parents[1]


class OfflineSurvey(unittest.TestCase):
    def test_published_review(self):
        with patch("socket.socket.connect", side_effect=AssertionError("unexpected network")):
            record = review.replay(ROOT / "agent/record", verbose=False)
            for name, text in survey.build(ROOT, record).items():
                self.assertEqual(text, (ROOT / name).read_text(encoding="utf8"))

    def test_changed_citation_or_query_is_rejected(self):
        for file, field in (("call2.json", "draft"), ("call1.json", "queries")):
            with self.subTest(file=file), tempfile.TemporaryDirectory() as tmp:
                record = Path(tmp) / "record"
                shutil.copytree(ROOT / "agent/record", record)
                path = record / file
                data = survey.read_json(path)
                data["answer"][field] += " [999]" if field == "draft" else ["unrecorded search"]
                path.write_text(json.dumps(data), encoding="utf8")
                with self.assertRaises(ValueError):
                    review.replay(record, verbose=False)

    def test_missing_or_duplicate_pair_is_rejected(self):
        lines = (ROOT / "results/test/scores.csv").read_text(encoding="utf8").splitlines()
        counts = survey.read_json(ROOT / "results/split.json")["test"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            for scores in (lines[:-1], lines+[lines[-1]]):
                path.write_text("\n".join(scores), encoding="utf8")
                with self.assertRaises(ValueError):
                    survey.matched_arms(path, counts)

    def test_modified_score_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name in ("scores.csv", "means.csv", "paired.csv"):
                shutil.copyfile(ROOT / "results/test" / name, path / name)
            scores = path / "scores.csv"
            data = scores.read_text(encoding="utf8").splitlines()
            fields = data[1].split(",")
            fields[data[0].split(",").index("energy")] = "99"
            data[1] = ",".join(fields)
            scores.write_text("\n".join(data), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "means mismatch"):
                survey.compare(path, survey.read_json(ROOT / "results/split.json")["test"], {})

    def test_changed_grid_is_rejected(self):
        table = survey.rows(ROOT / "agent/grid_audit.csv")
        run = survey.read_json(ROOT / "results/test/run.json")
        table[50]["control"] = table[49]["control"]
        with self.assertRaisesRegex(ValueError, "spacing constraint"):
            survey.inspect_grids(table, run)


if __name__ == "__main__":
    unittest.main()
