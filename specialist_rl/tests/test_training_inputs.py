import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from specialist_rl.routes import EXPECTED_BUCKETS, TEACHER_ROUTES, TEACHER_SPECS, teacher_routes
from specialist_rl.training import validate_opd_inputs


class OPDInputTests(unittest.TestCase):
    def test_complete_input_manifest_is_accepted_and_missing_bucket_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "train.jsonl").open("w") as handle:
                for bucket in EXPECTED_BUCKETS:
                    pool, group = bucket.split("@")
                    row = {"id": bucket, "pool": pool, "lang": "en" if group == "en" else "hi"}
                    handle.write(json.dumps(row) + "\n")
            config = teacher_routes()
            (root / "routes.json").write_text(json.dumps({"routes": TEACHER_ROUTES}))
            teachers = {}
            for name, spec in TEACHER_SPECS.items():
                spec = dict(spec)
                if spec["weights_required"]:
                    spec["weights"] = f"/external/{name}.pt"
                teachers[name] = spec
            (root / "teachers.json").write_text(json.dumps(teachers))
            mix = {bucket: row["share"] for bucket, row in config["buckets"].items()}
            args = SimpleNamespace(routes=str(root / "routes.json"), teachers=str(root / "teachers.json"),
                                   train=str(root / "train.jsonl"), mix=mix)
            resolved = validate_opd_inputs(args)
            self.assertEqual(len(resolved["bucket_rows"]), len(EXPECTED_BUCKETS))
            with (root / "train.jsonl").open("w") as handle:
                for bucket in EXPECTED_BUCKETS[:-1]:
                    pool, group = bucket.split("@")
                    handle.write(json.dumps({"id": bucket, "pool": pool, "lang": "en" if group == "en" else "hi"}) + "\n")
            with self.assertRaisesRegex(ValueError, "missing_buckets:translation@indic"):
                validate_opd_inputs(args)


if __name__ == "__main__":
    unittest.main()
