import copy
import math
import unittest

from specialist_rl.routes import (
    BUCKET_MODES,
    ENGLISH_POOLS,
    EXPECTED_BUCKETS,
    INDIC_LANGS,
    OPD_SHARES,
    TEACHER_ROUTES,
    TEACHER_SPECS,
    ManifestError,
    opd_mixture,
    release_gate,
    teacher_routes,
    validate_teacher_manifest,
)


EXPECTED_ROUTES = {
    "math@en": "stock_4b",
    "code@en": "stock_4b",
    "science@en": "stock_4b",
    "customer@en": "stock_4b",
    "tools@en": "stock_4b",
    "instructions@en": "stock_4b",
    "knowledge@en": "stock_4b",
    "translation@en": "stock_4b",
    "math@indic": "indic_stem_1p7b",
    "science@indic": "indic_stem_1p7b",
    "customer@indic": "indic_agent_4b",
    "tools@indic": "indic_agent_4b",
    "instructions@indic": "indic_language_1p7b",
    "knowledge@indic": "indic_language_1p7b",
    "translation@indic": "indic_language_1p7b",
}
EXPECTED_SHARES = {
    "math@en": 0.14,
    "code@en": 0.08,
    "science@en": 0.10,
    "customer@en": 0.09,
    "tools@en": 0.06,
    "instructions@en": 0.09,
    "knowledge@en": 0.035,
    "translation@en": 0.015,
    "math@indic": 0.06,
    "science@indic": 0.04,
    "customer@indic": 0.09,
    "tools@indic": 0.06,
    "instructions@indic": 0.09,
    "knowledge@indic": 0.035,
    "translation@indic": 0.015,
}
EXPECTED_MODES = {
    "math": {"high": 0.5, "low": 0.3, "off": 0.2},
    "code": {"high": 0.5, "low": 0.3, "off": 0.2},
    "science": {"high": 0.5, "low": 0.3, "off": 0.2},
    "customer": {"off": 0.6, "low": 0.4},
    "tools": {"low": 0.5, "off": 0.5},
    "instructions": {"off": 0.6, "low": 0.4},
    "knowledge": {"low": 0.6, "off": 0.4},
    "translation": {"off": 1.0},
}


def valid_manifest():
    return {
        "buckets": {
            bucket: {"rows": index + 1}
            for index, bucket in enumerate(EXPECTED_BUCKETS)
        },
        "routes": dict(EXPECTED_ROUTES),
        "teachers": {
            "stock_4b": {"rows": 44224},
            "indic_stem_1p7b": {
                "rows": 65536,
                "weights": "/models/indic-stem/weights.safetensors",
            },
            "indic_agent_4b": {
                "rows": 65536,
                "weights": "/models/indic-agent/weights.safetensors",
            },
            "indic_language_1p7b": {
                "rows": 65536,
                "weights": "/models/indic-language/weights.safetensors",
            },
        },
        "mix": dict(EXPECTED_SHARES),
    }


class RouteConfigTests(unittest.TestCase):
    def test_every_english_and_indic_pool_has_the_revised_teacher(self):
        config = teacher_routes()
        self.assertEqual(TEACHER_ROUTES, EXPECTED_ROUTES)
        self.assertEqual(config["routes"], EXPECTED_ROUTES)
        self.assertEqual(len(config["buckets"]), 15)
        for pool in ENGLISH_POOLS:
            self.assertEqual(config["buckets"][f"{pool}@en"]["teacher"], "stock_4b")
        self.assertNotIn("code@indic", config["buckets"])

    def test_exact_mix_modes_languages_and_teacher_specs(self):
        config = teacher_routes()
        self.assertEqual(OPD_SHARES, EXPECTED_SHARES)
        self.assertEqual(BUCKET_MODES, EXPECTED_MODES)
        self.assertTrue(math.isclose(sum(OPD_SHARES.values()), 1.0, abs_tol=1e-12))
        for bucket, details in config["buckets"].items():
            with self.subTest(bucket=bucket):
                self.assertEqual(details["share"], EXPECTED_SHARES[bucket])
                self.assertEqual(details["modes"], EXPECTED_MODES[details["pool"]])
                expected_langs = ["en"] if bucket.endswith("@en") else list(INDIC_LANGS)
                self.assertEqual(details["languages"], expected_langs)
        self.assertEqual(TEACHER_SPECS["stock_4b"]["rows"], 44224)
        self.assertFalse(TEACHER_SPECS["stock_4b"]["weights_required"])
        self.assertTrue(TEACHER_SPECS["stock_4b"]["directory_native_weights"])
        for name in ("indic_stem_1p7b", "indic_agent_4b", "indic_language_1p7b"):
            self.assertEqual(TEACHER_SPECS[name]["rows"], 65536)
            self.assertTrue(TEACHER_SPECS[name]["weights_required"])

    def test_returned_config_does_not_alias_mutable_constants(self):
        first = teacher_routes()
        first["routes"]["math@en"] = "changed"
        first["buckets"]["math@en"]["modes"]["high"] = 1.0
        first["teachers"]["stock_4b"]["rows"] = 1
        second = teacher_routes()
        self.assertEqual(second["routes"], EXPECTED_ROUTES)
        self.assertEqual(second["buckets"]["math@en"]["modes"]["high"], 0.5)
        self.assertEqual(second["teachers"]["stock_4b"]["rows"], 44224)

    def test_incomplete_mix_is_never_renormalized_even_when_requested(self):
        partial = dict(EXPECTED_SHARES)
        del partial["translation@indic"]
        for normalize in (False, True):
            with self.subTest(normalize=normalize), self.assertRaisesRegex(
                ValueError, "missing_opd_buckets:translation@indic"
            ):
                opd_mixture(partial, normalize=normalize)

    def test_complete_mix_is_normalized_only_explicitly(self):
        unnormalized = dict(EXPECTED_SHARES)
        unnormalized["math@en"] = 0.24
        with self.assertRaisesRegex(ValueError, "opd_shares_must_sum_to_one"):
            opd_mixture(unnormalized)
        normalized = opd_mixture(unnormalized, normalize=True)
        self.assertTrue(math.isclose(sum(normalized.values()), 1.0, abs_tol=1e-12))
        self.assertEqual(normalized["math@en"], 0.24 / 1.1)
        self.assertEqual(set(normalized), set(EXPECTED_BUCKETS))

    def test_unknown_empty_and_nonfinite_shares_fail_closed(self):
        unknown = dict(EXPECTED_SHARES)
        unknown["code@indic"] = 0.01
        with self.assertRaisesRegex(ValueError, "unknown_opd_buckets"):
            opd_mixture(unknown)
        for bad in (0, -0.1, float("nan"), float("inf"), True, "0.14"):
            shares = dict(EXPECTED_SHARES)
            shares["math@en"] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid_opd_share"):
                opd_mixture(shares)


class TeacherManifestTests(unittest.TestCase):
    def assert_rejected(self, manifest, fragment):
        with self.assertRaises(ManifestError) as caught:
            validate_teacher_manifest(manifest)
        self.assertIn(fragment, str(caught.exception))

    def test_valid_complete_manifest_resolves_config_and_optional_hashes(self):
        manifest = valid_manifest()
        manifest["teachers"]["stock_4b"]["sha256"] = "A" * 64
        manifest["teachers"]["indic_agent_4b"]["sha256"] = "0123456789abcdef" * 4
        before = copy.deepcopy(manifest)
        config = validate_teacher_manifest(manifest)
        self.assertEqual(manifest, before)
        self.assertEqual(config["routes"], EXPECTED_ROUTES)
        self.assertEqual(
            config["bucket_rows"],
            {bucket: index + 1 for index, bucket in enumerate(EXPECTED_BUCKETS)},
        )
        self.assertIsNone(config["teachers"]["stock_4b"]["weights"])
        self.assertEqual(config["teachers"]["stock_4b"]["sha256"], "A" * 64)
        self.assertEqual(
            config["teachers"]["indic_agent_4b"]["weights"],
            "/models/indic-agent/weights.safetensors",
        )
        self.assertEqual(config["buckets"]["science@indic"]["share"], 0.04)

    def test_nonempty_row_lists_are_valid_bucket_evidence(self):
        manifest = valid_manifest()
        manifest["buckets"]["math@en"] = [{"id": "one"}]
        config = validate_teacher_manifest(manifest)
        self.assertEqual(config["bucket_rows"]["math@en"], 1)

    def test_missing_expected_buckets_are_rejected(self):
        for buckets in ({}, None):
            manifest = valid_manifest()
            manifest["buckets"] = buckets
            with self.subTest(buckets=buckets):
                self.assert_rejected(manifest, "missing_buckets")
        manifest = valid_manifest()
        del manifest["buckets"]["tools@indic"]
        self.assert_rejected(manifest, "missing_buckets:tools@indic")

    def test_empty_and_malformed_expected_buckets_are_rejected(self):
        cases = (
            (0, "empty_bucket"),
            (-1, "empty_bucket"),
            ([], "empty_bucket"),
            ({"rows": 0}, "empty_bucket"),
            ({"rows": False}, "invalid_bucket"),
            ({}, "invalid_bucket"),
            (None, "invalid_bucket"),
            ("10", "invalid_bucket"),
        )
        for value, reason in cases:
            manifest = valid_manifest()
            manifest["buckets"]["knowledge@en"] = value
            with self.subTest(value=value):
                self.assert_rejected(manifest, f"{reason}:knowledge@en")

    def test_unknown_buckets_are_rejected(self):
        manifest = valid_manifest()
        manifest["buckets"]["code@indic"] = 10
        self.assert_rejected(manifest, "unknown_buckets:code@indic")

    def test_missing_and_empty_routes_are_rejected(self):
        for routes in ({}, None):
            manifest = valid_manifest()
            manifest["routes"] = routes
            with self.subTest(routes=routes):
                self.assert_rejected(manifest, "missing_routes")
        manifest = valid_manifest()
        del manifest["routes"]["math@indic"]
        self.assert_rejected(manifest, "missing_routes:math@indic")
        for value in ("", {}, {"teacher": ""}, None):
            manifest = valid_manifest()
            manifest["routes"]["science@en"] = value
            with self.subTest(value=value):
                self.assert_rejected(manifest, "missing_route:science@en")

    def test_unknown_route_buckets_are_rejected(self):
        manifest = valid_manifest()
        manifest["routes"]["code@indic"] = "stock_4b"
        self.assert_rejected(manifest, "unknown_route_buckets:code@indic")

    def test_unknown_teacher_names_are_rejected_in_routes_and_specs(self):
        manifest = valid_manifest()
        manifest["routes"]["math@en"] = "mystery_teacher"
        self.assert_rejected(manifest, "unknown_teacher:math@en:mystery_teacher")
        manifest = valid_manifest()
        manifest["teachers"]["mystery_teacher"] = {"rows": 65536}
        self.assert_rejected(manifest, "unknown_teachers:mystery_teacher")

    def test_known_but_wrong_route_is_rejected(self):
        manifest = valid_manifest()
        manifest["routes"]["customer@indic"] = "indic_stem_1p7b"
        self.assert_rejected(
            manifest,
            "wrong_route:customer@indic:expected=indic_agent_4b,actual=indic_stem_1p7b",
        )

    def test_missing_teacher_specs_are_rejected(self):
        for teachers in ({}, None):
            manifest = valid_manifest()
            manifest["teachers"] = teachers
            with self.subTest(teachers=teachers):
                self.assert_rejected(manifest, "missing_teachers")
        manifest = valid_manifest()
        del manifest["teachers"]["indic_language_1p7b"]
        self.assert_rejected(manifest, "missing_teachers:indic_language_1p7b")

    def test_every_trained_teacher_requires_explicit_nonempty_weights(self):
        for name in ("indic_stem_1p7b", "indic_agent_4b", "indic_language_1p7b"):
            for value in (None, "", "   "):
                manifest = valid_manifest()
                if value is None:
                    del manifest["teachers"][name]["weights"]
                else:
                    manifest["teachers"][name]["weights"] = value
                with self.subTest(name=name, value=value):
                    self.assert_rejected(manifest, f"missing_teacher_weights:{name}")

    def test_stock_teacher_may_omit_weights_but_rejects_malformed_explicit_weights(self):
        manifest = valid_manifest()
        self.assertIsNone(validate_teacher_manifest(manifest)["teachers"]["stock_4b"]["weights"])
        for value in ("", "   ", 123):
            manifest = valid_manifest()
            manifest["teachers"]["stock_4b"]["weights"] = value
            with self.subTest(value=value):
                self.assert_rejected(manifest, "invalid_teacher_weights:stock_4b")

    def test_wrong_teacher_rows_are_rejected_for_every_teacher(self):
        for name, expected in (("stock_4b", 44224), ("indic_stem_1p7b", 65536),
                               ("indic_agent_4b", 65536), ("indic_language_1p7b", 65536)):
            for rows in (expected + 1, True, str(expected), None):
                manifest = valid_manifest()
                manifest["teachers"][name]["rows"] = rows
                with self.subTest(name=name, rows=rows):
                    self.assert_rejected(manifest, f"wrong_teacher_rows:{name}")

    def test_malformed_supplied_sha256_is_rejected(self):
        for digest in ("", "a" * 63, "a" * 65, "g" * 64, "xyz", 123, None):
            manifest = valid_manifest()
            if digest is None:
                manifest["teachers"]["indic_stem_1p7b"]["sha256"] = []
            else:
                manifest["teachers"]["indic_stem_1p7b"]["sha256"] = digest
            with self.subTest(digest=digest):
                self.assert_rejected(manifest, "malformed_sha256:indic_stem_1p7b")

    def test_manifest_mix_is_not_silently_completed_or_renormalized(self):
        manifest = valid_manifest()
        del manifest["mix"]["translation@en"]
        self.assert_rejected(manifest, "missing_opd_buckets:translation@en")
        manifest = valid_manifest()
        manifest["mix"]["math@en"] = 0.24
        with self.assertRaisesRegex(ValueError, "opd_shares_must_sum_to_one"):
            validate_teacher_manifest(manifest)


class ReleaseGateTests(unittest.TestCase):
    def floors(self):
        return {
            "math@en": {"accuracy": 0.70, "eos": 0.95, "loop": 0.01},
            "math@indic": {"accuracy": 0.60, "eos": 0.94, "loop": 0.02},
        }

    def metrics(self):
        return {
            "math@en": {"accuracy": 0.75, "eos": 0.97, "loop": 0.005},
            "math@indic": {"accuracy": 0.65, "eos": 0.96, "loop": 0.01},
        }

    def test_all_cells_must_meet_their_own_absolute_floors(self):
        report = release_gate(self.metrics(), self.floors())
        self.assertTrue(report["passes"])
        self.assertTrue(all(cell["passes"] for cell in report["cells"].values()))
        cells = self.metrics()
        cells["math@indic"]["accuracy"] = 0.59
        report = release_gate(cells, self.floors())
        self.assertFalse(report["passes"])
        self.assertTrue(report["cells"]["math@en"]["passes"])
        self.assertFalse(report["cells"]["math@indic"]["checks"]["accuracy"])

    def test_sft_improvement_does_not_replace_absolute_accuracy_floor(self):
        cells = {"math@en": {"accuracy": 0.69, "eos": 0.99, "loop": 0.0, "sft_accuracy": 0.1}}
        floors = {"math@en": {"accuracy": 0.70, "eos": 0.95, "loop": 0.01}}
        report = release_gate(cells, floors)
        self.assertFalse(report["passes"])
        self.assertFalse(report["cells"]["math@en"]["checks"]["accuracy"])

    def test_eos_minimum_and_loop_maximum_are_independent(self):
        for metric, value, check in (("eos", 0.949, "eos"), ("loop", 0.011, "loop")):
            cells = {"math@en": self.metrics()["math@en"]}
            cells["math@en"][metric] = value
            floors = {"math@en": self.floors()["math@en"]}
            with self.subTest(metric=metric):
                report = release_gate(cells, floors)
                self.assertFalse(report["passes"])
                self.assertFalse(report["cells"]["math@en"]["checks"][check])

    def test_exact_floor_and_ceiling_boundaries_pass(self):
        cells = {"math@en": {"accuracy": 0.70, "eos": 0.95, "loop": 0.01}}
        floors = {"math@en": {"accuracy": 0.70, "eos": 0.95, "loop": 0.01}}
        self.assertTrue(release_gate(cells, floors)["passes"])

    def test_missing_or_invalid_cell_rates_fail_closed(self):
        cells = self.metrics()
        floors = self.floors()
        del floors["math@indic"]
        with self.assertRaisesRegex(ValueError, "missing_release_floors:math@indic"):
            release_gate(cells, floors)
        for metric in ("accuracy", "eos", "loop"):
            cells = {"math@en": self.metrics()["math@en"]}
            del cells["math@en"][metric]
            floors = {"math@en": self.floors()["math@en"]}
            with self.subTest(metric=metric), self.assertRaisesRegex(ValueError, "invalid_rate"):
                release_gate(cells, floors)


if __name__ == "__main__":
    unittest.main()
