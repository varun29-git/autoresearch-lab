import base64
import json
from pathlib import Path
import tempfile
import unittest

from specialist_rl.rebuild import (
    finalize_rows,
    load_mapping,
    repair_candidates,
    require_passrate_coverage,
    write_candidate,
)
from specialist_rl.validate import audit_rows


def prompt(user, bot="<think>"):
    return ("<｜start▁of▁sentence｜><|System|>you are a helpful assistant.<｜end▁of▁sentence｜>"
            "<｜start▁of▁sentence｜><|User|>" + user +
            "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|>" + bot)


def row(item_id, pool, **kwargs):
    value = {
        "id": item_id, "pool": pool, "lang": "hi", "target": "hi", "source": "fixture",
        "mode": "high", "check": pool, "gold": "x", "prompt": base64.b64encode(b"\x01\x00").decode(),
        "prompt_tokens": 1, "teacher_tokens": 1, "cap": 100,
    }
    value.update(kwargs)
    return value


def off_renderer(user):
    return [1, 2, 3, 4]


class RebuildIntegrationTests(unittest.TestCase):
    def candidates(self):
        science_user = "Choose.\nE: first\nA: second"
        math_user = "Solve 2+2 and box the answer."
        translation_user = "His role won him an award."
        rows = [
            row("science-1", "science", text=prompt(science_user), gold="A", check="letter"),
            row("math-1", "math", text=prompt(math_user), gold="4", check="math"),
            row("translation-1", "translation", text=prompt(translation_user, "</think>"),
                gold="उनकी भूमिका ने उन्हें पुरस्कार दिलाया।", target="en", check="chrf"),
            row("if-1", "instructions", gold={"instruction_id_list": ["detectable_format:title"], "kwargs": [{}]},
                user="कविता लिखें", check="ifeval_g"),
            row("knowledge-1", "knowledge", gold={"answers": ["उत्तर"]},
                user="उत्तर एक अच्छा उत्तर है।\n\nQuestion: क्या?\n\nAnswer with exact words.", check="short_answer"),
            row("tool-1", "tools", gold=[{"name": "search", "arguments": {"limit": "3"}}],
                tools=[{"name": "search", "parameters": {"type": "object", "properties": {
                    "limit": {"type": "integer"}, "query": {"type": "string"}}, "required": ["limit"]}}],
                check="tool_calls"),
            row("code-1", "code", gold={"tests": ["assert f()"]}, check="code"),
        ]
        native = [row("native-if", "instructions", split="train",
                      gold={"instruction_id_list": ["detectable_format:title"], "kwargs": [{}]},
                      user="निबंध लिखें", check="ifeval_g")]
        teachers = {"science-1": "Reasoning.\nAnswer: E"}
        aligned = {"knowledge-1": {"answers": ["उत्तर"], "passage": "उत्तर एक अच्छा उत्तर है।"}}
        events, counts = repair_candidates(
            rows, split="train", teacher_answers=teachers, aligned_answers=aligned,
            render_off=off_renderer, decode=lambda r: r.get("text"), native_if=native,
            banned_gram_predicate=lambda r: False,
        )
        return list(events), counts

    def test_real_schema_end_to_end(self):
        rows, counts = self.candidates()
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(by_id["science-1"]["gold"], "E")
        self.assertEqual(by_id["translation-1"]["target"], "hi")
        self.assertIn("Translate the following text into Hindi.", by_id["translation-1"]["user"])
        self.assertEqual(by_id["math-1/off"]["split"], "train")
        self.assertEqual(by_id["math-1/off"]["cap"], 2048)
        self.assertEqual(by_id["science-1/off"]["cap"], 1024)
        self.assertEqual(by_id["tool-1"]["gold"][0]["arguments"]["limit"], 3)
        self.assertIn("native-if", by_id)
        self.assertEqual(counts["off_variants"], 2)
        report = audit_rows(rows)
        self.assertTrue(report["structural_ready"], report["errors"])

    def test_science_missing_raw_evidence_drops(self):
        source = row("science-bad", "science", text=prompt("Choose.\nE: first\nA: second"), gold="A", check="letter")
        events, _ = repair_candidates([source], split="train", render_off=off_renderer,
                                      decode=lambda r: r.get("text"))
        self.assertEqual(list(events), [])

    def test_full_passrate_coverage_and_teacher_rescue(self):
        rows, _ = self.candidates()
        rates = {row["id"].removesuffix("/off"): (1, 8) for row in rows}
        self.assertIsNone(require_passrate_coverage(rows, rates))
        self.assertEqual(len(list(finalize_rows(rows, rates))), len(rows))
        zero = dict(rates)
        zero["math-1"] = (0, 8)
        with self.assertRaisesRegex(ValueError, "teacher reachability"):
            require_passrate_coverage(rows, zero)
        rescued = list(finalize_rows(rows, zero, {"math-1": (1, 8)}))
        self.assertTrue(any(row["id"] == "math-1/off" for row in rescued))
        unrescued = list(finalize_rows(rows, zero, {"math-1": (0, 8)}))
        self.assertFalse(any(row["id"].removesuffix("/off") == "math-1" for row in unrescued))
        with self.assertRaisesRegex(ValueError, "missing policy pass rates"):
            require_passrate_coverage(rows, {})
        for invalid in ((True, 8), (-1, 8), (0, 0), (9, 8), (0.5, 8)):
            with self.subTest(invalid=invalid):
                malformed = dict(rates, **{"math-1": invalid})
                with self.assertRaisesRegex(ValueError, "pass-rate"):
                    require_passrate_coverage(rows, malformed, {"math-1": (1, 8)})

    def test_atomic_candidate_and_mapping(self):
        rows, _ = self.candidates()
        class Tokenizer:
            def decode(self, ids, skip_special_tokens=False):
                return "unused"
        with tempfile.TemporaryDirectory() as tmp:
            mapping_path = Path(tmp) / "answers.jsonl"
            mapping_path.write_text(json.dumps({"id": "x", "answer": "E"}) + "\n")
            manifest = write_candidate(Path(tmp) / "candidate", rows, [], tokenizer=None,
                                       provenance={"source": str(mapping_path)})
            self.assertTrue((Path(tmp) / "candidate" / "train.jsonl").exists())
            self.assertFalse(manifest["launch_ready"])
            self.assertEqual(len(manifest["provenance_hashes"][str(mapping_path)]), 64)
            self.assertEqual(load_mapping(mapping_path), {"x": "E"})


if __name__ == "__main__":
    unittest.main()
