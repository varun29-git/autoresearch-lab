"""CPU tests for native integration boundaries; no ROCm claims."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from terminus_1_1.closure import closure_candidates
from terminus_1_1.evaluation import certificate_from_outcomes, paired_manifest
from terminus_1_1.native import hidden_box
from terminus_1_1.packing import pack
from terminus_1_1.tests.support import decision, environment


class Tokenizer:
    @staticmethod
    def encode(text, add_special_tokens=False):
        class Encoding:
            ids = [1]
        return Encoding()

    @staticmethod
    def decode(ids, skip_special_tokens=False):
        return "a\n" if len(ids) == 2 else "a"


class NativeBoundaryTests(unittest.TestCase):
    def test_forward_hook_registered_once(self):
        class Module:
            def __init__(self):
                self.calls = 0
            def register_forward_hook(self, hook):
                self.calls += 1
                return hook
        class Model:
            def __init__(self):
                self.embed_rot_out = Module()
        import spark_cpt.train
        model = Model()
        first = hidden_box(model)
        second = hidden_box(model)
        self.assertIs(first, second)
        self.assertEqual(model.embed_rot_out.calls, 1)

    def test_forced_closure_propagates_to_packed_mask(self):
        original = decision(environment())
        candidate = closure_candidates(original, Tokenizer(), "</think>", fractions=(.5,))[0]
        record = candidate.training_record(advantage=.5)
        rows = pack([record], len(record["ids"]) - 1, require_logp=True)
        self.assertTrue(rows[0]["forced"][-1])
        self.assertEqual(rows[0]["forced"].sum(), 1)
        self.assertEqual(candidate.metadata["forced_indices"], [len(candidate.action_ids) - 1])

    def test_exact_checkpoint_round_trip(self):
        import torch
        from terminus_1_1.native import exact_checkpoint, restore_exact_checkpoint
        from spark_cpt.opd_checkpoint import rank_rng
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        original = model.weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            result = exact_checkpoint(path, model, optimizer, state={"step": 1},
                rank_states=[dict(rank=0, rng=rank_rng(torch.device("cpu"))),
                             dict(rank=1, rng=rank_rng(torch.device("cpu")))],
                world_size=2, config_sha256="config", parent_sha256="parent", kind="rft")
            self.assertTrue(Path(result["path"]).is_file())
            with torch.no_grad():
                model.weight.zero_()
            state = restore_exact_checkpoint(path, model, optimizer,
                config_sha256="config", world_size=2, device=torch.device("cpu"))
            self.assertEqual(state["step"], 1)
            self.assertTrue(torch.equal(model.weight, original))

    def test_old_logprob_forced_correction_uses_old_value(self):
        import torch
        from terminus_1_1.train_rl import old_logprobs
        import terminus_1_1.train_rl as train_rl
        row = dict(inputs=np.zeros(3, dtype=np.int64),
                   positions=np.arange(3, dtype=np.int64),
                   segments=np.zeros(3, dtype=np.int64),
                   mask=np.array([False, True, True]),
                   targets=np.array([-100, 1, 2]),
                   sampler_logp=np.array([0., -.8, -.9], dtype=np.float32),
                   forced=np.array([False, False, True]))
        class Network:
            def __init__(self):
                self.embed_rot_out = torch.nn.Identity()
                self.tok_embeddings = torch.nn.Embedding(4, 2)
            def clear_fp8_weight_cache(self):
                pass
            def __call__(self, inputs, *args, **kwargs):
                return self.embed_rot_out(inputs)
        network = Network()
        import contextlib
        import sys
        import types
        layout_module = types.ModuleType("terminus.document_attention")
        class Layout:
            @classmethod
            def from_cpu(cls, positions, segments):
                return cls()
            def to(self, device):
                return self
        layout_module.DocumentLayout = Layout
        previous_layout = sys.modules.get("terminus.document_attention")
        sys.modules["terminus.document_attention"] = layout_module
        try:
            with unittest.mock.patch("spark_cpt.rl_loss.token_logprobs",
                                     return_value=torch.tensor([-.4, -.5])), \
                 unittest.mock.patch.object(torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext()), \
                 unittest.mock.patch.object(torch.nn.Identity, "forward", lambda self, x: torch.ones(1, 3, 2)):
                old_logprobs([row], network, network, torch.device("cpu"))
        finally:
            if previous_layout is not None:
                sys.modules["terminus.document_attention"] = previous_layout
            else:
                del sys.modules["terminus.document_attention"]
        self.assertAlmostEqual(float(row["sampler_logp"][1]), -.8)
        self.assertAlmostEqual(float(row["sampler_logp"][2]), -.5)

    def test_paired_selection_uses_original_attempts(self):
        old = [dict(task_id="a", attempt_id=0, domain="math", lang="en", mode="high",
                    family="f", outcome="MODEL_FAIL", closed=True, fidelity=1., covered=True),
               dict(task_id="b", attempt_id=0, domain="math", lang="en", mode="high",
                    family="g", outcome="MODEL_FAIL", closed=True, fidelity=1., covered=True)]
        new = [dict(row, outcome="VERIFIED_PASS") for row in old]
        evidence, insufficient = paired_manifest(old, new)
        self.assertEqual(insufficient, [])
        report = certificate_from_outcomes(old, new, final_fold=True)
        self.assertTrue(report["can_select"])
        self.assertEqual(report["support"]["gained_count"], 2)
        self.assertTrue(report["support"]["gained_count"] > 0)
        self.assertFalse(report["new_capability_evidence"])
        self.assertIn("independent", " ".join(report["claim_limits"]))

    def test_changed_attempt_manifest_blocks_selection(self):
        old = [dict(task_id="a", attempt_id=0, domain="math", lang="en", mode="high",
                    family="f", outcome="MODEL_FAIL")]
        new = [dict(old[0], attempt_id=1, outcome="VERIFIED_PASS")]
        evidence, insufficient = paired_manifest(old, new)
        self.assertEqual(insufficient, [("math", "en", "high")])
        self.assertFalse(evidence["math", "en", "high"]["complete"])


if __name__ == "__main__":
    unittest.main()
