from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spark_rl.posttraining_contract import admit_runtime,sha256,require_mi300x,restore_rank_rng


class PosttrainingContract(unittest.TestCase):
    def test_source_and_data_are_hash_bound_and_missing_files_reject(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);src=root/'src';src.mkdir();(src/'a.py').write_text('x=1\n')
            receipts=root/'receipts';receipts.mkdir();(receipts/'0.json').write_text('{}')
            data=root/'admission.json';data.write_text(json.dumps(dict(admitted=True,packed_receipts={'0.json':sha256(receipts/'0.json')})))
            receipt=root/'runtime.json';receipt.write_text(json.dumps(dict(schema='spark_code_posttraining_runtime_v1',admitted=True,source_root=str(src),files={'a.py':sha256(src/'a.py')},data_admission=dict(path=str(data),sha256=sha256(data)))))
            with patch.dict(os.environ,CI1_CHECKPOINT_RESERVE_BYTES=str(440*2**30)):
                result=admit_runtime(receipt,receipts,time.time()+60)
                self.assertEqual(result['optimizer_precision'],'unmodified')
                (src/'unlisted.py').write_text('y=2\n')
                with self.assertRaises(ValueError):admit_runtime(receipt,receipts,time.time()+60)
                (src/'unlisted.py').unlink();(receipts/'0.json').write_text('{"changed":true}')
                with self.assertRaises(ValueError):admit_runtime(receipt,receipts,time.time()+60)

    def test_low_disk_reserve_and_expired_deadline_reject_before_loading(self):
        with self.assertRaises(ValueError):admit_runtime(None,'/',time.time()-1)
        with patch.dict(os.environ,CI1_CHECKPOINT_RESERVE_BYTES='0'),self.assertRaises(ValueError):
            admit_runtime('unused','/',time.time()+60)

    def test_deadline_is_operational_not_part_of_the_run_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);src=root/'src';src.mkdir();(src/'a.py').write_text('x=1\n')
            receipts=root/'receipts';receipts.mkdir();(receipts/'0.json').write_text('{}')
            data=root/'admission.json';data.write_text(json.dumps(dict(admitted=True,packed_receipts={'0.json':sha256(receipts/'0.json')})))
            receipt=root/'runtime.json';receipt.write_text(json.dumps(dict(schema='spark_code_posttraining_runtime_v1',admitted=True,source_root=str(src),files={'a.py':sha256(src/'a.py')},data_admission=dict(path=str(data),sha256=sha256(data)))))
            with patch.dict(os.environ,CI1_CHECKPOINT_RESERVE_BYTES=str(440*2**30)):
                first=admit_runtime(receipt,receipts,time.time()+60)
                second=admit_runtime(receipt,receipts,time.time()+3600)
                self.assertEqual(first,second)
                self.assertNotIn('deadline',first)
                self.assertTrue(first['deadline_checked'])

    def test_h100_and_wrong_world_rejected(self):
        fake=SimpleNamespace(version=SimpleNamespace(hip='7'),cuda=SimpleNamespace(get_device_name=lambda _: 'NVIDIA H100',get_device_properties=lambda _:SimpleNamespace(gcnArchName='')))
        with self.assertRaises(ValueError):require_mi300x(fake,0,2)
        fake.cuda.get_device_name=lambda _:'AMD Instinct MI300X'
        require_mi300x(fake,0,2)
        with self.assertRaises(ValueError):require_mi300x(fake,0,1)

    def test_missing_rank_rng_rejected(self):
        with self.assertRaises(ValueError):restore_rank_rng({},rank=0,world=2,device=None)
        with self.assertRaises(ValueError):restore_rank_rng(dict(checkpoint_format='spark_cpt_exact_posttraining_v1',world_size=2,rng_by_rank=[dict(rank=1,rng={}),dict(rank=0,rng={})]),rank=0,world=2,device=None)

    def test_distillation_gradients_use_independent_output_head(self):
        import torch
        from torch import nn
        from spark_cpt.train import distill_sums
        from spark_cpt.model_contract import output_weight_of
        torch.manual_seed(14)
        model=nn.Module();model.config=SimpleNamespace(tie_word_embeddings=False)
        model.tok_embeddings=nn.Embedding(11,4);model.lm_head=nn.Linear(4,11,bias=False)
        teacher=nn.Module();teacher.config=model.config
        teacher.tok_embeddings=nn.Embedding(11,4);teacher.lm_head=nn.Linear(4,11,bias=False)
        hidden=torch.randn(1,3,4,requires_grad=True);reference=torch.randn(1,3,4)
        kl,ce=distill_sums(hidden,reference,output_weight_of(model),output_weight_of(teacher),torch.tensor([[1,2,3]]),torch.ones(1,3,dtype=torch.bool),2)
        (kl+ce).backward()
        self.assertIsNone(model.tok_embeddings.weight.grad)
        self.assertGreater(float(model.lm_head.weight.grad.abs().sum()),0)
        self.assertIsNone(teacher.lm_head.weight.grad)


if __name__=='__main__':unittest.main()
