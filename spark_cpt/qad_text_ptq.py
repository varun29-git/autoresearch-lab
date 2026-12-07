"""Bounded text calibration for native OPD G2PTQ on an existing non-H100 GPU."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from spark_cpt.data import file_sha
from spark_cpt.qad_g2ptq import upstream_identity
from spark_cpt.qad_int2 import FORMAT, apply_int2
from spark_cpt.qad_ptq import (DEFAULTS, _atomic_torch, _resume_blocks, advance_records,
    export_gguf, initialize_records, load_state, quantize_stage, save_state)
from spark_cpt.qad_train import atomic_json, dense_identity, digest, source_identity
from terminus.document_attention import DocumentLayout


def text_records(tokenizer, path, count, autotune_count, context):
    if context < 128 or count < 1 or autotune_count < 1:
        raise ValueError('positive calibration/autotune rows and at least 128 context tokens required')
    records = []
    with Path(path).open() as source:
        conversations = source.read().split('\n\n')
    for text in conversations:
        if not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False).ids[:context]
        if len(ids) < 128:
            continue
        values = torch.tensor([ids], dtype=torch.long)
        positions = np.arange(len(ids), dtype=np.int64)[None, :]
        segments = np.zeros((1, len(ids)), dtype=np.int64)
        records.append(dict(ids=values, mask=torch.ones_like(values, dtype=torch.bool),
                            layout=DocumentLayout.from_cpu(positions, segments)))
        if len(records) == count + autotune_count:
            break
    if len(records) != count + autotune_count:
        raise ValueError('insufficient complete calibration conversations')
    return records[:count], records[count:]


def contract(init, calibration, count, autotune_count, context, settings, teacher_files):
    data_identity = dict(kind='rendered_text_calibration_v1', calibration_sha256=file_sha(calibration),
                         calibration_rows=count, autotune_rows=autotune_count, context=context,
                         selection='first complete conversations with at least 128 tokens, cropped only for calibration')
    return dict(schema='spark_int2_ptq_contract_v1', format=FORMAT, method='g2ptq',
                teacher=teacher_files, tokenizer_sha256=teacher_files['tokenizer.json'],
                data_identity=data_identity, sources=source_identity(), g2ptq=upstream_identity(),
                settings=settings, calibration_cursor=0,
                calibration_rows=count, autotune_rows=autotune_count,
                runtime=dict(seed=settings['seed'], portable=True, activation_checkpointing=False,
                             on_policy_context=context, block_init_steps_4bit=0,
                             block_init_steps_2bit=0, block_init_lr=1e-4))


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('text PTQ requires an existing non-H100 GPU')
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    if 'H100' in torch.cuda.get_device_name(device).upper():
        raise ValueError('H100 use is prohibited')
    if file_sha(args.calibration) != args.calibration_sha256:
        raise ValueError('calibration checksum differs')
    root = Path(args.output).resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('PTQ output must stay outside Git')
    if args.resume and not (root/'progress.json').exists():
        raise ValueError('resume requires a progress receipt')
    if not args.resume and (root/'progress.json').exists():
        raise ValueError('existing output requires --resume')
    settings = dict(DEFAULTS, seed=args.seed, calibration_rows=args.rows,
                    autotune_rows=args.autotune_rows, alphas=[float(x) for x in args.alphas.split(',')],
                    channel_groups=args.channel_groups, act_order=True, true_sequential=True,
                    head_chunk=args.head_chunk, damping=args.damping, block_size=args.block_size)
    teacher_files = dense_identity(args.init)
    bound = contract(args.init, args.calibration, args.rows, args.autotune_rows,
                     args.context, settings, teacher_files)
    from tokenizers import Tokenizer
    from spark_cpt.train import build_model
    tokenizer = Tokenizer.from_file(str(Path(args.init)/'tokenizer.json'))
    build = SimpleNamespace(init=args.init, precision='bf16', portable=True,
                            qat=False, activation_checkpointing=False)
    student, _ = build_model(build, args.context)
    teacher, _ = build_model(build, args.context, path=args.init)
    if dense_identity(args.init) != teacher_files:
        raise ValueError('dense checkpoint changed while loading')
    student.eval()
    teacher.eval().requires_grad_(False)
    apply_int2(student)
    root.mkdir(parents=True, exist_ok=True)
    (root/'blocks').mkdir(exist_ok=True)
    if args.resume and (root/'state.pt').exists():
        if load_state(root/'state.pt')['contract'] != bound:
            raise ValueError('completed state differs from resume contract')
    else:
        next_block, reports = _resume_blocks(student, root, bound) if args.resume else (0, [])
        records, autotune_records = text_records(tokenizer, args.calibration, args.rows,
                                                args.autotune_rows, args.context)
        records = initialize_records(student, teacher, records, device)
        autotune_records = initialize_records(student, teacher, autotune_records, device)
        for index in range(next_block):
            records = advance_records(student, teacher, index, records, device)
            autotune_records = advance_records(student, teacher, index, autotune_records, device)
        started = time.monotonic()
        for index in range(next_block, len(student.layers)):
            for stage_number, stage in enumerate(('qkv', 'o', 'gate_up', 'down')):
                stage_seed = (args.seed + index * 4 + stage_number) % (2**32 - 1)
                torch.manual_seed(stage_seed)
                np.random.seed(stage_seed)
                report = quantize_stage(student, teacher, index, stage, records,
                                        autotune_records, settings, device)
                reports.append(dict(layer=index, calibration_seed=stage_seed, **report))
            records = advance_records(student, teacher, index, records, device)
            autotune_records = advance_records(student, teacher, index, autotune_records, device)
            _atomic_torch(root/'blocks'/f'block-{index:03d}.pt',
                          {name: value.detach().cpu() for name, value in student.layers[index].state_dict().items()})
            atomic_json(root/'progress.json', dict(contract_sha256=digest(bound), next_block=index+1,
                                                   stages=reports, seconds=time.monotonic()-started))
        save_state(root/'state.pt', student, bound,
                   dict(method='g2ptq', stages=reports, seconds=time.monotonic()-started))
    export_gguf(root/'state.pt', args.template, args.llama_cpp, root/'candidate', reserve_gib=0)
    return root/'candidate/model.gguf'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--init', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--calibration-sha256', required=True)
    parser.add_argument('--template', required=True)
    parser.add_argument('--llama-cpp', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--rows', type=int, default=16)
    parser.add_argument('--autotune-rows', type=int, default=1)
    parser.add_argument('--context', type=int, default=2048)
    parser.add_argument('--channel-groups', type=int, default=4)
    parser.add_argument('--head-chunk', type=int, default=128)
    parser.add_argument('--block-size', type=int, default=128)
    parser.add_argument('--damping', type=float, default=.01)
    parser.add_argument('--alphas', default='0,0.5,1,2,3')
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    print(run(args))


if __name__ == '__main__':
    main()
