"""Resumable G2PTQ initialization and direct native Q2_K export for OPD Spark.

Calibration uses only admitted training rows. Alpha selection uses disjoint
held-back training rows, never the validation catalog. Full-model execution
requires an existing non-H100 GPU; unit tests exercise the same math on CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

from spark_cpt.data import file_sha
from spark_cpt.qad_g2ptq import StageStatistics, quantize_native, upstream_identity
from spark_cpt.qad_int2 import FORMAT, apply_int2, forward_kl_sum, progressive_reconstruct
from spark_cpt.qad_train import atomic_json, configuration as qad_configuration, dense_identity, digest, source_identity
from spark_cpt.qad_data import QADPackedData
from terminus.document_attention import DocumentLayout

PTQ_SCHEMA = 'spark_int2_ptq_state_v1'
DEFAULTS = dict(init_method='g2ptq', calibration_rows=16, autotune_rows=1,
    channel_groups=4, alphas=[0., .5, 1., 2., 3.], damping=.01, act_order=True,
    block_size=128, true_sequential=True, head_chunk=128)


def configuration(path):
    config = dict(DEFAULTS, **qad_configuration(path))
    if config['init_method'] not in ('weight_mse', 'g2ptq'):
        raise ValueError('init_method must be weight_mse or g2ptq')
    if not config.get('ptq_output'):
        raise ValueError('ptq_output is required and must differ from the QAD output')
    output = Path(config['ptq_output']).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[1]) or output == Path(config['output']).resolve():
        raise ValueError('PTQ artifacts need a separate external output directory')
    for key in ('calibration_rows', 'autotune_rows', 'channel_groups', 'block_size', 'head_chunk'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError('invalid '+key)
    if config['init_method'] == 'g2ptq' and config['calibration_rows'] < 1:
        raise ValueError('G2PTQ requires calibration rows')
    if (not config['alphas'] or any(not math.isfinite(a) or not 0 <= a <= 100 for a in config['alphas'])
            or len(set(config['alphas'])) != len(config['alphas'])):
        raise ValueError('alphas must be unique finite values in [0,100]')
    if not math.isfinite(config['damping']) or not 0 < config['damping'] < 1:
        raise ValueError('invalid damping')
    if type(config['act_order']) is not bool or type(config['true_sequential']) is not bool:
        raise ValueError('act_order and true_sequential must be boolean')
    if config['channel_groups'] not in (1, 2, 4):
        raise ValueError('channel_groups must be 1, 2, or 4 for the selected Spark geometry')
    if config['block_size'] > 256:
        raise ValueError('block_size cannot exceed the 256-value native group')
    return config


def _record(inputs, targets, positions, segments):
    return dict(ids=torch.from_numpy(np.asarray(inputs, dtype=np.int64)),
                mask=torch.from_numpy(np.asarray(targets) != -100),
                layout=DocumentLayout.from_cpu(np.asarray(positions), np.asarray(segments)))


def calibration_records(data, calibration_rows, autotune_rows):
    total = calibration_rows + autotune_rows
    if total < 2 or total > data.micro_steps() * data.microbatch:
        raise ValueError('calibration/autotune rows exceed the admitted training prefix')
    batches, _, _ = data.update(0, (total + data.microbatch - 1) // data.microbatch)
    rows = []
    for batch in batches:
        for index in range(data.microbatch):
            rows.append(_record(batch['inputs'][index:index+1], batch['targets'][index:index+1],
                                batch['positions'][index:index+1], batch['segment_ids'][index:index+1]))
    if len(rows) < total:
        raise ValueError('packed calibration row inventory differs')
    rows = rows[:total]
    return rows[:calibration_rows], rows[calibration_rows:]


def _autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type in ('cuda', 'cpu', 'mps'))


def _rotary(model, record, device):
    ids = record['ids'].to(device)
    hidden = model.embed_rot_in(model.tok_embeddings(ids))
    hidden = hidden.to(torch.bfloat16 if model.config.residual_dtype == 'bf16' else torch.float32)
    cos, sin = model.rotary(ids.shape[1], device=device, dtype=hidden.dtype)
    layout = record['layout'].to(device)
    positions = layout.positions
    cos = cos[0, 0][positions].unsqueeze(1).contiguous()
    sin = sin[0, 0][positions].unsqueeze(1).contiguous()
    return hidden, cos, sin, layout


def initialize_records(student, teacher, records, device):
    initialized = []
    with torch.no_grad(), _autocast(device):
        for record in records:
            sh, _, _, _ = _rotary(student, record, device)
            th, _, _, _ = _rotary(teacher, record, device)
            initialized.append(dict(record, student=sh.cpu(), teacher=th.cpu()))
    return initialized


def _block(model, index, hidden, cos, sin, layout):
    return model.layers[index](hidden, cos, sin, document_layout=layout)


def _outputs(model, index, record, device, requires_grad=False):
    hidden = record['student'].to(device)
    reference = record['teacher'].to(device)
    ids = record['ids'].to(device)
    cos, sin = model.rotary(ids.shape[1], device=device, dtype=hidden.dtype)
    layout = record['layout'].to(device)
    cos = cos[0, 0][layout.positions].unsqueeze(1).contiguous()
    sin = sin[0, 0][layout.positions].unsqueeze(1).contiguous()
    with torch.set_grad_enabled(requires_grad):
        return _block(model, index, hidden, cos, sin, layout)


def _teacher_outputs(teacher, index, record, device):
    hidden = record['teacher'].to(device)
    ids = record['ids'].to(device)
    cos, sin = teacher.rotary(ids.shape[1], device=device, dtype=hidden.dtype)
    layout = record['layout'].to(device)
    cos = cos[0, 0][layout.positions].unsqueeze(1).contiguous()
    sin = sin[0, 0][layout.positions].unsqueeze(1).contiguous()
    with torch.no_grad():
        return _block(teacher, index, hidden, cos, sin, layout)


def _predictive(student, teacher, hidden, reference, mask, chunk):
    sh = student.embed_rot_out(student.norm(hidden))
    th = teacher.embed_rot_out(teacher.norm(reference))
    return forward_kl_sum(sh, th, student.output_weight,
                          teacher.output_weight, mask, chunk)


def _fisher_predictive(student, teacher, hidden, reference, mask, chunk):
    sh = student.embed_rot_out(student.norm(hidden))[mask]
    with torch.no_grad():
        th = teacher.embed_rot_out(teacher.norm(reference))[mask].detach()
    total = sh.sum() * 0.
    for start in range(0, len(sh), chunk):
        student_logits = torch.nn.functional.linear(sh[start:start+chunk], student.output_weight).float()
        with torch.no_grad():
            teacher_logits = torch.nn.functional.linear(th[start:start+chunk], teacher.output_weight).float()
            teacher_logits, indices = teacher_logits.topk(min(256, teacher_logits.shape[-1]), dim=-1, sorted=False)
            labels = torch.distributions.Categorical(logits=teacher_logits).sample()
        selected = student_logits.gather(-1, indices)
        total = total + torch.nn.functional.cross_entropy(selected, labels, reduction='sum')
    return total


def losses(student, teacher, index, hidden, reference, mask, final, chunk):
    if final:
        if not mask.any():
            raise ValueError("final predictive calibration requires target tokens")
        exact = _predictive(student, teacher, hidden, reference, mask, chunk)
        fisher = _fisher_predictive(student, teacher, hidden, reference, mask, chunk)
        return fisher, exact
    exact = (hidden.float() - reference.float()).square().mean() / 2
    noise = torch.randn_like(hidden, dtype=torch.float32) * math.sqrt(hidden.shape[-1])
    fisher = (hidden.float() - (hidden.float() + noise).detach()).square().mean() / 2
    return fisher, exact


def stage_modules(model, index, stage):
    layer = model.layers[index]
    names = {
        'qkv': ('attn.qkv_proj',), 'o': ('attn.o_proj',),
        'gate_up': ('ffn.gate_up_proj',), 'down': ('ffn.down_proj',),
        'block': ('attn.qkv_proj', 'attn.o_proj', 'ffn.gate_up_proj', 'ffn.down_proj'),
    }[stage]
    return [layer.get_submodule(name) for name in names]


def _apply_result(module, result):
    module.weight.detach().copy_(result.weight)
    module.qad_range.detach().copy_(result.ranges)


def _score(student, teacher, index, records, device, final, chunk):
    total, count = 0., 0
    with torch.no_grad(), _autocast(device):
        for record in records:
            hidden = _outputs(student, index, record, device)
            reference = _teacher_outputs(teacher, index, record, device)
            mask = record['mask'].to(device)
            if final:
                value = _predictive(student, teacher, hidden, reference, mask, chunk)
                total += float(value)
                count += int(mask.sum())
            else:
                total += float((hidden.float() - reference.float()).square().sum())
                count += hidden.numel()
    if count <= 0 or not math.isfinite(total):
        raise ValueError('invalid autotune objective')
    return total / count


def quantize_stage(student, teacher, index, stage, records, autotune_records, config, device):
    modules = stage_modules(student, index, stage)
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    for module in modules:
        module.weight.requires_grad_(True)
    stats = StageStatistics(modules, config['channel_groups'])
    final = index + 1 == len(student.layers)
    try:
        for record in records:
            for module in modules:
                module.weight.grad = None
            with _autocast(device):
                hidden = _outputs(student, index, record, device, requires_grad=True)
                reference = _teacher_outputs(teacher, index, record, device)
                mask = record['mask'].to(device)
                fisher, exact = losses(student, teacher, index, hidden, reference, mask, final, config['head_chunk'])
            stats.backward(fisher, exact, normalization_tokens=int(mask.sum()) if final else None)
        hessians, gradients = stats.finish()
    finally:
        stats.close()
    candidates = []
    best = None
    originals = {module: module.weight.detach().clone() for module in modules}
    for alpha in config['alphas']:
        results = {module: quantize_native(originals[module], hessians[module], gradients[module],
            channel_groups=config['channel_groups'], alpha=alpha, damping=config['damping'],
            act_order=config['act_order'], block_size=config['block_size']) for module in modules}
        for module, result in results.items():
            _apply_result(module, result)
        score = _score(student, teacher, index, autotune_records, device, final, config['head_chunk'])
        row = dict(alpha=alpha, objective=score,
                   weight_mse=sum(float(r.metrics['weight_mse']) * r.weight.numel() for r in results.values())
                   / sum(r.weight.numel() for r in results.values()))
        candidates.append(row)
        if best is None or (score, alpha) < (best[0], best[1]):
            best = (score, alpha)
    results = {module: quantize_native(originals[module], hessians[module], gradients[module],
        channel_groups=config['channel_groups'], alpha=best[1], damping=config['damping'],
        act_order=config['act_order'], block_size=config['block_size']) for module in modules}
    for module, result in results.items():
        _apply_result(module, result)
    return dict(stage=stage, selected_alpha=best[1], selected_objective=best[0],
                candidates=candidates, calibration_rows=len(records), autotune_rows=len(autotune_records),
                final_predictive_jsd=final)


def advance_records(student, teacher, index, records, device):
    advanced = []
    with torch.no_grad(), _autocast(device):
        for record in records:
            hidden = _outputs(student, index, record, device)
            reference = _teacher_outputs(teacher, index, record, device)
            advanced.append(dict(record, student=hidden.cpu(), teacher=reference.cpu()))
    return advanced


def _atomic_torch(path, payload):
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        torch.save(payload, temporary)
        with temporary.open('rb') as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def save_state(path, model, contract, report):
    payload = dict(schema=PTQ_SCHEMA, model={name: value.detach().cpu() for name, value in model.state_dict().items()},
                   contract=contract, contract_sha256=digest(contract), initialization=report)
    _atomic_torch(path, payload)
    return Path(path)


def load_state(path, expected_sha256=None):
    if expected_sha256 is not None and file_sha(path) != expected_sha256:
        raise ValueError('PTQ initialization checksum differs')
    payload = torch.load(str(path), map_location='cpu', mmap=True, weights_only=False)
    if payload.get('schema') != PTQ_SCHEMA or payload.get('contract_sha256') != digest(payload.get('contract')):
        raise ValueError('invalid PTQ initialization contract')
    return payload


def _contract(config, data):
    return dict(schema='spark_int2_ptq_contract_v1', format=FORMAT, method=config['init_method'],
                teacher=dense_identity(config['init']), tokenizer_sha256=config['tokenizer_sha256'],
                data_identity=data.identity, sources=source_identity(), g2ptq=upstream_identity(),
                settings={key: config[key] for key in DEFAULTS}, calibration_cursor=0,
                calibration_rows=config['calibration_rows'], autotune_rows=config['autotune_rows'],
                runtime={key: config[key] for key in ('seed', 'portable', 'activation_checkpointing',
                    'on_policy_context', 'block_init_steps_4bit', 'block_init_steps_2bit', 'block_init_lr')})


def _resume_blocks(model, root, contract):
    progress_path = root/'progress.json'
    if not progress_path.exists():
        return 0, []
    progress = json.loads(progress_path.read_text())
    if progress['contract_sha256'] != digest(contract):
        raise ValueError('PTQ resume contract differs')
    for index in range(progress['next_block']):
        state = torch.load(str(root/'blocks'/f'block-{index:03d}.pt'), map_location='cpu', weights_only=False)
        model.layers[index].load_state_dict(state, strict=True)
    return progress['next_block'], progress['stages']


def export_gguf(state_path, template, llama_cpp, output, reserve_gib=440):
    from spark_cpt.qad_export import tensor_specs, write_gguf
    from spark_cpt.qad_native import pinned_gguf, validate_template, validate_state
    from specialist_rl.checkpoint_io import checkpoint_lock
    if not math.isfinite(reserve_gib) or reserve_gib < 0:
        raise ValueError('invalid PTQ export disk reserve')
    payload = load_state(state_path)
    contract = payload['contract']
    if contract.get('sources') != source_identity():
        raise ValueError('PTQ quantizer/exporter source differs from its initialization contract')
    receipt = json.loads((Path(template).parent/'template.json').read_text())
    if (receipt['dense_files'] != contract['teacher']
            or receipt['tokenizer_sha256'] != contract['tokenizer_sha256']
            or receipt.get('template_sha256') != file_sha(template)):
        raise ValueError('PTQ teacher/tokenizer differs from native template')
    gguf, source = pinned_gguf(llama_cpp)
    if (receipt['llama_commit'] != source['commit']
            or receipt.get('converter_adapter_sha256') != file_sha(Path(__file__).with_name('qad_convert.py'))):
        raise ValueError('PTQ native toolchain differs')
    validate_template(gguf.GGUFReader(str(template)))
    state = payload['model']
    plain = {name: value for name, value in state.items() if not name.endswith('.qad_range')}
    untied_head = 'lm_head.weight' in state
    validate_state(plain, state_shapes(untied_head=untied_head))
    specs = tensor_specs(untied_head=untied_head)
    expected_ranges = {name.removesuffix('.weight')+'.qad_range'
        for name, _ in specs.values() if name.endswith(('qkv_proj.weight', 'o_proj.weight',
                                                     'gate_up_proj.weight', 'down_proj.weight'))}
    if {name for name in state if name.endswith('.qad_range')} != expected_ranges:
        raise ValueError('incomplete or unexpected PTQ projection ranges')
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('PTQ export needs a new external output directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name+'.staging')
    if temporary.exists():
        raise ValueError('unfinished PTQ export staging exists; inspect it before retrying')
    with checkpoint_lock(output.parent/'.qad-ptq-export.lock'):
        required = reserve_gib*2**30 + Path(template).stat().st_size + 4*2**30
        if shutil.disk_usage(output.parent).free < required:
            raise OSError('insufficient PTQ export space above the preserved reserve')
        temporary.mkdir()
        try:
            inventory = write_gguf(template, state, specs, temporary/'model.gguf', gguf,
                                   payload['contract_sha256'])
            model = temporary/'model.gguf'
            with model.open('rb') as handle:
                os.fsync(handle.fileno())
            atomic_json(temporary/'manifest.json', dict(schema='spark_int2_ptq_gguf_v1', format=FORMAT,
                state=str(state_path), state_sha256=file_sha(state_path),
                contract_sha256=payload['contract_sha256'], tensor_types=inventory,
                model_sha256=file_sha(model), bytes=model.stat().st_size,
                native_weight_reconstruction_passed=True, quality_qualified=False,
                target_device_qualified=False, lowbit_codes_not_requantized=True))
            os.rename(temporary, output)
            descriptor = os.open(output.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except BaseException:
            shutil.rmtree(temporary)
            raise
    return output


def run(config, resume=False):
    if not torch.cuda.is_available():
        raise RuntimeError('full-size PTQ requires a non-H100 GPU; CPU is for tests only')
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    if 'H100' in torch.cuda.get_device_name(device).upper():
        raise ValueError('H100 use is prohibited')
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    root = Path(config['ptq_output']).resolve()
    if resume and not (root/'progress.json').exists():
        raise ValueError('PTQ resume requires an existing progress receipt')
    if not resume and (root/'progress.json').exists():
        raise ValueError('existing PTQ state requires --resume')
    data = QADPackedData(config['train']['receipts'], config['train']['root'], seed=str(config['seed']),
        block_sequences=config['block_sequences'], microbatch=config['microbatch'], rank=0, world_size=1,
        tokenizer_sha256=config['tokenizer_sha256'], source_map=config['source_to_bucket'],
        artifact_roots=config['train'].get('artifact_roots'))
    data.verify_files()
    admission_spec = config.get('data_admission', {})
    if not admission_spec or file_sha(admission_spec['path']) != admission_spec['sha256']:
        raise ValueError('run CPU data admission before allocating a PTQ model')
    admission = json.loads(Path(admission_spec['path']).read_text())
    if (admission.get('schema') != 'spark_int2_qad_data_v1' or admission.get('admitted') is not True
            or admission['train']['data_identity'] != data.identity
            or admission['source_to_bucket'] != config['source_to_bucket']):
        raise ValueError('PTQ calibration data differs from its admitted catalog')
    teacher_files = dense_identity(config['init'])
    contract = _contract(config, data)
    if contract['teacher'] != teacher_files:
        raise ValueError('dense checkpoint changed during PTQ admission')
    from spark_cpt.train import build_model
    build = SimpleNamespace(init=config['init'], precision='bf16', portable=config['portable'],
                            qat=False, activation_checkpointing=config['activation_checkpointing'])
    student, _ = build_model(build, config['on_policy_context'] if config['on_policy_every'] else 32768)
    teacher, _ = build_model(build, student.config.max_seq_len, path=config['init'])
    if dense_identity(config['init']) != teacher_files:
        raise ValueError('dense checkpoint changed while loading PTQ teacher/student')
    student.eval()
    teacher.eval().requires_grad_(False)
    apply_int2(student)
    root.mkdir(parents=True, exist_ok=True)
    (root/'blocks').mkdir(exist_ok=True)
    if resume and (root/'state.pt').exists():
        if load_state(root/'state.pt')['contract'] != contract:
            raise ValueError('completed PTQ state differs from the resume contract')
        if config.get('template') and not (root/'candidate').exists():
            export_gguf(root/'state.pt', config['template'], config['llama_cpp'], root/'candidate',
                        reserve_gib=config['reserve_gib'])
        return root/'state.pt'
    next_block, reports = _resume_blocks(student, root, contract) if resume else (0, [])
    if config['init_method'] == 'weight_mse':
        report = progressive_reconstruct(student, steps_4bit=config['block_init_steps_4bit'],
            steps_2bit=config['block_init_steps_2bit'], lr=config['block_init_lr'])
        save_state(root/'state.pt', student, contract, dict(method='weight_mse', reconstruction=report))
        atomic_json(root/'progress.json', dict(contract_sha256=digest(contract), next_block=len(student.layers),
                                               stages=[dict(method='weight_mse', reconstruction=report)]))
        if config.get('template'):
            export_gguf(root/'state.pt', config['template'], config['llama_cpp'], root/'candidate',
                        reserve_gib=config['reserve_gib'])
        return root/'state.pt'
    records, autotune_records = calibration_records(data, config['calibration_rows'], config['autotune_rows'])
    records = initialize_records(student, teacher, records, device)
    autotune_records = initialize_records(student, teacher, autotune_records, device)
    for index in range(next_block):
        records = advance_records(student, teacher, index, records, device)
        autotune_records = advance_records(student, teacher, index, autotune_records, device)
    started = time.monotonic()
    for index in range(next_block, len(student.layers)):
        stages = ('qkv', 'o', 'gate_up', 'down') if config['true_sequential'] else ('block',)
        for stage_number, stage in enumerate(stages):
            stage_seed = (config['seed'] + index * len(stages) + stage_number) % (2**32 - 1)
            torch.manual_seed(stage_seed)
            np.random.seed(stage_seed)
            report = quantize_stage(student, teacher, index, stage, records, autotune_records, config, device)
            reports.append(dict(layer=index, calibration_seed=stage_seed, **report))
        records = advance_records(student, teacher, index, records, device)
        autotune_records = advance_records(student, teacher, index, autotune_records, device)
        _atomic_torch(root/'blocks'/f'block-{index:03d}.pt',
                      {name: value.detach().cpu() for name, value in student.layers[index].state_dict().items()})
        atomic_json(root/'progress.json', dict(contract_sha256=digest(contract), next_block=index+1,
                                               stages=reports, seconds=time.monotonic()-started))
    state_path = save_state(root/'state.pt', student, contract,
                            dict(method='g2ptq', stages=reports, seconds=time.monotonic()-started))
    if config.get('template'):
        export_gguf(state_path, config['template'], config['llama_cpp'], root/'candidate',
                    reserve_gib=config['reserve_gib'])
    return state_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    print(run(configuration(args.config), resume=args.resume))


if __name__ == '__main__':
    main()
