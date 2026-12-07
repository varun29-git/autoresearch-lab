"""Export trained INT2 codes directly to standard Spark Q2_K GGUF.

Validates the selected Spark inventory/metadata and uses the pinned upstream
GGUF reader/writer. Every tensor is replaced from the selected checkpoint;
the BF16 template supplies architecture/tokenizer metadata only. No RTN pass.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from spark_cpt.data import file_sha
from spark_cpt.qad_int2 import FORMAT, pack_q2k, reconstruction, upstream_identity
from spark_cpt.qad_native import (pinned_gguf, validate_template, validate_state,
                                  state_shapes, validate_template_receipt)
from spark_cpt.qad_train import atomic_json, digest
from specialist_rl.checkpoint_io import checkpoint_lock


def tensor_specs(layers=28, ffn=6656, *, untied_head=False):
    """Native names and trainer slices; a tied head appears only once."""
    result = {'token_embd.weight': ('tok_embeddings.weight', None),
              'output_norm.weight': ('norm.weight', None)}
    if untied_head:
        result['output.weight'] = ('lm_head.weight', None)
    for i in range(layers):
        target, source = f'blk.{i}', f'layers.{i}'
        for native, trainer in [('attn_norm', 'attn_norm'), ('ffn_norm', 'ffn_norm'),
                ('attn_qkv', 'attn.qkv_proj'), ('attn_gate', 'attn.g_proj'),
                ('attn_output', 'attn.o_proj'), ('ffn_down', 'ffn.down_proj')]:
            result[target+'.'+native+'.weight'] = (source+'.'+trainer+'.weight', None)
        result[target+'.ffn_gate.weight'] = (source+'.ffn.gate_up_proj.weight', (0, ffn))
        result[target+'.ffn_up.weight'] = (source+'.ffn.gate_up_proj.weight', (ffn, 2*ffn))
    return result


def encoded_tensors(state, specs):
    """Yield one tensor at a time; decoder payloads use standard Q2_K bytes."""
    for native, (name, span) in specs.items():
        weight = state[name]
        if span is not None: weight = weight[span[0]:span[1]]
        alpha_name = name.removesuffix('.weight')+'.qad_range'
        if alpha_name in state:
            alpha = state[alpha_name].reshape(state[name].shape[0], -1, 1)
            if span is not None: alpha = alpha[span[0]:span[1]]
            alpha = alpha.reshape(-1, 1)
            packed = pack_q2k(weight, alpha)
            expected = reconstruction(weight, alpha)[0].detach().numpy()
            yield native, packed, 'Q2_K', expected
        else:
            if not torch.isfinite(weight).all(): raise ValueError('nonfinite protected weight: '+name)
            # Matrix GEMMs use BF16 during training. BF16 values are exactly
            # representable in F16 in this admitted magnitude range.
            tensor = weight.bfloat16().half() if weight.ndim == 2 else weight.float()
            if not torch.isfinite(tensor).all(): raise ValueError('protected weight cannot be exported to F16')
            array = tensor.detach().contiguous().numpy()
            yield native, array, 'F16' if weight.ndim == 2 else 'F32', array


def write_gguf(template, state, specs, destination, gguf, contract_sha256):
    reader = gguf.GGUFReader(str(template))
    if set(specs) != {t.name for t in reader.tensors}:
        raise ValueError('template tensor inventory differs')
    architecture = reader.fields['general.architecture'].contents()
    writer = gguf.GGUFWriter(str(destination), architecture)
    for name, field in reader.fields.items():
        if name.startswith('GGUF.') or name in ('general.architecture', 'general.file_type'):
            continue
        writer.add_key_value(name, field.contents(), field.types[0],
            field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q2_K)
    writer.add_string('spark.qad.format', FORMAT)
    writer.add_string('spark.qad.contract_sha256', contract_sha256)
    inventory = {}
    try:
        template_shapes = {t.name: tuple(reversed(t.shape.tolist())) for t in reader.tensors}
        for name, array, kind, expected in encoded_tensors(state, specs):
            if template_shapes[name] != expected.shape: raise ValueError('template shape differs: '+name)
            dtype = getattr(gguf.GGMLQuantizationType, kind)
            writer.add_tensor(name, array, raw_dtype=dtype)
            inventory[name] = kind
        writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file()
    finally:
        writer.close()
    # Independent upstream GGUF dequantization, not this exporter's decoder.
    exported = gguf.GGUFReader(str(destination))
    if inventory != {t.name: t.tensor_type.name for t in exported.tensors}:
        raise ValueError('written native tensor types differ')
    actual = {t.name: t for t in exported.tensors}
    for name, _, kind, expected in encoded_tensors(state, specs):
        tensor = actual[name]
        restored = (gguf.quants.dequantize(tensor.data, tensor.tensor_type)
                    if kind == 'Q2_K' else tensor.data)
        if not np.array_equal(restored.reshape(expected.shape), expected):
            raise ValueError('exported tensor reconstruction differs: '+name)
    return inventory


def export(checkpoint, template, template_sha256, llama_cpp, output, reserve_gib=440):
    if not math.isfinite(reserve_gib) or reserve_gib < 0:
        raise ValueError('invalid export disk reserve')
    if file_sha(template) != template_sha256: raise ValueError('template hash differs')
    template_receipt = json.loads((Path(template).parent/'template.json').read_text())
    if template_receipt.get('template_sha256') != template_sha256:
        raise ValueError('build the template with spark_cpt.qad_native first')
    gguf, source = pinned_gguf(llama_cpp)
    payload = torch.load(str(checkpoint), map_location='cpu', mmap=True, weights_only=False)
    contract = payload['contract']; identity = digest(contract)
    if (payload.get('schema') != 'spark_int2_qad_exact_v1' or identity != payload['contract_sha256']
            or contract['quantization']['format'] != FORMAT
            or contract['quantization']['upstream'] != upstream_identity()):
        raise ValueError('not an admitted INT2 QAD checkpoint')
    if (template_receipt['dense_files'] != contract['teacher']
            or template_receipt['tokenizer_sha256'] != contract['tokenizer_sha256']
            or template_receipt['llama_commit'] != source['commit']):
        raise ValueError('template teacher/tokenizer/toolchain differs from training')
    if template_receipt.get('converter_adapter_sha256')!=file_sha(Path(__file__).with_name('qad_convert.py')):
        raise ValueError('template conversion adapter differs from the admitted source')
    algorithm = 'spark_cpt/qad_int2.py'
    if contract['sources'][algorithm] != file_sha(Path(__file__).with_name('qad_int2.py')):
        raise ValueError('checkpoint quantizer source differs from the exporter')
    state = payload['model']; untied = 'lm_head.weight' in state
    validate_template_receipt(template, contract['teacher'], contract['tokenizer_sha256'],
                              llama_cpp, untied_head=untied)
    specs = tensor_specs(untied_head=untied)
    if contract['quantization'].get('output_head', 'tied') != ('untied' if untied else 'tied'):
        raise ValueError('QAD output-head contract differs from the checkpoint')
    plain = {k: v for k, v in state.items() if not k.endswith('.qad_range')}
    validate_state(plain, state_shapes(untied_head=untied))
    expected_ranges = {name.removesuffix('.weight')+'.qad_range'
        for name, _ in specs.values() if name.endswith(('qkv_proj.weight', 'o_proj.weight',
                                                     'gate_up_proj.weight', 'down_proj.weight'))}
    if {k for k in state if k.endswith('.qad_range')} != expected_ranges:
        raise ValueError('incomplete or unexpected quantized projection ranges')
    output = Path(output).resolve()
    repo = Path(__file__).resolve().parents[1]
    if output.is_relative_to(repo): raise ValueError('generated model artifacts must stay outside Git')
    if output.exists(): raise ValueError('immutable export already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name+'.staging')
    if temporary.exists(): raise ValueError('unfinished export staging exists; inspect it before retrying')
    with checkpoint_lock(output.parent/'.qad-export.lock'):
        # Conservative full-precision template-size ceiling plus buffer.
        if shutil.disk_usage(output.parent).free < reserve_gib*2**30+Path(template).stat().st_size+4*2**30:
            raise OSError('insufficient export space above the preserved reserve')
        temporary.mkdir()
        try:
            inventory = write_gguf(template, state, specs, temporary/'model.gguf', gguf, identity)
            model = temporary/'model.gguf'
            with model.open('rb') as handle: os.fsync(handle.fileno())
            atomic_json(temporary/'manifest.json', dict(schema='spark_int2_qad_gguf_v1',
                format=FORMAT, checkpoint=str(checkpoint), checkpoint_sha256=file_sha(checkpoint),
                step=payload['run_state']['step'], contract_sha256=identity,
                template_sha256=template_sha256, source=source, tensor_types=inventory,
                model_sha256=file_sha(model), bytes=model.stat().st_size,
                native_weight_reconstruction_passed=True, quality_qualified=False,
                target_device_qualified=False, lowbit_codes_not_requantized=True))
            os.rename(temporary, output)
            descriptor = os.open(output.parent, os.O_RDONLY)
            try: os.fsync(descriptor)
            finally: os.close(descriptor)
        except BaseException:
            # Only this invocation's unpublished output is temporary.
            shutil.rmtree(temporary)
            raise
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'template', 'template-sha256', 'llama-cpp', 'output'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--reserve-gib', type=int, default=440)
    args = parser.parse_args()
    print(export(args.checkpoint, args.template, args.template_sha256,
                 args.llama_cpp, args.output, args.reserve_gib))


if __name__ == '__main__': main()
