"""Selected Spark geometry and clean upstream GGUF toolchain admission.

This is an INT2-specific adapter, not a second GGUF implementation. Encoding,
metadata serialization and independent decoding use llama.cpp's own gguf-py.
"""
import importlib
import json
from pathlib import Path
import subprocess
import sys

import torch

from spark_cpt.data import file_sha

LLAMA_COMMIT = '5fdfa6282936576d2f352d4b97f397a109f207a6'  # b10829
ARCH = 'spark2_5'


def pinned_gguf(directory):
    root = Path(directory).resolve()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != LLAMA_COMMIT or git('status', '--porcelain', '--untracked-files=all'):
        raise ValueError('requires the clean pinned llama.cpp b10829 checkout')
    package = root/'gguf-py'
    sys.path.insert(0, str(package))
    try:
        module = importlib.import_module('gguf')
    finally:
        sys.path.remove(str(package))
    if not Path(module.__file__).resolve().is_relative_to(package):
        raise ValueError('ambient gguf import; export in a fresh process with the pinned package')
    files = ['gguf-py/gguf/quants.py', 'gguf-py/gguf/gguf_writer.py',
             'gguf-py/gguf/gguf_reader.py', 'ggml/src/ggml-quants.c', 'conversion/spark2_5.py',
             'src/llama-vocab.cpp','src/unicode.cpp']
    return module, dict(commit=LLAMA_COMMIT, files={p: file_sha(root/p) for p in files})


def state_shapes(layers=28, dim=2048, ffn=6656, vocab=65536, q=2048, kv=512, heads=8, untied_head=False):
    shapes = {'tok_embeddings.weight': (vocab, dim), 'norm.weight': (dim,)}
    if untied_head:
        shapes['lm_head.weight'] = (vocab, dim)
    for i in range(layers):
        prefix = f'layers.{i}'
        for name, shape in [('attn.qkv_proj', (q+2*kv, dim)), ('attn.g_proj', (heads, dim)),
                            ('attn.o_proj', (dim, q)), ('ffn.gate_up_proj', (2*ffn, dim)),
                            ('ffn.down_proj', (dim, ffn)), ('attn_norm', (dim,)), ('ffn_norm', (dim,))]:
            shapes[prefix+'.'+name+'.weight'] = shape
        for name in ('attn.qkv_proj', 'attn.o_proj', 'ffn.gate_up_proj', 'ffn.down_proj'):
            shapes[prefix+'.'+name+'.quantization_strength'] = ()
    return shapes


def validate_state(state, shapes=None):
    shapes = state_shapes() if shapes is None else shapes
    if set(state) != set(shapes): raise ValueError('strict Spark trainer inventory differs')
    if 'lm_head.weight' in state and torch.equal(state['lm_head.weight'], state['tok_embeddings.weight']):
        raise ValueError('an explicitly untied output head must not alias the embedding')
    for name, shape in shapes.items():
        tensor = state[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu'
                or tensor.layout != torch.strided or tuple(tensor.shape) != shape
                or not tensor.is_floating_point()):
            raise ValueError('invalid trainer tensor: '+name)
        if name.endswith('.quantization_strength') and tensor.item() != 1.:
            raise ValueError('partial quantization strength is inadmissible: '+name)


def expected_metadata():
    return {'general.architecture': ARCH,
        **{ARCH+'.'+name: value for name, value in {
            'block_count': 28, 'context_length': 1048576, 'embedding_length': 2048,
            'feed_forward_length': 6656, 'vocab_size': 65536, 'attention.head_count': 8,
            'attention.head_count_kv': 2, 'attention.key_length': 256, 'attention.value_length': 256,
            'attention.layer_norm_rms_epsilon': 1e-6, 'attention.sliding_window': 512,
            'attention.sliding_window_pattern': [(i+1) % 4 != 0 for i in range(28)],
            'rope.dimension_count': 64, 'rope.dimension_count_swa': 256,
            'rope.freq_base': 5000000., 'rope.freq_base_swa': 10000.}.items()},
        'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.bos_token_id': 0,
        'tokenizer.ggml.pre':'spark2_5',
        'tokenizer.ggml.eos_token_id': 1, 'tokenizer.ggml.padding_token_id': 2,
        'tokenizer.ggml.unknown_token_id': 5}


def validate_template(reader, *, untied_head=None):
    import math
    from spark_cpt.qad_export import tensor_specs
    has_untied_output = 'output.weight' in {t.name for t in reader.tensors}
    if untied_head is not None and has_untied_output is not untied_head:
        raise ValueError('BF16 template output-head inventory differs')
    for key, expected in expected_metadata().items():
        actual = reader.fields[key].contents() if key in reader.fields else None
        match = (isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-6)
                 if isinstance(expected, float) else actual == expected)
        if not match: raise ValueError('BF16 template metadata differs: '+key)
    tokens = reader.fields.get('tokenizer.ggml.tokens')
    if tokens is None or len(tokens.contents()) != 65536:
        raise ValueError('BF16 template tokenizer vocabulary differs')
    specs, shapes = tensor_specs(untied_head=has_untied_output), state_shapes(untied_head=has_untied_output)
    if set(specs) != {t.name for t in reader.tensors}:
        raise ValueError('BF16 template tensor inventory differs')
    for tensor in reader.tensors:
        name, span = specs[tensor.name]; expected = shapes[name]
        if span is not None: expected = (span[1]-span[0], expected[1])
        kind = 'F32' if len(expected) == 1 else 'BF16'
        if tuple(reversed(tensor.shape.tolist())) != expected or tensor.tensor_type.name != kind:
            raise ValueError('BF16 template tensor differs: '+tensor.name)


def validate_template_receipt(path, dense_files, tokenizer_sha256, llama_cpp, *, untied_head):
    """Bind the immutable template to its teacher, packed tokenizer and toolchain."""
    path=Path(path);receipt=json.loads((path.parent/'template.json').read_text())
    gguf, source=pinned_gguf(llama_cpp)
    if (receipt.get('template_sha256')!=file_sha(path)
            or receipt.get('dense_files')!=dense_files
            or receipt.get('tokenizer_sha256')!=tokenizer_sha256
            or receipt.get('packed_tokenizer_sha256')!=tokenizer_sha256
            or receipt.get('source')!=source
            or receipt.get('converter_adapter_sha256')!=file_sha(Path(__file__).with_name('qad_convert.py'))
            or receipt.get('output_head')!=('untied' if untied_head else 'tied')):
        raise ValueError('template teacher, tokenizer or converter receipt differs')
    from spark_cpt.qad_native import pinned_gguf as load
    gguf,_=load(llama_cpp)
    validate_template(gguf.GGUFReader(str(path)),untied_head=untied_head)
    return receipt


def prepare_template(init, output, llama_cpp, reserve_gib=440):
    """Use the unmodified official HF converter; bind tokenizer and dense source."""
    import math
    import os
    import shutil
    from spark_cpt.qad_train import atomic_json, dense_identity
    if not math.isfinite(reserve_gib) or reserve_gib < 0: raise ValueError('invalid disk reserve')
    output = Path(output).resolve(); init = Path(init).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('template artifacts must stay outside Git')
    if output.exists() and any(output.iterdir()): raise ValueError('immutable template already exists')
    if output.exists(): output.rmdir()
    gguf, source = pinned_gguf(llama_cpp)
    from spark_cpt.qad_convert import packed_tokenizer
    before = dense_identity(init)
    packed = packed_tokenizer(init)
    tokenizer = file_sha(packed)
    untied = before.get('config.json') is not None and json.loads((init/'config.json').read_text()).get('tie_word_embeddings') is False
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name+'.staging')
    if staging.exists(): raise ValueError('inspect existing template staging first')
    if shutil.disk_usage(output.parent).free < (reserve_gib+8)*2**30:
        raise OSError('insufficient space above the template disk reserve')
    staging.mkdir()
    try:
        artifact = staging/'template.gguf'
        command = [sys.executable, '-m','spark_cpt.qad_convert',str(Path(llama_cpp).resolve()),
                   str(init), '--outfile', str(artifact), '--outtype', 'bf16']
        subprocess.run(command, check=True)
        if dense_identity(init) != before or file_sha(packed_tokenizer(init)) != tokenizer:
            raise ValueError('source changed during template conversion')
        validate_template(gguf.GGUFReader(str(artifact)),untied_head=untied)
        with artifact.open('rb') as stream: os.fsync(stream.fileno())
        atomic_json(staging/'template.json', dict(template_sha256=file_sha(artifact),
            dense_files=before, tokenizer_sha256=tokenizer, packed_tokenizer_sha256=tokenizer,
            output_head='untied' if untied else 'tied', llama_commit=source['commit'],
            converter_adapter_sha256=file_sha(Path(__file__).with_name('qad_convert.py')),
            source=source, converter_argv=command, quality_qualified=False))
        os.rename(staging, output)
        fd = os.open(output.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return output/'template.gguf'


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('init', 'output', 'llama-cpp'): parser.add_argument('--'+name, required=True)
    parser.add_argument('--reserve-gib', type=float, default=440)
    args = parser.parse_args()
    print(prepare_template(args.init, args.output, args.llama_cpp, args.reserve_gib))
