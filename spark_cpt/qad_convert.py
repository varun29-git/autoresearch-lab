"""Delegate conversion to llama.cpp with the exact packed-data tokenizer.

The repaired export differs only in ``<unk>``'s added-token flag. Preserve its
untied model and original chat template, but use the packed tokenizer for both
training and GGUF conversion. A temporary symlink view never edits the teacher.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from spark_cpt.data import file_sha

TOKENIZER_SHA256='19c2687fd40e400e48eaf0e17a96f831d20f0aef2d9426f3e9b56e3c4083d8b1'
REPAIRED_TOKENIZER_SHA256='443af19624d09c11f12c4f8ae79ad7534c152692922e81663541af37ba9eb480'
PRE_TOKENIZER_SHA256='520fd06a1b2aea25a71cb1ff515d130d306e6c71f6f70c0bb78cd09b6d5612f4'
SEEDS=['Hello world! 1234567890. 12.50e-3\n','हिंदी गणित: १२३ + ४५ = ?\n',
    'বাংলা বিজ্ঞান ১২৩ টাকা\n','தமிழ் கணிதம் ௧௨௩\n','తెలుగు విజ్ఞાનం ౧౨౩\n',
    'ಕನ್ನಡ ವಿಜ್ಞಾನ ೧೨೩\n','मराठी सूचना पाळा १२३\n','ગુજરાતી ગણિત ૧૨૩\n',
    '中文漢字かなカナ！\n','def f(x):\n    return x**2 # hello\\n\n',
    '  whitespace\t\t\r\n👩🏽\u200d💻 🚀 naïve café e\u0301\n',
    '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>Reason.</think>\n42<|im_end|>\n']


def packed_tokenizer(model):
    """Resolve and verify the exact tokenizer bytes used by the packed corpus."""
    model=Path(model)
    original=model/'tokenizer.json';canonical=model/'tokenizer.packed.json'
    original_sha=file_sha(original)
    if original_sha==TOKENIZER_SHA256:return original
    if original_sha!=REPAIRED_TOKENIZER_SHA256 or not canonical.is_file():
        raise ValueError('unadmitted QAD tokenizer')
    if file_sha(canonical)!=TOKENIZER_SHA256:raise ValueError('packed tokenizer hash differs')
    identity=json.loads((model/'tokenizer-identity-check.json').read_text())
    if (identity.get('passed') is not True or identity.get('bytes_equal') is not False
            or identity.get('packed_tokenizer_sha256')!=TOKENIZER_SHA256
            or identity.get('repaired_export_tokenizer_sha256')!=original_sha
            or identity.get('full_vocab_mapping_equal') is not True):
        raise ValueError('repaired tokenizer identity receipt differs')
    reference=json.loads(original.read_text());packed=json.loads(canonical.read_text())
    changed={t['id']:t for t in reference['added_tokens']}
    expected={t['id']:t for t in packed['added_tokens']}
    if (changed.keys()!=expected.keys() or changed[5]!=dict(expected[5],special=True)
            or any(i!=5 and changed[i]!=expected[i] for i in changed)
            or {k:v for k,v in reference.items() if k!='added_tokens'}
                !={k:v for k,v in packed.items() if k!='added_tokens'}):
        raise ValueError('repaired tokenizer is not the verified packed-data equivalent')
    from tokenizers import Tokenizer
    left,right=Tokenizer.from_file(str(original)),Tokenizer.from_file(str(canonical))
    if left.get_vocab()!=right.get_vocab():raise ValueError('packed vocabulary differs')
    witness=''.join(f'\n{i}: {SEEDS[i%len(SEEDS)]}' for i in range(1200))
    if left.encode(witness,add_special_tokens=False).ids!=right.encode(witness,add_special_tokens=False).ids:
        raise ValueError('repaired and packed tokenizer IDs differ')
    return canonical


def compatible(path,hparams):
    document=json.loads(Path(path).read_bytes())
    pre=json.dumps(document.get('pre_tokenizer'),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
    return (file_sha(path)==TOKENIZER_SHA256
        and hparams.get('model_type')=='spark2_5' and hparams.get('vocab_size')==65536
        and document.get('model',{}).get('type')=='BPE'
        and hashlib.sha256(pre).hexdigest()==PRE_TOKENIZER_SHA256)


def main():
    if len(sys.argv)<3:raise SystemExit('usage: qad_convert LLAMA_CPP_SOURCE HF_DIRECTORY [converter arguments]')
    source=Path(sys.argv.pop(1)).resolve();sys.path.insert(0,str(source))
    model=Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix='qad-convert-') as temporary:
        view=Path(temporary)
        for path in model.iterdir():os.symlink(path,view/path.name)
        (view/'tokenizer.json').unlink()
        os.symlink(packed_tokenizer(model),view/'tokenizer.json')
        # The repaired export records a transformers-5 backend name that the
        # pinned 4.57 converter does not know. The temporary view is not the
        # teacher, so point it at the standard fast tokenizer over tokenizer.json.
        tokenizer_config=view/'tokenizer_config.json'
        if tokenizer_config.exists():
            document=json.loads(tokenizer_config.read_text())
            if document.get('tokenizer_class') not in (None,'PreTrainedTokenizerFast'):
                document['tokenizer_class']='PreTrainedTokenizerFast'
                tokenizer_config.unlink()
                tokenizer_config.write_text(json.dumps(document))
        sys.argv[1]=str(view)
        from conversion.base import TextModel
        original=TextModel.get_vocab_base_pre
        def admitted(self,tokenizer):
            if compatible(Path(self.dir_model)/'tokenizer.json',self.hparams):return 'spark2_5'
            return original(self,tokenizer)
        TextModel.get_vocab_base_pre=admitted
        sys.argv[0]=str(source/'convert_hf_to_gguf.py')
        import convert_hf_to_gguf
        convert_hf_to_gguf.main()


if __name__=='__main__':main()
