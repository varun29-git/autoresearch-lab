"""Delegate conversion to unmodified llama.cpp with the admitted Spark tokenizer.

Reuses the repository's convert_spark65k adapter: upstream's vocabulary-dependent
recognition hash changes after the 65K vocabulary transplant, while its native
Spark2_5 pre-tokenizer already implements the selected regex sequence exactly.
This admission is narrowed to the full, selected tokenizer SHA, not a guessed
replacement for another tokenizer. Native tokenization is checked separately.
"""
import hashlib
import json
from pathlib import Path
import sys

TOKENIZER_SHA256='19c2687fd40e400e48eaf0e17a96f831d20f0aef2d9426f3e9b56e3c4083d8b1'
PRE_TOKENIZER_SHA256='520fd06a1b2aea25a71cb1ff515d130d306e6c71f6f70c0bb78cd09b6d5612f4'


def compatible(path,hparams):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=TOKENIZER_SHA256:return False
    document=json.loads(data)
    pre=json.dumps(document.get('pre_tokenizer'),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
    return (hparams.get('model_type')=='spark2_5' and hparams.get('vocab_size')==65536
        and document.get('model',{}).get('type')=='BPE'
        and hashlib.sha256(pre).hexdigest()==PRE_TOKENIZER_SHA256)


def main():
    if len(sys.argv)<3:raise SystemExit('usage: qad_convert LLAMA_CPP_SOURCE HF_DIRECTORY [converter arguments]')
    source=Path(sys.argv.pop(1)).resolve();sys.path.insert(0,str(source))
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
