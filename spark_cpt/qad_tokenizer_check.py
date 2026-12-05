"""CPU witness for the selected tokenizer against upstream llama-tokenize."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from spark_cpt.data import file_sha


def check(root,binary):
    from tokenizers import Tokenizer
    root=Path(root)
    seeds=['Hello world! 1234567890. 12.50e-3\n','हिंदी गणित: १२३ + ४५ = ?\n',
        'বাংলা বিজ্ঞান ১২৩ টাকা\n','தமிழ் கணிதம் ௧௨௩\n','తెలుగు విజ్ఞానం ౧౨౩\n',
        'ಕನ್ನಡ ವಿಜ್ಞಾನ ೧೨೩\n','मराठी सूचना पाळा १२३\n','ગુજરાતી ગણિત ૧૨૩\n',
        '中文漢字かなカナ！\n','def f(x):\n    return x**2 # hello\\n\n',
        '  whitespace\t\t\r\n👩🏽‍💻 🚀 naïve café e\u0301\n',
        '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>Reason.</think>\n42<|im_end|>\n']
    witness=''.join(f'\n{i}: {seeds[i%len(seeds)]}' for i in range(1200))
    source=root/'native-template/tokenizer-witness.txt';source.write_text(witness)
    command=[str(binary),'-m',str(root/'native-template/template.gguf'),'-f',str(source),
             '--ids','--no-bos','--no-escape']
    result=subprocess.run(command,check=True,text=True,capture_output=True)
    actual=json.loads(result.stdout)
    expected=Tokenizer.from_file(str(root/'teacher/tokenizer.json')).encode(witness,add_special_tokens=False).ids
    if actual!=expected:raise ValueError('native tokenizer IDs differ from selected training tokenizer')
    proof=dict(passed=True,witness_cases=1200,tokens=len(expected),
        witness_sha256=file_sha(source),tokenizer_sha256=file_sha(root/'teacher/tokenizer.json'),
        template_sha256=file_sha(root/'native-template/template.gguf'),
        ids_sha256=hashlib.sha256(json.dumps(expected,separators=(',',':')).encode()).hexdigest(),
        native_binary_sha256=file_sha(binary),cpu_only=True,quality_qualified=False)
    (root/'native-template/tokenizer-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--binary',required=True)
    a=p.parse_args();print(json.dumps(check(a.root,a.binary),indent=2))
