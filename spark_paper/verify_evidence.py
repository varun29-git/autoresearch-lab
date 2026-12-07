"""Recompute publication aggregates from read-only external evidence.

No raw text, checkpoint, token shard, credential, or generated trial result is
copied into Git. This tool only reads aggregate evaluation records and logs.
"""
from pathlib import Path
import argparse
import json


LANGS = ['hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu']
RUNS = ['window1_cpt', 'window2_cpt', 'window3_cpt', 'restore3b', 'final_a1', 'final_a2', 'final_b1', 'final_b2']
EXPECTED_BPB = {
    'hi': (0.4950, 0.3817), 'bn': (0.5408, 0.4076), 'ta': (0.4031, 0.3204),
    'te': (0.5760, 0.3929), 'kn': (0.5175, 0.3791), 'mr': (0.4782, 0.3545), 'gu': (0.6277, 0.4681),
}
EXPECTED_TASKS = {
    'milu': {'donor': 35.3, 'cpt': 39.7},
    'mmlu_indic': {'donor': 34.5, 'cpt': 38.4},
    'arc_indic': {'donor': 46.1, 'cpt': 59.6},
    'mmlu_pro_indic': {'donor': 20.6, 'cpt': 22.8},
    'bhashabench': {'donor': 31.2, 'cpt': 31.6},
}


def read(path):
    return json.loads(Path(path).read_text())


def close(actual, expected, label, tolerance=0.051):
    if abs(actual - expected) > tolerance:
        raise AssertionError(f'{label}: artifact={actual}, manuscript={expected}')
    print(f'PASS {label}: {actual:.6g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--eval-root', type=Path, required=True)
    args = parser.parse_args()
    data, ev = args.data_root.resolve(), args.eval_root.resolve()
    stock = read(ev / 'results_v4/bpb_stock.json')['groups']
    final = [json.loads(line) for line in (data / 'final_b2.events.jsonl').read_text().splitlines()]
    last_eval = [row for row in final if row.get('event') == 'eval'][-1]
    initial = read(ev / 'results_v5/bpb_transplanted.json')['groups']
    last_loss = [row for row in final if 'loss' in row][-1]
    close(last_loss['tokens'], 56718691135, 'final CPT scored targets', tolerance=0)
    close(last_loss['content_tokens'], 56629693934, 'final CPT content tokens', tolerance=0)
    close(last_loss['lr'], 1.2147827946428463e-5, 'final CPT learning rate', tolerance=1e-12)

    for lang, (want_stock, want_final) in EXPECTED_BPB.items():
        close(stock[f'{lang}/native']['bits_per_byte'], want_stock, f'{lang} donor native BPB', tolerance=1e-9)
        close(last_eval['groups'][f'{lang}/native']['bits_per_byte'], want_final, f'{lang} CPT native BPB', tolerance=1e-9)
        compression = 100 * (1 - stock[f'{lang}/native']['bytes_per_token'] / initial[f'{lang}/native']['bytes_per_token'])
        print(f'INFO {lang} token reduction: {compression:.1f}%')
    for domain, values in [('native', (0.5198, 0.3863)), ('translated', (0.4263, 0.2938)), ('romanized', (1.6971, 0.8088))]:
        for source, expected, label in [(stock, values[0], 'donor'), (last_eval['groups'], values[1], 'CPT')]:
            actual = sum(source[f'{lang}/{domain}']['bits_per_byte'] for lang in LANGS) / 7
            close(actual, expected, f'{label} {domain} macro BPB')
    for source, expected, label in [(stock, 0.4846, 'donor'), (last_eval['groups'], 0.4767, 'CPT')]:
        actual = sum(source[f'en/{domain}']['bits_per_byte'] for domain in ['web', 'code', 'math']) / 3
        close(actual, expected, f'{label} English macro BPB')

    donor_dir = Path(__file__).resolve().parents[1] / 'Alternate direction/results/evals'
    cpt_dir = ev / 'belebele_diag_20261122'
    for task, expected in EXPECTED_TASKS.items():
        donor_file = donor_dir / f'{task}__spark_base.json'
        cpt_file = cpt_dir / f'{task}__spark_cpt_w2_u5760.json'
        for path, key, expected_value in [(donor_file, 'donor', expected['donor']), (cpt_file, 'cpt', expected['cpt'])]:
            obj = read(path)
            scores = [obj[lang]['acc'] for lang in LANGS]
            assert all(obj[lang]['n'] >= 500 for lang in LANGS), f'incomplete task artifact: {path}'
            macro = sum(scores) / 7
            close(macro, expected_value, f'{task} {key} seven-language macro', tolerance=0.049)

    sft_dir = data.parent / 'eval_sft_u1192/indic_bos'
    sft = read(sft_dir / 'milu.json')
    close(sft['mean'], 42.96, '4K SFT MILU macro', tolerance=1e-9)
    sft = read(sft_dir / 'mmlu_indic.json')
    close(sft['mean'], 40.40, '4K SFT MMLU-Indic macro', tolerance=1e-9)
    for task, macro in [('arc_indic', 62.6), ('belebele_indic', 72.0)]:
        sft = read(sft_dir / f'{task}.json')
        close(sum(sft[lang]['acc'] for lang in LANGS) / 7, macro, f'4K SFT {task} macro', tolerance=0.049)
    sft = read(data / 'sft_u960/results/g0/sft_v1_s16384_u960.json')['tasks']['gsm8k']['summary']
    close(100 * sft['accuracy'], 72.33, '16K SFT non-thinking GSM8K', tolerance=0.005)
    close(sft['n'], 1319, '16K SFT GSM8K denominator', tolerance=0)
    sft = read(data / 'sft_u1192/results/bfcl_kept.json')['tasks']['bfcl_simple']['summary']
    close(100 * sft['accuracy'], 87.5, '4K SFT simple BFCL', tolerance=1e-9)
    sft = read(data / 'spark_post/results/post.json')['tasks']
    close(100 * sft['gsm8k']['summary']['accuracy'], 68.0, 'sibling non-thinking GSM8K', tolerance=1e-9)
    close(100 * sft['gsm8k_think']['summary']['accuracy'], 81.0, 'sibling high-thinking GSM8K', tolerance=1e-9)
    print('\nAll publication aggregates reconcile with the supplied evidence.')


if __name__ == '__main__':
    main()
