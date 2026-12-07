"""Recompute publication aggregates from read-only external evidence.

Raw text, checkpoints, token shards, credentials, and trial generations are not
copied into Git. Only aggregate evaluation records and logs are read.
"""
from pathlib import Path
import argparse
import json


LANGS = ['hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu']
EXPECTED_BPB = {
    'hi': (0.4950, 0.3817), 'bn': (0.5408, 0.4076), 'ta': (0.4031, 0.3204),
    'te': (0.5760, 0.3929), 'kn': (0.5175, 0.3791), 'mr': (0.4782, 0.3545), 'gu': (0.6277, 0.4681),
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
    parser.add_argument('--post-root', type=Path, default=Path(__file__).resolve().parents[1] / 'repaired_opd_score')
    parser.add_argument('--tokenizer-stats', type=Path, default=Path(__file__).resolve().parents[1] / 'spark_cpt/tokenizer/v5_rebuild/stats.json')
    args = parser.parse_args()
    data, ev, post = args.data_root.resolve(), args.eval_root.resolve(), args.post_root.resolve()
    manuscript = (Path(__file__).resolve().parent / 'terminus_1_5b_technical_report.tex').read_text()
    tokenizer_stats = read(args.tokenizer_stats)
    close(tokenizer_stats['vocab_size'], 65536, 'final vocabulary size', tolerance=0)
    close(tokenizer_stats['kept_spark'], 44224, 'retained donor vocabulary pieces', tolerance=0)
    close(tokenizer_stats['kept_spark_by_class']['indic'], 3599, 'retained donor target-script pieces', tolerance=0)
    close(tokenizer_stats['new_pieces'], 21312, 'vocabulary extension pieces', tolerance=0)
    close(tokenizer_stats['new_chars'], 113, 'new target-script characters', tolerance=0)
    close(tokenizer_stats['latin_indic_weight'], 8, 'romanized Indic vocabulary-selection weight', tolerance=0)
    close(tokenizer_stats['english_weight'], 4, 'English vocabulary-selection weight', tolerance=0)
    close(tokenizer_stats['code_weight'], 4, 'code vocabulary-selection weight', tolerance=0)
    close(tokenizer_stats['spark_indic_unreachable_final'], 0, 'remaining unreachable target-script entries', tolerance=0)
    for quantity in ['128K-entry', '43.187K', '21.25K', '113 required target-script', '64K entries']:
        if quantity not in manuscript:
            raise AssertionError(f'missing vocabulary statement: {quantity}')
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

    scores = read(data.parent / 'eval_opd_v16_u1415_20261205/opd_v16_scores.json')['benchmarks']
    for model, expected in [('spark', 32.23), ('opd', 66.23)]:
        cells = scores['gsm8k_indic']['languages']
        close(100 * sum(cells[lang][model]['accuracy'] for lang in LANGS) / 7, expected,
              f'{model} GSM8K-Indic non-thinking macro', tolerance=0.005)
    for task, expected in [('mmlu_indic', 40.19), ('mmlu_pro_indic', 33.50)]:
        cells = scores['letter']['tasks'][task]['languages']
        close(sum(cells[lang]['accuracy_percent'] for lang in LANGS) / 7, expected,
              f'{task} seven-language macro', tolerance=0.005)

    ab = read(post / 'AB_RESULTS.json')
    expected = {
        'gsm8k': (83.02, 82.87, 95.60, 1543.7),
        'math500': (58.40, 56.20, 79.20, 8848.4),
        'ifeval': (79.11, 76.71, 89.46, 3806.5),
        'ifbench': (31.00, 28.00, 71.00, 7910.2),
        'bfcl': (82.19, 82.03, 99.84, None),
    }
    for task, (raw, stop, finished, tokens) in expected.items():
        summary = ab[f'{task}:stop_gated']['repaired_summary']
        raw_key = 'raw_correct' if task in ('math500', 'bfcl', 'gsm8k') else 'raw_strict'
        raw_row = read(post / 'AB_RESULTS.json')[f'{task}:raw']['repaired_summary']
        if task in ('math500', 'gsm8k'):
            summary_key = 'raw_correct'
            close(100 * raw_row[summary_key], raw, f'{task} raw accuracy', tolerance=0.006)
        else:
            close(100 * raw_row[raw_key], raw, f'{task} raw accuracy', tolerance=0.006)
        stop_key = 'stop_gated_correct' if task in ('math500', 'bfcl', 'gsm8k') else 'stop_gated_strict'
        close(100 * summary[stop_key], stop, f'{task} stop-gated accuracy', tolerance=0.006)
        completion_key = 'finished_rate' if task != 'bfcl' else 'finished'
        close(100 * summary[completion_key], finished, f'{task} natural completion', tolerance=0.006)
        if tokens is not None:
            close(summary['avg_generated_tokens'], tokens, f'{task} mean generated tokens', tolerance=0.06)

    code = scores['humaneval_mbpp_nothink']['tasks']
    close(100 * code['humaneval']['opd']['accuracy'], 57.93, 'non-thinking HumanEval', tolerance=0.006)
    close(100 * code['mbpp']['opd']['accuracy'], 55.64, 'non-thinking MBPP', tolerance=0.006)
    code = scores['humaneval_mbpp_think_closed']['tasks']
    close(100 * code['humaneval']['opd']['accuracy'], 60.37, 'high-thinking HumanEval', tolerance=0.006)
    close(100 * code['mbpp']['opd']['accuracy'], 64.98, 'high-thinking MBPP', tolerance=0.006)
    close(100 * scores['bfcl_simple']['models']['opd']['accuracy'], 78.5, 'OPD BFCL-Simple', tolerance=0.006)
    close(100 * scores['bfcl_simple']['models']['spark']['accuracy'], 73.0, 'donor BFCL-Simple', tolerance=0.006)
    print('\nAll publication aggregates reconcile with the supplied evidence.')


if __name__ == '__main__':
    main()
