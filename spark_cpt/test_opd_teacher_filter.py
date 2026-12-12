import json
import tempfile
import unittest
from pathlib import Path

from spark_cpt.opd_monitor import instruction_rows, loop_tail
from spark_cpt.opd_teacher_filter import CAPS, candidates, repack
from spark_cpt.teacher_reliability import teacher_fingerprint, qualification_key


def row(split, bucket, mode, i, objective='opd', **extra):
    return dict(id=f'{bucket}/{i}/{mode}', family=f'{bucket}/{i}', split=split, budget_bucket=bucket, mode=mode,
                objective=objective, lang='en', prompt_ids=[5] * 10, cap=1024, rlvr_gold_qualified=True, **extra)


class TeacherFilter(unittest.TestCase):
    def test_repack_keeps_only_teacher_finished_rows_and_recaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack, measured, out = Path(tmp, 'v4'), Path(tmp, 'm'), Path(tmp, 'v5')
            pack.mkdir(); measured.mkdir()
            teacher=Path(tmp,'teacher.pt');teacher.write_bytes(b'synthetic test teacher')
            teacher_sha=teacher_fingerprint(teacher)
            train = [row('train', 'code', m, i) for m in ('off', 'low', 'high') for i in range(3)]
            train.append(row('train', 'indic_retention', 'off', 0, objective='replay'))
            unmeasured = row('train', 'code', 'off', 9)
            monitor = [row('monitor', 'math', 'high', i) for i in range(2)]
            final = [row('final', 'math', 'off', 0)]
            for name, rows in (('train', train + [unmeasured]), ('monitor', monitor), ('final', final)):
                Path(pack, name + '.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            Path(pack, 'receipt.json').write_text(json.dumps(dict(admitted=True, files={})))
            verdicts = [dict(split='train', id=r['id'], bucket=r['budget_bucket'], mode=r['mode'], finished=r['id'].startswith('code/0'), closed=True, looped=False,
                             tokens=50) for r in train if r['objective'] == 'opd']
            verdicts += [dict(split='monitor', id=monitor[0]['id'], bucket='math', mode='high', finished=True, closed=True, looped=True, tokens=9)]
            by_id={r['id']:r for r in train+monitor}
            for verdict in verdicts:
                source=by_id[verdict['id']]
                verdict['verified_correct']=True
                verdict['qualification_key']=qualification_key(dict(source,cap=CAPS[source['budget_bucket']][source['mode']]),teacher_sha)
            Path(measured, 'teacher-00.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in verdicts))
            args = type('A', (), dict(pack=str(pack), measured=str(measured), out=str(out), teacher=str(teacher),
                                      temperature=.6, pack_length=32768, min_rows=1,
                                      trust_rate=.85, trust_min=100, trust_buckets=set()))
            self.assertTrue(repack(args))
            kept = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines()]
            self.assertEqual(sorted(r['id'] for r in kept if r['objective'] == 'opd'),
                             ['code/0/high', 'code/0/low', 'code/0/off'])
            self.assertEqual({r['mode']: r['cap'] for r in kept if r['objective'] == 'opd'}, CAPS['code'])
            self.assertTrue(any(r['objective'] == 'replay' for r in kept))
            self.assertEqual((out / 'monitor.jsonl').read_text(), '')
            self.assertEqual(json.loads((out / 'final.jsonl').read_text())['cap'], CAPS['math']['off'])
            args.trust_rate, args.trust_min = .3, 3
            args.out=str(Path(tmp,'v6'))
            self.assertTrue(repack(args))
            kept = [json.loads(l)['id'] for l in (Path(args.out) / 'train.jsonl').read_text().splitlines()]
            self.assertNotIn('code/9/off', kept)
            self.assertNotIn('code/1/off', kept)
            args.min_rows = 3
            args.out=str(Path(tmp,'v7'))
            self.assertFalse(repack(args))

    def test_candidates_put_only_qualified_monitor_rows_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp)
            Path(pack, 'train.jsonl').write_text(''.join(json.dumps(row('train', 'math', 'off', i)) + '\n' for i in range(5)))
            monitor = [row('monitor', 'code', 'off', 0), dict(row('monitor', 'code', 'off', 1), reference_passed_all_cases=True)]
            monitor[0]['rlvr_gold_qualified'] = False
            Path(pack, 'monitor.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in monitor))
            chosen = candidates(pack, 2, 5)
            self.assertEqual(sum(r['split'] == 'train' for r in chosen), 2)
            self.assertEqual([r['id'] for r in chosen if r['split'] == 'monitor'], ['code/1/off'])


class MonitorFixes(unittest.TestCase):
    def test_loop_check_reads_only_the_tail(self):
        from spark_cpt.rl_rewards import looped
        reasoning = ('wait let me recheck the bound for k equals two because the multiple must stay below '
                     'the next square ') * 4 + ' '.join(f'step{i}' for i in range(1500))
        self.assertTrue(looped(reasoning))
        self.assertFalse(looped(loop_tail(reasoning)))

    def test_instruction_caps_follow_mode(self):
        class Template:
            def prompt(self, messages, tools, mode):
                return [1, 2, 3]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'h.jsonl')
            path.write_text(''.join(json.dumps(dict(id=m, check='ifeval', lang='en', mode=m, user='x', cap=1)) + '\n'
                                    for m in ('off', 'low', 'high')))
            self.assertEqual({r['mode']: r['cap'] for r in instruction_rows([path], Template())},
                             {'off': 2048, 'low': 4096, 'high': 8192})


if __name__ == '__main__':
    unittest.main()
