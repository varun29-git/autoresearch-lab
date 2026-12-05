import unittest
from spark_cpt.chatvector_panel import LANGS,MODES,reference_catalog,tasks


class Panel(unittest.TestCase):
    def test_identical_gold_across_language_mode_cells(self):
        rows=tasks();self.assertEqual(len(rows),8*3*5);self.assertEqual(len({r['id'] for r in rows}),len(rows))
        for language in LANGS:
            for mode in MODES:self.assertEqual(sum(r['lang']==language and r['mode']==mode for r in rows),5)
        for name,spec in reference_catalog().items():
            namespace={};exec(spec['reference'],namespace)
            self.assertGreater(len(spec['tests']),80)
            for case in spec['tests']:self.assertEqual(namespace[name](*case['args']),case['expected'])


if __name__=='__main__':unittest.main()
