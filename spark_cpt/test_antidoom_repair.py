import unittest
from spark_cpt.antidoom_repair import alternatives,partition,valid_pair,unique_pairs


class AntiDoomTests(unittest.TestCase):
    def test_conditional_filter_survives_extreme_logprobs(self):
        self.assertEqual(alternatives({1:0.,2:-800.,3:-2000.},1,temperature=.01,min_p=.01),[2])
        self.assertEqual(alternatives({1:0.,2:-8.,3:-20.},1,temperature=1.,min_p=.01),[2])

    def test_exact_ids_and_holdout_are_enforced(self):
        row=dict(context_token_ids=[0,4,11],rejected_token_id=12,chosen_token_ids=[13],partition='train')
        self.assertTrue(valid_pair(row,vocab_size=20))
        self.assertFalse(valid_pair({**row,'chosen_token_ids':[12]},vocab_size=20))
        self.assertFalse(valid_pair({**row,'partition':'holdout'},vocab_size=20))
        self.assertFalse(valid_pair(row,vocab_size=20,max_length=3))

    def test_duplicate_contexts_do_not_inflate_corpus(self):
        row=dict(context_token_ids=[0,4,11],rejected_token_id=12,prompt_fingerprint='same')
        self.assertEqual(len(unique_pairs([row,row])),1)
        self.assertEqual(partition('a  prompt'),partition('a prompt'))


if __name__=='__main__':unittest.main()
