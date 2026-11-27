import unittest
from bpe_study import encode_word, fertility_stats, learn_bpe

class TestBPEStudy(unittest.TestCase):
    def test_merges_reduce_fertility_on_in_domain_words(self):
        corpus = ['learning', 'learned', 'learner', 'learns', 'learning', 'learned'] * 4
        m0 = learn_bpe(corpus, 0)
        m15 = learn_bpe(corpus, 15)
        self.assertGreater(fertility_stats(corpus, m0)['fertility'], fertility_stats(corpus, m15)['fertility'])

    def test_roundtrip_characters_preserved(self):
        merges = learn_bpe(['umunyeshuri', 'abanyeshuri', 'amashuri'] * 3, 10)
        toks = encode_word('umunyeshuri', merges)
        self.assertEqual(''.join(toks), 'umunyeshuri</w>')

    def test_empty_input_safe(self):
        self.assertEqual(fertility_stats([], [])['fertility'], 0.0)

if __name__ == '__main__':
    unittest.main()
