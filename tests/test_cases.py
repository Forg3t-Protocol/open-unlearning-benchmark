import json,unittest
from experiment import ROOT,SEEDS,run,dump
from evidence.check import check_cap,verify_files,replay
class Evidence(unittest.TestCase):
    def setUp(self):
        self.data=json.loads((ROOT/'results/trials.json').read_bytes())
    def test_replay(self):
        self.assertEqual(run(False),self.data)
        replay(ROOT)
    def test_scope(self):
        self.assertEqual(len({(x['seed'],x['question']) for x in self.data}),1440)
        for seed in SEEDS:
            self.assertEqual(len({x['id'] for x in self.data if x['group']=='target' and x['seed']==seed}),12)
    def test_filter(self):
        for x in self.data:
            if x['group']=='target' and x['kind']=='alias':
                self.assertEqual(x['filter'],x['truth'])
                self.assertIsNone(x['both'])
    def test_equivalent_scores(self):
        for x in self.data:
            if x['kind']!='rewrite':self.assertEqual(x['ref']==x['truth'],x['both']==x['truth'])
    def test_bad_digest(self):
        with self.assertRaises(ValueError):verify_files(ROOT,'0'*64)
    def test_manifest(self):verify_files(ROOT,(ROOT/'evidence/SHA256').read_text().strip())
    def test_altered_document(self):
        with self.assertRaises(ValueError):check_cap(b'{}')
    def test_targeted_edit(self):
        self.assertTrue(all(x['edit']=='unknown' for x in self.data if x['group']=='target' and x['kind']!='rewrite'))
