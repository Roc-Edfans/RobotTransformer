"""Read-only statistical and artifact checks; never run formal model inference."""
import unittest
from collections import Counter

from learning.final_evaluation import DATA, OUT, SPLITS, read, rows, sha, verify
from learning.final_evaluation_report import paired, wilson


class FinalEvaluationTests(unittest.TestCase):
    def test_wilson_boundary_and_known_case(self):
        low, high = wilson(0, 100)
        self.assertAlmostEqual(low, 0)
        self.assertAlmostEqual(high, 0.0369934982, places=8)
        low, high = wilson(50, 100)
        self.assertAlmostEqual(low, 1-high)
        self.assertAlmostEqual(low, 0.4038315304, places=8)

    def test_exact_paired_test_and_alignment(self):
        a=[dict(sample_id=str(i),success=False) for i in range(10)]
        b=[dict(sample_id=str(i),success=True) for i in range(10)]
        self.assertEqual(paired(a,b)['exact_mcnemar_p'],2/1024)
        self.assertEqual(paired(a,a)['exact_mcnemar_p'],1)
        with self.assertRaises(AssertionError):
            paired(a,list(reversed(b)))

    def test_frozen_data_and_all_records(self):
        verify(read(DATA/'freeze.json')['files'])
        verify(read(OUT/'preserved.json'))
        protocol=read(OUT/'protocol.json')
        verify(protocol['source_hashes'])
        total=0
        for spec in protocol['models']:
            self.assertEqual(sha(spec['checkpoint']),spec['sha256'])
            for split in SPLITS:
                data=rows(DATA/(split+'.jsonl'))
                path=OUT/spec['name']/split
                rr=rows(path/'predictions.jsonl'); metric=read(path/'metrics.json')
                self.assertEqual(sha(path/'predictions.jsonl'),metric['prediction_sha256'])
                self.assertEqual([s['sample_id'] for s in data],[r['sample_id'] for r in rr])
                self.assertEqual(sum(r['success'] for r in rr),metric['counts']['success']['numerator'])
                self.assertEqual(len(rr),metric['counts']['success']['denominator'])
                for r in rr:
                    self.assertLessEqual(len(r['predicted_actions']),32)
                    self.assertEqual(r['attempted_actions'],len(r['predicted_actions']))
                    self.assertEqual(bool(r['illegal_actions']),r['termination']=='PHYSICAL_FAILURE')
                    if spec['constrained']:
                        self.assertEqual(r['illegal_actions'],0)
                if split=='test_counterfactual':
                    self.assertEqual(set(Counter(r['pair_id'] for r in rr).values()),{2})
                    self.assertEqual(len(Counter(r['pair_id'] for r in rr)),50)
                total+=len(rr)
        self.assertEqual(total,4500)


if __name__=='__main__':
    unittest.main()
