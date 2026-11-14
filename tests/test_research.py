import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from ecofraud.attribution import game_values, exact_shapley, permutation_shapley, loo
from ecofraud.data import load_dataset, views


class AttributionTests(unittest.TestCase):
    def test_efficiency_dummy_and_all_abstaining(self):
        values, _ = game_values([.9, .1, 1], [.8, .6, 0], .02, .5)
        phi = exact_shapley(values, 3)
        self.assertAlmostEqual(phi.sum(), values[7] - .02)
        self.assertAlmostEqual(phi[2], 0)
        zeros, _ = game_values([.9, .1], [0, 0], .02, .5)
        np.testing.assert_allclose(exact_shapley(zeros, 2), [0, 0])

    def test_closed_form_loo(self):
        r, c = np.array([.8,.2,.3]), np.array([.9,.4,.8])
        actual = loo(r, c)
        for i in range(3):
            keep = np.arange(3) != i
            self.assertAlmostEqual(actual[i], np.dot(r,c)/c.sum()-np.dot(r[keep],c[keep])/c[keep].sum())
        self.assertEqual(loo([.8], [1]), [None])

    def test_vanishing_and_naive_policy(self):
        credit = []
        for epsilon in [.1, .001, 0]:
            values, _ = game_values([.3, 1], [.8, epsilon], .02, .5)
            credit.append(abs(exact_shapley(values, 2)[1]))
        self.assertGreater(credit[0], credit[1])
        self.assertEqual(credit[-1], 0)
        values, count = game_values([.9, .1], [0, 0], .02, .5, 'naive')
        self.assertEqual(count, 4)
        self.assertEqual(values[0], .02)

    def test_sampling_reproducible(self):
        values, _ = game_values([.9,.1,.5], [.8,.9,.5], .02,.5)
        a = permutation_shapley(values,3,4000,42)
        np.testing.assert_array_equal(a, permutation_shapley(values,3,4000,42))
        np.testing.assert_allclose(a, exact_shapley(values,3), atol=.01)

    def test_invalid_output_rejected(self):
        for r,c in [([np.nan],[1]), ([1],[2]), ([1,0],[1])]:
            with self.assertRaises(ValueError):
                game_values(r,c,.1,.5)


class AdapterTests(unittest.TestCase):
    def test_no_target_or_future_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'train_transaction.csv'
            source = pd.DataFrame(dict(TransactionID=[1,2,3],TransactionDT=[1,2,3],
                TransactionAmt=[10,20,1000],ProductCD=['W']*3,card1=[7]*3,isFraud=[0,1,1]))
            source.to_csv(path,index=False)
            a = load_dataset('ieee',directory)
            source['isFraud'] = [1,0,0]
            source.loc[2,'TransactionAmt'] = 99999
            source.to_csv(path,index=False)
            b = load_dataset('ieee',directory)
            self.assertEqual(a.loc[1,'history_mean_amount'],10)
            self.assertEqual(a.loc[0,'history_count'],0)
            self.assertEqual(views(a.iloc[1],'ieee'), views(b.iloc[1],'ieee'))
            self.assertEqual(views(a.iloc[0],'ieee')['NetworkAnalyzer'],{})
            self.assertNotIn('isFraud',str(views(a.iloc[1],'ieee')))

    def test_baf_no_invented_history_and_paysim_no_post_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            pd.DataFrame(dict(fraud_bool=[0,1],month=[0,1],payment_type=['AA','AB'],income=[.2,.8])).to_csv(Path(directory)/'Base.csv',index=False)
            frame = load_dataset('baf',directory)
            self.assertEqual(views(frame.iloc[1],'baf')['NetworkAnalyzer'],{})
            self.assertNotIn('TransactionAmt',views(frame.iloc[1],'baf')['Sentinel'])
            row = pd.Series(dict(amount=5,type='TRANSFER',newbalanceOrig=0,isFlaggedFraud=1,history_count=0))
            evidence = views(row,'paysim')
            self.assertNotIn('newbalanceOrig',str(evidence))
            self.assertEqual(evidence['ComplianceOfficer'],{})



class CollectionTests(unittest.TestCase):
    def test_collection_replay_and_matched_comparison(self):
        import argparse
        import json
        from unittest.mock import patch, Mock
        from ecofraud.research import collect, audit, compare
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pd.DataFrame(dict(TransactionID=range(30),TransactionDT=[0]*18+[1]*6+[2]*6,
                TransactionAmt=[10,20,100]*10,ProductCD=['W']*30,card1=[7]*30,
                isFraud=[0,1,0]*10)).to_csv(root/'train_transaction.csv',index=False)
            response=Mock()
            response.json.return_value={'response':json.dumps(dict(risk_score=.3,confidence=.7,rationale='Amount evidence',cited_fields=[])),'done_reason':'stop'}
            with patch('ecofraud.research.requests.get',return_value=response), patch('ecofraud.research.requests.post',return_value=response):
                for name in ['a','b']:
                    args=argparse.Namespace(output=str(root/name), dataset='ieee', data_dir=str(root), rows=None,
                        variant='Base.csv',split='train',offline=False,seed=42,sample_seed=42,model='test',url='http://localhost:11434',
                        temperature=.1,max_tokens=800,timeout=10,cases=3)
                    collect(args)
                    audit(argparse.Namespace(run=args.output,seed=42,min_weight=1e-6))
            report=json.loads((root/'a'/'audit.json').read_text())
            self.assertLess(report['efficiency_max_error'],1e-12)
            self.assertEqual(report['D_elicitation']['Sentinel']['valid'],3)
            compare(argparse.Namespace(runs=[str(root/'a'),str(root/'b')],output=str(root/'comparison.json')))
            result=json.loads((root/'comparison.json').read_text())
            self.assertEqual(result['comparisons'][0]['mean_absolute_difference'],0)


if __name__ == "__main__":
    unittest.main()
