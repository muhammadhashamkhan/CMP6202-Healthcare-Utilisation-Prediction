"""Automated checks for the data preparation and grouped validation."""
import unittest
import pandas as pd
from analysis import ROOT, FEATURES, prepare, split_data

class TestExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample, cls.X, cls.y, cls.groups = prepare(pd.read_csv(ROOT/'data/randhie.csv'))
    def test_target_and_inputs(self):
        self.assertEqual(len(self.X),5000)
        self.assertEqual(list(self.X.columns),FEATURES)
        self.assertNotIn('mdvis',self.X)
        self.assertNotIn('physlm',self.X)
        self.assertNotIn('disea',self.X)
        self.assertTrue((self.y == (self.sample.mdvis>=4)).all())
    def test_partitions(self):
        tr,te,cv=split_data(self.X,self.y,self.groups)
        self.assertEqual(len(tr)+len(te),5000)
        self.assertFalse(set(self.groups[tr]) & set(self.groups[te]))
        self.assertEqual(len(cv),5)
        for a,b in cv:
            self.assertFalse(set(self.groups[tr][a]) & set(self.groups[tr][b]))
    def test_saved_metrics(self):
        from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
        import json
        p=pd.read_csv(ROOT/'outputs/predictions.csv'); m=pd.read_csv(ROOT/'outputs/metrics.csv')
        best=json.loads((ROOT/'outputs/selection.json').read_text())['best']
        row=m.loc[m.model==best].iloc[0]
        self.assertAlmostEqual(balanced_accuracy_score(p.actual,p.prediction),row.test_balanced_accuracy)
        self.assertAlmostEqual(f1_score(p.actual,p.prediction),row.test_f1)
        self.assertAlmostEqual(roc_auc_score(p.actual,p.probability),row.test_roc_auc)

if __name__=='__main__': unittest.main()
