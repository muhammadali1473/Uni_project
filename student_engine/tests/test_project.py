import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from advisor import path_to_next
from data_generator import LABELS, generate_students
from evaluation import accuracy, confusion_matrix, train_test_split
from models import EnsembleClassifier, KNNClassifier, RuleBasedClassifier, TrendForecaster, to_matrix


class TestProject(unittest.TestCase):
    def setUp(self):
        self.df = generate_students(300, 42)
        self.train, self.test = train_test_split(self.df)

    def test_dataset_has_all_classes(self):
        self.assertEqual(set(self.df["label"]), set(LABELS))

    def test_rule_extremes(self):
        r = RuleBasedClassifier()
        self.assertEqual(r.predict(np.array([[95, 98, 95, 30]]))[0], "Good")
        self.assertEqual(r.predict(np.array([[30, 50, 30, 2]]))[0], "Poor")

    def test_knn_accuracy_above_baseline(self):
        m = KNNClassifier(7).fit(to_matrix(self.train), self.train["label"])
        self.assertGreater(accuracy(self.test["label"], m.predict(to_matrix(self.test))), 0.7)

    def test_ensemble_probabilities_sum_to_one(self):
        m = EnsembleClassifier().fit(to_matrix(self.train), self.train["label"])
        P = m.predict_proba(to_matrix(self.test))
        np.testing.assert_allclose(P.sum(axis=1), 1.0)

    def test_confusion_matrix_total(self):
        m = EnsembleClassifier().fit(to_matrix(self.train), self.train["label"])
        M = confusion_matrix(self.test["label"], m.predict(to_matrix(self.test)))
        self.assertEqual(M.sum(), len(self.test))

    def test_forecast_rising_trend(self):
        nxt, slope = TrendForecaster().fit_predict([50, 55, 60, 65])
        self.assertAlmostEqual(nxt, 70, places=3)
        self.assertGreater(slope, 0)

    def test_path_to_next_lifts_class(self):
        m = EnsembleClassifier().fit(to_matrix(self.train), self.train["label"])
        x = np.array([55.0, 60.0, 55.0, 6.0])
        before = LABELS.index(m.predict(x[None, :])[0])
        res = path_to_next(m, x)
        if res:
            y = x.copy()
            for f, d in res[1].items():
                y[["prev_marks", "attendance", "assignment", "study_hours"].index(f)] += d
            self.assertGreater(LABELS.index(m.predict(y[None, :])[0]), before)


if __name__ == "__main__":
    unittest.main()
