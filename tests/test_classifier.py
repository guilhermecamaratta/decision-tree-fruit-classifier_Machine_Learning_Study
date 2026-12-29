"""Check the original ambiguity and the completeness of the small learning tree."""
import contextlib
import io
import runpy
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


class FruitClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()), patch('matplotlib.pyplot.show'):
            cls.project = runpy.run_path('fruit_classifier.py')

    @classmethod
    def tearDownClass(cls):
        plt.close('all')

    def test_pit_distinguishes_apple_from_cherry(self):
        project = self.project
        samples = pd.DataFrame([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], columns=project['features'])
        self.assertEqual(project['model'].predict(samples).tolist(), ['Apple', 'Cherry'])

    def test_dataset_is_binary_and_unambiguous(self):
        project = self.project
        self.assertEqual(project['df']['Fruit'].nunique(), 7)
        self.assertTrue(project['x'].isin([0, 1]).all().all())
        self.assertFalse(project['x'].duplicated().any())

    def test_complete_tree_is_drawn(self):
        project = self.project
        drawn_nodes = [text for text in plt.gcf().axes[0].texts if 'samples = ' in text.get_text()]
        self.assertEqual(len(drawn_nodes), project['model'].tree_.node_count)
        self.assertEqual(project['model'].get_n_leaves(), 7)


if __name__ == '__main__':
    unittest.main()
