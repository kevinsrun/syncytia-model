"""Numerical regression checks; analytic cases are not experimental validation."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import odeint, ODEintWarning

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('syncytia_model', ROOT / 'syncytia-model.py')
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


class DataTests(unittest.TestCase):
    def load(self, content):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'curve.csv'
            path.write_text(content)
            return model.read_csv_two_cols(path)

    def test_headerless_first_observation_is_retained(self):
        arr, header = self.load('0,1\n1,2\n2,3\n')
        np.testing.assert_array_equal(arr, [[0, 1], [1, 2], [2, 3]])
        self.assertIsNone(header)

    def test_header_and_blank_rows(self):
        arr, header = self.load('\ufefftime,value\n\n0,1\n1,2\n')
        self.assertEqual(header, ['time', 'value'])
        self.assertEqual(arr.shape, (2, 2))

    def test_malformed_observations_are_not_silently_dropped(self):
        for content in ['0,bad\n1,2\n', 'x,y\n0,1\n1,bad\n', '0,1\n1,nan\n', '0,1\n1,inf\n', '0,1\n2\n']:
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, ':'):
                self.load(content)

    def test_empty_data_rejected(self):
        for content in ['', 'time,value\n']:
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.load(content)

    def test_preprocessing_is_sorted_and_does_not_mutate_input(self):
        original = np.array([[2., 5.], [0., 1.], [1., 3.]])
        before = original.copy()
        actual = model.preprocess(original)
        np.testing.assert_array_equal(actual, [[0, 0], [1, .5], [2, 1]])
        np.testing.assert_array_equal(original, before)

    def test_empty_cutoff_and_single_time_rejected(self):
        for arr, cutoff in [(np.array([[1., 2.], [2., 3.]]), 0),
                            (np.array([[1., 2.], [1., 3.]]), None)]:
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                model.preprocess(arr, max_time=cutoff)

    def test_repository_headerless_sources_keep_all_rows(self):
        paths = list((ROOT / 'Fig.csvs').glob('*.csv'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                arr, header = model.read_csv_two_cols(path)
                self.assertIsNone(header)
                expected = sum(bool(line.strip()) for line in path.read_text().splitlines())
                self.assertEqual(len(arr), expected)


class IntegrationTests(unittest.TestCase):
    def test_total_living_mass_obeys_death_equation(self):
        # Summing the model equations cancels all fusion terms: dM/dt=-delta*M.
        times = np.linspace(0, 20, 101)
        delta = .03
        sol = odeint(model.ode_list, [.4, .6, 0, 0, 0], times,
                     args=(.2, .4, delta), rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(sol.sum(axis=1), np.exp(-delta * times),
                                   rtol=1e-9, atol=1e-10)
        self.assertGreaterEqual(sol.min(), -1e-12)

    def test_no_fusion_has_zero_signal(self):
        np.testing.assert_array_equal(model.simulate_y_values([.5, 0, .2, .1], np.linspace(0, 10, 20)), 0)

    def test_refined_tolerances_converge(self):
        times = np.linspace(0, 48, 241)
        params = [.4, .08, .3, .02]
        coarse = model.simulate_y_values(params, times, rtol=1e-5, atol=1e-7)
        fine = model.simulate_y_values(params, times, rtol=1e-8, atol=1e-10)
        reference = model.simulate_y_values(params, times, rtol=1e-11, atol=1e-13)
        fine_error = np.max(np.abs(fine - reference))
        coarse_error = np.max(np.abs(coarse - reference))
        self.assertLess(fine_error, coarse_error / 10)
        self.assertLess(fine_error, 1e-6)

    def test_invalid_parameters_and_times_rejected(self):
        for params, times in [([.5, .1, .2, .01], [1, 0]),
                              ([.5, .1, .2, .01], [0, np.nan]),
                              ([.5, .1, .2, .01], []),
                              ([1.1, .1, .2, .01], [0, 1]),
                              ([.5, -.1, .2, .01], [0, 1])]:
            with self.subTest(params=params, times=times), self.assertRaises(ValueError):
                model.simulate_y_values(params, times)

    def test_solver_warning_rejected(self):
        with patch.object(model, 'odeint', side_effect=ODEintWarning('failed')):
            with self.assertRaises(ODEintWarning):
                model.simulate_y_values([.5, .1, .2, .01], [0, 1])

    def test_undefined_observable_rejected(self):
        with patch.object(model, 'odeint', return_value=(np.zeros((2, 5)), {'message': 'Integration successful.'})):
            with self.assertRaisesRegex(ValueError, 'undefined observable'):
                model.simulate_y_values([.5, .1, .2, .01], [0, 1])


if __name__ == '__main__':
    unittest.main()
