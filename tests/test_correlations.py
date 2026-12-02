import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from correlations import NeuronCorrelationAnalyzer

class TestCorrelations:
    def test_correlation_matrix_properties(self):
        np.random.seed(42)
        T = 200
        # Simulated activations: 16 L1, 8 L2
        h1 = np.random.uniform(0, 1, size=(T, 16))
        h2 = np.random.uniform(0, 1, size=(T, 8))
        obs = np.random.randn(T, 4)
        actions = np.random.randint(0, 2, size=T)

        trace_data = {
            "obs": obs,
            "actions": actions,
            "h1": h1,
            "h2": h2
        }

        analyzer = NeuronCorrelationAnalyzer(trace_data)
        corr_matrix = analyzer.compute_correlation_matrix()

        # Shape must be (24, 24)
        assert corr_matrix.shape == (24, 24)
        # Symmetry check
        assert np.allclose(corr_matrix, corr_matrix.T, atol=1e-6)
        # Diagonal check (all active neurons have corr=1 with themselves)
        diag = np.diag(corr_matrix)
        assert np.allclose(diag, 1.0, atol=1e-5)
        # Bounds check
        assert (corr_matrix >= -1.0 - 1e-6).all() and (corr_matrix <= 1.0 + 1e-6).all()

    def test_edge_case_dead_neurons(self):
        # Edge case: Several neurons are completely inactive (all zeros, variance=0)
        T = 100
        h1 = np.zeros((T, 16))
        # Only activate 2 neurons
        h1[:, 0] = np.random.uniform(0.1, 1.0, size=T)
        h1[:, 1] = np.random.uniform(0.1, 1.0, size=T)
        h2 = np.zeros((T, 8))
        obs = np.zeros((T, 4))
        actions = np.random.randint(0, 2, size=T)

        trace_data = {
            "obs": obs,
            "actions": actions,
            "h1": h1,
            "h2": h2
        }

        analyzer = NeuronCorrelationAnalyzer(trace_data)
        corr_matrix = analyzer.compute_correlation_matrix()

        # Must not have NaNs
        assert not np.isnan(corr_matrix).any()
        # Dead neurons should have 0 correlation
        assert corr_matrix[2, 2] == 0.0

        # Action correlations must not crash or produce NaNs
        action_corrs = analyzer.compute_action_correlations()
        for k, v in action_corrs.items():
            assert not np.isnan(v)

    def test_action_correlations(self):
        T = 100
        h1 = np.zeros((T, 16))
        actions = np.array([0] * 50 + [1] * 50)
        # Neuron 0 perfectly aligns with action
        h1[:, 0] = actions.astype(float)
        # Neuron 1 perfectly opposes action
        h1[:, 1] = 1.0 - actions.astype(float)
        h2 = np.zeros((T, 8))

        trace_data = {
            "obs": np.zeros((T, 4)),
            "actions": actions,
            "h1": h1,
            "h2": h2
        }

        analyzer = NeuronCorrelationAnalyzer(trace_data)
        corrs = analyzer.compute_action_correlations()

        assert np.isclose(corrs["L1_N0"], 1.0, atol=1e-5)
        assert np.isclose(corrs["L1_N1"], -1.0, atol=1e-5)
