"""Check how BFMT handles a failure after computing some redshift rows."""

import numpy as np

from bfmt import bfmt


class FixedCosmology:
    """Provide the Hubble constant and densities needed by BCEmu."""

    def get_param(self, name):
        """Return a scalar at a cosmology inside the BCEmu training range."""
        values = {
            "H0": 67.0,
            "omegab": 0.049,
            "omegam": 0.31,
        }
        return values[name]


class FixedBCEmu:
    """Return a known factor, with an optional failure after the first row."""

    ks0 = np.array([0.1, 1.0])

    def __init__(self, fail):
        """Set whether the sampled backend will fail at positive redshift."""
        self.fail = fail

    def update_cosmology(self, omegab, omegam):
        """The test factors are independent of cosmology."""

    def get_boost(self, z, parameters, k):
        """Evaluate one row or raise the injected backend error."""
        if self.fail and z > 0.0:
            raise RuntimeError("feedback backend did not return this row")
        return np.full_like(k, 0.8)


class ControlledFeedback(bfmt):
    """Use the actual BCEmu consumer with a controlled emulator response."""

    fail: bool = False

    def initialize(self):
        """Keep BFMT's settings and install the test backend instance."""
        super().initialize()
        self.bcemulator = FixedBCEmu(fail=self.fail)


def test_bcemu_rejects_partial_suppression():
    """Reject the failed sample and preserve calibrated unity at high z."""
    z = np.array([0.0, 0.5, 1.0, 3.0])
    k = np.array([0.01, 0.1, 1.0, 10.0])
    params = {"eta_bcemu": 0.15, "deta_bcemu": 0.14}
    for fail in (False, True):
        theory = ControlledFeedback({"baryon_model": 2, "fail": fail})
        theory.initialize_with_provider(FixedCosmology())
        theory.must_provide(baryon_suppression={"z": z, "k": k})
        state = {}
        result = theory.calculate(state, **params)
        if fail:
            assert result is False
            assert "baryon_suppression" not in state
        else:
            factors = state["baryon_suppression"]
            np.testing.assert_allclose(factors[0.0], [1.0, 0.8, 0.8, 0.8])
            np.testing.assert_array_equal(factors[3.0], np.ones_like(k))
