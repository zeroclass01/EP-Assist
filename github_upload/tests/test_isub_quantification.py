from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from isub_generator import (biclonal_components, compose_components, gaussian,
                            generate_channels, make_component)
from isub_quantification import (POSITIVE_CHANNELS, quantify_component_subtraction,
                                 delimit_component_peak, validate_isub_pattern)


class TestISUBQuantification(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0, 1, 300)
        self.component = make_component("IgM-Kappa", .82, .014, .42)
        self.peak = gaussian(self.x, .82, .014) * .42
        self.baseline = np.full_like(self.x, .08)
        self.reference = self.baseline + self.peak

    def test_residual_and_difference_area_formulas_agree(self):
        treated = self.baseline + .27 * self.peak
        result = quantify_component_subtraction(self.reference, treated, self.x, self.component, [self.component])
        self.assertTrue(result["valid"]); self.assertTrue(result["evaluable"])
        self.assertAlmostEqual(result["fraction"], result["difference_fraction"], places=12)
        self.assertGreater(result["fraction"], .70)
        self.assertGreaterEqual(result["percent"], 0); self.assertLessEqual(result["percent"], 100)

    def test_negative_raw_fraction_is_invalid(self):
        treated = self.reference + .05 * self.peak
        result = quantify_component_subtraction(self.reference, treated, self.x, self.component, [self.component])
        self.assertFalse(result["valid"]); self.assertLess(result["raw_fraction"], 0)
        self.assertTrue(np.isnan(result["percent"]))

    def test_tiny_reference_area_is_not_evaluable(self):
        tiny = np.full_like(self.x, 1e-12)
        result = quantify_component_subtraction(tiny, tiny, self.x, self.component, [self.component])
        self.assertFalse(result["evaluable"]); self.assertEqual(result["reason"], "reference_area_too_small")

    def test_single_clone_has_one_heavy_and_one_light_positive(self):
        rng = np.random.default_rng(12)
        curves = generate_channels(self.reference, self.x, [self.component], rng, incomplete_probability=0)
        validation = validate_isub_pattern(curves, self.x, [self.component])
        self.assertTrue(validation["valid"], validation["issues"])
        self.assertEqual(set(validation["measurements"][0]["positive"]), POSITIVE_CHANNELS["IgM-Kappa"])

    def test_positive_channel_follows_full_visible_elp_peak_shape(self):
        rng = np.random.default_rng(31)
        baseline = .06 + .025 * (1 - self.x)
        broad_asymmetric_peak = (.34 * gaussian(self.x, .82, .019)
                                 + .11 * gaussian(self.x, .835, .029))
        reference = baseline + broad_asymmetric_peak
        # Deliberately narrower metadata width: it is a locator, not the shape
        # that should be cut out of the displayed ELP peak.
        component = make_component("IgM-Kappa", .82, .009, .45)
        curves = generate_channels(reference, self.x, [component], rng,
                                   incomplete_probability=0, analytical_noise_fraction=0)
        delimitation = delimit_component_peak(reference, self.x, component, [component])
        difference = reference - curves[3].astype(float)
        visible = delimitation["profile"] > delimitation["profile"].max() * .03
        ratios = difference[visible] / delimitation["profile"][visible]
        self.assertGreater(ratios.mean(), .88)
        self.assertLess(ratios.std(), .01)
        self.assertTrue(visible[np.argmin(np.abs(self.x - .795))])
        self.assertTrue(visible[np.argmin(np.abs(self.x - .85))])
        result = quantify_component_subtraction(reference, curves[3], self.x, component, [component])
        self.assertGreaterEqual(result["fraction"], .88)

    def test_same_peak_in_igm_kappa_lambda_is_artifact(self):
        curves = np.repeat(self.reference[None, :], 6, axis=0)
        for channel_index in (3, 4, 5): curves[channel_index] = self.reference - .8 * self.peak
        validation = validate_isub_pattern(curves, self.x, [self.component])
        self.assertFalse(validation["valid"])
        self.assertEqual(validation["classification"], "Nonspecific subtraction artifact")

    def test_biclonal_two_components_have_valid_pairings(self):
        rng = np.random.default_rng(21)
        base = gaussian(self.x, .22, .045) * .85 + gaussian(self.x, .79, .12) * .12
        components = biclonal_components(["IgM-Kappa", "IgG-Lambda"], .80, .55,
                                         "partially_overlapping_asymmetric_doublet", rng)
        reference = compose_components(base, self.x, components)
        curves = generate_channels(reference, self.x, components, rng, incomplete_probability=0)
        validation = validate_isub_pattern(curves, self.x, components, "partially_overlapping_asymmetric_doublet")
        self.assertEqual(validation["component_count"], 2)
        self.assertTrue(validation["valid"], validation["issues"])
        for measurement, component in zip(validation["measurements"], components):
            self.assertEqual(set(measurement["positive"]), POSITIVE_CHANNELS[component["clone_type"]])


if __name__ == "__main__":
    unittest.main()
