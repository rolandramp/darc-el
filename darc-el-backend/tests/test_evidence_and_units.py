import unittest

from core.property_analysis import Quantity
from service.evidence import EvidenceChecker, quote_in_text
from service.units import normalize_value


class EvidenceTest(unittest.TestCase):
    def test_exact_quote(self):
        self.assertTrue(quote_in_text("overpotential of 195 mV", "The overpotential of 195 mV at"))

    def test_pypdf_line_breaks_and_hyphenation(self):
        text = "The \noverpotential of electrodeposited amor-\nphous Ce-doped NiFe is only 195 mV \nat 10 mA cm\n−2 ."
        self.assertTrue(
            quote_in_text(
                "overpotential of electrodeposited amorphous Ce-doped NiFe is only 195 mV at 10 mA cm-2",
                text,
            )
        )

    def test_latex_and_unicode_variants(self):
        text = "a small overpotential of 148 mV at 10 mA cm $^{-2}$ for MoSe $_{2}$"
        self.assertTrue(quote_in_text("148 mV at 10 mA cm⁻² for MoSe₂", text))

    def test_case_and_quotes_ignored(self):
        self.assertTrue(quote_in_text("“Low Cost”", 'a "low cost" catalyst'))

    def test_dropped_comma_and_brackets_ignored(self):
        text = "Ce-NiFe-20%, and Ce-NiFe-30%, exhibit overpotentials (≈195 mV)"
        self.assertTrue(quote_in_text("Ce-NiFe-30% exhibit overpotentials ≈195 mV", text))

    def test_changed_number_is_not_found(self):
        self.assertFalse(quote_in_text("overpotential of 196 mV", "overpotential of 195 mV"))

    def test_empty_quote_is_never_found(self):
        self.assertFalse(EvidenceChecker("text").contains("  "))


class NormalizeValueTest(unittest.TestCase):
    def test_overpotential(self):
        self.assertEqual(normalize_value(Quantity.OVERPOTENTIAL_MV, 270, "mV"), 270)
        self.assertEqual(normalize_value(Quantity.OVERPOTENTIAL_MV, 0.31, "V"), 310)
        self.assertIsNone(normalize_value(Quantity.OVERPOTENTIAL_MV, 270, None))

    def test_activation_energy(self):
        self.assertEqual(normalize_value(Quantity.ACTIVATION_ENERGY_KJ_MOL, 45, "kJ mol⁻¹"), 45)
        self.assertEqual(normalize_value(Quantity.ACTIVATION_ENERGY_KJ_MOL, 45, "kJ·mol−1"), 45)
        self.assertAlmostEqual(
            normalize_value(Quantity.ACTIVATION_ENERGY_KJ_MOL, 0.5, "eV"), 48.2425
        )

    def test_duration(self):
        self.assertEqual(normalize_value(Quantity.DURATION_H, 30, "min"), 0.5)
        self.assertEqual(normalize_value(Quantity.DURATION_H, 2, "days"), 48)
        self.assertEqual(normalize_value(Quantity.DURATION_H, 100, "hours"), 100)

    def test_unitless_quantities(self):
        self.assertEqual(normalize_value(Quantity.CYCLES, 2000, None), 2000)
        self.assertEqual(normalize_value(Quantity.CYCLES, 2000, "CV cycles"), 2000)
        self.assertEqual(normalize_value(Quantity.PERFORMANCE_LOSS_PCT, 5, "%"), 5)

    def test_unknown_unit_or_missing_value(self):
        self.assertIsNone(normalize_value(Quantity.DURATION_H, 3, "fortnights"))
        self.assertIsNone(normalize_value(Quantity.DURATION_H, None, "h"))


if __name__ == "__main__":
    unittest.main()
