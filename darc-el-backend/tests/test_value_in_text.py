"""Finding a Ground Truth value in a text: the number must be written with its unit."""

import time
import unittest

from analysis import value_in_text
from vocabulary import Quantity

MV = Quantity.OVERPOTENTIAL_MV
HOURS = Quantity.DURATION_H
CYCLES = Quantity.CYCLES
LOSS = Quantity.PERFORMANCE_LOSS_PCT


class ValueInTextTest(unittest.TestCase):
    def found(self, quantity, value, text):
        self.assertTrue(value_in_text(quantity, value, text), text)

    def missing(self, quantity, value, text):
        self.assertFalse(value_in_text(quantity, value, text), text)

    def test_a_number_with_its_unit(self):
        self.found(MV, 310, "η = 310 mV at 10 mA cm-2")
        self.found(MV, 310, "η10 of310mV.")
        self.found(MV, 92.7, "an overpotential of 92.7 mV")
        self.missing(MV, 310, "310 K, and 3.10 V")
        self.missing(MV, 310, "1310 mV and 0.310 mV and 310.5 mV")

    def test_volts(self):
        self.found(MV, 310, "an overpotential of 0.31 V")
        self.missing(MV, 310, "an overpotential of 0.3 V")

    def test_every_number_of_a_list(self):
        for value in (310, 350, 390):
            self.found(MV, value, "310, 350 and 390 mV")
            self.found(MV, value, "≈310, ≈350, and ≈390 mV")
            self.found(MV, value, "0.31, 0.35, or 0.39 V")
            self.found(MV, value, "310/350/390 mV")
        self.found(MV, 310, "310 mV, 350 mV")
        self.found(MV, 310, "310 mV / 350 mV")
        self.found(MV, 310, "310 & 350 mV")

    def test_an_error_margin_is_not_the_value(self):
        for text in ("310 ± 5 mV", r"$310 \pm 5$ mV", "310 ± 5 and 350 ± 6 mV"):
            self.found(MV, 310, text)
            self.missing(MV, 5, text)

    def test_activation_energy_units(self):
        for text in ("50 kJ mol-1", "50 kJ·mol⁻¹", "50 kJ/mol"):
            self.found(Quantity.ACTIVATION_ENERGY_KJ_MOL, 50, text)

    def test_a_list_without_its_unit_does_not_count(self):
        self.missing(MV, 310, "310, 350 and")

    def test_markup_of_the_ocr_rendition(self):
        self.found(MV, 310, r"$\eta_{10} = 310 \mathrm{~mV}$")
        self.found(MV, 310, r"$310\,\text{mV}$")
        self.found(MV, 310, "<td>310 mV</td>")
        self.missing(MV, 310350, "<td>310</td><td>350 mV</td>")

    def test_a_slope_or_scan_rate_is_not_an_overpotential(self):
        for text in (
            "92 mV dec-1",
            "92 mV dec $^{-1}$",
            "61 and 92 mV dec⁻¹",
            "92 mV/dec",
            "92 mV per decade",
            "92 mV s⁻¹",
            "92 mV s $^{-1}$",
            "92 mV/s",
            "92 mV·dec⁻¹",
            "92 mV·s-1",
            "92 mV h⁻¹",
        ):
            self.missing(MV, 92, text)
        self.found(MV, 92, "92 mV smaller")
        self.found(MV, 92, "a 92 mV decrease")

    def test_hours_also_as_days_or_minutes(self):
        self.found(HOURS, 100, "stable for 100 h.")
        self.found(HOURS, 48, "stable for 2 days")
        self.found(HOURS, 100, "a 100-hour test")
        self.missing(HOURS, 9, "9 ng h⁻¹")
        self.missing(HOURS, 100, "100 h⁻¹")
        self.missing(HOURS, 100, "100 hPa")

    def test_cycles(self):
        self.found(CYCLES, 5000, "after 5000 cycles")
        self.found(CYCLES, 5000, "after 5,000 CV cycles")
        self.found(CYCLES, 2000, "1,000 and 2,000 cycles")
        self.found(CYCLES, 2000, "the 2000th cycle")
        self.found(CYCLES, 15000, "15 000 cycles")
        self.missing(CYCLES, 5000, "5000 rpm")

    def test_a_number_with_a_thousands_separator_may_have_decimals(self):
        for text in ("stable for 1,000.0 h", "stable for 1 000.0 h"):
            self.found(HOURS, 1000, text)
            self.missing(HOURS, 1, text)
        self.found(HOURS, 1000.5, "stable for 1,000.5 h")

    def test_a_list_without_spaces_may_end_in_a_decimal(self):
        self.found(MV, 310, "310,350.5 mV")
        self.found(MV, 350.5, "310,350.5 mV")

    def test_a_long_list_of_numbers_without_the_unit_is_searched_quickly(self):
        # Each more number doubled the time: 22 took seconds, 40 would take days.
        numbers = [str(number) for number in range(300, 322)]
        for separator in (", ", ",", " - "):
            with self.subTest(separator):
                started = time.monotonic()
                self.missing(MV, 300, f"at positions {separator.join(numbers)} of the sample")
                self.assertLess(time.monotonic() - started, 0.5)

    def test_percentages(self):
        self.found(LOSS, 8.7, "a loss of 8.7%")
        self.found(LOSS, 8.7, "a loss of 8.7 percent")
        self.missing(LOSS, 8.7, "a loss of 8.7")


if __name__ == "__main__":
    unittest.main()
