"""Which numbers of a figure are kept: only those printed in it, and no axis ticks."""

import json
import unittest

from text_extraction.figures import read_chart

# What OvisOCR3 answered for the panels of 10.1039/d4ta02205j.
FIG_7B = """{"title": "Overpotential of different catalysts", "source": "None", "x_title": "None",
"y_title": "None", "values": {
"Ni(OH)2": {"222.7": "222.7"}, "Co3O4": {"239.7": "239.7"},
"Co9S8": {"148.7": "148.7"}, "Co9S8@Ni(OH)2": {"92.7": "92.7"},
"Ni(OH)2": {"171.95": "171.95"}, "Co3O4": {"174.12": "174.12"},
"Co9S8": {"156.04": "156.04"}, "Co9S8@Ni(OH)2": {"147.86": "147.86"}}}"""
FIG_7B_PLAIN = """Ni(OH)2\nCo3O4\nCo9S8\nCo9S8@Ni(OH)2

222.7\n239.7\n148.7\n92.7\n\n171.95\n174.12\n156.04\n147.86"""


def chart(values, title="None"):
    return json.dumps({"title": title, "source": "None", "values": values})


def kept(values, plain):
    return [(v.label, v.value) for v in read_chart(chart(values), plain).values]


class KeptValuesTest(unittest.TestCase):
    def test_every_value_of_a_repeated_key_is_kept_with_its_material(self):
        reading = read_chart(FIG_7B, FIG_7B_PLAIN)

        self.assertEqual(reading.title, "Overpotential of different catalysts")
        self.assertEqual(
            [(v.label, v.value) for v in reading.values],
            [
                ("Ni(OH)2", "222.7"),
                ("Co3O4", "239.7"),
                ("Co9S8", "148.7"),
                ("Co9S8@Ni(OH)2", "92.7"),
                ("Ni(OH)2", "171.95"),
                ("Co3O4", "174.12"),
                ("Co9S8", "156.04"),
                ("Co9S8@Ni(OH)2", "147.86"),
            ],
        )

    def test_a_number_that_is_not_printed_is_not_kept(self):
        self.assertEqual(
            kept({"Pt": "31", "Ir": "45", "Ru": "50.5"}, "Pt\n31\nIr\n45\nRu"),
            [("Pt", "31"), ("Ir", "45")],
        )

    def test_printed_axis_ticks_give_no_values(self):
        curves = {"Ni": {"at 1.0 V": "0", "at 1.8 V": "400"}, "Co": {"at 1.8 V": "400"}}
        ticks = "0\n100\n200\n300\n400\n1.0\n1.2\n1.4\n1.6\n1.8\nNi\nCo"
        self.assertEqual(kept(curves, ticks), [])

    def test_a_panel_whose_answer_uses_a_tick_is_not_trusted_at_all(self):
        # Only two ticks of the x axis were read, so 1.8 looks like a value.
        self.assertEqual(kept({"Ni": "400", "Co": "1.8"}, "0\n200\n400\n1.0\n1.8"), [])

    def test_powers_of_ten_on_a_log_axis_are_ticks(self):
        self.assertEqual(kept({"Ni": "100", "Co": "10"}, "1\n10\n100\nNi\nCo"), [])

    def test_a_printed_zero_is_the_end_of_an_axis(self):
        # A colour bar with only its two ends printed: 10.1002/smtd.202301763, page 7.
        self.assertEqual(kept({"Height (nm)": "0"}, "WSe2 on SiO2\n6\n0\nHeight (nm)"), [])

    def test_values_printed_among_the_ticks_are_kept(self):
        self.assertEqual(
            kept({"Ni": "222.7", "Co": "92.7"}, "0\n50\n100\n150\n222.7\n92.7"),
            [("Ni", "222.7"), ("Co", "92.7")],
        )

    def test_a_number_given_to_more_labels_than_it_is_printed_for_is_not_kept(self):
        self.assertEqual(kept({"Se": "0.5", "TiO2": "0.5"}, "Se\nTiO2\n0.5 μm"), [])
        self.assertEqual(
            kept({"Se": "0.5", "TiO2": "0.5"}, "0.5\n0.5"), [("Se", "0.5"), ("TiO2", "0.5")]
        )

    def test_a_panel_of_mostly_estimates_keeps_only_what_is_printed_with_its_unit(self):
        values = {"Pt": "0.31", "Ir": "0.42", "Rh": "0.5", "Ru": "0.6", "ΔE": "36 mV"}
        self.assertEqual(kept(values, "Pt Ir Rh Ru\n0.6\nΔE = 36 mV"), [("ΔE", "36 mV")])

    def test_a_unit_that_is_not_printed_is_not_written(self):
        self.assertEqual(kept({"Pt": "195 mV"}, "Pt\n195"), [("Pt", "195")])

    def test_numbers_in_labels_formulas_units_and_ranges_are_not_values(self):
        for values, plain in [
            ({"2.5 kHz": "2.5"}, "2.5 kHz"),
            ({"Pt": "3"}, "Pt3Ti"),
            ({"Pt": "-2"}, "mA cm-2"),
            ({"Pt": "0.6"}, "EoL at 0.05-0.6 V"),
            ({"Pt": "10"}, "10^16"),
            ({"ΔG": "ΔG > 0"}, "ΔG > 0"),
        ]:
            with self.subTest(plain=plain):
                self.assertEqual(kept(values, plain), [])

    def test_scale_bars_are_not_values(self):
        for bar in ("40 nm", "40nm", "40 μm", "40 Å"):
            with self.subTest(bar=bar):
                self.assertEqual(kept({"Area": bar}, bar), [])
                self.assertEqual(kept({"Area": "40"}, bar), [])

    def test_minus_signs_and_trailing_zeros_are_compared_as_numbers(self):
        self.assertEqual(kept({"Pt": "-0.20"}, "Pt −0.2"), [("Pt", "-0.20")])

    def test_nested_labels_and_lists_are_joined(self):
        self.assertEqual(
            kept({"HER": {"Pt": ["31", "45"]}}, "31 45"), [("HER, Pt", "31"), ("HER, Pt", "45")]
        )

    def test_a_value_without_a_label_is_not_kept(self):
        self.assertEqual(kept({"68.55": "68.55", "": "7.1"}, "68.55\n7.1"), [])

    def test_an_answer_that_is_not_the_expected_json_gives_no_values(self):
        for answer in ("", "no chart", '{"values": {"Pt": "31"', '["31"]', '{"values": null}'):
            with self.subTest(answer=answer):
                self.assertEqual(read_chart(answer, "31").values, [])


if __name__ == "__main__":
    unittest.main()
