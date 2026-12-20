"""Regression checks on the paper's plotted estimates."""

import json
import unittest

from analysis.figures import export, plot


class TestMainFigures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {n: plot.load_table(plot.DEFAULT_INPUT / f"figure_{n}.csv") for n in (3, 4, 5, 6)}

    def cell(self, number, **query):
        (row,) = plot.select(self.data[number], **query)
        return row

    def test_source_integrity(self):
        saved = json.loads((plot.DEFAULT_INPUT / "provenance.json").read_text())
        self.assertEqual([len(rows) for rows in self.data.values()], [224, 60, 36, 6])
        for key in self.data:
            filename = f"figure_{key}.csv"
            self.assertEqual(export.digest(plot.DEFAULT_INPUT / filename), saved["output_sha256"][filename])

    def test_format(self):
        r = self.cell(3, task="synthetic", row_group="question", layer=40)
        self.assertEqual((r["n"], r["estimate_pp"]), (100, 41))
        r = self.cell(3, task="synthetic", tau=128, layer=64)
        self.assertEqual((r["n"], r["applied"]), (50, 19))
        self.assertEqual(self.cell(3, task="tallyqa", tau=128, layer=64)["n"], 100)

    def test_descriptions(self):
        for task, access, partial in [
            ("single_turn", "allowed", 36),
            ("follow_up", "allowed", 54),
            ("gqa", "blocked", 14),
        ]:
            row = self.cell(4, task=task, access=access, description="partial", tau=0)
            self.assertEqual((row["n"], row["estimate_pp"]), (50, partial))

    def test_histories(self):
        for history, effect in [("label_only", 36), ("attribute_stating", -1), ("shape_only", 54)]:
            row = self.cell(5, history=history, access="blocked", tau=0)
            self.assertEqual((row["n"], row["estimate_pp"]), (100, effect))

    def test_distinct_common_sets(self):
        for treatment, n, effect in [
            ("knockout", 85, 20),
            ("lower_count", 79, 63.3),
            ("higher_count", 79, 43),
        ]:
            for stage, value in [("before", effect), ("after", 0)]:
                row = self.cell(6, intervention=treatment, stage=stage)
                self.assertEqual((row["n"], row["estimate_pp"]), (n, value))

    def test_estimator_pairs_by_id_and_preserves_sign(self):
        self.assertEqual(export.paired_loss({"b": 0, "a": 1}, {"a": 0, "b": 1}, ["a", "b"]), (0, -100, 100))

    def test_duplicate_measurements(self):
        with self.assertRaises(ValueError):
            export.unique([{"id": "a"}, {"id": "a"}], "id")

    def test_render_all(self):
        for number, expected_axes in zip(range(3, 7), (4, 3, 1, 2)):
            figure = plot.FIGURES[number](self.data[number])
            try:
                self.assertEqual(len(figure.axes), expected_axes)
                figure.canvas.draw()
            finally:
                plot.plt.close(figure)
