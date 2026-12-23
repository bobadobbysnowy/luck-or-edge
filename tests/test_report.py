import contextlib
import io
import json
import os
import re
import tempfile
import unittest

import numpy as np

from luck_or_edge import check_trades, check_versions, to_html
from luck_or_edge.cli import main
from luck_or_edge.files import read_trades, read_versions
from luck_or_edge.page import _label, _ticks
from luck_or_edge.report import HOLDS, LUCK, NO_EDGE, WARN

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def example(name):
    return os.path.join(EXAMPLES, name)


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class Verdicts(unittest.TestCase):
    def test_same_trades_different_number_of_tries(self):
        lucky = read_trades(example("lucky.csv"))
        self.assertEqual(check_trades(lucky, tried=1).verdict, HOLDS)
        self.assertEqual(check_trades(lucky, tried=200).verdict, LUCK)

    def test_edge_and_loser(self):
        edge = read_trades(example("edge.csv"))
        self.assertEqual(check_trades(edge, tried=20).verdict, HOLDS)
        self.assertEqual(check_trades([-t for t in edge], tried=1).verdict, NO_EDGE)

    def test_one_big_trade_is_a_warning(self):
        trades = np.random.default_rng(0).normal(0, 1, 100)
        trades += -0.05 - trades.mean()
        trades[50] = 60
        statuses = {c.name: c.status for c in check_trades(trades, tried=1).checks}
        self.assertEqual(statuses["Not carried by a few trades"], WARN)

    def test_versions(self):
        names, table, ignored = read_versions(example("versions.csv"))
        self.assertEqual((len(names), table.shape, ignored), (40, (500, 40), ["date"]))
        self.assertEqual(check_versions(names, table, samples=500).verdict, LUCK)
        table = table.copy()
        table[:, 3] += 40
        report = check_versions(names, table, samples=500)
        self.assertEqual((report.verdict, report.numbers["Best version"]), (HOLDS, "v4"))

    def test_all_winners(self):
        report = check_trades(np.linspace(1, 2, 50), tried=1)
        self.assertEqual(report.numbers["Profit factor"], "no losses")
        to_html(report)

    def test_too_few(self):
        with self.assertRaises(ValueError):
            check_trades([1, -1] * 5, tried=1)


class Page(unittest.TestCase):
    def test_escapes_and_stands_alone(self):
        page = to_html(check_trades(read_trades(example("lucky.csv")), tried=5, title="<b>x</b>", samples=300))
        self.assertNotIn("<b>x</b>", page)
        self.assertIsNone(re.search(r'(?:src|href)=|https?://|url\(', page))
        self.assertNotIn("nan", page.lower().replace("finance", "").replace("financial", ""))

    def test_ticks(self):
        self.assertEqual(_ticks(0, 250), [0, 50, 100, 150, 200, 250])
        self.assertEqual([_label(t, _ticks(-1, 1)) for t in _ticks(-1, 1)], ["-1.0", "-0.5", "0.0", "0.5", "1.0"])


class CommandLine(unittest.TestCase):
    def test_check_with_html_and_json(self):
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, "report.html")
            code, out, _ = run("check", example("lucky.csv"), "--tried", "200", "--json", "--html", target)
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["verdict"], LUCK)
            self.assertTrue(os.path.getsize(target) > 5000)

    def test_cost_comes_off_every_trade(self):
        first = json.loads(run("check", example("edge.csv"), "--tried", "1", "--json")[1])
        second = json.loads(run("check", example("edge.csv"), "--tried", "1", "--json", "--cost", "5")[1])
        self.assertAlmostEqual(first["numbers"]["Average trade"] - second["numbers"]["Average trade"], 5)

    def test_same_input_same_answer(self):
        args = ("compare", example("versions.csv"), "--samples", "500", "--json")
        code, out, _ = run(*args)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["verdict"], LUCK)
        self.assertEqual(out, run(*args)[1])

    def test_account_tools(self):
        self.assertIn("Contracts:         5", run("size", "--risk", "200", "--stop", "20")[1])
        self.assertIn("33.3%", run("breakeven", "--stop", "20", "--target", "40")[1])
        code, out, _ = run("odds", "--trades", example("edge.csv"), "--profit-target", "3000",
                           "--max-loss", "2000", "--runs", "200")
        self.assertEqual(code, 0)
        self.assertIn("Passed:", out)

    def test_tried_is_required(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            main(["check", example("edge.csv")])

    def test_readable_errors(self):
        self.assertIn("no column named 'x'", run("check", example("edge.csv"), "--tried", "1", "--column", "x")[2])
        self.assertEqual(run("check", "missing.csv", "--tried", "1")[0], 2)
        self.assertEqual(run("check", example("edge.csv"), "--tried", "0")[0], 2)


class Files(unittest.TestCase):
    def write(self, text):
        handle = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8")
        self.addCleanup(os.unlink, handle.name)
        with handle:
            handle.write(text)
        return handle.name

    def test_money_formats(self):
        path = self.write('date,pnl\n1,"$1,200.50"\n2,($80)\n3,\n4,-5\n')
        self.assertEqual(read_trades(path), [1200.5, -80.0, -5.0])

    def test_gap_in_versions_is_an_error(self):
        path = self.write("day,a,b\nmon,1,2\ntue,,3\n")
        with self.assertRaisesRegex(ValueError, "Use 0 for a period with no trades"):
            read_versions(path)


if __name__ == "__main__":
    unittest.main()
