"""Tests for the methods added in 0.2.0."""

import contextlib
import io
import os
import unittest
from math import comb

import numpy as np

from luck_or_edge import (adjust_p_values, check_trades, check_versions, haircut_sharpe,
                          haircut_sharpes, mean_test, optimal_block, purged_cv, purged_splits,
                          reality_check, romano_wolf, spa_and_stepdown, spa_test)
from luck_or_edge.cli import main
from luck_or_edge.files import read_versions

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def lcg_series(n, phi, seed=12345):
    """AR(1) series built from a linear congruential generator, so it does not
    depend on NumPy's random streams. Each shock is a sum of 12 uniforms minus 6."""
    state, out, last = seed, [], 0.0
    for _ in range(n):
        total = 0.0
        for _ in range(12):
            state = (1103515245 * state + 12345) % 2 ** 31
            total += state / 2 ** 31
        last = phi * last + (total - 6.0)
        out.append(last)
    return np.array(out)


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class BlockLength(unittest.TestCase):
    def test_matches_reference_code(self):
        # Values from arch 9.0.0, optimal_block_length(x)["stationary"], which follows
        # Patton's reference code for Politis and White (2004) with the 2009 correction.
        self.assertAlmostEqual(optimal_block(lcg_series(800, 0.4)), 6.729575242566656, places=10)
        self.assertAlmostEqual(optimal_block(lcg_series(2000, 0.6)), 19.29207783256412, places=10)

    def test_matches_theory_for_ar1(self):
        # For AR(1) the optimal length is (2 phi / (1 - phi^2))^(2/3) * n^(1/3).
        n, phi = 20000, 0.5
        theory = (2 * phi / (1 - phi ** 2)) ** (2 / 3) * n ** (1 / 3)
        self.assertLess(abs(optimal_block(lcg_series(n, phi)) / theory - 1), 0.25)

    def test_no_streaks_gives_short_blocks(self):
        rng = np.random.default_rng(3)
        self.assertLess(np.mean([optimal_block(rng.normal(size=2000)) for _ in range(5)]), 3)
        self.assertEqual(optimal_block(np.ones(50)), 1.0)

    def test_auto_in_the_tests(self):
        x = lcg_series(400, 0.3) + 0.2
        auto = mean_test(x, samples=500, block="auto", seed=1)
        fixed = mean_test(x, samples=500, block=optimal_block(x), seed=1)
        self.assertEqual(auto.p_value, fixed.p_value)
        with self.assertRaises(ValueError):
            mean_test(x, block="long")
        with self.assertRaises(ValueError):
            optimal_block([1.0, 2.0, 3.0])


class SuperiorAbility(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.real = rng.normal(0.1, 1, (500, 1))
        self.bad = rng.normal(-0.5, 1, (500, 49))

    def test_upper_is_the_reality_check(self):
        x = np.hstack([self.real, self.bad + 0.5])
        spa = spa_test(x, samples=999, seed=2)
        self.assertEqual(spa.upper, reality_check(x, samples=999, seed=2))
        self.assertLessEqual(spa.lower, spa.consistent)
        self.assertLessEqual(spa.consistent, spa.upper)

    def test_bad_versions_do_not_hide_a_good_one(self):
        alone = spa_test(self.real, samples=999, seed=2)
        crowd = spa_test(np.hstack([self.real, self.bad]), samples=999, seed=2)
        self.assertEqual(crowd.consistent, alone.consistent)
        self.assertEqual(crowd.best, 0)
        # The Reality Check treats every bad version as a possible zero, so it loses power.
        self.assertGreater(crowd.upper, 5 * crowd.consistent)

    def test_benchmark(self):
        rng = np.random.default_rng(8)
        x, base = rng.normal(0.05, 1, (300, 4)), rng.normal(0, 1, 300)
        self.assertEqual(spa_test(x, benchmark=base, samples=499, seed=1),
                         spa_test(x - base[:, None], samples=499, seed=1))
        with self.assertRaises(ValueError):
            spa_test(x, benchmark=base[:10])

    def test_noise_and_edge(self):
        rng = np.random.default_rng(9)
        noise = rng.normal(size=(400, 20))
        self.assertGreater(spa_test(noise, samples=999, seed=1).consistent, 0.05)
        noise[:, 7] += 0.3
        result = spa_test(noise, samples=999, seed=1)
        self.assertLess(result.consistent, 0.01)
        self.assertEqual(result.best, 7)


class Stepdown(unittest.TestCase):
    def test_first_step_is_the_reality_check(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(300, 15))
        x[:, 2] += 0.1
        rw = romano_wolf(x, samples=999, seed=4)
        self.assertEqual(rw.p_values.min(), reality_check(x, samples=999, seed=4))

    def test_finds_which_versions_are_real(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(500, 20))
        x[:, [3, 9, 14]] += [0.35, 0.3, 0.25]
        rw = romano_wolf(x, samples=999, seed=1)
        self.assertEqual(rw.real, [3, 9, 14])
        order = np.argsort(-rw.t_stats)
        self.assertTrue(np.all(np.diff(rw.p_values[order]) >= 0))

    def test_noise_finds_nothing(self):
        rng = np.random.default_rng(13)
        self.assertEqual(romano_wolf(rng.normal(size=(300, 30)), samples=999, seed=1).real, [])

    def test_shared_redraws_match_separate_calls(self):
        rng = np.random.default_rng(14)
        x = rng.normal(0.02, 1, (250, 10))
        spa, rw = spa_and_stepdown(x, samples=499, seed=3)
        self.assertEqual(spa, spa_test(x, samples=499, seed=3))
        np.testing.assert_array_equal(rw.p_values, romano_wolf(x, samples=499, seed=3).p_values)
        with self.assertRaises(ValueError):
            romano_wolf(x, alpha=1.5)


class PValueAdjustment(unittest.TestCase):
    # Worked example in Harvey and Liu (2015), Backtesting, section on Holm and BHY.
    published = [0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06]

    def test_published_example(self):
        np.testing.assert_allclose(adjust_p_values(self.published, "bonferroni"),
                                   [0.03, 0.054, 0.0768, 0.081, 0.27, 0.36])
        np.testing.assert_allclose(adjust_p_values(self.published, "holm"),
                                   [0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09])
        bhy = adjust_p_values(self.published, "bhy")
        # c(6) = 2.45, and BHY finds the first four at 5%, as in the paper.
        np.testing.assert_allclose(bhy[:4], 0.0135 * 6 * 2.45 / 4)
        self.assertEqual(int(np.sum(bhy <= 0.05)), 4)
        self.assertEqual(int(np.sum(adjust_p_values(self.published, "holm") <= 0.05)), 2)

    def test_by_hand(self):
        p = [0.04, 0.01, 0.03]
        np.testing.assert_allclose(adjust_p_values(p, "bh"), [0.04, 0.03, 0.04])
        np.testing.assert_allclose(adjust_p_values(p, "sidak"), [1 - 0.96 ** 3, 1 - 0.99 ** 3, 1 - 0.97 ** 3])
        np.testing.assert_allclose(adjust_p_values([0.5, 0.9], "bonferroni"), [1.0, 1.0])
        for bad in ([], [1.2], [0.1, float("nan")]):
            with self.assertRaises(ValueError):
                adjust_p_values(bad)
        with self.assertRaises(ValueError):
            adjust_p_values([0.1], "fdr")


class Haircut(unittest.TestCase):
    def test_published_example(self):
        # Harvey and Liu (2015): annual Sharpe ratio 0.75 over 20 years, 200 tests.
        # The paper gives p = 0.0008, p = 0.15 after the correction and 0.32 after the haircut.
        cut = haircut_sharpe(0.75, 20, 200, "sidak")
        self.assertAlmostEqual(cut.p_value, 0.0008, places=4)
        self.assertAlmostEqual(cut.adjusted_p, 0.15, places=2)
        self.assertAlmostEqual(cut.adjusted, 0.32, places=2)
        self.assertAlmostEqual(haircut_sharpe(0.75, 20, 200).adjusted_p, 200 * cut.p_value)

    def test_shape(self):
        self.assertEqual(haircut_sharpe(0.2, 250, 1).adjusted, 0.2)
        cuts = [haircut_sharpe(0.2, 250, m).adjusted for m in (1, 10, 100, 1000)]
        self.assertTrue(all(a > b for a, b in zip(cuts, cuts[1:])))
        self.assertEqual(haircut_sharpe(0.01, 100, 50).adjusted, 0.0)
        self.assertEqual(haircut_sharpe(8.0, 400, 10).adjusted, 8.0)  # p-value below float range
        self.assertLess(haircut_sharpe(-0.3, 100, 5).adjusted, 0)

    def test_every_version_known(self):
        cuts = haircut_sharpes([0.3, 0.1, -0.05, 0.2], 200, "holm")
        self.assertEqual([c.sharpe for c in cuts], [0.3, 0.1, -0.05, 0.2])
        for cut in cuts:
            self.assertLessEqual(abs(cut.adjusted), abs(cut.sharpe) + 1e-12)
            self.assertGreaterEqual(cut.adjusted_p, cut.p_value)
        self.assertGreater(cuts[0].adjusted, cuts[3].adjusted)
        with self.assertRaises(ValueError):
            haircut_sharpe(0.2, 100, 10, "holm")


class PurgedCV(unittest.TestCase):
    def test_counts_and_coverage(self):
        rng = np.random.default_rng(20)
        x = rng.normal(size=(120, 4))
        for groups, test_groups in [(6, 2), (8, 3), (5, 1)]:
            result = purged_cv(x, groups=groups, test_groups=test_groups)
            self.assertEqual(len(result.picks), comb(groups, test_groups))
            self.assertEqual(result.paths.shape, (comb(groups - 1, test_groups - 1), 120))
        # With one version every path is that version.
        one = purged_cv(x[:, :1])
        np.testing.assert_array_equal(one.paths, np.tile(x[:, 0], (5, 1)))

    def test_every_row_comes_from_a_split_that_did_not_train_on_it(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(90, 6))
        splits = list(purged_splits(90, groups=6, test_groups=2, horizon=3, embargo=2))
        edges = np.linspace(0, 90, 7).astype(int)
        for train, held in splits:
            banned = np.zeros(90, dtype=bool)
            for g in held:
                banned[max(0, edges[g] - 3):min(90, edges[g + 1] + 3 + 2)] = True
            np.testing.assert_array_equal(np.sort(train), np.flatnonzero(~banned))
        # With nothing purged, training rows are exactly the rows not held out.
        train, held = next(purged_splits(90, groups=6, test_groups=2))
        self.assertEqual(train.size, 60)
        result = purged_cv(x, horizon=3, embargo=2)
        self.assertEqual(result.fewest_training_rows, min(t.size for t, _ in splits))

    def test_noise_and_edge(self):
        rng = np.random.default_rng(22)
        noise = rng.normal(size=(1200, 30))
        self.assertLess(abs(purged_cv(noise).median_sharpe), 0.08)
        noise[:, 11] += 0.3
        result = purged_cv(noise)
        self.assertEqual(set(result.picks), {11})
        self.assertEqual(result.losing_paths, 0.0)
        self.assertGreater(result.path_sharpes.min(), 0.15)

    def test_errors(self):
        x = np.zeros((40, 3))
        for options in [dict(test_groups=6), dict(test_groups=0), dict(horizon=-1), dict(groups=30)]:
            with self.assertRaises(ValueError):
                purged_cv(x, **options)
        with self.assertRaises(ValueError):
            purged_cv(np.random.default_rng(0).normal(size=(40, 3)), groups=4, test_groups=3, horizon=20)


class Reports(unittest.TestCase):
    def test_compare_names_the_real_versions(self):
        rng = np.random.default_rng(30)
        x = rng.normal(size=(500, 12))
        x[:, 4] += 0.35
        names = [f"v{i}" for i in range(12)]
        report = check_versions(names, x, samples=999)
        self.assertEqual(report.numbers["Versions that beat luck (Romano-Wolf, 5%)"], "v4")
        self.assertIn("1 version passes: v4", report.checks[1].detail)
        self.assertLess(float(report.numbers["SPA p-value (Hansen)"]), 0.01)
        self.assertGreater(report.numbers["Purged cross-validation, median path Sharpe"], 0.2)

    def test_compare_example_finds_nothing(self):
        names, table, _ = read_versions(os.path.join(EXAMPLES, "versions.csv"))
        report = check_versions(names, table, samples=999)
        self.assertEqual(report.numbers["Versions that beat luck (Romano-Wolf, 5%)"], "none")

    def test_mixed_example_names_the_two_real_versions(self):
        names, table, _ = read_versions(os.path.join(EXAMPLES, "mixed.csv"))
        report = check_versions(names, table, samples=999)
        self.assertEqual(report.numbers["Versions that beat luck (Romano-Wolf, 5%)"], "v18, v7")

    def test_check_shows_the_haircut(self):
        x = np.random.default_rng(31).normal(0.15, 1, 300)
        report = check_trades(x, tried=50, samples=500)
        cut = report.numbers["Sharpe ratio after a haircut for 50 tries"]
        self.assertAlmostEqual(cut, haircut_sharpe(float(x.mean() / x.std(ddof=1)), 300, 50).adjusted)
        self.assertLess(cut, report.numbers["Sharpe ratio per trade"])
        auto = check_trades(x, tried=50, samples=500, block="auto")
        self.assertEqual(auto.numbers["Average bootstrap block, in trades"], optimal_block(x))

    def test_command_line(self):
        code, out, _ = run("haircut", "--sharpe", "0.75", "--periods", "20", "--tries", "200",
                           "--method", "sidak")
        self.assertEqual(code, 0)
        self.assertIn("0.324", out)
        code, out, _ = run("haircut", "--file", os.path.join(EXAMPLES, "versions.csv"))
        self.assertEqual(code, 0)
        self.assertIn("bhy, 40 tests", out)
        self.assertEqual(run("haircut", "--sharpe", "0.5")[0], 2)
        code, out, _ = run("check", os.path.join(EXAMPLES, "edge.csv"), "--tried", "5",
                           "--block", "auto", "--samples", "500")
        self.assertEqual(code, 0)
        self.assertIn("Average bootstrap block", out)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["check", os.path.join(EXAMPLES, "edge.csv"), "--tried", "5", "--block", "long"])
        code, out, _ = run("compare", os.path.join(EXAMPLES, "versions.csv"), "--samples", "500",
                           "--horizon", "2", "--embargo", "1")
        self.assertEqual(code, 0)
        self.assertIn("SPA p-value (Hansen)", out)


if __name__ == "__main__":
    unittest.main()
