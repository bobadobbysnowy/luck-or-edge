import math
import unittest

import numpy as np

from luck_or_edge.bootstrap import stationary_indices
from luck_or_edge.resample import max_drawdown, mean_test, outlook
from luck_or_edge.sharpe import (Moments, best_by_luck, deflated_sharpe, luck_factor, moments,
                                 probabilistic_sharpe, trades_needed)
from luck_or_edge.versions import backtest_overfitting, reality_check, sharpes, walk_forward


class DeflatedSharpe(unittest.TestCase):
    # Worked example in Bailey and Lopez de Prado (2014): annualized Sharpe 2.5 over
    # five years of daily data, skew -3, kurtosis 10, annualized variance across trials 1/2.
    example = Moments(1250, 2.5 / math.sqrt(250), -3, 10)

    def test_published_example(self):
        self.assertAlmostEqual(deflated_sharpe(self.example, 100, 0.5 / 250), 0.9004, places=4)
        self.assertAlmostEqual(deflated_sharpe(self.example, 46, 0.5 / 250), 0.9505, places=4)
        self.assertAlmostEqual(best_by_luck(100, 1250, 0.5 / 250), 0.1132, places=4)

    def test_one_trial_is_the_plain_version(self):
        self.assertEqual(luck_factor(1), 0)
        self.assertEqual(deflated_sharpe(self.example, 1), probabilistic_sharpe(self.example))

    def test_luck_factor_matches_simulation(self):
        rng = np.random.default_rng(1)
        for trials in (5, 50, 500):
            simulated = rng.normal(size=(20000, trials)).max(axis=1).mean()
            self.assertAlmostEqual(luck_factor(trials), simulated, delta=0.05)

    def test_trades_needed_reaches_the_bar(self):
        for trials in (1, 20, 300):
            m = Moments(100, 0.12, -0.5, 4)
            needed = trades_needed(m, trials)
            self.assertGreaterEqual(deflated_sharpe(m._replace(n=needed), trials), 0.95)
            self.assertLess(deflated_sharpe(m._replace(n=needed - 1), trials), 0.95)
        self.assertIsNone(trades_needed(Moments(100, -0.1, 0, 3)))

    def test_moments(self):
        m = moments([1, 2, 3, 4, 10])
        self.assertAlmostEqual(m.sharpe, 4 / math.sqrt(12.5))
        self.assertAlmostEqual(m.skew, 36 / 10 ** 1.5)
        self.assertAlmostEqual(m.kurtosis, 278.8 / 100)
        for bad in ([5, 5, 5, 5], [0.1] * 30, [1, 2], [1, 2, float("nan")]):
            with self.assertRaises(ValueError):
                moments(bad)


class Bootstrap(unittest.TestCase):
    def draw(self, **kwargs):
        return np.concatenate(list(stationary_indices(rng=np.random.default_rng(0), **kwargs)))

    def test_shape_and_range(self):
        index = self.draw(n=50, samples=300, block=5)
        self.assertEqual(index.shape, (300, 50))
        self.assertEqual((index.min(), index.max()), (0, 49))

    def test_block_length(self):
        index = self.draw(n=1000, samples=200, block=8)
        follows = (np.diff(index, axis=1) % 1000 == 1).mean()
        self.assertAlmostEqual(follows, 1 - 1 / 8, delta=0.005)

    def test_streaks_widen_the_range(self):
        rng = np.random.default_rng(3)
        x = np.zeros(1000)
        for i in range(1, 1000):
            x[i] = 0.7 * x[i - 1] + rng.normal()
        single, blocks = mean_test(x, block=1, seed=1), mean_test(x, block=25, seed=1)
        self.assertGreater(blocks.high - blocks.low, 1.6 * (single.high - single.low))

    def test_range_matches_theory_without_streaks(self):
        x = np.random.default_rng(4).normal(0.1, 1, 800)
        t = mean_test(x, block=1, samples=20000, seed=1)
        self.assertAlmostEqual(t.high - t.low, 2 * 1.96 * x.std() / math.sqrt(800), delta=0.005)


class Drawdown(unittest.TestCase):
    def test_by_hand(self):
        self.assertEqual(max_drawdown([5, -3, -4, 10, -2]), 7)
        self.assertEqual(max_drawdown([-5, -5, 20]), 10)
        self.assertEqual(max_drawdown([1, 2, 3]), 0)
        self.assertEqual(max_drawdown([[1, -1], [-2, 1]]).tolist(), [1, 2])

    def test_outlook(self):
        future = outlook(np.random.default_rng(0).normal(0, 1, 300), samples=500, seed=0)
        self.assertEqual(future.drawdowns.shape, (500,))
        self.assertEqual(future.steps[-1], 300)
        self.assertTrue((np.diff(future.bands, axis=0) >= 0).all())


class Versions(unittest.TestCase):
    def test_sharpes(self):
        x = np.random.default_rng(0).normal(0.1, 2, (200, 3))
        x[:, 2] = 0.1
        expected = x[:, :2].mean(axis=0) / x[:, :2].std(axis=0, ddof=1)
        np.testing.assert_allclose(sharpes(x)[:2], expected)
        self.assertEqual(sharpes(x)[2], 0)

    def test_noise_is_a_coin_flip(self):
        rng = np.random.default_rng(1)
        found = [backtest_overfitting(rng.normal(size=(200, 20)), blocks=8).probability for _ in range(150)]
        self.assertAlmostEqual(np.mean(found), 0.5, delta=0.06)

    def test_real_winner_is_not_overfit(self):
        x = np.random.default_rng(2).normal(size=(640, 20))
        x[:, 7] += 0.4
        self.assertLess(backtest_overfitting(x).probability, 0.01)
        self.assertLess(reality_check(x, samples=500, seed=0), 0.01)

    def test_overfitting_matches_a_slow_version(self):
        from itertools import combinations
        x = np.random.default_rng(5).normal(size=(43, 6))
        fast = backtest_overfitting(x, blocks=4)
        self.assertEqual(fast.dropped_rows, 3)
        pieces, low = np.split(x[3:], 4), 0
        picks = list(combinations(range(4), 2))
        for pick in picks:
            seen = np.concatenate([pieces[i] for i in pick])
            unseen = np.concatenate([pieces[i] for i in range(4) if i not in pick])
            later = unseen.mean(axis=0) / unseen.std(axis=0, ddof=1)
            best = (seen.mean(axis=0) / seen.std(axis=0, ddof=1)).argmax()
            rank = (later <= later[best]).sum()
            low += math.log(rank / 7 / (1 - rank / 7)) <= 0
        self.assertAlmostEqual(fast.probability, low / len(picks))

    def test_reality_check_ignores_copies(self):
        # Fifty copies of one version are one try, not fifty.
        x = np.random.default_rng(6).normal(0.08, 1, (400, 1))
        one = reality_check(x, samples=3000, seed=0)
        self.assertEqual(one, reality_check(np.repeat(x, 50, axis=1), samples=3000, seed=0))

    def test_reality_check_with_rare_big_losses(self):
        # Measuring the spread once, instead of in every resample, passes about 40% of these.
        rng = np.random.default_rng(8)
        passed = 0
        for i in range(60):
            losses = rng.random((250, 50)) < 0.1
            x = np.where(losses, -9.0, 1.0) + rng.normal(0, 0.3, (250, 50))
            passed += reality_check(x, samples=300, seed=i) < 0.05
        self.assertLessEqual(passed, 9)

    def test_walk_forward_cannot_see_the_future(self):
        rng = np.random.default_rng(7)
        x = rng.normal(0, 0.1, (120, 2))
        x[:60, 0] += 1   # good early, bad later
        x[60:, 0] -= 1
        x[60:, 1] += 5   # best overall, but only from row 60
        result = walk_forward(x, steps=3, rolling=True)
        self.assertEqual(result.picks, [0, 0, 1])
        np.testing.assert_array_equal(result.results, np.concatenate([x[30:60, 0], x[60:90, 0], x[90:, 1]]))

    def test_errors(self):
        with self.assertRaises(ValueError):
            backtest_overfitting(np.zeros((100, 1)))
        with self.assertRaises(ValueError):
            backtest_overfitting(np.random.default_rng(0).normal(size=(20, 3)))
        with self.assertRaises(ValueError):
            walk_forward(np.zeros((5, 2)))


if __name__ == "__main__":
    unittest.main()
