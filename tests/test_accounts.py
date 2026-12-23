import unittest

from luck_or_edge.accounts import (AccountRules, _run_account, breakeven_win_rate, expectancy,
                                   position_size, simulate, trade_outcomes)


def play(rules, results, trades_per_day=1):
    """Run one account through a fixed list of trades."""
    feed = iter(results)
    return _run_account(rules, lambda: next(feed), trades_per_day, len(results) // trades_per_day)


class Formulas(unittest.TestCase):
    def test_position_size(self):
        self.assertEqual(position_size(200, 20, 2), 5)
        self.assertEqual(position_size(200, 20, 2, cost=1), 4)
        self.assertEqual(position_size(30, 20, 2), 0)
        self.assertEqual(position_size(0.3, 0.1, 1), 3)

    def test_breakeven(self):
        self.assertAlmostEqual(breakeven_win_rate(20, 20, 2), 0.5)
        self.assertAlmostEqual(breakeven_win_rate(10, 20, 2), 1 / 3)
        rate = breakeven_win_rate(20, 20, 2, cost=1.5)
        win, loss = trade_outcomes(20, 20, 2, 3, 1.5)
        self.assertAlmostEqual(expectancy(rate, win, loss), 0)

    def test_bad_input(self):
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                position_size(100, bad, 2)


class Rules(unittest.TestCase):
    def test_static_floor_does_not_move(self):
        rules = AccountRules(3000, 1000, "static")
        self.assertEqual(play(rules, [900, -900, -900])[0], "unfinished")

    def test_eod_floor_trails_day_end_only(self):
        rules = AccountRules(3000, 1000, "eod", lock_at=None)
        # Up 900 then back to 0 inside one day: the floor stays at -1000.
        self.assertEqual(play(rules, [900, -900, -900, 0], 2)[0], "unfinished")
        # Day ends at 900, so the floor becomes -100.
        self.assertEqual(play(rules, [900, 0, -1000, 0], 2), ("failed", 2))

    def test_trade_floor_trails_inside_the_day(self):
        rules = AccountRules(3000, 1000, "trade", lock_at=None)
        self.assertEqual(play(rules, [900, -1000], 2), ("failed", 1))

    def test_floor_locks_at_start(self):
        results = [2500, -1600]
        self.assertEqual(play(AccountRules(3000, 1000, "eod"), results)[0], "unfinished")
        self.assertEqual(play(AccountRules(3000, 1000, "eod", lock_at=None), results)[0], "failed")

    def test_daily_loss_ends_day_or_account(self):
        soft = AccountRules(3000, 2000, "static", daily_loss=500)
        feed = iter([-500, 100, 100])
        self.assertEqual(_run_account(soft, lambda: next(feed), 2, 2)[0], "unfinished")
        self.assertEqual(list(feed), [])  # day 1 stopped after one trade
        hard = AccountRules(3000, 2000, "static", daily_loss=500, daily_loss_fails=True)
        self.assertEqual(play(hard, [-500]), ("failed", 1))

    def test_minimum_days(self):
        self.assertEqual(play(AccountRules(1000, 1000, min_days=3), [1000, 1, 1]), ("passed", 3))


class Simulation(unittest.TestCase):
    def test_matches_gamblers_ruin(self):
        # Fair +/-200 bets, floor -2000, target 3000: exact pass chance is 2000/5000.
        rules = AccountRules(3000, 2000, "static")
        result = simulate(rules, win_rate=0.5, win=200, loss=-200,
                          max_days=5000, runs=8000, seed=1)
        self.assertEqual(result.unfinished, 0)
        self.assertAlmostEqual(result.pass_rate, 0.4, delta=0.025)

    def test_matches_gamblers_ruin_with_edge(self):
        p, q, a, b = 0.55, 0.45, 10, 15
        exact = (1 - (q / p) ** a) / (1 - (q / p) ** (a + b))
        result = simulate(AccountRules(3000, 2000, "static"), win_rate=p, win=200, loss=-200,
                          max_days=5000, runs=8000, seed=2)
        self.assertAlmostEqual(result.pass_rate, exact, delta=0.02)

    def test_seed_and_totals(self):
        rules = AccountRules(3000, 2000)
        kwargs = dict(win_rate=0.5, win=200, loss=-200, runs=500, seed=7)
        first = simulate(rules, **kwargs)
        self.assertEqual(first, simulate(rules, **kwargs))
        self.assertEqual(first.passed + first.failed + first.unfinished, 500)

    def test_trades_pool(self):
        rules = AccountRules(300, 300)
        self.assertEqual(simulate(rules, trades=[100], runs=10).passed, 10)
        self.assertEqual(simulate(rules, trades=[-100], runs=10).failed, 10)
        with self.assertRaises(ValueError):
            simulate(rules, trades=[])


if __name__ == "__main__":
    unittest.main()
