"""Regression tests for realized backtest P&L, without loading model weights."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_trading(package_root):
    # Run the real trading code without importing the heavyweight model package.
    package = ModuleType("_backtest_fixture")
    package.__path__ = [str(package_root)]
    model = ModuleType("_backtest_fixture.model")
    model.KronosPredictor = object
    name = "_backtest_fixture.trading"
    spec = spec_from_file_location(
        name, package_root / "trading" / "__init__.py",
        submodule_search_locations=[str(package_root / "trading")],
    )
    trading = module_from_spec(spec)
    with patch.dict(sys.modules, {package.__name__: package, model.__name__: model, name: trading}):
        spec.loader.exec_module(trading)
        return trading, sys.modules[f"{name}.backtest"]


class BacktestCommissionTests(unittest.TestCase):
    def test_both_exit_paths_include_entry_commission_in_realized_pnl(self):
        for package_root in (ROOT, ROOT / "algogpt"):
            trading, backtest = load_trading(package_root)
            for final_close in (False, True):
                with self.subTest(implementation=package_root.name, final_close=final_close):
                    index = pd.date_range("2026-01-02 09:15", periods=4, freq="15min")
                    exit_price = 100.15
                    prices = [100., 100., 101. if final_close else exit_price,
                              exit_price if final_close else 102.]
                    bars = pd.DataFrame(
                        {column: prices for column in ("open", "high", "low", "close")},
                        index=index,
                    ).assign(volume=100, amount=10000)
                    timestamps = pd.Series(index)
                    predictor = SimpleNamespace(predict=lambda **_: None, is_kronos_loaded=False)
                    config = trading.BacktestConfig(
                        initial_capital=1050., max_position_pct=1., commission=0.001,
                        slippage=0., lookback=1, pred_len=1,
                    )
                    signals = [
                        trading.TradeSignal(direction, 0., 1., 0, 0)
                        for direction in (1, 0 if final_close else -1)
                    ]
                    with patch.object(backtest.SignalGenerator, "generate", side_effect=signals):
                        result = trading.run_backtest(predictor, bars, timestamps, config, verbose=False)

                    self.assertEqual(["BUY", "SELL"], result.trades.action.tolist())
                    buy, sell = (result.trades.iloc[i] for i in (0, 1))
                    self.assertEqual(10, buy.shares)
                    self.assertAlmostEqual(1001., buy.cost)
                    self.assertAlmostEqual(1000.4985, sell.proceeds)
                    self.assertAlmostEqual(-0.5015, sell.pnl)
                    self.assertAlmostEqual(sell.pnl, result.equity_curve.iloc[-1] - config.initial_capital)
                    self.assertEqual(index[-1 if final_close else 2], sell.timestamp)
                    self.assertEqual("final_close" if final_close else None, sell.get("reason"))
                    self.assertEqual(1, result.metrics["num_trades"])
                    self.assertEqual(0., result.metrics["win_rate"])
                    self.assertEqual(0., result.metrics["profit_factor"])
