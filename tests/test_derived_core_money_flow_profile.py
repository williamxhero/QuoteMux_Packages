from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pandas as pd


WORKTREE_ROOT = Path(__file__).absolute().parents[1]
WORKSPACE_ROOT = next(
    parent
    for parent in WORKTREE_ROOT.parents
    if (parent / "QuoteMux" / "src").is_dir()
)
sys.path[:0] = [
    str(WORKSPACE_ROOT / "QuoteMux" / "src"),
]

import quotemux_packages  # noqa: E402

quotemux_packages.__path__.insert(0, str(WORKTREE_ROOT / "packages"))

from quotemux.source_packages.instance_context import current_source_instance  # noqa: E402
from quotemux_packages.derived_core import source  # noqa: E402


class FakeSettings:
    def __init__(self, instances):
        self.instances = instances
        self.requests = []

    def get_contract_source_instances(self, capability, fallback):
        self.requests.append((capability, fallback))
        return self.instances


class FakeFlowItem:
    def model_dump(self):
        return {
            "main_inflow": 100_000_000,
            "main_outflow": 40_000_000,
            "net_inflow": 60_000_000,
        }


def make_quote_mux(stock_calls):
    return SimpleNamespace(
        concepts=SimpleNamespace(
            get_members=lambda board, date: [SimpleNamespace(code="600000")]
        ),
        stocks=SimpleNamespace(
            get_money_flow_batch=lambda codes, date, view: (
                stock_calls.append((codes, date, view)) or [FakeFlowItem()]
            )
        ),
    )


def make_instance(package_id: str, instance_id: str):
    return SimpleNamespace(
        package_id=package_id,
        instance_id=instance_id,
        enabled=True,
        secret_values={"api_key": "fake-key"},
    )


class DerivedMoneyFlowProfileTests(unittest.TestCase):
    def test_disabled_tushare_skips_import_and_uses_quotemux_fallback(self):
        settings = FakeSettings(())
        stock_calls = []
        quote_mux = make_quote_mux(stock_calls)
        original_import = __import__
        imported_modules = []

        def guarded_import(name, *args, **kwargs):
            if name == "quotemux_packages.tushare.source":
                imported_modules.append(name)
                raise AssertionError("disabled Tushare module was imported")
            return original_import(name, *args, **kwargs)

        with (
            patch("quotemux.settings.QuoteMuxSettings", return_value=settings),
            patch.object(source, "_quote_mux", return_value=quote_mux),
            patch("builtins.__import__", side_effect=guarded_import),
        ):
            rows = source.get_concept_money_flow("BK100", "2026-12-01", "", "", "concept")

        self.assertEqual(stock_calls, [("600000", "2026-12-01", "main")])
        self.assertEqual(len(rows), 1)
        self.assertEqual(imported_modules, [])
        self.assertEqual(
            settings.requests,
            [("stocks.indicators.money_flow.batch", ("tushare", "akshare"))],
        )

    def test_akshare_first_skips_shortcut_and_keeps_quotemux_fallback(self):
        settings = FakeSettings((make_instance("akshare", "akshare-main"),))
        stock_calls = []
        quote_mux = make_quote_mux(stock_calls)

        with (
            patch("quotemux.settings.QuoteMuxSettings", return_value=settings),
            patch.object(source, "_quote_mux", return_value=quote_mux),
        ):
            rows = source.get_concept_money_flow("BK100", "2026-12-01", "", "", "concept")

        self.assertEqual(stock_calls, [("600000", "2026-12-01", "main")])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].inflow, 1.0)
        self.assertEqual(rows[0].outflow, 0.4)
        self.assertEqual(rows[0].net_inflow, 0.6)

    def test_selected_tushare_runs_inside_selected_instance_context(self):
        selected = make_instance("tushare", "tushare-primary")
        settings = FakeSettings((selected,))
        context_seen = []
        stock_calls = []
        quote_mux = make_quote_mux(stock_calls)
        pro = SimpleNamespace(
            moneyflow=lambda **kwargs: pd.DataFrame(
                [
                    {
                        "ts_code": "600000.SH",
                        "trade_date": "20261201",
                        "buy_lg_amount": 1,
                        "buy_elg_amount": 2,
                        "sell_lg_amount": 3,
                        "sell_elg_amount": 4,
                        "net_mf_amount": 5,
                    }
                ]
            )
        )
        tushare_source = ModuleType("quotemux_packages.tushare.source")

        def get_ts_pro():
            context_seen.append(current_source_instance())
            return pro

        def call_tushare_api(api_name, function, **kwargs):
            self.assertEqual(api_name, "moneyflow")
            context_seen.append(current_source_instance())
            return function(**kwargs)

        tushare_source.get_ts_pro = get_ts_pro
        tushare_source.call_tushare_api = call_tushare_api

        with (
            patch("quotemux.settings.QuoteMuxSettings", return_value=settings),
            patch.object(source, "_quote_mux", return_value=quote_mux),
            patch(
                "quotemux.infra.common.stock_code_to_ts",
                side_effect=lambda code: "600000.SH",
            ),
            patch.dict(
                sys.modules,
                {"quotemux_packages.tushare.source": tushare_source},
            ),
        ):
            rows = source.get_concept_money_flow("BK100", "2026-12-01", "", "", "concept")

        self.assertEqual(context_seen, [selected, selected])
        self.assertEqual(stock_calls, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].inflow, 0.0003)
        self.assertEqual(rows[0].outflow, 0.0007)
        self.assertEqual(rows[0].net_inflow, 0.0005)


if __name__ == "__main__":
    unittest.main()
