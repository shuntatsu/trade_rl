from __future__ import annotations

import ast
from pathlib import Path

import trade_rl.simulation as simulation

ROOT = Path(__file__).resolve().parents[2]
SIMULATION = ROOT / "trade_rl" / "simulation"

EXPECTED_ROOT_FILES = {
    "__init__.py",
    "accounting.py",
    "bar_path.py",
    "capacity_reference.py",
    "execution.py",
    "liquidity.py",
    "margin.py",
    "native_transition.py",
    "quantities.py",
    "terminal_residual.py",
    "training_identity.py",
    "depth.py",
    "depth_calibration.py",
}

EXPECTED_PACKAGE_FILES = {
    "orders": {"__init__.py", "model.py", "admission.py", "reconciliation.py"},
    "product_accounts": {
        "__init__.py",
        "_values.py",
        "futures.py",
        "collateral.py",
        "collateral_conversion.py",
        "collateral_exposure.py",
        "collateral_event.py",
        "collateral_tape.py",
        "isolated.py",
        "isolated_event.py",
        "credit.py",
        "credit_margin.py",
        "credit_borrowing.py",
        "credit_reservation.py",
        "credit_liquidation.py",
        "credit_clearing.py",
        "credit_event.py",
        "binance_interest.py",
        "credit_tape.py",
        "reservation.py",
        "liquidation.py",
        "liquidation_clearing.py",
        "clearing_capital.py",
        "hyperliquid.py",
        "hyperliquid_documented.py",
        "event.py",
        "event_tape.py",
    },
    "stateful": {
        "__init__.py",
        "runtime.py",
        "execution.py",
        "bar_lifecycle.py",
        "order_transitions.py",
        "symbol_fills.py",
        "portfolio_session.py",
        "hyperliquid_session.py",
        "hyperliquid_collateral_session.py",
        "hyperliquid_partition_episode.py",
        "hyperliquid_partition_clearing.py",
        "clearing_batch.py",
        "clearing_product_clock.py",
        "multi_collateral_session.py",
        "multi_collateral_allocation.py",
        "multi_collateral_episode.py",
        "credit_session.py",
        "credit_risk.py",
    },
    "targets": {"__init__.py", "execution.py"},
    "diagnostics": {
        "__init__.py",
        "execution_stress.py",
        "fill_cash.py",
        "funding.py",
        "runtime_performance.py",
        "runtime_performance_io.py",
    },
    "objectives": {"__init__.py", "binding.py", "clock.py", "contract.py"},
}

RETIRED_FLAT_FILES = {
    "orders.py",
    "order_admission.py",
    "order_reconciliation.py",
    "stateful_runtime.py",
    "stateful_execution.py",
    "stateful_bar_lifecycle.py",
    "stateful_order_transitions.py",
    "stateful_symbol_fills.py",
    "target_execution.py",
    "target_exposure_controller.py",
    "execution_stress.py",
    "funding_evidence.py",
    "runtime_performance.py",
    "runtime_performance_io.py",
}

RETIRED_MODULES = {
    "trade_rl.simulation.orders",
    "trade_rl.simulation.order_admission",
    "trade_rl.simulation.order_reconciliation",
    "trade_rl.simulation.stateful_runtime",
    "trade_rl.simulation.stateful_execution",
    "trade_rl.simulation.stateful_bar_lifecycle",
    "trade_rl.simulation.stateful_order_transitions",
    "trade_rl.simulation.stateful_symbol_fills",
    "trade_rl.simulation.target_execution",
    "trade_rl.simulation.target_exposure_controller",
    "trade_rl.simulation.execution_stress",
    "trade_rl.simulation.funding_evidence",
    "trade_rl.simulation.runtime_performance",
    "trade_rl.simulation.runtime_performance_io",
}

EXPECTED_PUBLIC = {
    "BookState",
    "EconomicTerminationReason",
    "ExecutionCostConfig",
    "ExecutionEnvironmentStress",
    "ExecutionResult",
    "MarketExecutor",
    "runtime_execution_policy_digest",
}


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_simulation_root_contains_only_core_economic_owners_and_subpackages() -> None:
    observed_files = {path.name for path in SIMULATION.glob("*.py")}
    assert observed_files == EXPECTED_ROOT_FILES

    observed_directories = {
        path.name
        for path in SIMULATION.iterdir()
        if path.is_dir() and path.name != "__pycache__"
    }
    assert observed_directories == set(EXPECTED_PACKAGE_FILES)


def test_simulation_subpackage_layout_matches_approved_ownership() -> None:
    for package, expected_files in EXPECTED_PACKAGE_FILES.items():
        package_root = SIMULATION / package
        assert package_root.is_dir(), package
        observed = {path.name for path in package_root.glob("*.py")}
        assert observed == expected_files, package


def test_retired_flat_simulation_paths_are_absent() -> None:
    assert not ({path.name for path in SIMULATION.glob("*.py")} & RETIRED_FLAT_FILES)
    for filename in RETIRED_FLAT_FILES:
        assert not (SIMULATION / filename).exists(), filename


def test_simulation_package_public_api_is_preserved_exactly() -> None:
    assert set(simulation.__all__) == EXPECTED_PUBLIC
    for name in EXPECTED_PUBLIC:
        assert getattr(simulation, name) is not None


def test_liquidity_inventory_guard_does_not_own_book_or_venue_state() -> None:
    forbidden = (
        "trade_rl.simulation.accounting",
        "trade_rl.simulation.stateful",
        "trade_rl.simulation.orders",
        "trade_rl.integrations",
    )
    for filename in ("capacity_reference.py", "liquidity.py"):
        imports = _imported_modules(SIMULATION / filename)
        assert not any(
            name == prefix or name.startswith(prefix + ".")
            for name in imports
            for prefix in forbidden
        )


def test_simulation_tree_has_no_retired_private_imports_or_upward_dependencies() -> (
    None
):
    offenders: list[tuple[str, list[str]]] = []
    for path in SIMULATION.rglob("*.py"):
        modules = _imported_modules(path)
        invalid = sorted(
            module
            for module in modules
            if module in RETIRED_MODULES
            or module.startswith("trade_rl.strategies")
            or module.startswith("trade_rl.evaluation")
        )
        if invalid:
            offenders.append((str(path.relative_to(ROOT)), invalid))
    assert offenders == []


def test_margin_policy_is_an_independent_numeric_authority() -> None:
    imports = _imported_modules(SIMULATION / "margin.py")
    assert not any(
        name.startswith(
            (
                "trade_rl.simulation.",
                "trade_rl.strategies",
                "trade_rl.evaluation",
                "trade_rl.integrations",
                "trade_rl.risk",
                "trade_rl.data",
            )
        )
        for name in imports
    )


def test_product_accounting_does_not_import_the_legacy_book_or_executor() -> None:
    for name in (
        "_values.py",
        "futures.py",
        "collateral.py",
        "collateral_conversion.py",
        "collateral_exposure.py",
        "collateral_event.py",
        "collateral_tape.py",
        "isolated.py",
        "isolated_event.py",
        "credit.py",
        "credit_margin.py",
        "credit_borrowing.py",
        "credit_reservation.py",
        "credit_liquidation.py",
        "credit_clearing.py",
        "credit_event.py",
        "binance_interest.py",
        "credit_tape.py",
        "reservation.py",
        "liquidation.py",
        "liquidation_clearing.py",
        "clearing_capital.py",
        "hyperliquid.py",
        "hyperliquid_documented.py",
        "event.py",
        "event_tape.py",
    ):
        imports = _imported_modules(SIMULATION / "product_accounts" / name)
        assert not any(
            module.startswith(
                (
                    "trade_rl.simulation.accounting",
                    "trade_rl.simulation.execution",
                    "trade_rl.simulation.stateful",
                    "trade_rl.data",
                    "trade_rl.integrations",
                )
            )
            for module in imports
        )
