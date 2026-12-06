from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from tools.agent_repo.source_index import ImportCollector, within_module

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "trade_rl"


def collect_imports(path: Path) -> set[str]:
    return ImportCollector(PACKAGE).collect(path)


def collect_trade_rl_imports(path: Path) -> set[str]:
    return {name for name in collect_imports(path) if within_module(name, "trade_rl")}


def _offenders(root: Path, forbidden_prefixes: tuple[str, ...]) -> list[str]:
    collector = ImportCollector(PACKAGE)
    result: list[str] = []
    for path in sorted(root.rglob("*.py")):
        imports = collector.collect(path)
        if any(
            within_module(name, prefix)
            for name in imports
            for prefix in forbidden_prefixes
        ):
            result.append(path.relative_to(ROOT).as_posix())
    return result


def _symbol_offenders(root: Path, forbidden_names: frozenset[str]) -> list[str]:
    result: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and any(
                alias.name in forbidden_names for alias in node.names
            ):
                found = True
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
                found = True
            elif isinstance(node, ast.Name) and node.id in forbidden_names:
                found = True
        if found:
            result.append(path.relative_to(ROOT).as_posix())
    return result


def test_no_production_imports_retired_domain() -> None:
    assert _offenders(PACKAGE, ("trade_rl.domain",)) == []


def test_core_does_not_import_external_research_package() -> None:
    assert _offenders(PACKAGE, ("trade_rl_research",)) == []


def test_validation_module_is_standard_library_only() -> None:
    path = PACKAGE / "_validation.py"
    assert path.is_file()
    external = sorted(
        name
        for name in collect_imports(path)
        if name.split(".", 1)[0] not in sys.stdlib_module_names
    )
    assert external == []


def test_artifacts_do_not_depend_on_upper_layers() -> None:
    forbidden = (
        "trade_rl.data",
        "trade_rl.risk",
        "trade_rl.simulation",
        "trade_rl.strategies",
        "trade_rl.evaluation",
        "trade_rl.integrations",
    )
    assert _offenders(PACKAGE / "artifacts", forbidden) == []


def test_data_does_not_depend_on_strategy_evaluation_or_simulation() -> None:
    forbidden = (
        "trade_rl.strategies",
        "trade_rl.evaluation",
        "trade_rl.simulation",
    )
    assert _offenders(PACKAGE / "data", forbidden) == []


def test_market_order_rule_values_do_not_import_venue_adapters() -> None:
    imports = collect_imports(PACKAGE / "data" / "market_order_rules.py")
    assert not any(within_module(name, "trade_rl.integrations") for name in imports)


def test_integrations_do_not_depend_on_strategy_or_evaluation() -> None:
    forbidden = ("trade_rl.strategies", "trade_rl.evaluation")
    assert _offenders(PACKAGE / "integrations", forbidden) == []


def test_strategies_do_not_depend_on_evaluation() -> None:
    assert _offenders(PACKAGE / "strategies", ("trade_rl.evaluation",)) == []


def test_portfolio_observation_builder_is_strategy_owned_and_reused() -> None:
    builder = PACKAGE / "strategies" / "portfolio_observation.py"
    assert builder.is_file()
    assert not any(
        within_module(imported, "trade_rl.evaluation")
        for imported in collect_trade_rl_imports(builder)
    )
    builder_tree = ast.parse(builder.read_text(encoding="utf-8"))
    builder_function = next(
        node
        for node in ast.walk(builder_tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "build_portfolio_decision_snapshot"
    )
    parameters = {
        argument.arg
        for argument in (*builder_function.args.args, *builder_function.args.kwonlyargs)
    }
    assert {
        "dataset",
        "index",
        "agent_stop_index",
        "book",
        "active_orders",
        "risk_config",
    } <= parameters
    assert not {"executor", "risk"} & parameters

    replay = (PACKAGE / "evaluation" / "replay.py").read_text(encoding="utf-8")
    tree = ast.parse(replay)
    imported_builder = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "trade_rl.strategies.portfolio_observation"
        and any(
            alias.name == "build_portfolio_decision_snapshot" for alias in node.names
        )
        for node in ast.walk(tree)
    )
    called_builder = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "build_portfolio_decision_snapshot"
        for node in ast.walk(tree)
    )
    assert imported_builder
    assert called_builder


def test_portfolio_policy_codec_stays_numpy_and_strategy_owned() -> None:
    path = PACKAGE / "strategies" / "portfolio_policy_codec.py"
    assert path.is_file()
    imports = collect_imports(path)
    assert collect_trade_rl_imports(path) == {"trade_rl.strategies.portfolio"}
    forbidden = (
        "trade_rl.evaluation",
        "trade_rl.simulation",
        "trade_rl.risk",
        "trade_rl.strategies.rl",
        "gym",
        "gymnasium",
        "stable_baselines3",
        "torch",
    )
    assert not any(
        within_module(imported, prefix) for imported in imports for prefix in forbidden
    )


def test_portfolio_policy_contract_is_detached_from_runtime_owners() -> None:
    path = PACKAGE / "strategies" / "portfolio.py"
    forbidden = (
        "trade_rl.evaluation",
        "trade_rl.risk",
        "trade_rl.simulation",
    )
    imports = collect_trade_rl_imports(path)
    assert not any(
        within_module(imported, prefix) for imported in imports for prefix in forbidden
    )


def test_single_symbol_portfolio_adapter_stays_in_the_strategy_layer() -> None:
    path = PACKAGE / "strategies" / "portfolio_adapter.py"
    assert path.is_file()
    imports = collect_trade_rl_imports(path)
    forbidden = (
        "trade_rl.risk",
        "trade_rl.simulation",
        "trade_rl.evaluation",
    )
    assert not any(
        within_module(imported, prefix) for imported in imports for prefix in forbidden
    )


def test_rl_does_not_depend_on_forecast_family() -> None:
    assert (
        _offenders(
            PACKAGE / "strategies" / "rl",
            ("trade_rl.strategies.forecasts",),
        )
        == []
    )


def test_portfolio_gym_is_an_opt_in_adapter_over_existing_owners() -> None:
    path = PACKAGE / "strategies" / "rl" / "portfolio_env.py"
    imports = collect_trade_rl_imports(path)
    assert "trade_rl.strategies.portfolio_observation" in imports
    assert "trade_rl.simulation.stateful.portfolio_session" in imports
    assert "trade_rl.simulation.objectives.contract" in imports
    assert not any(within_module(name, "trade_rl.evaluation") for name in imports)

    facade = (PACKAGE / "strategies" / "rl" / "__init__.py").read_text(encoding="utf-8")
    assert "portfolio_env" not in facade
    assert "SharedPortfolioGymEnv" not in facade


def test_portfolio_observation_transform_stays_opt_in_and_out_of_evaluation() -> None:
    path = PACKAGE / "strategies" / "rl" / "portfolio_transform.py"
    imports = collect_trade_rl_imports(path)
    assert "trade_rl.strategies.rl.portfolio_env" in imports
    assert "trade_rl.strategies.rl.ppo_normalization" in imports
    assert not any(within_module(name, "trade_rl.evaluation") for name in imports)

    facade = (PACKAGE / "strategies" / "rl" / "__init__.py").read_text(encoding="utf-8")
    assert "portfolio_transform" not in facade
    assert "PortfolioObservationTransform" not in facade
    assert "PortfolioObservationRuntimeBinding" not in facade
    assert "PortfolioGymObservationWrapper" not in facade


def test_portfolio_episode_journal_stays_an_opt_in_strategy_wrapper() -> None:
    path = PACKAGE / "strategies" / "rl" / "portfolio_episode_journal.py"
    assert path.is_file()
    imports = collect_trade_rl_imports(path)
    assert "trade_rl.strategies.rl.portfolio_env" in imports
    assert not any(within_module(name, "trade_rl.evaluation") for name in imports)

    facade = (PACKAGE / "strategies" / "rl" / "__init__.py").read_text(encoding="utf-8")
    assert "portfolio_episode_journal" not in facade
    assert "PortfolioEpisodeJournalWrapper" not in facade


def test_policy_sample_journal_keeps_torch_and_sb3_optional_at_import_time() -> None:
    command = (
        "import sys; "
        "import trade_rl.strategies.rl.portfolio_policy_sample_journal; "
        "assert 'torch' not in sys.modules; "
        "assert not any(name.startswith('stable_baselines3') for name in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_joint_portfolio_trainer_is_opt_in_and_keeps_training_runtime_lazy() -> None:
    path = PACKAGE / "strategies" / "rl" / "portfolio_training.py"
    imports = collect_trade_rl_imports(path)
    assert "trade_rl.strategies.rl.portfolio_env" in imports
    assert not any(within_module(name, "trade_rl.evaluation") for name in imports)

    facade = (PACKAGE / "strategies" / "rl" / "__init__.py").read_text(encoding="utf-8")
    assert "portfolio_training" not in facade
    assert "fit_shared_portfolio_ppo" not in facade

    command = (
        "import sys; "
        "import trade_rl.strategies.rl.portfolio_training; "
        "assert 'torch' not in sys.modules; "
        "assert not any(name.startswith('stable_baselines3') for name in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_portfolio_inference_bundle_is_opt_in_and_keeps_runtime_lazy() -> None:
    path = PACKAGE / "strategies" / "rl" / "portfolio_inference_bundle.py"
    imports = collect_trade_rl_imports(path)
    assert "trade_rl.strategies.rl.portfolio_env" in imports
    assert not any(within_module(name, "trade_rl.evaluation") for name in imports)

    facade = (PACKAGE / "strategies" / "rl" / "__init__.py").read_text(encoding="utf-8")
    assert "portfolio_inference_bundle" not in facade
    assert "PortfolioInferencePolicy" not in facade

    command = (
        "import sys; "
        "import trade_rl.strategies.rl.portfolio_inference_bundle; "
        "assert 'torch' not in sys.modules; "
        "assert not any(name.startswith('stable_baselines3') for name in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_portfolio_inference_replay_keeps_gym_and_sb3_lazy_at_import() -> None:
    path = PACKAGE / "evaluation" / "portfolio_inference.py"
    assert path.is_file()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    module_imports = {
        node.module
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module is not None
    } | {
        alias.name
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert not any(
        name == "gymnasium"
        or name.startswith("stable_baselines3")
        or name == "trade_rl.strategies.rl.portfolio_env"
        or name == "trade_rl.strategies.rl.portfolio_inference_bundle"
        for name in module_imports
    )
    command = (
        "import sys; "
        "import trade_rl.evaluation.portfolio_inference; "
        "assert 'torch' not in sys.modules; "
        "assert not any(name.startswith('stable_baselines3') for name in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_risk_does_not_depend_on_strategy_or_evaluation() -> None:
    forbidden = ("trade_rl.strategies", "trade_rl.evaluation")
    assert _offenders(PACKAGE / "risk", forbidden) == []


def test_simulation_does_not_depend_on_strategy_or_evaluation() -> None:
    forbidden = ("trade_rl.strategies", "trade_rl.evaluation")
    assert _offenders(PACKAGE / "simulation", forbidden) == []


def test_native_target_transition_stays_in_simulation_without_facade_export() -> None:
    path = PACKAGE / "simulation" / "native_transition.py"
    imports = collect_trade_rl_imports(path)
    assert "trade_rl.risk.pretrade" in imports
    assert "trade_rl.simulation.accounting" in imports
    assert "trade_rl.simulation.execution" in imports
    assert _offenders(path.parent, ("trade_rl.strategies", "trade_rl.evaluation")) == []
    facade = (PACKAGE / "simulation" / "__init__.py").read_text(encoding="utf-8")
    assert "execute_native_target_transition" not in facade


def test_candidate_runs_do_not_depend_on_controlled_experiments() -> None:
    assert (
        _offenders(
            PACKAGE / "evaluation" / "runs",
            ("trade_rl.evaluation.experiments",),
        )
        == []
    )


def test_controlled_experiments_cannot_reach_sealed_final_test() -> None:
    experiments = PACKAGE / "evaluation" / "experiments"
    assert (
        _offenders(
            experiments,
            ("trade_rl.evaluation.robustness.walk_forward.sealed_test",),
        )
        == []
    )


def test_canonical_bootstrap_dependency_is_one_way_and_development_only() -> None:
    bootstrap = PACKAGE / "evaluation" / "experiments" / "bootstrap"
    forbidden_bootstrap = ("trade_rl.evaluation.robustness.walk_forward.sealed_test",)
    assert _offenders(bootstrap, forbidden_bootstrap) == []

    forbidden_lower_to_bootstrap = ("trade_rl.evaluation.experiments.bootstrap",)
    assert _offenders(PACKAGE / "integrations", forbidden_lower_to_bootstrap) == []
    assert (
        _offenders(PACKAGE / "evaluation" / "runs", forbidden_lower_to_bootstrap) == []
    )


def test_canonical_bootstrap_cannot_execute_research_or_final_lifecycle() -> None:
    bootstrap = PACKAGE / "evaluation" / "experiments" / "bootstrap"
    forbidden = frozenset(
        {
            "run_baseline",
            "define_experiment",
            "run_experiment",
            "verify_experiment",
            "compare_experiment",
            "decide_experiment",
            "freeze_study",
            "SealedTestLedger",
            "authorize_once",
        }
    )
    assert _symbol_offenders(bootstrap, forbidden) == []


def test_terminal_settlement_is_shared_and_does_not_import_study_runners() -> None:
    path = PACKAGE / "evaluation" / "terminal_settlement.py"
    assert path.is_file()
    imports = collect_trade_rl_imports(path)
    assert not any(
        within_module(name, prefix)
        for name in imports
        for prefix in (
            "trade_rl.evaluation.dev_realdata_study",
            "trade_rl.evaluation.core7_mtf_study",
            "trade_rl.evaluation.trend_stop_study",
        )
    )


def test_public_equity_statistics_are_read_only_study_independent() -> None:
    for path in (
        PACKAGE / "evaluation" / "equity_path.py",
        PACKAGE / "evaluation" / "comparison" / "overlapping_blocks.py",
    ):
        assert path.is_file()
        assert not collect_trade_rl_imports(path)


def test_product_gym_reuses_the_numeric_session_without_legacy_wallet_or_runtime():
    session = PACKAGE / "simulation" / "stateful" / "hyperliquid_session.py"
    env = PACKAGE / "strategies" / "rl" / "hyperliquid_env.py"
    imports = collect_imports(session)
    assert "trade_rl.simulation.product_accounts.event" in imports
    assert "trade_rl.risk.pretrade" in imports
    assert not any(
        within_module(name, prefix)
        for name in imports
        for prefix in (
            "gymnasium",
            "torch",
            "stable_baselines3",
            "trade_rl.simulation.accounting",
            "trade_rl.simulation.execution",
            "trade_rl.strategies",
            "trade_rl.evaluation",
            "trade_rl.integrations",
        )
    )
    imports = collect_imports(env)
    assert "trade_rl.simulation.stateful.hyperliquid_session" in imports
    assert "trade_rl.strategies.portfolio_policy_codec" in imports
    assert not any(
        within_module(name, prefix)
        for name in imports
        for prefix in (
            "torch",
            "stable_baselines3",
            "trade_rl.simulation.accounting",
            "trade_rl.simulation.execution",
            "trade_rl.evaluation",
            "trade_rl.integrations",
        )
    )


def test_product_ppo_bundle_reuses_artifact_and_gym_boundaries_without_eager_runtime():
    path = PACKAGE / "strategies" / "rl" / "hyperliquid_bundle.py"
    imports = collect_imports(path)
    assert "trade_rl.strategies.rl.hyperliquid_env" in imports
    assert "trade_rl.artifacts.verified_file" in imports
    assert "trade_rl.artifacts.atomic_write" in imports
    assert not any(
        within_module(name, prefix)
        for name in imports
        for prefix in (
            "torch",
            "stable_baselines3",
            "trade_rl.evaluation",
            "trade_rl.integrations",
        )
    )
    command = (
        "import sys; "
        "import trade_rl.strategies.rl.hyperliquid_bundle; "
        "assert 'torch' not in sys.modules; "
        "assert not any(name.startswith('stable_baselines3') for name in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_product_published_comparison_delegates_to_shared_replay_and_artifact_admission():
    path = PACKAGE / "evaluation" / "runs" / "hyperliquid_published.py"
    imports = collect_imports(path)
    assert {
        "trade_rl.evaluation.hyperliquid_dataset",
        "trade_rl.evaluation.runs.provenance",
        "trade_rl.strategies.rl.hyperliquid_bundle",
        "trade_rl.strategies.rl.hyperliquid_replay",
        "trade_rl.artifacts.atomic_write",
    } <= imports
    assert not any(
        within_module(name, prefix)
        for name in imports
        for prefix in (
            "torch",
            "stable_baselines3",
            "trade_rl.simulation.accounting",
            "trade_rl.simulation.execution",
            "trade_rl.integrations",
        )
    )
    replay = PACKAGE / "strategies" / "rl" / "hyperliquid_replay.py"
    imports = collect_imports(replay)
    assert "trade_rl.strategies.rl.hyperliquid_env" in imports
    assert not any(
        within_module(name, prefix)
        for name in imports
        for prefix in (
            "torch",
            "stable_baselines3",
            "trade_rl.evaluation",
            "trade_rl.simulation.accounting",
            "trade_rl.simulation.execution",
            "trade_rl.integrations",
        )
    )


def test_product_controlled_experiment_reuses_study_store_and_has_no_final_authority():
    directory = PACKAGE / "evaluation" / "experiments"
    imports = collect_imports(directory / "hyperliquid_experiment.py")
    assert {
        "trade_rl.evaluation.experiments.hyperliquid_study",
        "trade_rl.evaluation.experiments.hyperliquid_experiment_contract",
        "trade_rl.evaluation.experiments.store",
    } <= imports
    for filename in ("hyperliquid_experiment.py", "hyperliquid_experiment_contract.py"):
        imports = collect_imports(directory / filename)
        assert not any(
            within_module(name, prefix)
            for name in imports
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.evaluation.final_test",
                "trade_rl.evaluation.robustness.walk_forward.sealed_test",
                "trade_rl.evaluation.runs",
                "trade_rl.integrations",
            )
        )


def test_credit_target_session_reuses_only_product_event_and_native_order_authorities():
    path = PACKAGE / "simulation" / "stateful" / "credit_session.py"
    imports = collect_imports(path)
    assert "trade_rl.simulation.product_accounts.credit_event" in imports
    assert "trade_rl.simulation.product_accounts.credit_tape" in imports
    assert "trade_rl.simulation.orders.model" in imports
    assert not any(
        within_module(name, prefix)
        for name in imports
        for prefix in (
            "gymnasium",
            "torch",
            "stable_baselines3",
            "trade_rl.simulation.accounting",
            "trade_rl.simulation.execution",
            "trade_rl.strategies",
            "trade_rl.evaluation",
            "trade_rl.integrations",
            "trade_rl.data",
        )
    )


def test_credit_weight_projection_reuses_shared_risk_and_credit_event():
    path = PACKAGE / "simulation" / "stateful" / "credit_risk.py"
    imports = collect_imports(path)
    assert {
        "trade_rl.risk.pretrade",
        "trade_rl.simulation.product_accounts.credit_event",
        "trade_rl.simulation.product_accounts.credit_reservation",
    } <= imports
    assert not any(
        within_module(name, prefix)
        for name in imports
        for prefix in (
            "gymnasium",
            "torch",
            "stable_baselines3",
            "trade_rl.simulation.accounting",
            "trade_rl.simulation.execution",
            "trade_rl.strategies",
            "trade_rl.evaluation",
            "trade_rl.integrations",
            "trade_rl.data",
        )
    )


def test_credit_gym_reuses_native_weight_session_and_replay_reuses_gym():
    directory = PACKAGE / "strategies" / "rl"
    imports = collect_imports(directory / "credit_env.py")
    assert {
        "trade_rl.simulation.stateful.credit_session",
        "trade_rl.strategies.portfolio_policy_codec",
    } <= imports
    assert "trade_rl.strategies.rl.credit_env" in collect_imports(
        directory / "credit_replay.py"
    )
    for name in ("credit_env.py", "credit_replay.py"):
        imports = collect_imports(directory / name)
        assert not any(
            within_module(module, prefix)
            for module in imports
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.integrations",
                "trade_rl.evaluation",
                "trade_rl.strategies.rl.hyperliquid_env",
            )
        )


def test_credit_bundle_uses_existing_optimizer_evidence_and_native_gym():
    directory = PACKAGE / "strategies" / "rl"
    imports = collect_imports(directory / "credit_bundle.py")
    assert {
        "trade_rl.strategies.rl.credit_env",
        "trade_rl.strategies.rl.credit_replay",
        "trade_rl.strategies.rl.credit_training_journal",
        "trade_rl.strategies.rl.hyperliquid_optimizer_recorder",
        "trade_rl.strategies.rl.hyperliquid_optimizer_lineage",
        "trade_rl.artifacts.verified_file",
    } <= imports
    for name in (
        "credit_bundle.py",
        "credit_bundle_contract.py",
        "credit_training_journal.py",
    ):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(directory / name)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.evaluation",
                "trade_rl.integrations",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.strategies.rl.hyperliquid_bundle",
            )
        )


def test_credit_published_workflow_delegates_to_same_gym_bundle_and_normalizer():
    path = PACKAGE / "evaluation" / "runs" / "credit_published.py"
    imports = collect_imports(path)
    assert {
        "trade_rl.evaluation.credit_dataset",
        "trade_rl.evaluation.runs.provenance",
        "trade_rl.strategies.rl.credit_bundle",
        "trade_rl.strategies.rl.credit_replay",
        "trade_rl.artifacts.atomic_write",
    } <= imports
    features = PACKAGE / "strategies" / "rl" / "credit_features.py"
    assert "trade_rl.strategies.rl.ppo_normalization" in collect_imports(features)
    for target in (path, features):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(target)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.integrations",
            )
        )


def test_credit_seed_study_reuses_store_and_verified_comparison():
    directory = PACKAGE / "evaluation" / "experiments"
    imports = collect_imports(directory / "credit_study.py")
    assert {
        "trade_rl.evaluation.experiments.store",
        "trade_rl.evaluation.experiments.credit_study_samples",
        "trade_rl.evaluation.runs.credit_published",
        "trade_rl.strategies.rl.credit_bundle",
    } <= imports
    assert "trade_rl.evaluation.comparison.bootstrap" in collect_imports(
        directory / "credit_study_samples.py"
    )
    for name in ("credit_study.py", "credit_study_samples.py"):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(directory / name)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.integrations",
                "trade_rl.evaluation.experiments.hyperliquid_study",
            )
        )


def test_credit_controlled_experiment_reuses_study_and_has_no_final_authority():
    directory = PACKAGE / "evaluation" / "experiments"
    imports = collect_imports(directory / "credit_experiment.py")
    assert {
        "trade_rl.evaluation.experiments.credit_study",
        "trade_rl.evaluation.experiments.credit_experiment_contract",
        "trade_rl.evaluation.experiments.store",
    } <= imports
    for filename in ("credit_experiment.py", "credit_experiment_contract.py"):
        assert not any(
            within_module(name, prefix)
            for name in collect_imports(directory / filename)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.evaluation.final_test",
                "trade_rl.evaluation.robustness.walk_forward.sealed_test",
                "trade_rl.evaluation.runs",
                "trade_rl.integrations",
                "trade_rl.evaluation.experiments.hyperliquid_experiment",
                "trade_rl.evaluation.experiments.hyperliquid_experiment_contract",
            )
        )


def test_scoped_futures_reuse_native_accounts_and_pinned_event_owner():
    directory = PACKAGE / "simulation" / "product_accounts"
    assert {
        "trade_rl.simulation.product_accounts.futures",
        "trade_rl.simulation.product_accounts.reservation",
        "trade_rl.simulation.product_accounts.hyperliquid",
    } <= collect_imports(directory / "isolated.py")
    assert {
        "trade_rl.simulation.product_accounts.event",
        "trade_rl.simulation.product_accounts.isolated",
    } <= collect_imports(directory / "isolated_event.py")
    session = PACKAGE / "simulation" / "stateful" / "hyperliquid_collateral_session.py"
    assert {
        "trade_rl.simulation.product_accounts.isolated",
        "trade_rl.simulation.product_accounts.isolated_event",
        "trade_rl.simulation.product_accounts.event_tape",
        "trade_rl.risk.pretrade",
    } <= collect_imports(session)
    for path in (directory / "isolated.py", directory / "isolated_event.py", session):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(path)
            for prefix in (
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.strategies",
                "trade_rl.data",
                "trade_rl.evaluation",
                "trade_rl.integrations",
                "torch",
                "stable_baselines3",
            )
        )


def test_owned_multi_collateral_uses_single_futures_wallet_and_margin_owner():
    directory = PACKAGE / "simulation" / "product_accounts"
    assert "trade_rl.simulation.product_accounts.collateral" in collect_imports(
        directory / "futures.py"
    )
    assert "trade_rl.simulation.product_accounts.reservation" in collect_imports(
        directory / "collateral_conversion.py"
    )
    for path in (directory / "collateral.py", directory / "collateral_conversion.py"):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(path)
            for prefix in (
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.data",
                "trade_rl.evaluation",
                "trade_rl.strategies",
                "trade_rl.integrations",
                "torch",
                "stable_baselines3",
            )
        )


def test_multi_collateral_tape_delegates_execution_and_preserves_boundaries():
    directory = PACKAGE / "simulation" / "product_accounts"
    assert {
        "trade_rl.simulation.product_accounts.collateral",
        "trade_rl.simulation.product_accounts.futures",
        "trade_rl.simulation.product_accounts.reservation",
        "trade_rl.simulation.product_accounts.liquidation",
        "trade_rl.simulation.product_accounts.event",
    } <= collect_imports(directory / "collateral_event.py")
    assert "trade_rl.simulation.product_accounts.collateral_event" in collect_imports(
        directory / "collateral_tape.py"
    )
    cursor = PACKAGE / "simulation" / "stateful" / "multi_collateral_session.py"
    assert {
        "trade_rl.simulation.product_accounts.collateral_conversion",
        "trade_rl.simulation.product_accounts.collateral_event",
        "trade_rl.simulation.product_accounts.collateral_tape",
        "trade_rl.risk.pretrade",
    } <= collect_imports(cursor)
    loader = PACKAGE / "evaluation" / "multi_collateral_dataset.py"
    assert {
        "trade_rl.data.artifacts.publication",
        "trade_rl.simulation.stateful.multi_collateral_session",
    } <= collect_imports(loader)
    for path in (
        directory / "collateral_event.py",
        directory / "collateral_tape.py",
        cursor,
        loader,
    ):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(path)
            for prefix in (
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.strategies",
                "trade_rl.integrations",
                "torch",
                "stable_baselines3",
            )
        )


def test_multi_collateral_episode_and_gym_reuse_native_cursor():
    episode = PACKAGE / "simulation" / "stateful" / "multi_collateral_episode.py"
    env = PACKAGE / "strategies" / "rl" / "multi_collateral_env.py"
    assert "trade_rl.simulation.stateful.multi_collateral_session" in collect_imports(
        episode
    )
    assert {
        "trade_rl.simulation.stateful.multi_collateral_episode",
        "trade_rl.strategies.portfolio_policy_codec",
    } <= collect_imports(env)
    for path in (episode, env):
        assert not any(
            within_module(name, prefix)
            for name in collect_imports(path)
            for prefix in (
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.evaluation",
                "trade_rl.integrations",
                "torch",
                "stable_baselines3",
            )
        )
    assert not any(
        within_module(name, prefix)
        for name in collect_imports(episode)
        for prefix in ("gymnasium", "trade_rl.strategies")
    )


def test_multi_collateral_bundle_reuses_native_gym_and_optimizer_evidence():
    directory = PACKAGE / "strategies" / "rl"
    assert {
        "trade_rl.strategies.rl.multi_collateral_env",
        "trade_rl.strategies.rl.multi_collateral_replay",
        "trade_rl.strategies.rl.multi_collateral_training_journal",
        "trade_rl.strategies.rl.hyperliquid_optimizer_recorder",
        "trade_rl.strategies.rl.hyperliquid_optimizer_lineage",
        "trade_rl.artifacts.verified_file",
        "trade_rl.artifacts.atomic_write",
    } <= collect_imports(directory / "multi_collateral_bundle.py")
    for filename in (
        "multi_collateral_bundle.py",
        "multi_collateral_bundle_contract.py",
        "multi_collateral_training_journal.py",
        "multi_collateral_replay.py",
    ):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(directory / filename)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.evaluation",
                "trade_rl.integrations",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.strategies.rl.credit_bundle",
                "trade_rl.strategies.rl.hyperliquid_bundle",
            )
        )
    command = (
        "import sys; "
        "import trade_rl.strategies.rl.multi_collateral_bundle; "
        "assert 'torch' not in sys.modules; "
        "assert not any(name.startswith('stable_baselines3') for name in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_multi_collateral_features_and_published_comparison_reuse_native_owners():
    features = PACKAGE / "strategies" / "rl" / "multi_collateral_features.py"
    comparison = PACKAGE / "evaluation" / "runs" / "multi_collateral_published.py"
    assert "trade_rl.strategies.rl.ppo_normalization" in collect_imports(features)
    assert {
        "trade_rl.evaluation.multi_collateral_dataset",
        "trade_rl.evaluation.runs.provenance",
        "trade_rl.strategies.rl.multi_collateral_bundle",
        "trade_rl.strategies.rl.multi_collateral_replay",
        "trade_rl.artifacts.atomic_write",
    } <= collect_imports(comparison)
    for path in (features, comparison):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(path)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.integrations",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
            )
        )
    assert not any(
        within_module(module, "trade_rl.evaluation")
        for module in collect_imports(features)
    )


def test_dynamic_credit_borrowing_is_an_observation_not_another_ledger():
    directory = PACKAGE / "simulation" / "product_accounts"
    imports = collect_imports(directory / "credit_borrowing.py")
    assert not any(
        within_module(module, prefix)
        for module in imports
        for prefix in (
            "trade_rl.simulation.product_accounts.credit",
            "trade_rl.simulation.product_accounts.credit_margin",
            "trade_rl.simulation.product_accounts.credit_reservation",
            "trade_rl.simulation.product_accounts.credit_event",
            "trade_rl.data",
            "trade_rl.evaluation",
            "trade_rl.strategies",
            "trade_rl.integrations",
        )
    )
    for name in ("credit_margin.py", "credit_event.py", "credit_reservation.py"):
        assert (
            "trade_rl.simulation.product_accounts.credit_borrowing"
            in collect_imports(directory / name)
        )


def test_multi_collateral_study_reuses_store_comparison_episode_and_bootstrap():
    directory = PACKAGE / "evaluation" / "experiments"
    study = directory / "multi_collateral_study.py"
    samples = directory / "multi_collateral_study_samples.py"
    assert {
        "trade_rl.evaluation.experiments.store",
        "trade_rl.evaluation.experiments.multi_collateral_study_samples",
        "trade_rl.evaluation.runs.multi_collateral_published",
        "trade_rl.strategies.rl.multi_collateral_bundle",
    } <= collect_imports(study)
    assert {
        "trade_rl.simulation.stateful.multi_collateral_episode",
        "trade_rl.simulation.stateful.multi_collateral_session",
        "trade_rl.evaluation.comparison.bootstrap",
    } <= collect_imports(samples)
    for path in (study, samples):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(path)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.integrations",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.evaluation.robustness.walk_forward.sealed_test",
                "trade_rl.evaluation.final_test",
            )
        )


def test_multi_collateral_controlled_experiment_delegates_to_study_and_store():
    directory = PACKAGE / "evaluation" / "experiments"
    assert {
        "trade_rl.evaluation.experiments.multi_collateral_study",
        "trade_rl.evaluation.experiments.multi_collateral_experiment_contract",
        "trade_rl.evaluation.experiments.store",
    } <= collect_imports(directory / "multi_collateral_experiment.py")
    for name in (
        "multi_collateral_experiment.py",
        "multi_collateral_experiment_contract.py",
    ):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(directory / name)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.evaluation.final_test",
                "trade_rl.evaluation.robustness.walk_forward.sealed_test",
                "trade_rl.integrations",
                "trade_rl.evaluation.runs",
            )
        )


def test_partition_episode_and_gym_reuse_native_scope_accounting():
    episode = PACKAGE / "simulation" / "stateful" / "hyperliquid_partition_episode.py"
    env = PACKAGE / "strategies" / "rl" / "hyperliquid_partition_env.py"
    assert {
        "trade_rl.simulation.stateful.hyperliquid_collateral_session",
        "trade_rl.simulation.product_accounts.isolated",
    } <= collect_imports(episode)
    assert {
        "trade_rl.simulation.stateful.hyperliquid_partition_episode",
        "trade_rl.strategies.portfolio_policy_codec",
    } <= collect_imports(env)
    for path in (episode, env):
        assert not any(
            within_module(name, prefix)
            for name in collect_imports(path)
            for prefix in (
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.evaluation",
                "trade_rl.integrations",
                "torch",
                "stable_baselines3",
            )
        )
    assert not any(
        within_module(name, prefix)
        for name in collect_imports(episode)
        for prefix in ("gymnasium", "trade_rl.strategies")
    )


def test_partition_bundle_reuses_native_gym_and_optimizer_evidence():
    directory = PACKAGE / "strategies" / "rl"
    assert {
        "trade_rl.strategies.rl.hyperliquid_partition_env",
        "trade_rl.strategies.rl.hyperliquid_partition_replay",
        "trade_rl.strategies.rl.hyperliquid_partition_training_journal",
        "trade_rl.strategies.rl.hyperliquid_optimizer_recorder",
        "trade_rl.strategies.rl.hyperliquid_optimizer_lineage",
        "trade_rl.artifacts.atomic_write",
        "trade_rl.artifacts.verified_file",
    } <= collect_imports(directory / "hyperliquid_partition_bundle.py")
    for filename in (
        "hyperliquid_partition_bundle.py",
        "hyperliquid_partition_bundle_contract.py",
        "hyperliquid_partition_training_journal.py",
        "hyperliquid_partition_replay.py",
    ):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(directory / filename)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.evaluation",
                "trade_rl.integrations",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.strategies.rl.multi_collateral_bundle",
                "trade_rl.strategies.rl.credit_bundle",
                "trade_rl.strategies.rl.hyperliquid_bundle",
            )
        )
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; import trade_rl.strategies.rl.hyperliquid_partition_bundle; "
            "assert 'torch' not in sys.modules; "
            "assert not any(n.startswith('stable_baselines3') for n in sys.modules)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_partition_features_and_comparison_delegate_to_existing_owners():
    features = PACKAGE / "strategies" / "rl" / "hyperliquid_partition_features.py"
    comparison = PACKAGE / "evaluation" / "runs" / "hyperliquid_partition_published.py"
    assert {
        "trade_rl.strategies.rl.ppo_normalization",
        "trade_rl.simulation.stateful.hyperliquid_partition_episode",
    } <= collect_imports(features)
    assert {
        "trade_rl.evaluation.hyperliquid_dataset",
        "trade_rl.strategies.rl.hyperliquid_partition_bundle",
        "trade_rl.strategies.rl.hyperliquid_partition_replay",
        "trade_rl.strategies.rl.hyperliquid_partition_features",
        "trade_rl.evaluation.runs.provenance",
        "trade_rl.artifacts.atomic_write",
    } <= collect_imports(comparison)
    for path in (features, comparison):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(path)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.integrations",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
            )
        )


def test_partition_study_experiment_reuse_native_episode_and_existing_store():
    root = PACKAGE / "evaluation" / "experiments"
    study = root / "hyperliquid_partition_study.py"
    samples = root / "hyperliquid_partition_study_samples.py"
    experiment = root / "hyperliquid_partition_experiment.py"
    contract = root / "hyperliquid_partition_experiment_contract.py"
    assert {
        "trade_rl.evaluation.experiments.store",
        "trade_rl.evaluation.runs.hyperliquid_partition_published",
        "trade_rl.strategies.rl.hyperliquid_partition_bundle",
    } <= collect_imports(study)
    assert {
        "trade_rl.simulation.stateful.hyperliquid_partition_episode",
        "trade_rl.evaluation.comparison.bootstrap",
        "trade_rl.evaluation.experiments.credit_study_samples",
    } <= collect_imports(samples)
    assert {
        "trade_rl.evaluation.experiments.store",
        "trade_rl.evaluation.experiments.hyperliquid_partition_study",
        "trade_rl.evaluation.experiments.hyperliquid_partition_experiment_contract",
    } <= collect_imports(experiment)
    for path in (study, samples, experiment, contract):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(path)
            for prefix in (
                "torch",
                "stable_baselines3",
                "trade_rl.integrations",
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
            )
        )


def test_owned_collateral_risk_and_allocation_delegate_to_existing_native_owners():
    product = PACKAGE / "simulation" / "product_accounts"
    stateful = PACKAGE / "simulation" / "stateful"
    exposure = product / "collateral_exposure.py"
    allocation = stateful / "multi_collateral_allocation.py"
    assert "trade_rl.simulation.product_accounts.reservation" in collect_imports(
        exposure
    )
    assert (
        "trade_rl.simulation.product_accounts.collateral_exposure"
        in collect_imports(product / "collateral_event.py")
    )
    assert {
        "trade_rl.simulation.stateful.multi_collateral_session",
        "trade_rl.simulation.product_accounts.collateral_conversion",
        "trade_rl.simulation.product_accounts.collateral_exposure",
    } <= collect_imports(allocation)
    for path in (exposure, allocation):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(path)
            for prefix in (
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.data",
                "trade_rl.evaluation",
                "trade_rl.integrations",
                "torch",
                "stable_baselines3",
            )
        )


def test_joint_allocation_reuses_native_episode_and_actor_journal():
    episode = PACKAGE / "simulation" / "stateful" / "multi_collateral_episode.py"
    actions = PACKAGE / "strategies" / "rl" / "multi_collateral_actions.py"
    gym = PACKAGE / "strategies" / "rl" / "multi_collateral_env.py"
    samples = (
        PACKAGE / "evaluation" / "experiments" / "multi_collateral_study_samples.py"
    )
    assert (
        "trade_rl.simulation.stateful.multi_collateral_allocation"
        in collect_imports(episode)
    )
    assert "trade_rl.strategies.portfolio_policy_codec" in collect_imports(actions)
    assert "trade_rl.strategies.rl.multi_collateral_actions" in collect_imports(gym)
    assert "trade_rl.strategies.rl.multi_collateral_actions" in collect_imports(samples)
    for path in (episode, actions, gym, samples):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(path)
            for prefix in (
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.integrations",
                "torch",
                "stable_baselines3",
            )
        )


def test_external_clearing_reuses_native_owners_without_automatic_learning_route():
    product = PACKAGE / "simulation" / "product_accounts"
    stateful = PACKAGE / "simulation" / "stateful"
    futures = product / "liquidation_clearing.py"
    credit = product / "credit_clearing.py"
    partition = stateful / "hyperliquid_partition_clearing.py"
    assert {
        "trade_rl.simulation.product_accounts.futures",
        "trade_rl.simulation.product_accounts.reservation",
        "trade_rl.simulation.product_accounts.liquidation",
        "trade_rl.simulation.product_accounts.event_tape",
    } <= collect_imports(futures)
    assert "trade_rl.simulation.product_accounts.credit_reservation" in collect_imports(
        credit
    )
    assert {
        "trade_rl.simulation.product_accounts.liquidation_clearing",
        "trade_rl.simulation.stateful.hyperliquid_collateral_session",
    } <= collect_imports(partition)
    for path in (futures, credit, partition):
        assert not any(
            within_module(module, prefix)
            for module in collect_imports(path)
            for prefix in (
                "trade_rl.simulation.accounting",
                "trade_rl.simulation.execution",
                "trade_rl.strategies",
                "trade_rl.evaluation",
                "trade_rl.integrations",
                "torch",
                "stable_baselines3",
            )
        )
    for path in (
        product / "event.py",
        product / "isolated_event.py",
        product / "collateral_event.py",
        product / "credit_event.py",
        stateful / "hyperliquid_partition_episode.py",
        stateful / "multi_collateral_episode.py",
    ):
        assert not any(
            module.endswith(
                (
                    "liquidation_clearing",
                    "credit_clearing",
                    "hyperliquid_partition_clearing",
                )
            )
            for module in collect_imports(path)
        )


def test_clearing_registry_persists_only_native_replayed_batch_transitions():
    batch = PACKAGE / "simulation" / "stateful" / "clearing_batch.py"
    registry = PACKAGE / "evaluation" / "clearing_registry.py"
    assert {
        "trade_rl.simulation.product_accounts.liquidation_clearing",
        "trade_rl.simulation.product_accounts.credit_clearing",
        "trade_rl.simulation.product_accounts.event",
        "trade_rl.simulation.product_accounts.event_tape",
    } <= collect_imports(batch)
    assert not {"sqlite3", "psycopg"} & collect_imports(batch)
    assert "sqlite3" not in collect_imports(registry)
    assert {
        "psycopg",
        "trade_rl.simulation.stateful.clearing_batch",
        "trade_rl.artifacts.canonical",
    } <= collect_imports(registry)
    assert not any(
        within_module(module, prefix)
        for module in collect_imports(registry)
        for prefix in (
            "trade_rl.simulation.accounting",
            "trade_rl.simulation.execution",
            "trade_rl.integrations",
            "trade_rl.strategies",
            "torch",
            "stable_baselines3",
        )
    )
    assert not _offenders(
        PACKAGE / "strategies", ("trade_rl.simulation.stateful.clearing_batch",)
    )


def test_clearing_product_clock_delegates_native_interest_funding_and_liquidation():
    clock = PACKAGE / "simulation" / "stateful" / "clearing_product_clock.py"
    batch = PACKAGE / "simulation" / "stateful" / "clearing_batch.py"
    assert {
        "trade_rl.simulation.product_accounts.credit_event",
        "trade_rl.simulation.product_accounts.credit_tape",
        "trade_rl.simulation.product_accounts.collateral_event",
        "trade_rl.simulation.product_accounts.collateral_tape",
    } <= collect_imports(clock)
    assert not {"sqlite3", "psycopg"} & collect_imports(clock)
    assert {
        "trade_rl.simulation.stateful.clearing_product_clock",
        "trade_rl.simulation.product_accounts.collateral_conversion",
    } <= collect_imports(batch)


def test_clearing_capital_uses_paired_native_accounts_and_no_strategy_authority():
    capital = PACKAGE / "simulation" / "product_accounts" / "clearing_capital.py"
    batch = PACKAGE / "simulation" / "stateful" / "clearing_batch.py"
    assert {
        "trade_rl.simulation.product_accounts.credit_clearing",
        "trade_rl.simulation.product_accounts.liquidation_clearing",
        "trade_rl.simulation.product_accounts.reservation",
    } <= collect_imports(capital)
    assert not {"sqlite3", "psycopg"} & collect_imports(capital)
    assert "trade_rl.simulation.product_accounts.clearing_capital" in collect_imports(
        batch
    )
    assert not _offenders(
        PACKAGE / "strategies",
        ("trade_rl.simulation.product_accounts.clearing_capital",),
    )


def test_documented_priority_is_opt_in_and_uses_native_liquidation_owners():
    profile = PACKAGE / "simulation" / "product_accounts" / "hyperliquid_documented.py"
    batch = PACKAGE / "simulation" / "stateful" / "clearing_batch.py"
    assert "trade_rl.simulation.product_accounts.futures" in collect_imports(profile)
    assert {
        "trade_rl.simulation.product_accounts.hyperliquid_documented",
        "trade_rl.simulation.product_accounts.liquidation_clearing",
        "trade_rl.simulation.product_accounts.event",
    } <= collect_imports(batch)
    assert not _offenders(
        PACKAGE / "strategies",
        ("trade_rl.simulation.product_accounts.hyperliquid_documented",),
    )


def test_binance_interest_clock_keeps_native_credit_ledger_and_opt_in_boundary():
    clock = PACKAGE / "simulation" / "product_accounts" / "binance_interest.py"
    event = PACKAGE / "simulation" / "product_accounts" / "credit_event.py"
    assert "trade_rl.simulation.product_accounts.binance_interest" in collect_imports(
        event
    )
    assert "trade_rl.simulation.product_accounts.credit_reservation" in collect_imports(
        event
    )
    assert not any(
        within_module(module, prefix)
        for module in collect_imports(clock)
        for prefix in (
            "trade_rl.simulation.stateful",
            "trade_rl.evaluation",
            "trade_rl.strategies",
            "trade_rl.integrations",
            "psycopg",
            "sqlite3",
        )
    )
    assert not _offenders(
        PACKAGE / "strategies",
        ("trade_rl.simulation.product_accounts.binance_interest",),
    )
