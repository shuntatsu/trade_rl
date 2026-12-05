from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
TARGET_TEST = "tests/evaluation/test_portfolio_family_comparison.py"
ATTEMPT_TEST = "tests/evaluation/test_portfolio_family_attempt.py"
SCENARIO_ATTEMPT_TEST = "tests/evaluation/test_portfolio_family_scenario_attempt_v2.py"
SCENARIO_REPLAY_TEST = "tests/evaluation/test_portfolio_family_scenario_replay_v2.py"
MANIFEST_TEST = "tests/evaluation/experiments/test_four_family_input_manifest.py"
PROBABILITY_PROBE_TEST = "tests/tools/test_issue810_portfolio_probability_probe.py"


def test_ppo_runtime_runs_four_family_actual_ppo_integration() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]

    assert (
        "- name: Install PPO runtime\n        run: uv sync --extra dev --extra train-sb3"
        in job
    )
    integration_step = job.split("      - name: Real SB3 PPO integration\n", 1)[1]
    command_match = re.search(r"^        run: (.+)$", integration_step, re.MULTILINE)

    assert command_match is not None
    selected_tests = command_match.group(1).split()
    assert TARGET_TEST in selected_tests
    assert ATTEMPT_TEST in selected_tests
    assert SCENARIO_ATTEMPT_TEST in selected_tests
    assert SCENARIO_REPLAY_TEST in selected_tests
    assert MANIFEST_TEST in selected_tests
    assert "tests/evaluation/test_hyperliquid_published_comparison.py" in selected_tests
    assert "tests/evaluation/experiments/test_hyperliquid_study.py" in selected_tests
    assert (
        "tests/evaluation/experiments/test_hyperliquid_experiment.py" in selected_tests
    )
    assert PROBABILITY_PROBE_TEST not in selected_tests


def test_ppo_runtime_requires_credit_gym_actual_learning():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/strategies/rl/" in job
    assert '--junitxml="$RUNNER_TEMP/ppo-runtime.xml"' in job
    assert '"test_credit_gym"' in job
    assert '"test_real_sb3_ppo_learning_and_checkpoint_smoke"' in job
    assert "assert len(credit) == 1" in job
    assert "credit[0].find(tag)" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_credit_bundle_actual_training():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/strategies/rl/" in job
    assert '"test_credit_bundle"' in job
    assert '"test_real_credit_bundle_fit_and_verified_later_replay"' in job
    assert "assert len(credit_bundle) == 1" in job
    assert "credit_bundle[0].find(tag)" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_binance_hourly_credit_actual_training():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/strategies/rl/" in job
    assert '"test_binance_credit_runtime"' in job
    assert (
        '"test_real_binance_hourly_credit_bundle_fit_and_verified_later_replay"' in job
    )
    assert "assert len(binance_credit) == 1" in job
    assert "binance_credit[0].find(tag)" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_hourly_published_raw_fitted_and_study():
    job = (
        WORKFLOW.read_text(encoding="utf-8")
        .split("  ppo-runtime:\n", 1)[1]
        .split("  market-store:\n", 1)[0]
    )
    assert "tests/evaluation/test_binance_credit_published.py" in job
    for name in (
        "test_real_hourly_published_credit_comparison_and_reverification[False]",
        "test_real_hourly_published_credit_comparison_and_reverification[True]",
        "test_real_hourly_published_credit_seed_study_and_reverification",
        "test_real_hourly_fractional_credit_controlled_experiment",
    ):
        assert f'"{name}"' in job
    assert "assert len(hourly_published) == 4" in job
    assert "case.find(tag)" in job and '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_published_credit_raw_and_feature_fit():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/evaluation/test_credit_published_comparison.py" in job
    assert '"test_credit_published_comparison"' in job
    assert '"test_real_published_credit_feature_fit_comparison_and_verify"' in job
    assert '"test_published_raw_mode_real_bundle_comparison"' in job
    assert "assert len(published_credit) == 2" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_actual_credit_seed_study():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/evaluation/experiments/test_credit_study.py" in job
    assert '"test_credit_study"' in job
    assert '"test_real_credit_seed_study_preparation_run_and_reverification"' in job
    assert "assert len(credit_study) == 1" in job
    assert "credit_study[0].find(tag)" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_actual_credit_experiment_and_failure():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/evaluation/experiments/test_credit_experiment.py" in job
    assert '"test_credit_experiment"' in job
    assert '"test_real_credit_registered_experiment_and_freeze_replayed"' in job
    assert '"test_real_failed_child_prefix_is_retained_without_selection"' in job
    assert "assert len(credit_experiment) == 2" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_multi_collateral_features_and_comparison():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/evaluation/test_multi_collateral_published_comparison.py" in job
    assert '"test_multi_collateral_features"' in job
    assert '"test_real_published_fitted_bundle_and_frozen_later_replay"' in job
    assert "assert len(multi_features) == 1" in job
    assert '"test_real_published_multi_collateral_comparison[False]"' in job
    assert '"test_real_published_multi_collateral_comparison[True]"' in job
    assert "assert len(multi_comparison) == 2" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_actual_dynamic_credit_bundle():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/evaluation/test_credit_dynamic_published.py" in job
    assert '"test_credit_dynamic_published"' in job
    assert '"test_real_dynamic_credit_published_ppo_bundle_and_replay"' in job
    assert "assert len(dynamic_credit) == 1" in job
    assert "dynamic_credit[0].find(tag)" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_actual_multi_collateral_seed_study():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/evaluation/experiments/test_multi_collateral_study.py" in job
    assert '"test_multi_collateral_study"' in job
    assert (
        '"test_real_multi_collateral_seed_study_preparation_run_and_reverification"'
        in job
    )
    assert "assert len(multi_study) == 1" in job
    assert "multi_study[0].find(tag)" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_actual_multi_collateral_experiment_and_failure():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/evaluation/experiments/test_multi_collateral_experiment.py" in job
    assert '"test_multi_collateral_experiment"' in job
    assert (
        '"test_real_multi_collateral_registered_experiment_and_freeze_replayed[budget]"'
        in job
    )
    assert (
        '"test_real_multi_collateral_registered_experiment_and_freeze_replayed[features]"'
        in job
    )
    assert (
        '"test_real_multi_collateral_failed_child_prefix_is_retained_without_selection"'
        in job
    )
    assert "assert len(multi_experiment) == 3" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_actual_partition_ppo():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/strategies/rl/" in job
    assert '"test_hyperliquid_partition_gym"' in job
    assert '"test_real_sb3_partition_ppo_learning_and_checkpoint_smoke"' in job
    assert "assert len(partition_gym) == 1" in job
    assert "partition_gym[0].find(tag)" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_actual_partition_raw_and_published_bundles():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/strategies/rl/" in job
    assert '"test_hyperliquid_partition_bundle"' in job
    assert '"test_real_partition_bundle_fit_verified_later_replay"' in job
    assert '"test_real_published_partition_bundle_with_independent_dataset_pins"' in job
    assert "assert len(partition_bundles) == 2" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_partition_fitted_bundle_and_comparison():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/evaluation/test_hyperliquid_partition_published_comparison.py" in job
    assert '"test_real_partition_fitted_bundle_and_later_replay"' in job
    assert '"test_real_published_partition_comparison[False]"' in job
    assert '"test_real_published_partition_comparison[True]"' in job
    assert "assert len(partition_feature) == 1" in job
    assert "assert len(partition_comparison) == 2" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_partition_study_experiments():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/evaluation/experiments/test_hyperliquid_partition_study.py" in job
    assert (
        "tests/evaluation/experiments/test_hyperliquid_partition_experiment.py" in job
    )
    assert '"test_real_partition_seed_study_preparation_run_and_reverification"' in job
    assert (
        '"test_real_hyperliquid_partition_registered_experiment_and_freeze_replayed[budget]"'
        in job
    )
    assert (
        '"test_real_hyperliquid_partition_registered_experiment_and_freeze_replayed[features]"'
        in job
    )
    assert (
        '"test_real_hyperliquid_partition_failed_child_prefix_is_retained_without_selection"'
        in job
    )
    assert "assert len(partition_study) == 1" in job
    assert "assert len(partition_experiment) == 3" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_owned_collateral_risk_bundle():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/strategies/rl/" in job
    assert '"test_owned_collateral_risk_runtime"' in job
    assert '"test_real_owned_collateral_risk_bundle_and_published_later_replay"' in job
    assert "assert len(owned_risk) == 1" in job
    assert '("skipped", "failure", "error")' in job


def test_ppo_runtime_requires_joint_allocation_actual_ppo_and_study():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "tests/strategies/rl/" in job
    assert '"test_multi_collateral_joint_allocation"' in job
    for case in (
        "test_real_joint_allocation_ppo_published_comparison[False]",
        "test_real_joint_allocation_ppo_published_comparison[True]",
        "test_real_joint_fit_refuses_unsettled_new_collateral_and_preserves_receipt",
        "test_joint_source_drift_and_resealed_allocation_journal",
        "test_real_joint_allocation_seed_study_and_reverification",
        "test_joint_cpu_tensor_action_bridge_retains_strict_mask_boundary",
    ):
        assert f'"{case}"' in job
    assert "assert len(joint) == 6" in job
    assert '("skipped", "failure", "error")' in job


def test_full_software_ci_requires_dedicated_clearing_postgres():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  market-store:\n", 1)[1].split(
        "  main-integrated-software-verification:\n", 1
    )[0]
    assert "clearing-postgres:" in job
    assert "POSTGRES_DB: clearing_registry" in job
    assert "TRADE_RL_TEST_CLEARING_URL:" in job
    assert "tests/evaluation/test_clearing_registry.py" in job
    assert "test_real_process_concurrency_single_winner" in job
    assert "test_database_global_capital_claims_and_atomic_creation" in job
    assert "test_independent_batch_not_blocked_by_frontier_lock" in job
    assert "test_process_exit_before_commit_recovers_both_accounts" in job
    assert "test_process_exit_after_commit_exact_retry_is_idempotent" in job
    assert "test_clock_registry_native_history_restart_and_tamper" in job
    assert "test_clock_and_payment_share_one_postgres_frontier" in job
    assert "test_credit_clock_postgres_repayment_interest_and_restart" in job
    assert "test_capital_lifecycle_postgres_topup_retirement_replay_and_claims" in job
    assert "test_documented_owner_cooldown_postgres_replay" in job
    assert "test_binance_hourly_clearing_postgres_replay_and_repayment" in job
    assert "test_documented_ranked_adl_postgres_race_and_resealed_rank_refusal" in job
    assert "test_capital_lifecycle_postgres_activation_topup_race_and_crash" in job
    assert (
        "test_credit_capital_lifecycle_postgres_clock_and_in_kind_replenishment" in job
    )
    assert (
        "test_multi_clock_postgres_collateral_sale_shared_capacity_and_recovery" in job
    )
    assert (
        "test_clock_postgres_process_exit_before_commit_rolls_back_all_members" in job
    )
    assert '("skipped", "failure", "error")' in job
    assert "assert required <= names" in job
    assert (
        "market-store"
        in workflow.split("  pr-software-verification:\n", 1)[1].split(
            "  independent-review:\n", 1
        )[0]
    )


def test_ppo_runtime_requires_actual_m2_full_study():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("  ppo-runtime:\n", 1)[1].split("  market-store:\n", 1)[0]
    assert "uv sync --extra dev --extra train-sb3 --extra forecast-gbm --locked" in job
    assert (
        "tests/tools/test_m2_full_study_acceptance.py::test_real_full_study_publishes_and_reloads"
        in job
    )
    assert '"test_m2_full_study_acceptance"' in job
    assert '"test_real_full_study_publishes_and_reloads"' in job
    assert "assert len(m2) == 1" in job
    assert "m2[0].find(tag)" in job
    assert '("skipped", "failure", "error")' in job
