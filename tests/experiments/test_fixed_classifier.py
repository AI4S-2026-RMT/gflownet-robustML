import csv
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from gflownet_robustml.experiments.fixed_classifier import (
    Checkpoint,
    Schedule,
    run_experiment,
    run_method,
)
from gflownet_robustml.metrics import gradient_errors
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.reference import enumerate_reference
from gflownet_robustml.samplers import (
    ExactIndependentSampler,
    GFlowNetSampler,
    ImportanceSampler,
    MetropolisSampler,
    estimate_gradients,
)
from gflownet_robustml.seeding import make_rng

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
N, D = 6, 6


def compose_config(*overrides: str) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name="config", overrides=list(overrides))


def instance(gamma: float = 1.0):
    problem = BinaryClassificationProblem.generate(d=D, n=N, gamma=gamma, tau=0.6, seed=0)
    theta = np.random.default_rng(0).uniform(-1.5, 1.5, size=D)
    return problem, theta, enumerate_reference(problem, theta).gradients


def rng_for(i: int) -> np.random.Generator:
    return make_rng(0, 99, i)


# ---------------------------------------------------------------------- schedule


@pytest.mark.parametrize(
    "protocol, checkpoints",
    [
        ("sometimes", [Checkpoint(0, 1)]),
        ("fresh", []),
        ("fresh", [Checkpoint(-1, 1)]),
        ("fresh", [Checkpoint(0, 0)]),
        ("continuing", [Checkpoint(5, 1), Checkpoint(2, 1)]),
    ],
)
def test_invalid_schedules_are_rejected(protocol: str, checkpoints: list[Checkpoint]) -> None:
    with pytest.raises(ValueError):
        Schedule(protocol, tuple(checkpoints))  # type: ignore[arg-type]


def test_schedule_from_config() -> None:
    cfg = compose_config("experiment=study")
    schedule = Schedule.from_config(cfg.methods.gflownet.schedule)
    assert schedule.protocol == "continuing"
    assert schedule.checkpoints[0] == Checkpoint(160, 64)
    assert not schedule.requires_separable
    assert Schedule.from_config(cfg.methods.exact_independent.schedule).requires_separable


@pytest.mark.parametrize("profile, doublings", [("study", 6), ("scaling", 8)])
def test_every_method_spends_the_same_budget_ladder(profile: str, doublings: int) -> None:
    cfg = compose_config(f"experiment={profile}")
    n, d = 64, max(16, int(cfg.problem.d))
    assert len(cfg.methods) == 6
    for name, method in cfg.methods.items():
        schedule = Schedule.from_config(method.schedule)
        assert len(schedule.checkpoints) == doublings
        for k, cp in enumerate(schedule.checkpoints):
            u, s = cp.updates, cp.num_samples
            # loss evaluations per method, from the cost table of the plan
            if name == "exact_independent":
                loss = n * (d + 1)
            elif name == "importance":
                loss = n * s
            elif name.startswith("mcmc"):
                sampler = method.sampler
                loss = n * sampler.chains * (1 + u * sampler.steps_per_update) + n * s
                assert s % sampler.chains == 0
            else:
                loss = n + method.sampler.batch_size * u
                loss += n * s if method.sampler.reweight else 0
            # the exact sampler's fixed N (d + 1) is visible at the smallest budget
            tolerance = n * (d + 1) if name == "exact_independent" else 0.02 * 2 ** (15 + k)
            assert loss + 3 * n * s == pytest.approx(2 ** (15 + k), abs=tolerance), (name, k)


# ---------------------------------------------------------------------- run_method


def test_fresh_runs_charge_exactly_their_own_cost_and_report_true_errors() -> None:
    problem, theta, exact = instance()
    schedule = Schedule("fresh", (Checkpoint(0, 16), Checkpoint(0, 4096)))
    factory = lambda p, rng: ImportanceSampler(p, rng)  # noqa: E731
    records = run_method("importance", problem, theta, exact, factory, schedule, rng_for)
    assert [(r.loss_evaluations, r.gradient_evaluations) for r in records] == [
        (N * 16, N * 16),
        (N * 4096, N * 4096),
    ]
    assert records[1].error_per_observation < records[0].error_per_observation
    assert 0 < records[0].ess_fraction <= 1
    assert np.isnan(records[0].acceptance_rate) and np.isnan(records[0].training_loss)
    # the reported error is the error of an independent re-run with the same random stream
    sampler = ImportanceSampler(problem, rng_for(0))
    estimate = estimate_gradients(problem, theta, sampler.sample(theta, 16))
    assert records[0].error_per_observation == pytest.approx(
        gradient_errors(estimate, exact).per_observation
    )


def test_fresh_mcmc_cost_includes_initialization_burn_in_and_every_proposal() -> None:
    problem, theta, exact = instance()
    chains, steps = 8, 16
    schedule = Schedule("fresh", (Checkpoint(2, 64),))
    factory = lambda p, rng: MetropolisSampler(p, rng, chains=chains, steps_per_update=steps)  # noqa: E731
    (record,) = run_method("mcmc", problem, theta, exact, factory, schedule, rng_for)
    per_transition = N * chains
    expected = per_transition * (1 + 2 * steps + 64 // chains)
    assert record.loss_evaluations == expected
    assert record.gradient_evaluations == N * 64
    assert 0 < record.acceptance_rate < 1


def test_exact_independent_cost_is_d_plus_one_evaluations_per_observation() -> None:
    problem, theta, exact = instance(gamma=0.0)
    schedule = Schedule("fresh", (Checkpoint(0, 2000),))
    factory = lambda p, rng: ExactIndependentSampler(p, rng)  # noqa: E731
    (record,) = run_method("exact", problem, theta, exact, factory, schedule, rng_for)
    assert record.loss_evaluations == N * (D + 1)
    assert record.gradient_evaluations == N * 2000


def test_continuing_runs_carry_the_training_prefix_but_not_earlier_estimates() -> None:
    problem, theta, exact = instance()
    batch, samples = 16, 20
    schedule = Schedule(
        "continuing", (Checkpoint(5, samples), Checkpoint(5, samples), Checkpoint(12, samples))
    )
    factory = lambda p, rng: GFlowNetSampler(p, rng, batch_size=batch)  # noqa: E731
    records = run_method("gflownet", problem, theta, exact, factory, schedule, rng_for)
    # N clean-input offsets once, then `batch` loss evaluations per training update so far
    assert [r.loss_evaluations for r in records] == [N + 5 * batch, N + 5 * batch, N + 12 * batch]
    # every checkpoint pays for its own estimate only (never cumulative)
    assert {r.gradient_evaluations for r in records} == {N * samples}
    assert all(np.isfinite(r.training_loss) for r in records)
    assert records[2].seconds > records[0].seconds * 0.5  # sanity: later prefix is not free


def test_continuing_reweighted_runs_charge_their_log_weights_to_each_checkpoint_only() -> None:
    # Regression: the estimate used to run with the training tracker paused, so the N * S
    # log-weights the reweighted GFlowNet evaluates inside `sample` were never counted.
    problem, theta, exact = instance()
    batch, samples = 16, 20
    schedule = Schedule(
        "continuing", (Checkpoint(5, samples), Checkpoint(5, samples), Checkpoint(12, samples))
    )
    rows = {}
    for reweight in (False, True):
        factory = lambda p, rng, r=reweight: GFlowNetSampler(p, rng, batch_size=batch, reweight=r)  # noqa: E731
        rows[reweight] = run_method("g", problem, theta, exact, factory, schedule, rng_for)
    # same seed: identical training, so the only difference is the estimate's log-weights,
    # charged once per checkpoint and never carried forward
    assert [r.loss_evaluations for r in rows[True]] == [
        r.loss_evaluations + N * samples for r in rows[False]
    ]
    assert [r.gradient_evaluations for r in rows[True]] == [N * samples] * 3
    assert all(0 < r.ess_fraction <= 1 for r in rows[True])
    assert all(np.isnan(r.ess_fraction) for r in rows[False])


# ---------------------------------------------------------------------- run_experiment


SMALL = ("problem.d=6", "problem.n=6", "experiment=smoke")


def read_rows(path: Path) -> list[dict[str, str]]:
    with (path / "metrics.csv").open() as handle:
        return list(csv.DictReader(handle))


def test_experiment_writes_results_and_skips_methods_that_do_not_apply(tmp_path: Path) -> None:
    cfg = compose_config(*SMALL, "problem.gamma=1")
    records = run_experiment(cfg, tmp_path)
    rows = read_rows(tmp_path)
    # smoke schedules: importance 2, mcmc_individual 2, mcmc_joint 2, gflownet 5 and
    # gflownet_reweighted 5 checkpoints; exact_independent (2) is skipped (gamma = 1)
    assert len(rows) == len(records) == 2 + 2 + 2 + 5 + 5
    assert {r["method"] for r in rows} == {
        "importance",
        "mcmc_individual",
        "mcmc_joint",
        "gflownet",
        "gflownet_reweighted",
    }
    assert {"d", "gamma", "tau", "seed", "method", "loss_evaluations", "error_averaged"} <= set(
        rows[0]
    )
    assert (tmp_path / "reference.npz").is_file()
    reference = (tmp_path / "reference.yaml").read_text()
    assert "objective" in reference and "reference_seconds" in reference


def test_experiment_includes_the_exact_sampler_when_separable(tmp_path: Path) -> None:
    run_experiment(compose_config(*SMALL, "problem.gamma=0"), tmp_path)
    assert "exact_independent" in {r["method"] for r in read_rows(tmp_path)}


def test_experiment_is_reproducible_apart_from_wall_clock(tmp_path: Path) -> None:
    cfg = compose_config(*SMALL, "seed=3")
    outputs = []
    for run in ("a", "b"):
        run_experiment(cfg, tmp_path / run)
        outputs.append(
            [{k: v for k, v in r.items() if k != "seconds"} for r in read_rows(tmp_path / run)]
        )
    assert outputs[0] == outputs[1]


def test_all_methods_see_the_same_instance_and_predictor(tmp_path: Path) -> None:
    run_experiment(compose_config(*SMALL), tmp_path)
    reference = np.load(tmp_path / "reference.npz")
    problem = BinaryClassificationProblem.generate(d=6, n=6, gamma=1.0, tau=0.5, seed=0)
    exact = enumerate_reference(problem, reference["theta"])
    np.testing.assert_allclose(reference["gradients"], exact.gradients)


def test_large_separable_problems_use_the_per_bit_reference(tmp_path: Path) -> None:
    # 2**32 perturbations cannot be enumerated, so finishing shows which reference ran
    run_experiment(compose_config(*SMALL, "problem.d=32", "problem.gamma=0"), tmp_path)
    assert np.load(tmp_path / "reference.npz")["gradients"].shape == (6, 32)


def test_large_non_separable_problems_are_refused(tmp_path: Path) -> None:
    cfg = compose_config(*SMALL, "problem.d=17", "problem.gamma=1")
    with pytest.raises(ValueError, match="non-separable"):
        run_experiment(cfg, tmp_path)
