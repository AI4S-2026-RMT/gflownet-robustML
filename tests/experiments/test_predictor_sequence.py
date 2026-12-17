import csv
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from gflownet_robustml.experiments.predictor_sequence import (
    Arm,
    PredictorPath,
    gradient_path,
    run_arm,
    run_experiment,
)
from gflownet_robustml.problems import BinaryClassificationProblem
from gflownet_robustml.problems.base import Array, Problem
from gflownet_robustml.reference import conditional_distribution, enumerate_reference
from gflownet_robustml.samplers import (
    GFlowNetSampler,
    ImportanceSampler,
    MetropolisSampler,
    Sampler,
    Samples,
)
from gflownet_robustml.seeding import make_rng

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
N, D = 6, 6
STEPS, LENGTH = 3, 0.3


def compose_config(*overrides: str) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name="config", overrides=list(overrides))


def make_problem(gamma: float = 1.0) -> BinaryClassificationProblem:
    return BinaryClassificationProblem.generate(d=D, n=N, gamma=gamma, tau=0.6, seed=0)


def theta0() -> Array:
    return np.random.default_rng(0).uniform(-1.5, 1.5, size=D)


@pytest.fixture(scope="module")
def problem() -> BinaryClassificationProblem:
    return make_problem()


@pytest.fixture(scope="module")
def path(problem: BinaryClassificationProblem) -> PredictorPath:
    return gradient_path(problem, theta0(), STEPS, LENGTH)


def rng_for(t: int) -> np.random.Generator:
    return make_rng(0, 99, t)


# ---------------------------------------------------------------------- gradient_path


def test_path_follows_normalized_descent_on_the_exact_objective(
    problem: BinaryClassificationProblem, path: PredictorPath
) -> None:
    assert path.thetas.shape == (STEPS + 1, D) and path.steps == STEPS
    np.testing.assert_array_equal(path.thetas[0], theta0())
    gradient = enumerate_reference(problem, path.thetas[0]).average_gradient  # independent call
    np.testing.assert_allclose(
        path.thetas[1], path.thetas[0] - LENGTH * gradient / np.linalg.norm(gradient)
    )
    np.testing.assert_allclose(np.linalg.norm(np.diff(path.thetas, axis=0), axis=1), LENGTH)


def test_path_decreases_the_objective_at_the_rate_given_by_the_gradient(
    problem: BinaryClassificationProblem,
) -> None:
    # first-order check, independent of the path code: F(theta - h g/|g|) ~ F(theta) - h |g|
    h = 1e-4
    short = gradient_path(problem, theta0(), 1, h)
    gradient = short.references[0].average_gradient
    drop = short.references[0].objective - short.references[1].objective
    assert drop == pytest.approx(h * np.linalg.norm(gradient), rel=1e-2)


def test_path_stays_in_the_parameter_box_and_reports_the_realised_step(
    problem: BinaryClassificationProblem,
) -> None:
    long = gradient_path(problem, theta0(), 2, 50.0)
    assert np.abs(long.thetas).max() <= 2.0
    assert np.linalg.norm(long.thetas[1] - long.thetas[0]) < 50.0


def test_path_without_steps_is_just_the_start(problem: BinaryClassificationProblem) -> None:
    only = gradient_path(problem, theta0(), 0, 0.1)
    assert only.steps == 0 and only.thetas.shape == (1, D)


@pytest.mark.parametrize("steps, length", [(-1, 0.1), (2, 0.0), (2, -1.0)])
def test_path_validates_arguments(
    problem: BinaryClassificationProblem, steps: int, length: float
) -> None:
    with pytest.raises(ValueError):
        gradient_path(problem, theta0(), steps, length)


# ---------------------------------------------------------------------- Arm


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "sometimes", "updates": 0, "num_samples": 1},
        {"mode": "fresh", "updates": -1, "num_samples": 1},
        {"mode": "fresh", "updates": 0, "num_samples": 0},
        {"mode": "fresh", "updates": 0, "num_samples": 1, "initial_updates": 2},
        {"mode": "reuse", "updates": 0, "num_samples": 1, "initial_updates": -1},
    ],
)
def test_arm_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        Arm(**kwargs)


def test_arm_updates_at_uses_initial_updates_only_for_the_first_reuse_step() -> None:
    reuse = Arm("reuse", updates=2, num_samples=8, initial_updates=7)
    assert [reuse.updates_at(t) for t in range(3)] == [7, 2, 2]
    assert Arm("reuse", updates=2, num_samples=8).updates_at(0) == 2
    assert Arm("fresh", updates=2, num_samples=8).updates_at(0) == 2


def test_arm_from_config() -> None:
    cfg = compose_config("experiment=sequence_study")
    arm = Arm.from_config(cfg.methods.gflownet_b65k_reuse.arm)
    assert arm == Arm("reuse", updates=20, num_samples=128, initial_updates=320)
    assert Arm.from_config(cfg.methods.exact_independent_b65k_fresh.arm).requires_separable


# ---------------------------------------------------------------------- run_arm


def test_fresh_importance_pays_the_same_every_step_and_cumulates(
    problem: BinaryClassificationProblem, path: PredictorPath
) -> None:
    samples = 32
    arm = Arm("fresh", updates=0, num_samples=samples)
    factory = lambda p, rng: ImportanceSampler(p, rng)  # noqa: E731
    records = run_arm("is", problem, path, arm, factory, rng_for)
    assert [r.step for r in records] == list(range(STEPS + 1))
    assert {r.loss_evaluations for r in records} == {N * samples}
    assert [r.cumulative_loss_evaluations for r in records] == [
        N * samples * (t + 1) for t in range(STEPS + 1)
    ]
    assert {r.gradient_evaluations for r in records} == {N * samples}
    np.testing.assert_allclose(
        np.cumsum([r.seconds for r in records]), [r.cumulative_seconds for r in records]
    )
    assert [r.objective for r in records] == [ref.objective for ref in path.references]
    np.testing.assert_allclose([r.theta_step for r in records], [0, *[LENGTH] * STEPS])


def mcmc_cost(updates: int, samples: int, chains: int = 8, steps_per_update: int = 16) -> int:
    """Loss evaluations of one MCMC step derived from the sampler's documented cost rules:
    re-weighting the current states (N*chains, once per new predictor), N*chains per transition."""
    return N * chains * (1 + updates * steps_per_update) + N * samples


def test_mcmc_reuse_skips_the_burn_in_and_builds_one_sampler(
    problem: BinaryClassificationProblem, path: PredictorPath
) -> None:
    samples = 16
    builds = {"fresh": 0, "reuse": 0}

    def factory_for(mode: str):
        def factory(p: Problem, rng: np.random.Generator) -> Sampler:
            builds[mode] += 1
            return MetropolisSampler(p, rng)

        return factory

    fresh = run_arm("m", problem, path, Arm("fresh", 1, samples), factory_for("fresh"), rng_for)
    reuse = run_arm(
        "m",
        problem,
        path,
        Arm("reuse", 0, samples, initial_updates=1),
        factory_for("reuse"),
        rng_for,
    )
    assert builds == {"fresh": STEPS + 1, "reuse": 1}
    assert [r.loss_evaluations for r in fresh] == [mcmc_cost(1, samples)] * (STEPS + 1)
    assert [r.loss_evaluations for r in reuse] == [
        mcmc_cost(1, samples),
        *[mcmc_cost(0, samples)] * STEPS,
    ]
    assert reuse[-1].cumulative_loss_evaluations == sum(r.loss_evaluations for r in reuse)
    assert reuse[-1].cumulative_loss_evaluations < fresh[-1].cumulative_loss_evaluations


def test_gflownet_reuse_continues_training_across_predictors(
    problem: BinaryClassificationProblem, path: PredictorPath
) -> None:
    batch, samples = 16, 20
    factory = lambda p, rng: GFlowNetSampler(p, rng, batch_size=batch)  # noqa: E731
    arm = Arm("reuse", updates=3, num_samples=samples, initial_updates=8)
    records = run_arm("g", problem, path, arm, factory, rng_for)
    # every new predictor re-evaluates the N clean-input offsets, then `batch` loss evaluations
    # per training update
    assert [r.loss_evaluations for r in records] == [N + 8 * batch, *[N + 3 * batch] * STEPS]
    assert {r.gradient_evaluations for r in records} == {N * samples}  # estimate paid every step
    assert all(np.isfinite(r.training_loss) for r in records)


def test_gflownet_reweighted_reuse_pays_its_log_weights_at_every_predictor(
    problem: BinaryClassificationProblem, path: PredictorPath
) -> None:
    batch, samples = 16, 20
    arm = Arm("reuse", updates=3, num_samples=samples, initial_updates=8)
    rows = {}
    for reweight in (False, True):
        factory = lambda p, rng, r=reweight: GFlowNetSampler(p, rng, batch_size=batch, reweight=r)  # noqa: E731
        rows[reweight] = run_arm("g", problem, path, arm, factory, rng_for)
    # identical training (same seed); the reweighted estimate adds N * S log-weights per step
    assert [r.loss_evaluations for r in rows[True]] == [
        r.loss_evaluations + N * samples for r in rows[False]
    ]


class OracleSampler(Sampler):
    """Test-only sampler that draws exactly from the enumerated target at the *given* theta."""

    def __init__(
        self, problem: Problem, rng: np.random.Generator, exact: BinaryClassificationProblem
    ):
        super().__init__(problem, rng)
        self.exact = exact

    def sample(self, theta: Array, num_samples: int) -> Samples:
        rows = []
        for i in range(self.exact.num_observations):
            dist = conditional_distribution(self.exact, theta, i)
            picks = self.rng.choice(len(dist.probabilities), size=num_samples, p=dist.probabilities)
            rows.append(dist.perturbations[picks])
        return Samples(x=np.stack(rows))


@pytest.mark.parametrize("mode", ["fresh", "reuse"])
def test_errors_are_measured_against_the_reference_of_the_current_predictor(
    problem: BinaryClassificationProblem, mode: str
) -> None:
    # With a long path the exact gradients move a lot; a perfect sampler has small error at every
    # step only if each step is compared with its own reference (not the first or the previous one).
    long = gradient_path(problem, theta0(), 4, 1.0)
    moved = np.linalg.norm(long.references[4].gradients - long.references[0].gradients)
    assert moved > 0.3 * np.linalg.norm(
        long.references[0].gradients
    )  # sanity: path moves gradients
    factory = lambda p, rng: OracleSampler(p, rng, problem)  # noqa: E731
    arm = Arm(mode, updates=0, num_samples=4000)  # type: ignore[arg-type]
    records = run_arm("oracle", problem, long, arm, factory, rng_for)
    # measured max 0.026 (fresh) / 0.022 (reuse) with 4000 draws;
    # stale references would give errors of order `moved`
    assert max(r.error_averaged for r in records) < 0.1


# ---------------------------------------------------------------------- run_experiment


SMALL = ("problem.d=6", "problem.n=6", "experiment=sequence_smoke")


def read_rows(path: Path) -> list[dict[str, str]]:
    with (path / "sequence.csv").open() as handle:
        return list(csv.DictReader(handle))


def test_experiment_writes_results_and_skips_methods_that_do_not_apply(tmp_path: Path) -> None:
    records = run_experiment(compose_config(*SMALL, "problem.gamma=1"), tmp_path)
    rows = read_rows(tmp_path)
    # 7 arms (exact_independent_fresh is skipped at gamma = 1) x 4 predictors
    assert len(rows) == len(records) == 7 * 4
    assert "exact_independent_fresh" not in {r["method"] for r in rows}
    assert {"d", "gamma", "tau", "seed", "steps", "step_length", "mode", "step"} <= set(rows[0])
    saved = np.load(tmp_path / "path.npz")
    assert saved["thetas"].shape == (4, 6) and saved["gradients"].shape == (4, 6, 6)
    assert saved["objective"].shape == (4,)


def test_experiment_includes_the_exact_arm_when_separable(tmp_path: Path) -> None:
    run_experiment(compose_config(*SMALL, "problem.gamma=0"), tmp_path)
    assert "exact_independent_fresh" in {r["method"] for r in read_rows(tmp_path)}


def test_experiment_is_reproducible_apart_from_wall_clock(tmp_path: Path) -> None:
    cfg = compose_config(*SMALL, "seed=3")
    outputs = []
    for run in ("a", "b"):
        run_experiment(cfg, tmp_path / run)
        outputs.append(
            [{k: v for k, v in r.items() if "seconds" not in k} for r in read_rows(tmp_path / run)]
        )
    assert outputs[0] == outputs[1]


def test_all_arms_follow_the_same_path(tmp_path: Path) -> None:
    run_experiment(compose_config(*SMALL), tmp_path)
    rows = read_rows(tmp_path)
    for column in ("objective", "theta_step"):
        per_method = {
            m: [r[column] for r in rows if r["method"] == m] for m in {r["method"] for r in rows}
        }
        assert len({tuple(v) for v in per_method.values()}) == 1


def test_study_arms_spend_the_stated_budget_and_reuse_trains_less() -> None:
    cfg = compose_config("experiment=sequence_study")
    n, d = 64, int(cfg.problem.d)
    budgets = {"b16k": 2**14, "b65k": 2**16, "b262k": 2**18}
    assert len(cfg.methods) == len(budgets) * (2 + 4 * 2)
    for name, method in cfg.methods.items():
        sampler_name, tag, mode = name.rsplit("_", 2)
        arm = Arm.from_config(method.arm)
        assert arm.mode == mode
        u, s = arm.updates_at(0), arm.num_samples
        # loss evaluations at the first predictor, from the cost table of the plan
        if sampler_name == "exact_independent":
            loss = n * (d + 1)
        elif sampler_name == "importance":
            loss = n * s
        elif sampler_name.startswith("mcmc"):
            loss = n * method.sampler.chains * (1 + u * method.sampler.steps_per_update) + n * s
        else:
            loss = n + method.sampler.batch_size * u
            loss += n * s if method.sampler.reweight else 0
        # 4%: at 16k the N * chains evaluation of the MCMC chain starts is 3% of the budget
        tolerance = n * (d + 1) if sampler_name == "exact_independent" else 0.04 * budgets[tag]
        assert loss + 3 * n * s == pytest.approx(budgets[tag], abs=tolerance), name
        if mode == "reuse":
            fresh = Arm.from_config(cfg.methods[f"{sampler_name}_{tag}_fresh"].arm)
            assert (u, s) == (fresh.updates, fresh.num_samples)
            assert arm.updates_at(1) == (0 if sampler_name.startswith("mcmc") else u // 16)
