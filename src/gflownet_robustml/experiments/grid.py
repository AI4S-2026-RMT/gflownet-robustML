"""Sequential grid execution so methods do not contend for wall-clock resources."""

from __future__ import annotations

import itertools
import json
import logging
import time
import zipfile
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from gflownet_robustml.experiments.fixed import run_fixed
from gflownet_robustml.metadata import write_metadata

log = logging.getLogger(__name__)


def run_grid(cfg: DictConfig, output_dir: Path) -> None:
    """Run the declared grid, recording successes and failures in an append-only ledger."""
    config_root = Path(__file__).resolve().parents[3] / "configs"
    failures = 0
    combinations = itertools.product(
        cfg.experiment.seeds,
        cfg.experiment.dimensions,
        cfg.experiment.gammas,
        cfg.experiment.taus,
    )
    with (output_dir / "ledger.jsonl").open("a") as ledger:
        for seed, d, gamma, tau in combinations:
            setting = f"seed{seed}_d{d}_g{gamma}_t{tau}"
            cache = output_dir / "references" / f"{setting}.npz"
            for name, settings in cfg.experiment.methods.items():
                if name == "exact_independent" and gamma != 0:
                    continue
                child = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
                assert isinstance(child, DictConfig)
                child.seed = int(seed)
                child.problem.seed = int(seed)
                child.problem.d = int(d)
                child.problem.gamma = float(gamma)
                child.problem.tau = float(tau)
                child.sampler = OmegaConf.load(config_root / "sampler" / f"{name}.yaml")
                for key, value in settings.get("sampler", {}).items():
                    child.sampler[key] = value
                child.experiment = {
                    "_target_": "gflownet_robustml.experiments.fixed.run_fixed",
                    "updates": list(settings.updates),
                    "samples": list(settings.samples),
                    "reference_cache": str(cache),
                }
                run_dir = output_dir / setting / str(name)
                run_dir.mkdir(parents=True, exist_ok=True)
                if (run_dir / "DONE").exists():
                    previous = json.loads((run_dir / "metadata.json").read_text())["config"]
                    if previous != OmegaConf.to_container(child, resolve=True):
                        raise ValueError("completed run config changed; use a new output directory")
                    with zipfile.ZipFile(run_dir / "source.zip") as archive:
                        for source in archive.namelist():
                            if source.startswith("src/") and source.endswith(".py"):
                                current = config_root.parent / source
                                if (
                                    not current.is_file()
                                    or archive.read(source) != current.read_bytes()
                                ):
                                    raise ValueError(
                                        "completed run source changed; use a new output directory"
                                    )
                    log.info("Skipping completed %s/%s", setting, name)
                    continue
                log.info("Starting %s/%s", setting, name)
                handler = logging.FileHandler(run_dir / "run.log")
                handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
                logging.getLogger().addHandler(handler)
                start = time.perf_counter()
                record: dict[str, str | float] = {"setting": setting, "method": str(name)}
                try:
                    write_metadata(child, run_dir)
                    run_fixed(child, run_dir)
                    (run_dir / "DONE").write_text("completed\n")
                    record["status"] = "completed"
                except Exception as exc:
                    log.exception("Failed %s/%s", setting, name)
                    record.update(status="failed", error=repr(exc))
                    failures += 1
                finally:
                    record["elapsed_seconds"] = time.perf_counter() - start
                    ledger.write(json.dumps(record) + "\n")
                    ledger.flush()
                    logging.getLogger().removeHandler(handler)
                    handler.close()
    if failures:
        raise RuntimeError(f"{failures} jobs failed; see ledger.jsonl and individual run.log files")
