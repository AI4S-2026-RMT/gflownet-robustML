"""Command-line entry point, configured with hydra (see the top-level `configs/` directory).

uv run gflownet-robustml                       # smoke experiment, single instance
uv run gflownet-robustml -m                    # smoke sweep over gamma in {0, 1}
uv run gflownet-robustml -m experiment=study   # the full proposed grid (108 jobs)
uv run gflownet-robustml experiment=sequence_smoke  # part B: predictor sequence
uv run gflownet-robustml experiment=grid       # profiles from the first study (experiment._target_)
uv run gflownet-robustml seed=3 problem.d=12   # override values
uv run gflownet-robustml --cfg job             # print the resolved config
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_method
from omegaconf import DictConfig

from gflownet_robustml.metadata import write_metadata

log = logging.getLogger(__name__)

# Absolute, so it works from the console script, `python -m`, and any working directory.
# (src/gflownet_robustml/cli.py -> repo root / configs)
CONFIG_PATH = str(Path(__file__).resolve().parents[2] / "configs")


def run(cfg: DictConfig, output_dir: Path) -> None:
    """Run one configured job, writing its results into `output_dir`.

    Two dispatch conventions coexist until the experiment layers are unified: profiles that set
    a top-level `runner` (dotted path to `run_experiment(cfg, output_dir)`), and older profiles
    with an `experiment._target_` node. Without either, only metadata is recorded.
    """
    path = write_metadata(cfg, output_dir)
    log.info("Wrote run metadata to %s", path)
    # No registry: the experiment profile names its own entry point.
    if "runner" in cfg:
        get_method(str(cfg.runner))(cfg, output_dir)
    elif "experiment" in cfg and "_target_" in cfg.experiment:
        get_method(str(cfg.experiment._target_))(cfg, output_dir)
    else:
        return
    log.info("Wrote results to %s", output_dir)


@hydra.main(version_base="1.3", config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
