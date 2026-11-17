"""Command-line entry point, configured with hydra (see the top-level `configs/` directory).

uv run gflownet-robustml                 # run with the default config
uv run gflownet-robustml seed=3 name=foo # override values
uv run gflownet-robustml -m seed=0,1,2   # sweep
uv run gflownet-robustml --cfg job       # print the resolved config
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

    Without an experiment group this records metadata only.
    """
    path = write_metadata(cfg, output_dir)
    log.info("Wrote run metadata to %s", path)
    if "experiment" in cfg:
        get_method(str(cfg.experiment._target_))(cfg, output_dir)


@hydra.main(version_base="1.3", config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
