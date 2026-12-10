"""Console and JSONL metrics; TensorBoard and W&B are opt-in."""

import json
import logging
from pathlib import Path

from .io import json_safe


def setup_logging(output_dir):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pmsca3d")
    logger.setLevel(logging.INFO)
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(Path(output_dir) / "run.log")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


class MetricLogger:
    def __init__(self, output_dir, config):
        self.path = Path(output_dir) / "metrics.jsonl"
        self.writer = self.run = None
        if config["logging"]["tensorboard"]:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(Path(output_dir) / "tensorboard"))
        if config["logging"]["wandb"]:
            import wandb

            self.run = wandb.init(
                project=config["logging"]["wandb_project"], config=config, dir=str(output_dir)
            )

    def log(self, metrics, step):
        values = json_safe({"epoch": step, **metrics})
        with self.path.open("a") as f:
            f.write(json.dumps(values, allow_nan=False) + "\n")
        scalars = {k: v for k, v in values.items() if isinstance(v, (float, int))}
        if self.writer:
            for key, value in scalars.items():
                self.writer.add_scalar(key, value, step)
        if self.run:
            self.run.log(scalars, step=step)

    def close(self):
        if self.writer:
            self.writer.close()
        if self.run:
            self.run.finish()
