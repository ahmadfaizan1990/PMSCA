"""AdamW training, warm restarts, validation, atomic checkpoints, and exact epoch resume."""

import hashlib
import math
import platform
from pathlib import Path

import torch

from src.data.dataset import assert_disjoint_patients, build_loader
from src.evaluation.metrics import MetricAccumulator
from src.models.losses import PMSCALoss
from src.models.model import build_model
from src.utils.config import save_config
from src.utils.io import atomic_checkpoint, atomic_json
from src.utils.logging import MetricLogger, setup_logging
from src.utils.seed import restore_rng, rng_state, seed_everything


def resolve_device(request):
    if request == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(request)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("This implementation supports CPU and CUDA")
    return device


def manifest_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_checkpoint_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    config = checkpoint["config"]
    model = build_model(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval(), config, checkpoint


class Trainer:
    def __init__(self, config):
        self.config = config
        seed_everything(config["seed"], config["deterministic"], config["strict_determinism"])
        self.device = resolve_device(config["device"])
        self.output = Path(config["output_dir"])
        self.logger = setup_logging(self.output)
        manifests = [config["data"]["train_manifest"], config["data"]["val_manifest"]]
        test_manifest = Path(config["data"]["test_manifest"])
        if test_manifest.exists():
            manifests.append(str(test_manifest))
        assert_disjoint_patients(*manifests)
        self.manifest_hashes = {
            key: manifest_digest(config["data"][key]) for key in ("train_manifest", "val_manifest")
        }
        self.train_loader = build_loader(manifests[0], config, training=True)
        self.val_loader = build_loader(manifests[1], config, training=False)
        self.model = build_model(config).to(self.device)
        self.criterion = PMSCALoss(**config["loss"])
        training = config["training"]
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=training["learning_rate"],
            betas=tuple(training["betas"]),
            weight_decay=training["weight_decay"],
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=training["restart_epochs"],
            T_mult=training["restart_multiplier"],
            eta_min=training["min_learning_rate"],
        )
        self.amp = bool(training["amp"] and self.device.type == "cuda")
        # torch.cuda.amp is supported by the paper's PyTorch 2.2 baseline;
        # prefer the unified API on newer versions.
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=self.amp)
            if hasattr(torch.amp, "GradScaler")
            else torch.cuda.amp.GradScaler(enabled=self.amp)
        )
        self.start_epoch, self.best, self.bad_epochs, self.global_step = 0, -math.inf, 0, 0

    def resume(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint")
        if state["manifest_hashes"] != self.manifest_hashes:
            raise ValueError("Training/validation manifest changed since the checkpoint")
        for key in ("model", "loss", "seed", "deterministic", "strict_determinism"):
            if state["config"][key] != self.config[key]:
                raise ValueError(f"Resume requires the same {key} settings")
        for key in (
            "learning_rate",
            "weight_decay",
            "betas",
            "restart_epochs",
            "restart_multiplier",
            "min_learning_rate",
            "batch_size",
            "accumulate_steps",
            "amp",
            "gradient_clip",
        ):
            if state["config"]["training"][key] != self.config["training"][key]:
                raise ValueError(f"Resume requires the same training.{key}")
        if state["config"]["data"] != self.config["data"]:
            raise ValueError("Resume requires the same data/augmentation settings")
        effective_workers = {
            "train": self.train_loader.num_workers,
            "val": self.val_loader.num_workers,
        }
        if state.get("effective_workers", effective_workers) != effective_workers:
            raise ValueError(
                "Effective DataLoader worker counts changed; exact resume is unavailable"
            )
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.start_epoch = state["epoch"] + 1
        self.best, self.bad_epochs = state["best_dice"], state["bad_epochs"]
        self.global_step = state["global_step"]
        self.train_loader.generator.set_state(state["train_generator"].cpu())
        self.val_loader.generator.set_state(state["val_generator"].cpu())
        restore_rng(state["rng"])
        self.logger.info("Resumed after epoch %d", self.start_epoch)

    def _checkpoint(self, epoch):
        return {
            "format_version": 1,
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "config": self.config,
            "best_dice": self.best,
            "bad_epochs": self.bad_epochs,
            "global_step": self.global_step,
            "manifest_hashes": self.manifest_hashes,
            "rng": rng_state(),
            "train_generator": self.train_loader.generator.get_state(),
            "val_generator": self.val_loader.generator.get_state(),
            "effective_workers": {
                "train": self.train_loader.num_workers,
                "val": self.val_loader.num_workers,
            },
        }

    def _batch_to_device(self, batch):
        return {
            key: value.to(self.device, non_blocking=True)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in batch.items()
        }

    def train_epoch(self, epoch):
        self.model.train()
        training = self.config["training"]
        total_batches = len(self.train_loader)
        if training["max_train_batches"]:
            total_batches = min(total_batches, training["max_train_batches"])
        accumulation = training["accumulate_steps"]
        self.optimizer.zero_grad(set_to_none=True)
        totals, seen = {}, 0
        for index, batch in enumerate(self.train_loader):
            if index >= total_batches:
                break
            batch = self._batch_to_device(batch)
            group_start = (index // accumulation) * accumulation
            group_end = min(group_start + accumulation, total_batches)
            # Exact example weighting for an uneven final microbatch.
            dataset_size = len(self.train_loader.dataset)
            nominal = training["batch_size"]
            group_examples = sum(
                min(nominal, dataset_size - j * nominal) for j in range(group_start, group_end)
            )
            with torch.autocast(
                device_type=self.device.type, dtype=torch.float16, enabled=self.amp
            ):
                outputs = self.model(batch["image"])
            # Overlap losses reduce in float32 even when convolutions use AMP.
            loss, values = self.criterion(outputs, batch["mask"], batch["distance"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {index}")
            n = batch["image"].shape[0]
            self.scaler.scale(loss * n / group_examples).backward()
            if index + 1 == group_end:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), training["gradient_clip"], error_if_nonfinite=True
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step(epoch + (index + 1) / total_batches)
                self.global_step += 1
            seen += n
            for key, value in values.items():
                totals[key] = totals.get(key, 0.0) + float(value) * n
        return {f"train/{k}": v / seen for k, v in totals.items()}

    @torch.inference_mode()
    def validate(self):
        self.model.eval()
        metrics = MetricAccumulator(compute_hd95=False)
        total, seen = 0.0, 0
        for index, batch in enumerate(self.val_loader):
            limit = self.config["training"]["max_val_batches"]
            if limit and index >= limit:
                break
            batch = self._batch_to_device(batch)
            outputs = self.model(batch["image"])
            loss, _ = self.criterion(outputs, batch["mask"], batch["distance"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            predictions = outputs["logits"].sigmoid().cpu().numpy()[:, 0]
            targets = batch["mask"].cpu().numpy()[:, 0]
            for i, sample_id in enumerate(batch["id"]):
                metrics.update(
                    predictions[i] >= self.config["evaluation"]["threshold"],
                    targets[i],
                    batch["spacing"][i].cpu().numpy(),
                    sample_id,
                )
            n = len(batch["id"])
            seen, total = seen + n, total + float(loss) * n
        return {"val/loss": total / seen, **{f"val/{k}": v for k, v in metrics.compute().items()}}

    def fit(self, resume=None):
        if resume:
            self.resume(resume)
        elif (self.output / "last.pt").exists():
            raise FileExistsError(
                "Output already has a checkpoint. Use --resume or a new output_dir."
            )
        save_config(self.config, self.output / "config.yaml")
        atomic_json(
            {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "device": str(self.device),
                "cuda": torch.version.cuda,
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "manifest_hashes": self.manifest_hashes,
            },
            self.output / "environment.json",
        )
        self.logger.info(
            "Device %s; %s parameters",
            self.device,
            f"{sum(p.numel() for p in self.model.parameters()):,}",
        )
        tracker = MetricLogger(self.output, self.config)
        try:
            for epoch in range(self.start_epoch, self.config["training"]["epochs"]):
                values = {
                    **self.train_epoch(epoch),
                    **self.validate(),
                    "lr": self.optimizer.param_groups[0]["lr"],
                }
                dice = values["val/dice"]
                improved = dice > self.best + self.config["training"]["min_delta"]
                if improved:
                    self.best, self.bad_epochs = dice, 0
                else:
                    self.bad_epochs += 1
                state = self._checkpoint(epoch)
                atomic_checkpoint(state, self.output / "last.pt")
                if improved:
                    atomic_checkpoint(state, self.output / "best.pt")
                tracker.log(values, epoch + 1)
                self.logger.info(
                    "Epoch %d: train loss %.5f, val Dice %.5f, lr %.3g",
                    epoch + 1,
                    values["train/loss"],
                    dice,
                    values["lr"],
                )
                patience = self.config["training"]["early_stopping_patience"]
                if patience and self.bad_epochs >= patience:
                    self.logger.info("Early stopping after %d unimproved epochs", patience)
                    break
        finally:
            tracker.close()
        atomic_json(
            {
                "best_validation_dice": self.best,
                "global_step": self.global_step,
                "last_checkpoint": str(self.output / "last.pt"),
            },
            self.output / "summary.json",
        )
        return self.best
