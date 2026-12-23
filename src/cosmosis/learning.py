"""Minimal, PyTorch-idiomatic training, evaluation, and logging engine."""

from datetime import datetime
import gc
import logging
import os
from pathlib import Path
import sys
from typing import Any, Callable

import matplotlib.pyplot as plt
import pandas as pd
from sklearn import metrics as sk_metrics
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

_SK_METRICS = {"accuracy_score", "roc_auc_score", "f1_score", "r2_score"}
_TORCH_METRICS = {"auc", "multiclass_accuracy", "multiclass_auprc", "binary_accuracy"}


def setup_logging(log_name: str = "experiment", log_dir: str | Path = "log") -> logging.Logger:
    """Initialize stdout + flushed file logging and return the configured logger."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_path / f"{log_name}_{timestamp}.log"

    class _FlushFileHandler(logging.FileHandler):
        def emit(self, record: logging.LogRecord) -> None:
            super().emit(record)
            self.flush()
            try:
                os.fsync(self.stream.fileno())
            except OSError:
                pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[_FlushFileHandler(log_file), logging.StreamHandler(sys.stdout)],
        force=True,
    )
    log = logging.getLogger(log_name)
    log.info("Logging initialized at %s", log_file)
    return log


def make_metric(name: str, **metric_kwargs: Any) -> Callable[[torch.Tensor, torch.Tensor], float]:
    """Build a callable `metric(y_pred, y_true) -> float` for common sklearn/torcheval metrics."""
    if name in _SK_METRICS:
        fn = getattr(sk_metrics, name)
        use_torch = False
    elif name in _TORCH_METRICS:
        from torcheval.metrics import functional as t_metrics

        fn = getattr(t_metrics, name)
        use_torch = True
    else:
        raise ValueError(f"Unknown metric {name!r}. Supported: {sorted(_SK_METRICS | _TORCH_METRICS)}")

    def compute(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
        preds = y_pred.detach().cpu()
        targets = y_true.detach().cpu()

        if name in {"accuracy_score", "multiclass_accuracy", "multiclass_auprc"}:
            preds = F.softmax(preds, dim=-1)
        if name in {"accuracy_score", "multiclass_accuracy"}:
            preds = preds.argmax(dim=-1)

        if use_torch:
            score = fn(preds, targets, **metric_kwargs)
        else:
            score = fn(targets.numpy(), preds.numpy(), **metric_kwargs)
        return score.item() if torch.is_tensor(score) else float(score)

    return compute


class Trainer:
    """Dependency-injected PyTorch training, evaluation, and inference engine."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        metric_fn: Callable[[torch.Tensor, torch.Tensor], float] | None = None,
        device: str | torch.device | None = None,
        target_key: str = "y",
        log_dir: str | Path = "log",
    ):
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device) if criterion is not None else None
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.metric_fn = metric_fn
        self.target_key = target_key
        self.log_dir = Path(log_dir)
        self.history: list[dict[str, Any]] = []
        logger.info("Trainer ready: %s on %s", self.model.__class__.__name__, self.device)

    def _move_to_device(self, batch: Any) -> Any:
        non_blocking = self.device.type == "cuda"
        if isinstance(batch, dict):
            return {
                k: v.to(self.device, non_blocking=non_blocking) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
        return batch.to(self.device, non_blocking=non_blocking)

    def _extract_target(self, batch: Any) -> torch.Tensor:
        if isinstance(batch, dict):
            return batch[self.target_key]
        return getattr(batch, self.target_key)

    def run_epoch(self, loader: DataLoader, train: bool = False) -> tuple[float, float | None]:
        """Run one pass over `loader`, returning (mean_loss, metric_score)."""
        if self.criterion is None:
            raise RuntimeError("Trainer.criterion must be set to run training or evaluation.")
        if train and self.optimizer is None:
            raise RuntimeError("Trainer.optimizer must be set for training.")

        self.model.train(train)
        total_loss = 0.0
        total_samples = 0
        all_preds: list[torch.Tensor] = []
        all_targets: list[torch.Tensor] = []

        with torch.set_grad_enabled(train):
            for batch in loader:
                batch = self._move_to_device(batch)
                y = self._extract_target(batch)
                y_pred = self.model(batch)
                loss = self.criterion(y_pred, y)

                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.optimizer.step()

                bs = y.size(0)
                total_loss += loss.item() * bs
                total_samples += bs
                if self.metric_fn is not None:
                    all_preds.append(y_pred.detach().cpu())
                    all_targets.append(y.detach().cpu())

        if total_samples == 0:
            logger.warning("Empty dataloader encountered; returning NaN loss.")
            return float("nan"), None

        avg_loss = total_loss / total_samples
        score = (
            self.metric_fn(torch.cat(all_preds, dim=0), torch.cat(all_targets, dim=0))
            if self.metric_fn is not None
            else None
        )
        return avg_loss, score

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        test_loader: DataLoader | None = None,
        epochs: int = 1,
        min_lr: float = 0.0,
        report_interval: int = 1,
    ) -> dict[str, Any]:
        """Train for up to `epochs`, optionally validating and evaluating on `test_loader`."""
        start = datetime.now()
        self.history = []

        for epoch in range(1, epochs + 1):
            train_loss, train_metric = self.run_epoch(train_loader, train=True)
            val_loss, val_metric = (
                self.run_epoch(val_loader, train=False) if val_loader is not None else (None, None)
            )

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss if val_loss is not None else train_loss)
                else:
                    self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"] if self.optimizer is not None else None
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_metric": train_metric,
                "val_metric": val_metric,
                "lr": lr,
            }
            self.history.append(record)

            if epoch % report_interval == 0:
                msg = f"Epoch {epoch}/{epochs} | train_loss: {train_loss:.4f}"
                if val_loss is not None:
                    msg += f" | val_loss: {val_loss:.4f}"
                if train_metric is not None:
                    msg += f" | train_metric: {train_metric:.4f}"
                if val_metric is not None:
                    msg += f" | val_metric: {val_metric:.4f}"
                if lr is not None:
                    msg += f" | lr: {lr:.6g}"
                logger.info(msg)

            if epoch > 1 and lr is not None and lr <= min_lr:
                logger.info("Early stopping at epoch %d: lr (%.6g) <= min_lr (%.6g)", epoch, lr, min_lr)
                break

        result: dict[str, Any] = {
            "status": "completed",
            "total_time": datetime.now() - start,
            "history": self.history,
        }
        if test_loader is not None:
            test_loss, test_metric = self.run_epoch(test_loader, train=False)
            result["test_loss"] = test_loss
            result["test_metric"] = test_metric
            logger.info("Test | loss: %.4f | metric: %s", test_loss, test_metric)

        return result

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> torch.Tensor:
        """Run inference across all batches in `loader` and return concatenated CPU predictions."""
        self.model.eval()
        outputs = [self.model(self._move_to_device(batch)).detach().cpu() for batch in loader]
        return torch.cat(outputs, dim=0) if outputs else torch.empty(0)

    def save(self, path: str | Path) -> Path:
        """Save model weights (including nn.ModuleDict embeddings) to a .pth file."""
        path = Path(path).with_suffix(".pth")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info("Saved model state_dict to %s", path)
        return path

    def load(self, path: str | Path) -> None:
        """Load model weights safely into self.model on self.device."""
        path = Path(path).with_suffix(".pth")
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        logger.info("Loaded model state_dict from %s", path)

    def save_history(self, path: str | Path | None = None) -> Path:
        """Persist training history to CSV."""
        if path is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = self.log_dir / f"history_{stamp}.csv"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.history).to_csv(path, index=False)
        logger.info("Saved training history to %s", path)
        return path

    def cleanup(self) -> None:
        """Release Python garbage and cached CUDA memory."""
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def plot_history(
    csv_path: str | Path,
    logy: bool = False,
    save_path: str | Path | None = None,
) -> None:
    """Plot logged loss and metric curves from a training history CSV."""
    df = pd.read_csv(csv_path)
    loss_cols = [c for c in ("train_loss", "val_loss") if c in df and df[c].notna().any()]
    metric_cols = [c for c in ("train_metric", "val_metric") if c in df and df[c].notna().any()]

    x = "epoch" if "epoch" in df.columns else None
    n_panels = int(bool(loss_cols)) + int(bool(metric_cols))
    if n_panels == 0:
        return

    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4), sharex=x is not None)
    axes_list = [axes] if n_panels == 1 else list(axes)
    idx = 0

    if loss_cols:
        ax_loss = axes_list[idx]
        idx += 1
        df.plot(x=x, y=loss_cols, ax=ax_loss, marker="o", logy=logy)
        ax_loss.set_title("Loss")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, which="both", alpha=0.3)

    if metric_cols:
        ax_metric = axes_list[idx]
        df.plot(x=x, y=metric_cols, ax=ax_metric, marker="o", logy=False)
        ax_metric.axhline(0.0, color="gray", linestyle="--", linewidth=1)
        ax_metric.set_title("Metric")
        ax_metric.set_ylabel("Metric")
        ax_metric.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()