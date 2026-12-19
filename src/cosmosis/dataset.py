"""Minimal, PyTorch-idiomatic dataset and preprocessing utilities."""

from abc import ABC, abstractmethod
import logging
from pathlib import Path
import pickle
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageFile, ImageStat
import torch
from torch.utils.data import Dataset, Subset, random_split

ImageFile.LOAD_TRUNCATED_IMAGES = True
logger = logging.getLogger(__name__)


def split_dataset(
    dataset: Dataset,
    splits: Sequence[float] = (0.7, 0.15),
    seed: int | None = None,
    subset: float | None = None,
) -> tuple[Subset, ...]:
    """Deterministically split a Dataset into (train, val) or (train, val, test).

    Uses a local torch.Generator so global RNG state is never mutated.
    """
    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(seed)

    base = dataset
    if subset is not None:
        n_sub = max(1, int(len(dataset) * subset))
        idx = torch.randperm(len(dataset), generator=gen)[:n_sub].tolist()
        base = Subset(dataset, idx)

    total = len(base)
    if len(splits) == 1:
        n_train = int(total * splits[0])
        lengths = [n_train, total - n_train]
    elif len(splits) == 2:
        n_train = int(total * splits[0])
        n_val = int(total * splits[1])
        lengths = [n_train, n_val, total - n_train - n_val]
    else:
        raise ValueError("splits must have length 1 (train,) or 2 (train, val).")

    return tuple(random_split(base, lengths, generator=gen))


class CDataset(Dataset, ABC):
    """Base dataset supporting feature grouping, per-feature transforms, and pickle caching."""

    def __init__(
        self,
        input_dict: dict[str, list[str]] | None = None,
        transforms: dict[str, list[Callable]] | None = None,
        **kwargs: Any,
    ):
        self.input_dict = input_dict
        self.transforms = transforms or {}
        self.ds = self.load_data(**kwargs)

        if not hasattr(self, "ds_idx"):
            if isinstance(self.ds, dict):
                self.ds_idx = list(self.ds.keys())
            elif hasattr(self.ds, "__len__"):
                self.ds_idx = list(range(len(self.ds)))
            else:
                raise NotImplementedError(
                    "load_data() must return a dict/sequence or set self.ds_idx."
                )

        logger.info("%s initialized with %d samples", self.__class__.__name__, len(self.ds_idx))

    @abstractmethod
    def load_data(self, **kwargs: Any) -> Any:
        """Load and return the underlying data container."""

    @staticmethod
    def load_pickle(path: str | Path) -> Any:
        path = Path(path)
        logger.info("Loading pickle from %s", path)
        with path.open("rb") as f:
            return pickle.load(f)

    @staticmethod
    def save_pickle(data: Any, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(data, f)
        logger.info("Saved pickle to %s", path)

    def __len__(self) -> int:
        return len(self.ds_idx)

    def __getitem__(self, idx: int) -> Any:
        key = self.ds_idx[idx]
        sample = self.ds[key]
        if self.input_dict is None:
            return sample
        return {
            out_key: self._get_features(sample, features)
            for out_key, features in self.input_dict.items()
        }

    def _get_features(self, sample: Any, features: list[str]) -> Any:
        parts = []
        for feat in features:
            val = sample[feat] if isinstance(sample, dict) else getattr(sample, feat)
            for fn in self.transforms.get(feat, ()):
                val = fn(val)
            parts.append(val)

        if len(parts) == 1:
            return parts[0]
        if torch.is_tensor(parts[0]):
            return torch.cat(parts, dim=-1)
        return np.concatenate(parts, axis=-1)


class Encoder:
    """Maps categorical tokens to int64 indices and back."""

    def __init__(
        self,
        vocab: dict[Any, int] | None = None,
        pad_token: Any = "0",
        pad_value: int = 0,
    ):
        self.vocab = dict(vocab) if vocab is not None else {}
        self.vocab.setdefault(pad_token, pad_value)
        self.rev_vocab = {v: k for k, v in self.vocab.items()}

    def __call__(self, tokens: Any) -> np.ndarray:
        flat = np.asarray(tokens).reshape(-1)
        return np.array([self.vocab[t] for t in flat], dtype=np.int64)

    def decode(self, indices: Any) -> list[Any]:
        flat = np.asarray(indices).reshape(-1)
        return [self.rev_vocab[int(i)] for i in flat]


class TDataset(CDataset):
    """Sliding-window token dataset for autoregressive sequence models."""

    def __init__(
        self,
        tokens: Sequence[int] | np.ndarray,
        d_seq: int = 128,
        transforms: dict[str, list[Callable]] | None = None,
    ):
        self.d_seq = d_seq
        super().__init__(input_dict=None, transforms=transforms, tokens=tokens)

    def load_data(self, tokens: Sequence[int] | np.ndarray) -> np.ndarray:
        arr = np.asarray(tokens, dtype=np.int64)
        n_windows = max(0, len(arr) - self.d_seq)
        self.ds_idx = list(range(n_windows))
        return arr

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        i = self.ds_idx[idx]
        sample = {
            "tokens": torch.as_tensor(self.ds[i : i + self.d_seq], dtype=torch.long),
            "position": torch.arange(self.d_seq, dtype=torch.long),
            "y": torch.as_tensor(self.ds[i + 1 : i + 1 + self.d_seq], dtype=torch.long),
        }
        for key, val in sample.items():
            for fn in self.transforms.get(key, ()):
                val = fn(val)
            sample[key] = val
        return sample


class Pad1d:
    """Right-pad (or truncate) a 1D numpy array to a fixed length."""

    def __init__(self, length: int, value: Any = 0):
        self.length = length
        self.value = value

    def __call__(self, arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=object if isinstance(self.value, str) else None)
        if arr.shape[0] >= self.length:
            return arr[: self.length]
        return np.pad(arr, (0, self.length - arr.shape[0]), constant_values=self.value)



class AsTensor:
    """Convert an array-like input to a torch.Tensor with optional dtype."""

    _DTYPE_MAP = {
        "float32": torch.float32,
        "float64": torch.float64,
        "int64": torch.int64,
        "long": torch.long,
    }

    def __init__(self, dtype: str | torch.dtype | None = None):
        if isinstance(dtype, str):
            if dtype not in self._DTYPE_MAP:
                raise ValueError(f"Unsupported dtype string: {dtype!r}")
            self.dtype = self._DTYPE_MAP[dtype]
        else:
            self.dtype = dtype

    def __call__(self, arr: Any) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=self.dtype)


class TVDataset(CDataset):
    """Thin wrapper around torchvision.datasets returning {'image': ..., 'y': ...}."""

    def load_data(self, dataset: str, tv_param: dict[str, Any] | None = None) -> Any:
        from torchvision import datasets as tvds

        logger.info("Creating torchvision dataset: %s", dataset)
        return getattr(tvds, dataset)(**(tv_param or {}))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        image, label = self.ds[self.ds_idx[idx]]
        return {"image": image, "y": label}


class SKDataset(CDataset):
    """Thin wrapper around sklearn.datasets sample generators."""

    def load_data(self, dataset: str, sk_param: dict[str, Any] | None = None) -> list[dict[str, np.ndarray]]:
        from sklearn import datasets as skds

        logger.info("Creating sklearn dataset: %s", dataset)
        X, y = getattr(skds, dataset)(**(sk_param or {}))
        return [
            {
                "X": np.asarray(X[i], dtype=np.float32).reshape(-1),
                "y": np.asarray(y[i], dtype=np.float32).reshape(-1),
            }
            for i in range(len(X))
        ]


def compute_image_stats(
    dataset: Dataset,
    image_key: str = "image",
    log_every: int = 10_000,
) -> tuple[list[float], list[float]]:
    """Compute per-channel mean and stddev across a PIL image dataset."""
    hist: list[np.ndarray] | None = None
    for i, sample in enumerate(dataset, start=1):
        img = sample[image_key] if isinstance(sample, dict) else sample
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        stat = ImageStat.Stat(img)
        if hist is None:
            hist = [np.array(stat.h, dtype=np.int64)]
        else:
            hist[0] += np.array(stat.h, dtype=np.int64)
        if i % log_every == 0:
            logger.info("Processed %d images", i)

    if hist is None:
        raise ValueError("Dataset is empty.")

    combined = ImageStat.Stat(hist[0].tolist())
    logger.info("Image stats — mean: %s, stddev: %s", combined.mean, combined.stddev)
    return combined.mean, combined.stddev