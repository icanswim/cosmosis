"""Minimal, PyTorch-idiomatic model building blocks and architectures."""

import logging
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)


def ff_unit(
    in_features: int,
    out_features: int,
    activation: str | None = "ReLU",
    norm: bool = True,
    dropout: float | None = 0.2,
) -> nn.Sequential:
    """Linear -> optional BatchNorm1d -> optional Activation -> optional Dropout."""
    layers: list[nn.Module] = [nn.Linear(in_features, out_features)]
    if norm:
        layers.append(nn.BatchNorm1d(out_features))
    if activation is not None:
        layers.append(getattr(nn, activation)())
    if dropout is not None:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def conv_unit(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    dilation: int = 1,
    bias: bool = False,
    activation: str | None = "ReLU",
    dropout: float | None = None,
    pool: tuple[int, int, int] | None = (5, 2, 1),
) -> nn.Sequential:
    """Conv2d -> BatchNorm2d -> optional Activation -> optional MaxPool2d -> Conv2d -> optional Dropout."""
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias),
        nn.BatchNorm2d(out_channels),
    ]
    if activation is not None:
        layers.append(getattr(nn, activation)())
    if pool is not None:
        layers.append(nn.MaxPool2d(kernel_size=pool[0], stride=pool[1], padding=pool[2]))
    layers.append(
        nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias)
    )
    if dropout is not None:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class CModel(nn.Module):
    """Base PyTorch model with native nn.ModuleDict embeddings and flexible input handling.

    Args:
        embed_param: Mapping of feature name -> (vocab_size, embed_dim, padding_idx, trainable).
        flatten_embeddings: If True, flatten each embedded tensor starting at embed_start_dim.
        embed_start_dim: Dimension to start flattening embeddings (default: 1, preserving batch dim).
        data_keys: Attribute names to extract when `data` is an object rather than a dict/tensor.
        target_key: Key to exclude when concatenating dict inputs.
    """

    def __init__(
        self,
        embed_param: dict[str, tuple[int, int, int | None, bool]] | None = None,
        flatten_embeddings: bool = False,
        embed_start_dim: int = 1,
        data_keys: Sequence[str] = ("X",),
        target_key: str | None = "y",
    ):
        super().__init__()
        self.data_keys = tuple(data_keys)
        self.target_key = target_key
        self.flatten_embeddings = flatten_embeddings
        self.embed_start_dim = embed_start_dim
        self.embeddings = nn.ModuleDict()
        self.layers = nn.ModuleList()

        if embed_param:
            for feat, (vocab_size, embed_dim, padding_idx, trainable) in embed_param.items():
                emb = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
                emb.weight.requires_grad = trainable
                self.embeddings[feat] = emb

    def count_params(self, trainable_only: bool = False) -> int:
        params = (p for p in self.parameters() if not trainable_only or p.requires_grad)
        return sum(p.numel() for p in params)

    def embed_features(self, data: Any) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for feat, emb in self.embeddings.items():
            if isinstance(data, dict):
                tokens = data[feat]
            elif hasattr(data, feat):
                tokens = getattr(data, feat)
            else:
                tokens = data
            val = emb(tokens)
            if self.flatten_embeddings:
                val = torch.flatten(val, start_dim=self.embed_start_dim)
            out[feat] = val
        return out

    def forward(self, data: Any) -> torch.Tensor:
        exclude = set(self.embeddings.keys())
        if self.target_key is not None:
            exclude.add(self.target_key)

        parts: list[torch.Tensor] = []
        if isinstance(data, dict):
            parts.extend(v for k, v in data.items() if k not in exclude)
        elif torch.is_tensor(data):
            if not self.embeddings:
                parts.append(data)
        elif self.data_keys and all(hasattr(data, k) for k in self.data_keys):
            parts.extend(getattr(data, k) for k in self.data_keys if k not in exclude)
        else:
            parts.append(data)

        if self.embeddings:
            parts.extend(self.embed_features(data).values())

        x = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        for layer in self.layers:
            x = layer(x)
        return x

    def adapt(self, in_features: int, out_features: int, dropout: float | None = 0.2) -> None:
        """Prepend a trainable adapter block ahead of existing layers."""
        adapter = ff_unit(in_features, out_features, activation=None, dropout=dropout)
        self.layers.insert(0, adapter)


class FFNet(CModel):
    """Configurable feedforward network."""

    PRESETS: dict[str, dict[str, Any]] = {
        "simple": {
            "scales": [1.0, 1.0, 1.0],
            "dropout": [0.1, 0.2, 0.3],
        },
        "funnel": {
            "scales": [1.0, 1.0, 1.0, 0.5, 0.5],
            "dropout": [0.1, 0.2, 0.3, 0.1, 0.2],
        },
    }

    def __init__(
        self,
        in_channels: int,
        hidden: int,
        out_channels: int,
        preset: str = "funnel",
        activation: str = "ReLU",
        norm: bool = True,
        **base_kwargs: Any,
    ):
        super().__init__(**base_kwargs)
        if preset not in self.PRESETS:
            raise ValueError(f"Unknown preset {preset!r}. Choose from {list(self.PRESETS)}.")

        cfg = self.PRESETS[preset]
        dims = [in_channels] + [int(s * hidden) for s in cfg["scales"]]
        for i in range(len(dims) - 1):
            self.layers.append(
                ff_unit(dims[i], dims[i + 1], activation=activation, norm=norm, dropout=cfg["dropout"][i])
            )
        self.layers.append(ff_unit(dims[-1], out_channels, activation=None, norm=False, dropout=None))
        logger.info("FFNet (%s) initialized with %d params", preset, self.count_params())


class IdentityModel(CModel):
    def __init__(self, **base_kwargs: Any):
        super().__init__(**base_kwargs)
        self.layers.append(nn.Identity())


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_head ({n_head}).")
        self.d_model = d_model
        self.n_head = n_head
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        head_dim = C // self.n_head
        q, k, v = self.qkv(x).split(self.d_model, dim=2)
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj_dropout(self.proj(y))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with causal attention and GELU MLP."""

    def __init__(self, d_model: int, n_head: int, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model, bias=False)
        self.attn = CausalSelfAttention(d_model, n_head, dropout=dropout)
        self.ln_2 = nn.LayerNorm(d_model, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model, bias=False),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """Minimal nanoGPT-style causal language model."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_layer: int,
        n_head: int,
        d_model: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, n_head, dropout=dropout) for _ in range(n_layer)
        )
        self.ln_f = nn.LayerNorm(d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying
        self.token_emb.weight = self.lm_head.weight
        self.apply(self._init_weights)
        logger.info("GPT initialized with %d params", sum(p.numel() for p in self.parameters()))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, data: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """Return logits of shape (B, V, T) for direct use with CrossEntropyLoss."""
        if isinstance(data, dict):
            tokens = data["tokens"]
            pos = data.get("position")
        else:
            tokens = data
            pos = None

        _, T = tokens.shape
        if T > self.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.block_size}.")
        if pos is None:
            pos = torch.arange(T, device=tokens.device)

        x = self.drop(self.token_emb(tokens) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))  # (B, T, V)
        return logits.transpose(1, 2)  # (B, V, T)

    @torch.no_grad()
    def generate(
        self,
        tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample `max_new_tokens` given prompt `tokens` of shape (B, T)."""
        if temperature <= 0:
            raise ValueError("temperature must be > 0.")

        was_training = self.training
        self.eval()
        idx = tokens
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits = self.forward(idx_cond).transpose(1, 2)[:, -1, :] / temperature  # (B, V)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)

        self.train(was_training)
        return idx


class _TVModelWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, image_key: str = "image"):
        super().__init__()
        self.backbone = backbone
        self.image_key = image_key

    def forward(self, data: Any) -> torch.Tensor:
        x = data[self.image_key] if isinstance(data, dict) else data
        return self.backbone(x)


def tv_model(model_name: str, image_key: str = "image", **tv_param: Any) -> nn.Module:
    """Load a torchvision model wrapped to accept either dict batches or raw tensors."""
    from torchvision import models as tv_models

    backbone = getattr(tv_models, model_name)(**tv_param)
    logger.info("Loaded torchvision model: %s", model_name)
    return _TVModelWrapper(backbone, image_key=image_key)