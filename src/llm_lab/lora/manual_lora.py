"""Minimal, transparent PyTorch implementation of LoRA (Hu et al., 2021).

Use this module to understand exactly how LoRA modifies an existing nn.Linear layer:
    h = W x + (alpha / r) * B (A x)
where:
    - W is frozen (pretrained weights)
    - A has shape (r, in_features), initialized with Kaiming uniform
    - B has shape (out_features, r), initialized to zeros -> delta_W = 0 at step 0
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear with a low-rank trainable adapter."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")

        self.base_layer = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.merged = False

        # Freeze base weights & bias
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        # Low-rank matrices A (down-projection) and B (up-projection)
        self.lora_A = nn.Parameter(torch.empty((r, in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        """Compute explicit delta_W = (alpha / r) * (B @ A) with shape (out_features, in_features)."""
        return (self.lora_B @ self.lora_A) * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        """Fold LoRA weights permanently into base_layer.weight for zero-overhead inference."""
        if not self.merged:
            self.base_layer.weight.add_(self.delta_weight().to(self.base_layer.weight.dtype))
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Subtract folded LoRA weights back out of base_layer.weight."""
        if self.merged:
            self.base_layer.weight.sub_(self.delta_weight().to(self.base_layer.weight.dtype))
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.merged:
            return base_out
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.base_layer.in_features}, "
            f"out_features={self.base_layer.out_features}, "
            f"r={self.r}, alpha={self.alpha}, merged={self.merged}"
        )


def inject_lora(
    model: nn.Module,
    target_modules: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    freeze_non_lora: bool = True,
) -> list[str]:
    """Replace matching nn.Linear layers in-place with LoRALinear wrappers.

    Returns the list of full module names that were replaced.
    """
    target_set = set(target_modules)
    if freeze_non_lora:
        for param in model.parameters():
            param.requires_grad = False

    replaced: list[str] = []
    # Collect first to avoid mutating module tree during iteration
    matches: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for parent_name, parent in model.named_modules():
        for child_name, child in parent.named_children():
            if child_name in target_set and isinstance(child, nn.Linear):
                full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                matches.append((parent, child_name, full_name, child))

    for parent, child_name, full_name, linear_mod in matches:
        setattr(parent, child_name, LoRALinear(linear_mod, r=r, alpha=alpha, dropout=dropout))
        replaced.append(full_name)

    return replaced


def count_trainable_parameters(model: nn.Module) -> dict[str, float | int]:
    """Return trainable vs total parameter counts and percentage."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(pct, 4),
    }
