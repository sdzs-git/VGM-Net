"""Grouped multi-task MLP architecture used by the released checkpoint."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class MLPBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        current_dim = in_dim
        for _ in range(layers):
            modules.extend(
                [
                    nn.Linear(current_dim, hidden),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            current_dim = hidden
        self.net = nn.Sequential(*modules)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class GroupedMTLMLP(nn.Module):
    """Shared encoder with peak-anchor and profile-shape branches."""

    def __init__(
        self,
        *,
        in_dim: int,
        task_names: Sequence[str],
        shared_hidden: int,
        shared_layers: int,
        peak_hidden: int,
        peak_mid: int,
        shape_hidden: int,
        shape_mid: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.task_names = list(task_names)
        self.log_vars = nn.Parameter(torch.zeros(len(task_names)))

        self.shared_encoder = MLPBlock(
            in_dim=in_dim,
            hidden=shared_hidden,
            layers=shared_layers,
            dropout=dropout,
        )
        self.peak_branch = nn.Sequential(
            nn.Linear(shared_hidden, peak_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(peak_hidden, peak_mid),
            nn.ReLU(inplace=True),
        )
        self.peak_heads = nn.ModuleDict(
            {
                "NmF2": nn.Linear(peak_mid, 1),
                "hmF2": nn.Linear(peak_mid, 1),
                "H0": nn.Linear(peak_mid, 1),
            }
        )
        self.shape_branch = nn.Sequential(
            nn.Linear(shared_hidden, shape_hidden),
            nn.LayerNorm(shape_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(shape_hidden, shape_hidden),
            nn.LayerNorm(shape_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(shape_hidden, shape_mid),
            nn.ReLU(inplace=True),
        )
        self.shape_heads = nn.ModuleDict(
            {
                "a1": nn.Linear(shape_mid, 1),
                "a2": nn.Linear(shape_mid, 1),
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        shared = self.shared_encoder(inputs)
        peak = self.peak_branch(shared)
        shape = self.shape_branch(shared)

        outputs: list[torch.Tensor] = []
        for task in self.task_names:
            if task in self.peak_heads:
                outputs.append(self.peak_heads[task](peak))
            elif task in self.shape_heads:
                outputs.append(self.shape_heads[task](shape))
            else:
                raise KeyError(f"Unknown task name: {task}")
        return torch.cat(outputs, dim=1)

