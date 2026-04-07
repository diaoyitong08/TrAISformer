# coding=utf-8
"""Simple recurrent baselines for AIS trajectory prediction."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class RecurrentBaseline(nn.Module):
    """Causal recurrent baseline trained with next-step MSE."""

    def __init__(
        self,
        config,
        model_type: str = "lstm",
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.model_type = model_type.lower()
        if self.model_type not in {"lstm", "gru"}:
            raise ValueError(f"Unsupported baseline model: {model_type}")

        rnn_cls = nn.LSTM if self.model_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=4,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 4)

        self.max_seqlen = config.max_seqlen
        self.output_representation = "regression"
        self.loss_type = "mse"
        self.mode = f"{self.model_type}_baseline"

        self.lat_min = config.lat_min
        self.lat_max = config.lat_max
        self.lon_min = config.lon_min
        self.lon_max = config.lon_max

        logger.info(
            "Initialized %s baseline with hidden_size=%d, num_layers=%d.",
            self.model_type,
            hidden_size,
            num_layers,
        )

    def get_max_seqlen(self) -> int:
        return self.max_seqlen

    def configure_optimizers(self, train_config):
        return torch.optim.AdamW(
            self.parameters(),
            lr=train_config.learning_rate,
            betas=train_config.betas,
            weight_decay=train_config.weight_decay,
        )

    def forward(self, x, masks=None, with_targets=False, return_loss_tuple=False):
        if with_targets:
            inputs = x[:, :-1, :].contiguous()
            targets = x[:, 1:, :].contiguous()
        else:
            inputs = x
            targets = None

        outputs, _ = self.rnn(inputs)
        preds = torch.sigmoid(self.head(outputs))

        loss = None
        if targets is not None:
            loss = (preds - targets).pow(2).sum(dim=-1)
            if masks is not None:
                loss = (loss * masks).sum(dim=1) / masks.sum(dim=1)
            loss = loss.mean()

        if return_loss_tuple:
            return preds, loss, None
        return preds, loss
