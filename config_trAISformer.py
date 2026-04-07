# coding=utf-8
# Copyright 2021, Duong Nguyen
#
# Licensed under the CECILL-C License;
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.cecill.info
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration helpers for TrAISformer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


DATASET_PRESETS = {
    "ct_dma": {
        "lat_size": 250,
        "lon_size": 270,
        "sog_size": 30,
        "cog_size": 72,
        "n_lat_embd": 256,
        "n_lon_embd": 256,
        "n_sog_embd": 128,
        "n_cog_embd": 128,
        "lat_min": 55.5,
        "lat_max": 58.0,
        "lon_min": 10.3,
        "lon_max": 13.0,
        "eval_lat_range": 2.0,
        "eval_lon_range": 3.0,
    },
}


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Pick the best available device for the current machine."""
    if isinstance(device, torch.device):
        return device
    if device not in (None, "", "auto"):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Config:
    """Mutable config object compatible with the original codebase."""

    def __init__(self, **overrides: Any) -> None:
        dataset_name = overrides.get("dataset_name", "ct_dma")

        self.retrain = True
        self.tb_log = False
        self.device = "auto"
        self.seed = 42

        self.max_epochs = 50
        self.batch_size = 32
        self.n_samples = 16

        self.init_seqlen = 18
        self.max_seqlen = 120
        self.min_seqlen = 36
        self.prediction_steps = 24
        self.moving_threshold = 0.05

        self.dataset_name = dataset_name
        self.ablation = "full"
        self.data_dir = None
        self.trainset_name = None
        self.validset_name = None
        self.testset_name = None
        self.lat_size = None
        self.lon_size = None
        self.sog_size = None
        self.cog_size = None
        self.n_lat_embd = None
        self.n_lon_embd = None
        self.n_sog_embd = None
        self.n_cog_embd = None
        self.lat_min = None
        self.lat_max = None
        self.lon_min = None
        self.lon_max = None
        self.eval_lat_range = None
        self.eval_lon_range = None

        self.mode = "pos"
        self.sample_mode = "pos_vicinity"
        self.top_k = 10
        self.r_vicinity = 40

        self.blur = True
        self.blur_learnable = False
        self.blur_loss_w = 1.0
        self.blur_n = 2

        self.n_head = 8
        self.n_layer = 8
        self.embd_pdrop = 0.1
        self.resid_pdrop = 0.1
        self.attn_pdrop = 0.1

        self.learning_rate = 6e-4
        self.betas = (0.9, 0.95)
        self.grad_norm_clip = 1.0
        self.weight_decay = 0.1
        self.lr_decay = True
        self.warmup_tokens = 512 * 20
        self.final_tokens = 260e9
        self.num_workers = 0

        self.results_root = "./results"
        self.run_name = None
        self.ckpt_path = None

        self.max_train_tracks = None
        self.max_valid_tracks = None
        self.max_test_tracks = None
        self.quick_run = False

        if dataset_name in DATASET_PRESETS:
            self._apply_dataset_preset(dataset_name)

        for key, value in overrides.items():
            if value is not None:
                setattr(self, key, value)

        self.ablation = self._normalize_ablation_name(self.ablation)
        self._apply_ablation_defaults()

        if self.quick_run:
            self._apply_quick_run_defaults()

        self._finalize()

    def _apply_dataset_preset(self, dataset_name: str) -> None:
        for key, value in DATASET_PRESETS[dataset_name].items():
            setattr(self, key, value)

    def _apply_quick_run_defaults(self) -> None:
        self.max_epochs = min(self.max_epochs, 1)
        self.n_samples = min(self.n_samples, 2)
        if self.max_train_tracks is None:
            self.max_train_tracks = 128
        if self.max_valid_tracks is None:
            self.max_valid_tracks = 64
        if self.max_test_tracks is None:
            self.max_test_tracks = 64

    def _normalize_ablation_name(self, ablation: str | None) -> str:
        mapping = {
            None: "full",
            "": "full",
            "full": "full",
            "baseline": "full",
            "traisformer": "full",
            "standard_transformer": "standard_transformer",
            "without_et_ht": "standard_transformer",
            "without_e_t_h_t": "standard_transformer",
            "standard": "standard_transformer",
            "mlp_embedding": "mlp_embedding",
            "without_ht": "mlp_embedding",
            "mlp": "mlp_embedding",
            "regression_loss": "regression_loss",
            "without_classification_loss": "regression_loss",
            "without_lce": "regression_loss",
            "mse_loss": "regression_loss",
        }
        key = str(ablation).lower() if ablation is not None else None
        if key not in mapping:
            raise ValueError(f"Unknown ablation setting: {ablation}")
        return mapping[key]

    def _apply_ablation_defaults(self) -> None:
        if self.ablation == "standard_transformer":
            self.input_representation = "continuous_direct"
            self.input_embedding = "none"
            self.output_representation = "regression"
            self.loss_type = "mse"
            self.blur = False
        elif self.ablation == "mlp_embedding":
            self.input_representation = "continuous_mlp"
            self.input_embedding = "mlp"
            self.output_representation = "regression"
            self.loss_type = "mse"
            self.blur = False
        elif self.ablation == "regression_loss":
            self.input_representation = "fourhot"
            self.input_embedding = "lookup"
            self.output_representation = "regression"
            self.loss_type = "mse"
            self.blur = False
        else:
            self.input_representation = "fourhot"
            self.input_embedding = "lookup"
            self.output_representation = "classification"
            self.loss_type = "cross_entropy"

    def _finalize(self) -> None:
        self.device = resolve_device(self.device)
        self.data_dir = self.data_dir or f"./data/{self.dataset_name}"
        self.datadir = self.data_dir
        self.trainset_name = self.trainset_name or f"{self.dataset_name}_train.pkl"
        self.validset_name = self.validset_name or f"{self.dataset_name}_valid.pkl"
        self.testset_name = self.testset_name or f"{self.dataset_name}_test.pkl"

        if not self.blur:
            self.blur_n = 0
            self.blur_loss_w = 0.0

        required = (
            "lat_size", "lon_size", "sog_size", "cog_size",
            "n_lat_embd", "n_lon_embd", "n_sog_embd", "n_cog_embd",
            "lat_min", "lat_max", "lon_min", "lon_max",
        )
        missing = [name for name in required if getattr(self, name) is None]
        if missing:
            raise ValueError(
                f"Missing dataset geometry for '{self.dataset_name}': {', '.join(missing)}"
            )

        self.full_size = self.lat_size + self.lon_size + self.sog_size + self.cog_size
        self.input_dim = 4
        if self.input_representation == "continuous_direct":
            self.n_embd = self.input_dim
        else:
            self.n_embd = self.n_lat_embd + self.n_lon_embd + self.n_sog_embd + self.n_cog_embd

        if self.n_embd % self.n_head != 0:
            valid_heads = [h for h in range(min(self.n_head, self.n_embd), 0, -1) if self.n_embd % h == 0]
            self.n_head = valid_heads[0]

        self.eval_lat_range = self.eval_lat_range if self.eval_lat_range is not None else self.lat_max - self.lat_min
        self.eval_lon_range = self.eval_lon_range if self.eval_lon_range is not None else self.lon_max - self.lon_min

        ablation_tag = "" if self.ablation == "full" else f"-ablation-{self.ablation}"
        filename = self.run_name or (
            f"{self.dataset_name}{ablation_tag}"
            f"-{self.mode}-{self.sample_mode}-{self.top_k}-{self.r_vicinity}"
            f"-blur-{self.blur}-{self.blur_learnable}-{self.blur_n}-{self.blur_loss_w}"
            f"-data_size-{self.lat_size}-{self.lon_size}-{self.sog_size}-{self.cog_size}"
            f"-embd_size-{self.n_lat_embd}-{self.n_lon_embd}-{self.n_sog_embd}-{self.n_cog_embd}"
            f"-head-{self.n_head}-{self.n_layer}"
            f"-bs-{self.batch_size}"
            f"-lr-{self.learning_rate}"
            f"-seqlen-{self.init_seqlen}-{self.max_seqlen}"
        )
        self.filename = filename
        self.savedir = str(Path(self.results_root) / filename) + "/"
        self.ckpt_path = self.ckpt_path or str(Path(self.savedir) / "model.pt")
        self._validate()

    def _validate(self) -> None:
        if self.init_seqlen <= 0:
            raise ValueError("init_seqlen must be positive.")
        if self.max_seqlen <= self.init_seqlen:
            raise ValueError("max_seqlen must be larger than init_seqlen.")
        if self.min_seqlen < self.init_seqlen:
            raise ValueError("min_seqlen must be at least init_seqlen.")
        if self.prediction_steps <= 0:
            raise ValueError("prediction_steps must be positive.")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive or None.")

    def to_dict(self) -> dict[str, Any]:
        result = dict(self.__dict__)
        result["device"] = str(self.device)
        return result
