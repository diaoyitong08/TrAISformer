#!/usr/bin/env python
# coding: utf-8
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

"""Pytorch implementation of TrAISformer for AIS trajectory prediction."""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
from pathlib import Path

_CACHE_ROOT = (Path.cwd() / ".cache").resolve()
_MPL_CACHE = (_CACHE_ROOT / "matplotlib").resolve()
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
_MPL_CACHE.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import datasets
import models
import trainers
import utils
from config_trAISformer import Config

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover - optional dependency
    SummaryWriter = None


def parse_optional_int(value: str) -> int | None:
    if value.lower() == "none":
        return None
    return int(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce TrAISformer from the IEEE Access paper "
            "'A Transformer Network With Sparse Augmented Data Representation "
            "and Cross Entropy Loss for AIS-Based Vessel Trajectory Prediction'."
        )
    )
    parser.add_argument("--dataset-name", default="ct_dma", help="Dataset prefix used for split filenames.")
    parser.add_argument(
        "--ablation",
        default="full",
        help=(
            "Paper ablation setting: full, standard_transformer, mlp_embedding, regression_loss. "
            "Aliases such as without_et_ht, without_ht, without_lce are also accepted."
        ),
    )
    parser.add_argument("--data-dir", default=None, help="Directory containing the dataset pickle files.")
    parser.add_argument("--trainset-name", default=None, help="Training split filename.")
    parser.add_argument("--validset-name", default=None, help="Validation split filename.")
    parser.add_argument("--testset-name", default=None, help="Test split filename.")
    parser.add_argument("--results-root", default="./results", help="Root directory for experiment outputs.")
    parser.add_argument("--run-name", default=None, help="Optional short name for the run directory.")
    parser.add_argument("--device", default="auto", help="Device string, for example auto, cpu, cuda, cuda:0, mps.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--max-epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--n-samples", type=int, default=16, help="Number of stochastic samples during evaluation.")
    parser.add_argument("--init-seqlen", type=int, default=18, help="Observed prefix length.")
    parser.add_argument("--max-seqlen", type=int, default=120, help="Maximum trajectory length used for training.")
    parser.add_argument("--min-seqlen", type=int, default=36, help="Shortest usable trajectory length.")
    parser.add_argument(
        "--prediction-steps",
        type=int,
        default=24,
        help="Number of 10-minute steps evaluated after the observed prefix. Default is 24 (= 4 hours).",
    )
    parser.add_argument("--top-k", type=parse_optional_int, default=10, help="Top-k sampling cutoff or 'none'.")
    parser.add_argument("--r-vicinity", type=int, default=40, help="Spatial vicinity for constrained sampling.")
    parser.add_argument("--mode", default="pos", help="Model mode. Default matches the official release.")
    parser.add_argument("--sample-mode", default="pos_vicinity", help="Sampling mode used during evaluation.")
    parser.add_argument("--learning-rate", type=float, default=6e-4, help="AdamW learning rate.")
    parser.add_argument("--tb-log", action="store_true", help="Enable TensorBoard logging.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only run evaluation.")
    parser.add_argument("--quick-run", action="store_true", help="Use a very small subset for a smoke test.")
    parser.add_argument("--max-train-tracks", type=int, default=None, help="Limit the number of train trajectories.")
    parser.add_argument("--max-valid-tracks", type=int, default=None, help="Limit the number of valid trajectories.")
    parser.add_argument("--max-test-tracks", type=int, default=None, help="Limit the number of test trajectories.")

    parser.add_argument("--lat-size", type=int, default=None, help="Number of latitude bins.")
    parser.add_argument("--lon-size", type=int, default=None, help="Number of longitude bins.")
    parser.add_argument("--sog-size", type=int, default=None, help="Number of speed-over-ground bins.")
    parser.add_argument("--cog-size", type=int, default=None, help="Number of course-over-ground bins.")
    parser.add_argument("--n-lat-embd", type=int, default=None, help="Latitude embedding size.")
    parser.add_argument("--n-lon-embd", type=int, default=None, help="Longitude embedding size.")
    parser.add_argument("--n-sog-embd", type=int, default=None, help="SOG embedding size.")
    parser.add_argument("--n-cog-embd", type=int, default=None, help="COG embedding size.")
    parser.add_argument("--lat-min", type=float, default=None, help="ROI minimum latitude.")
    parser.add_argument("--lat-max", type=float, default=None, help="ROI maximum latitude.")
    parser.add_argument("--lon-min", type=float, default=None, help="ROI minimum longitude.")
    parser.add_argument("--lon-max", type=float, default=None, help="ROI maximum longitude.")
    parser.add_argument(
        "--eval-lat-range",
        type=float,
        default=None,
        help="Latitude span used to convert normalized coordinates back to degrees during evaluation.",
    )
    parser.add_argument(
        "--eval-lon-range",
        type=float,
        default=None,
        help="Longitude span used to convert normalized coordinates back to degrees during evaluation.",
    )
    return parser


def build_config(args: argparse.Namespace) -> Config:
    config = Config(
        dataset_name=args.dataset_name,
        ablation=args.ablation,
        data_dir=args.data_dir,
        trainset_name=args.trainset_name,
        validset_name=args.validset_name,
        testset_name=args.testset_name,
        results_root=args.results_root,
        run_name=args.run_name,
        device=args.device,
        seed=args.seed,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        num_workers=args.num_workers,
        n_samples=args.n_samples,
        init_seqlen=args.init_seqlen,
        max_seqlen=args.max_seqlen,
        min_seqlen=args.min_seqlen,
        prediction_steps=args.prediction_steps,
        top_k=args.top_k,
        r_vicinity=args.r_vicinity,
        mode=args.mode,
        sample_mode=args.sample_mode,
        learning_rate=args.learning_rate,
        tb_log=args.tb_log,
        retrain=not args.eval_only,
        quick_run=args.quick_run,
        max_train_tracks=args.max_train_tracks,
        max_valid_tracks=args.max_valid_tracks,
        max_test_tracks=args.max_test_tracks,
        lat_size=args.lat_size,
        lon_size=args.lon_size,
        sog_size=args.sog_size,
        cog_size=args.cog_size,
        n_lat_embd=args.n_lat_embd,
        n_lon_embd=args.n_lon_embd,
        n_sog_embd=args.n_sog_embd,
        n_cog_embd=args.n_cog_embd,
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        lon_min=args.lon_min,
        lon_max=args.lon_max,
        eval_lat_range=args.eval_lat_range,
        eval_lon_range=args.eval_lon_range,
    )
    return config


def ensure_savedir(cf: Config) -> Path:
    savedir = Path(cf.savedir)
    savedir.mkdir(parents=True, exist_ok=True)
    utils.new_log(cf.savedir, "log")
    config_path = savedir / "config.json"
    config_path.write_text(json.dumps(cf.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return savedir


def load_split(datapath: Path, cf: Config, phase: str, limit: int | None) -> list[dict]:
    logging.info("Loading %s split from %s", phase, datapath)
    with datapath.open("rb") as handle:
        raw_records = pickle.load(handle)

    usable_records = []
    for vessel in raw_records:
        record = dict(vessel)
        trajectory = np.asarray(record["traj"]).copy()
        try:
            moving_idx = np.where(trajectory[:, 2] > cf.moving_threshold)[0][0]
        except IndexError:
            moving_idx = len(trajectory) - 1
        trajectory = trajectory[moving_idx:, :]
        if np.isnan(trajectory).any() or len(trajectory) <= cf.min_seqlen:
            continue
        record["traj"] = trajectory
        usable_records.append(record)
        if limit is not None and len(usable_records) >= limit:
            break

    logging.info(
        "%s split: %d raw trajectories, %d usable after filtering.",
        phase,
        len(raw_records),
        len(usable_records),
    )
    return usable_records


def build_dataset(records: list[dict], cf: Config):
    dataset_cls = datasets.AISDataset_grad if cf.mode in ("pos_grad", "grad") else datasets.AISDataset
    return dataset_cls(records, max_seqlen=cf.max_seqlen + 1, device=cf.device)


def build_dataloader(dataset, cf: Config, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cf.batch_size,
        shuffle=shuffle,
        num_workers=cf.num_workers,
        pin_memory=cf.device.type == "cuda",
    )


def prepare_data(cf: Config):
    split_filenames = {
        "train": (cf.trainset_name, cf.max_train_tracks),
        "valid": (cf.validset_name, cf.max_valid_tracks),
        "test": (cf.testset_name, cf.max_test_tracks),
    }

    raw_data = {}
    split_datasets = {}
    split_loaders = {}
    for phase, (filename, limit) in split_filenames.items():
        datapath = Path(cf.datadir) / filename
        raw_data[phase] = load_split(datapath, cf, phase, limit)
        split_datasets[phase] = build_dataset(raw_data[phase], cf)
        split_loaders[phase] = build_dataloader(split_datasets[phase], cf, shuffle=phase != "test")

    cf.final_tokens = 2 * len(split_datasets["train"]) * cf.max_seqlen
    return raw_data, split_datasets, split_loaders


def evaluate(model: torch.nn.Module, test_loader: DataLoader, cf: Config) -> np.ndarray:
    checkpoint_path = Path(cf.ckpt_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. "
            "Run training first or pass --eval-only only after a checkpoint exists."
        )

    state_dict = torch.load(checkpoint_path, map_location=cf.device)
    model.load_state_dict(state_dict)
    model.eval()

    v_ranges = torch.tensor([cf.eval_lat_range, cf.eval_lon_range, 0, 0], device=cf.device)
    v_roi_min = torch.tensor([model.lat_min, model.lon_min, 0, 0], device=cf.device)
    max_eval_seqlen = min(cf.max_seqlen, cf.init_seqlen + cf.prediction_steps)

    min_error_batches = []
    mask_batches = []
    progress = tqdm(enumerate(test_loader), total=len(test_loader), desc="Evaluating")
    with torch.no_grad():
        for _, (seqs, masks, seqlens, mmsis, time_starts) in progress:
            seqs_init = seqs[:, :cf.init_seqlen, :].to(cf.device)
            masks = masks[:, :max_eval_seqlen].to(cf.device)
            inputs = seqs[:, :max_eval_seqlen, :].to(cf.device)
            batch_size = seqs.shape[0]
            eval_samples = cf.n_samples if getattr(model, "output_representation", "classification") == "classification" else 1

            error_ensemble = torch.zeros(
                (batch_size, max_eval_seqlen - cf.init_seqlen, eval_samples),
                device=cf.device,
            )
            for sample_id in range(eval_samples):
                preds = trainers.sample(
                    model,
                    seqs_init,
                    max_eval_seqlen - cf.init_seqlen,
                    temperature=1.0,
                    sample=getattr(model, "output_representation", "classification") == "classification",
                    sample_mode=cf.sample_mode,
                    r_vicinity=cf.r_vicinity,
                    top_k=cf.top_k,
                )
                input_coords = (inputs * v_ranges + v_roi_min) * torch.pi / 180
                pred_coords = (preds * v_ranges + v_roi_min) * torch.pi / 180
                distances = utils.haversine(input_coords, pred_coords) * masks
                error_ensemble[:, :, sample_id] = distances[:, cf.init_seqlen:]

            min_error_batches.append(error_ensemble.min(dim=-1).values)
            mask_batches.append(masks[:, cf.init_seqlen:])

    masks = torch.cat(mask_batches, dim=0)
    min_errors = torch.cat(min_error_batches, dim=0) * masks
    prediction_errors = min_errors.sum(dim=0) / masks.sum(dim=0)
    return prediction_errors.detach().cpu().numpy()


def save_prediction_plot(pred_errors: np.ndarray, cf: Config) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    savedir = Path(cf.savedir)
    output_path = savedir / "prediction_error.png"
    metrics_path = savedir / "metrics.json"

    plt.figure(figsize=(9, 6), dpi=150)
    times = np.arange(len(pred_errors)) / 6
    plt.plot(times, pred_errors)

    for hour, timestep in ((1, 6), (2, 12), (3, 18)):
        if timestep >= len(pred_errors):
            continue
        plt.plot(hour, pred_errors[timestep], "o")
        plt.plot([hour, hour], [0, pred_errors[timestep]], "r")
        plt.plot([0, hour], [pred_errors[timestep], pred_errors[timestep]], "r")
        plt.text(hour + 0.12, pred_errors[timestep] - 0.5, f"{pred_errors[timestep]:.4f}", fontsize=10)

    plt.xlabel("Time (hours)")
    plt.ylabel("Prediction errors (km)")
    plt.xlim([0, 12])
    plt.ylim([0, 20])
    plt.savefig(output_path)
    plt.close()

    headline_metrics = {
        "pred_errors_km": pred_errors.tolist(),
        "hour_1_km": float(pred_errors[6]) if len(pred_errors) > 6 else None,
        "hour_2_km": float(pred_errors[12]) if len(pred_errors) > 12 else None,
        "hour_3_km": float(pred_errors[18]) if len(pred_errors) > 18 else None,
    }
    metrics_path.write_text(json.dumps(headline_metrics, indent=2), encoding="utf-8")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cf = build_config(args)

    utils.set_seed(cf.seed)
    torch.pi = torch.acos(torch.zeros(1)).item() * 2

    savedir = ensure_savedir(cf)
    logging.info("Using device: %s", cf.device)
    logging.info("Results directory: %s", savedir)
    logging.info("Paper-aligned mode: %s / %s", cf.mode, cf.sample_mode)
    logging.info(
        "Ablation setting: %s (input=%s, loss=%s)",
        cf.ablation,
        cf.input_representation,
        cf.loss_type,
    )

    tb_writer = None
    if cf.tb_log:
        if SummaryWriter is None:
            raise RuntimeError("TensorBoard logging requested, but tensorboard is not installed.")
        tb_writer = SummaryWriter(log_dir=str(savedir / "tensorboard"))

    _, split_datasets, split_loaders = prepare_data(cf)
    model = models.TrAISformer(cf, partition_model=None)
    trainer = trainers.Trainer(
        model,
        split_datasets["train"],
        split_datasets["valid"],
        cf,
        savedir=cf.savedir,
        device=cf.device,
        aisdls=split_loaders,
        INIT_SEQLEN=cf.init_seqlen,
        tb_writer=tb_writer,
    )

    if cf.retrain:
        logging.info("Starting training.")
        trainer.train()
    else:
        logging.info("Skipping training because --eval-only was requested.")

    pred_errors = evaluate(model, split_loaders["test"], cf)
    plot_path = save_prediction_plot(pred_errors, cf)
    logging.info("Saved prediction plot to %s", plot_path)
    logging.info(
        "Prediction error summary (km): 1h=%s, 2h=%s, 3h=%s",
        f"{pred_errors[6]:.4f}" if len(pred_errors) > 6 else "n/a",
        f"{pred_errors[12]:.4f}" if len(pred_errors) > 12 else "n/a",
        f"{pred_errors[18]:.4f}" if len(pred_errors) > 18 else "n/a",
    )

    if tb_writer is not None:
        tb_writer.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
