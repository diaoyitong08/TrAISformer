#!/usr/bin/env python
# coding=utf-8
"""Train and evaluate simple recurrent baselines on the ct_dma splits."""

from __future__ import annotations

import argparse
import logging

import torch

import baseline_models
import trainers
import utils
from config_trAISformer import Config
from trAISformer import ensure_savedir, prepare_data, evaluate, save_prediction_plot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run recurrent baselines for model comparison.")
    parser.add_argument("--model", choices=("lstm", "gru"), default="lstm", help="Baseline model type.")
    parser.add_argument("--dataset-name", default="ct_dma", help="Dataset prefix used for split filenames.")
    parser.add_argument("--data-dir", default=None, help="Directory containing dataset pickle files.")
    parser.add_argument("--results-root", default="./results", help="Root directory for outputs.")
    parser.add_argument("--run-name", default=None, help="Optional short name for the run directory.")
    parser.add_argument("--device", default="auto", help="Device string: auto, cpu, cuda, cuda:0, mps.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--max-epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--init-seqlen", type=int, default=18, help="Observed prefix length.")
    parser.add_argument("--max-seqlen", type=int, default=120, help="Maximum trajectory length used for training.")
    parser.add_argument("--min-seqlen", type=int, default=36, help="Shortest usable trajectory length.")
    parser.add_argument("--prediction-steps", type=int, default=24, help="Number of evaluated future steps.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="AdamW learning rate.")
    parser.add_argument("--hidden-size", type=int, default=256, help="RNN hidden size.")
    parser.add_argument("--num-layers", type=int, default=2, help="RNN layer count.")
    parser.add_argument("--dropout", type=float, default=0.1, help="RNN dropout.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only run evaluation.")
    parser.add_argument("--quick-run", action="store_true", help="Use a very small subset for a smoke test.")
    parser.add_argument("--max-train-tracks", type=int, default=None, help="Limit the number of train trajectories.")
    parser.add_argument("--max-valid-tracks", type=int, default=None, help="Limit the number of valid trajectories.")
    parser.add_argument("--max-test-tracks", type=int, default=None, help="Limit the number of test trajectories.")
    return parser


def build_config(args: argparse.Namespace) -> Config:
    run_name = args.run_name or f"{args.dataset_name}_compare_{args.model}"
    cf = Config(
        dataset_name=args.dataset_name,
        data_dir=args.data_dir,
        results_root=args.results_root,
        run_name=run_name,
        device=args.device,
        seed=args.seed,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        num_workers=args.num_workers,
        init_seqlen=args.init_seqlen,
        max_seqlen=args.max_seqlen,
        min_seqlen=args.min_seqlen,
        prediction_steps=args.prediction_steps,
        learning_rate=args.learning_rate,
        retrain=not args.eval_only,
        quick_run=args.quick_run,
        max_train_tracks=args.max_train_tracks,
        max_valid_tracks=args.max_valid_tracks,
        max_test_tracks=args.max_test_tracks,
    )
    cf.baseline_model = args.model
    cf.hidden_size = args.hidden_size
    cf.num_layers = args.num_layers
    cf.dropout = args.dropout
    return cf


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cf = build_config(args)

    utils.set_seed(cf.seed)
    torch.pi = torch.acos(torch.zeros(1)).item() * 2

    savedir = ensure_savedir(cf)
    logging.info("Using device: %s", cf.device)
    logging.info("Results directory: %s", savedir)
    logging.info(
        "Running %s baseline (hidden=%d, layers=%d, dropout=%.2f).",
        args.model,
        args.hidden_size,
        args.num_layers,
        args.dropout,
    )

    _, split_datasets, split_loaders = prepare_data(cf)
    model = baseline_models.RecurrentBaseline(
        cf,
        model_type=args.model,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    trainer = trainers.Trainer(
        model,
        split_datasets["train"],
        split_datasets["valid"],
        cf,
        savedir=cf.savedir,
        device=cf.device,
        aisdls=split_loaders,
        INIT_SEQLEN=cf.init_seqlen,
    )

    if cf.retrain:
        logging.info("Starting %s baseline training.", args.model)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
