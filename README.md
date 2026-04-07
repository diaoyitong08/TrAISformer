# TrAISformer

PyTorch workspace for:

- Preprint: *TrAISformer - A generative transformer for AIS trajectory prediction* ([arXiv](https://arxiv.org/abs/2109.03958))
- Journal version: *A Transformer Network With Sparse Augmented Data Representation and Cross Entropy Loss for AIS-Based Vessel Trajectory Prediction* ([IEEE Access](https://doi.org/10.1109/ACCESS.2024.3349957))

The upstream transformer implementation is adapted from [minGPT](https://github.com/karpathy/minGPT).

## What is in this repo

- Official `ct_dma` processed dataset under [data/ct_dma](./data/ct_dma)
- A modernized `trAISformer.py` entrypoint with CLI arguments
- Automatic device selection for `cpu`, `cuda`, or `mps`
- A dataset validator for swapping in your own AIS data later
- The original paper settings as defaults for the bundled `ct_dma` run

## Minimal environment

The original repository ships a large historical Conda environment in [requirements.yml](./requirements.yml). For a current lightweight setup, install:

```bash
python -m pip install -r requirements-minimal.txt
```

If you want TensorBoard logging:

```bash
python -m pip install tensorboard
```

If you want the new raw-DMA preprocessing script to use geodesic interpolation
that is closer to the upstream GeoTrackNet preprocessing, also install:

```bash
python -m pip install pyproj
```

## Run with the official data

Quick smoke test:

```bash
python trAISformer.py --quick-run --device auto
```

Full training + evaluation:

```bash
python trAISformer.py --device auto
```

Run the paper ablations one by one:

```bash
python trAISformer.py --ablation full --device auto
python trAISformer.py --ablation standard_transformer --device auto
python trAISformer.py --ablation mlp_embedding --device auto
python trAISformer.py --ablation regression_loss --device auto
```

Or launch all four sequentially with the helper script:

```bash
bash scripts/run_paper_ablations.sh --dataset-name ct_dma --data-dir ./data/ct_dma --max-epochs 50
```

The four ablation names follow the paper:

- `full`: sparse `four-hot` input + embedding lookup + classification loss
- `standard_transformer`: direct continuous `[lat, lon, sog, cog]` input, no sparse encoding, MSE loss
- `mlp_embedding`: continuous `[lat, lon, sog, cog]` input passed through an MLP embedding, MSE loss
- `regression_loss`: sparse `four-hot` input retained, but the training objective is changed from cross-entropy to MSE

For thesis-style model comparison, two simple recurrent baselines are also included:

```bash
python run_sequence_baseline.py --model lstm --device auto --dataset-name ct_dma --data-dir ./data/ct_dma
python run_sequence_baseline.py --model gru --device auto --dataset-name ct_dma --data-dir ./data/ct_dma
```

Or launch both sequentially:

```bash
bash scripts/run_recurrent_baselines.sh --dataset-name ct_dma --data-dir ./data/ct_dma --max-epochs 50
```

Evaluation only, reusing an existing checkpoint:

```bash
python trAISformer.py --eval-only --device auto
```

If you trained with a custom `--run-name`, use the same `--run-name` again for evaluation.

Outputs are written to `results/<run-name-or-derived-config>/`:

- `model.pt`: best checkpoint
- `metrics.json`: headline 1h / 2h / 3h errors in km
- `prediction_error.png`: prediction error curve
- `config.json`: exact run configuration

To bundle the latest run for download or backup:

```bash
bash scripts/package_results.sh
```

## Prepare a new DMA time range

If you want to stay on the same Danish Maritime Authority source as the paper
but switch to a different period, use the two helper scripts in `scripts/`.

1. Download raw daily DMA zip files:

```bash
python scripts/download_dma_ais.py \
  --start-date 2024-04-01 \
  --end-date 2024-06-30 \
  --output-dir ./raw_dma_2024q2 \
  --skip-existing
```

2. Convert those raw zip files directly into TrAISformer `train/valid/test.pkl`
   files. The defaults already keep the paper ROI around Denmark:
   `lat=[55.5, 58.0]`, `lon=[10.3, 13.0]`, `sampling=10 minutes`,
   `cargo+tanker only`.

```bash
python scripts/prepare_dma_dataset.py \
  --input-dir ./raw_dma_2024q2 \
  --dataset-name dma_2024q2 \
  --train-start 2024-04-01 --train-end 2024-05-20 \
  --valid-start 2024-05-21 --valid-end 2024-05-31 \
  --test-start 2024-06-01 --test-end 2024-06-30
```

This creates:

- `data/dma_2024q2/dma_2024q2_train.pkl`
- `data/dma_2024q2/dma_2024q2_valid.pkl`
- `data/dma_2024q2/dma_2024q2_test.pkl`
- `data/dma_2024q2/dma_2024q2_metadata.json`

Validate the generated split:

```bash
python scripts/validate_dataset.py data/dma_2024q2/dma_2024q2_train.pkl
```

Then train with the same geometry as the paper ROI:

```bash
python trAISformer.py \
  --dataset-name dma_2024q2 \
  --data-dir ./data/dma_2024q2 \
  --lat-size 250 \
  --lon-size 270 \
  --sog-size 30 \
  --cog-size 72 \
  --n-lat-embd 256 \
  --n-lon-embd 256 \
  --n-sog-embd 128 \
  --n-cog-embd 128 \
  --lat-min 55.5 \
  --lat-max 58.0 \
  --lon-min 10.3 \
  --lon-max 13.0 \
  --eval-lat-range 2.5 \
  --eval-lon-range 2.7
```

Notes:

- The raw DMA archive is read directly from the official daily zip files.
- The preprocessing keeps the public GeoTrackNet/TrAISformer steps that are
  available in code: cargo+tanker filtering, gap-based voyage splitting,
  outlier removal, fixed-interval resampling, 24 h subtrack splitting, and
  `[lat, lon, sog, cog]` normalization.
- Raw DMA daily files do not expose the GeoTrackNet distance-to-coast column,
  so that specific filter is omitted in `scripts/prepare_dma_dataset.py`.

## Custom dataset format

Each split file must be a pickle containing a Python `list` of trajectory dictionaries.

Each item should look like:

```python
{
    "mmsi": 209155000,
    "traj": np.ndarray,  # shape: (T, >=5)
}
```

Expected `traj` columns:

```text
[lat_norm, lon_norm, sog_norm, cog_norm, unix_timestamp, ...optional extra columns]
```

Important assumptions:

- `lat_norm`, `lon_norm`, `sog_norm`, `cog_norm` are normalized to `[0, 1)`.
- The first four columns are what the model consumes.
- Column 5 is the starting timestamp used for bookkeeping.
- File naming defaults to:
  - `<dataset_name>_train.pkl`
  - `<dataset_name>_valid.pkl`
  - `<dataset_name>_test.pkl`

Validate a split before training:

```bash
python scripts/validate_dataset.py data/ct_dma/ct_dma_train.pkl
```

## Train on your own dataset later

See also [CUSTOM_DATASET.md](./CUSTOM_DATASET.md) for a practical checklist of what files to keep and how the replacement dataset must be structured.

If your new dataset follows the same filename convention:

```bash
python trAISformer.py \
  --dataset-name my_ais \
  --data-dir ./data/my_ais \
  --lat-size 250 \
  --lon-size 300 \
  --sog-size 30 \
  --cog-size 72 \
  --n-lat-embd 256 \
  --n-lon-embd 256 \
  --n-sog-embd 128 \
  --n-cog-embd 128 \
  --lat-min 20.0 \
  --lat-max 30.0 \
  --lon-min 110.0 \
  --lon-max 125.0 \
  --eval-lat-range 10.0 \
  --eval-lon-range 15.0
```

If your filenames differ, also pass:

```bash
--trainset-name your_train.pkl --validset-name your_valid.pkl --testset-name your_test.pkl
```

## Notes on the paper alignment

- The model keeps the official sparse discretization over `lat/lon/sog/cog`.
- Loss remains cross-entropy over the discretized bins.
- The bundled `ct_dma` preset keeps the release defaults from the official code.
- Evaluation is reported in kilometers, matching the upstream repository note.

## License

See [LICENSE](./LICENSE).
