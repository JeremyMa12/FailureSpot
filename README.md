# FailureSpot on LIBERO-10

Train MLP and LSTM failure detectors on recorded π₀, π₀-FAST, and OpenVLA trajectories. Each detector predicts a failure probability at every policy timestamp.

## Setup

Run the commands below from the repository root with Python 3.11.

```bash
python -m pip install -r requirements.txt
```

## Dataset

Download the [FailureSpot LIBERO-10 dataset](https://drive.google.com/file/d/1sMfDm5yOzuBOQ7LIf2VKtja_Zc7BrMPl/view?usp=drive_link). If you saved the ZIP in your Downloads folder, run this command from the repository root.

```bash
unzip ~/Downloads/failurespot_libero_data.zip
```

This creates `data/pi0/`, `data/pi0_fast/`, and `data/openvla/`, with 500 episodes per policy. If you extract the archive elsewhere, pass the extracted `data/` directory to `--data`. The [dataset README](DATASET.md) describes the episode format and timestamp annotations.

## Train

You can train any of the six combinations of policy (π₀, π₀-FAST, or OpenVLA) and detector head (MLP or LSTM). For example, this command trains only the π₀ MLP.

```bash
python run.py --data data --output runs/pi0-mlp --pair pi0 mlp
```

Repeat `--pair` to train several combinations in one run. This example trains the π₀ MLP and the OpenVLA LSTM.

```bash
python run.py --data data --output runs/train --pair pi0 mlp --pair openvla lstm
```

Policy names are `pi0`, `pi0fast`, and `openvla`. Head names are `mlp` and `lstm`. Omit the selection to train all six combinations, or use `--policy` or `--head` alone to select a whole policy or head.

Use a new output directory for each run. Its `table.csv` contains one row per selected combination, with trajectory- and timestamp-level AUROC on seen and unseen tasks, averaged over three splits on a 0–100 scale. Each split's checkpoint is saved under `<policy>/<head>/fold<N>/model.pt`.

## Evaluate trained detectors

Point `--weights` at the training output directory. By default, evaluation uses every combination saved in that run and the same held-out episodes.

```bash
python run.py --data data --weights runs/train --output runs/eval
```

To evaluate only the OpenVLA LSTM from the two-pair run above, select it explicitly.

```bash
python run.py --data data --weights runs/train --output runs/eval-lstm --pair openvla lstm
```

Both commands write `table.csv` in their respective output directories.

## Predict on one episode

```bash
python predict.py --episode data/pi0/task0--ep0.npz \
  --checkpoint runs/train/pi0/mlp/fold0/model.pt --head mlp \
  --output runs/predictions/task0--ep0.npy
```

Use a checkpoint for the episode’s policy and the matching head. Prediction requires only the `features[T,D]` array. The output is a length-`T` NumPy array of failure probabilities in timestamp order. Set `--device` to select the CPU or a specific GPU.
