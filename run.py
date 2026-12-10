"""Train and evaluate FailureSpot detectors on LIBERO-10."""
import argparse
import csv
import io
import json
import secrets
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.stats import rankdata

from data import POLICY_DIRS, SEEN_TASKS, load_episodes, split_episodes, weak_targets
from detectors import HEADS, acquire, fit, pack, predict

METRICS = ("trajectory_seen", "trajectory_unseen", "timestamp_seen", "timestamp_unseen")


def auroc(truth, scores):
    truth = np.asarray(truth)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite prediction during evaluation")
    positives = int(truth.sum())
    negatives = len(truth) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[truth == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def evaluate(episodes, keys, probabilities, horizons):
    labels, scores, outcomes = [], [], []
    for key in keys:
        episode = episodes[key]
        horizon = horizons[episode.task]
        scores.append(probabilities[key][:horizon])
        labels.append(episode.labels[:horizon])
        outcomes.append(1 - episode.success)
    return (auroc(outcomes, [score.max() for score in scores]),
            auroc(np.concatenate(labels), np.concatenate(scores)))


def metric_record(values):
    return {name: float(value) if np.isfinite(value) else None
            for name, value in zip(METRICS, values)}


def load_weights(model, archive, member):
    state = torch.load(io.BytesIO(archive.read(member)), map_location="cpu", weights_only=True)
    model.load_state_dict(state)


def train_or_replay(episodes, policy, head, fold, split, weak, args, archive, dest):
    train = split["train"]
    weak_seed = args.seed + fold
    policy_index = list(POLICY_DIRS).index(policy)
    fine_seed = 730000 + 10000 * policy_index + 1000 * (head == "lstm") + weak_seed
    torch.manual_seed(weak_seed)
    dim = episodes[train[0]].features.shape[1]
    model = HEADS[head](dim).to(args.device)
    learning_rate = 1e-4 if head == "mlp" else 3e-4
    member = f"seed{fold}_{policy}_{head}.pt"
    if archive is None:
        fit(model, pack(episodes, train, weak, args.device), learning_rate)
        torch.save(model.state_dict(), dest / "weak.pt")
    else:
        load_weights(model, archive, "weak_weights/" + member)

    ranked = acquire(predict(model, episodes, train, args.device))
    chosen = set(ranked)
    precise = [key for key in train if key in chosen]
    remaining = [key for key in train if key not in chosen]
    if archive is None:
        torch.manual_seed(fine_seed)
        targets = {key: episodes[key].labels for key in precise}
        fit(model, pack(episodes, precise, targets, args.device), learning_rate,
            pack(episodes, remaining, weak, args.device))
        torch.save(model.state_dict(), dest / "model.pt")
    else:
        load_weights(model, archive, "weights/" + member)

    record = {"seen_tasks": SEEN_TASKS[fold], "fold_seed": weak_seed, "fine_tuning_seed": fine_seed,
              **split, "selected_by_rank": ranked}
    return model, record


def run_head(episodes, policy, head, fold, split, weak, horizons, args, archive):
    fold_path = Path(policy, head, f"fold{fold}")
    dest = args.output / fold_path
    dest.mkdir(parents=True)
    if args.weights is not None and args.weights.is_dir():
        source = args.weights / fold_path
        result = json.loads((source / "result.json").read_text())
        dim = episodes[result["train"][0]].features.shape[1]
        model = HEADS[head](dim).to(args.device)
        model.load_state_dict(torch.load(source / "model.pt", map_location="cpu", weights_only=True))
    else:
        model, result = train_or_replay(episodes, policy, head, fold, split, weak, args, archive, dest)

    scores = predict(model, episodes, result["seen"] + result["unseen"], args.device)
    seen, unseen = [evaluate(episodes, result[group], scores, horizons) for group in ("seen", "unseen")]
    values = 100 * np.array([seen[0], unseen[0], seen[1], unseen[1]])
    result["auroc_points"] = metric_record(values)
    (dest / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(policy, head, "fold", fold, np.round(values, 3), flush=True)
    return values


def select_pairs(parser, args, available):
    if args.pair:
        if args.policy or args.head:
            parser.error("Use --pair on its own or filter with --policy and --head")
        for policy, head in args.pair:
            if [policy, head] not in available:
                parser.error(f"Unavailable pair: {policy} {head}")
        return [pair for pair in available if pair in args.pair]

    pairs = [[policy, head] for policy, head in available
             if args.policy in (None, policy) and args.head in (None, head)]
    if not pairs:
        parser.error("No trained policy and head match the requested selection")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing pi0, pi0_fast and openvla")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for this run")
    parser.add_argument("--seed", type=int, help="Optional seed to repeat the episode draw and training.")
    parser.add_argument("--weights", type=Path, help="Evaluate a training output directory or a checkpoint ZIP")
    parser.add_argument("--policy", choices=POLICY_DIRS, help="Select one policy")
    parser.add_argument("--head", choices=HEADS, help="Select one detector head")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("POLICY", "HEAD"),
                        help="Select a policy and head together. Repeat for multiple pairs.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    available = [[policy, head] for policy in POLICY_DIRS for head in HEADS]
    saved_run = args.weights is not None and args.weights.is_dir()
    if args.weights is not None:
        seed = 0
        if saved_run:
            metadata = args.weights / "run.json"
            if not metadata.is_file():
                parser.error("--weights must point to a training output directory containing run.json")
            previous = json.loads(metadata.read_text())
            if previous["mode"] != "train":
                parser.error("--weights requires a training run with saved model checkpoints")
            if "pairs" in previous:
                available = previous["pairs"]
            else:
                available = [[p, h] for p in previous["policies"] for h in previous["heads"]]
            seed = previous["base_seed"]
        elif not args.weights.is_file():
            parser.error(f"Checkpoint path does not exist: {args.weights}")
        if args.seed not in (None, seed):
            parser.error(f"The supplied weights use base seed {seed}")
        args.seed = seed
    elif args.seed is None:
        args.seed = secrets.randbelow(2**31)
    if not 0 <= args.seed < 2**31:
        parser.error("--seed must be in [0, 2**31)")
    pairs = select_pairs(parser, args, available)
    heads_by_policy = {}
    for policy, head in pairs:
        heads_by_policy.setdefault(policy, []).append(head)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_device(torch.device(args.device).index or 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {"base_seed": args.seed, "seen_tasks": SEEN_TASKS, "pairs": pairs,
                "policies": list(heads_by_policy), "heads": list(dict.fromkeys(head for _, head in pairs)),
                "mode": "replay" if args.weights else "train", "device": args.device,
                "torch": torch.__version__, "numpy": np.__version__}
    (args.output / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Base seed {args.seed} | {args.output}", flush=True)
    rows = []
    with (ZipFile(args.weights) if args.weights and not saved_run else nullcontext()) as archive:
        for policy, heads in heads_by_policy.items():
            episodes = load_episodes(args.data, policy)
            horizons = {task: min(len(ep.labels) for ep in episodes.values() if ep.task == task)
                        for task in range(10)}
            by_head = {head: [] for head in heads}
            for fold, tasks in enumerate(SEEN_TASKS):
                split, weak = None, None
                if not saved_run:
                    split = split_episodes(policy, tasks, args.seed + fold)
                    if archive is None:
                        weak = weak_targets(episodes, split["train"], policy)
                for head in heads:
                    values = run_head(episodes, policy, head, fold, split, weak, horizons, args, archive)
                    by_head[head].append(values)
            for head, folds in by_head.items():
                means = metric_record(np.mean(folds, axis=0))
                rows.append([policy, head, *means.values()])
    with (args.output / "table.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("policy", "head", *METRICS))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
