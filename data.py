from dataclasses import dataclass
from pathlib import Path

import numpy as np


SEEN_TASKS = ((1, 2, 3), (2, 3, 7), (0, 2, 7))
POLICY_DIRS = {"pi0": "pi0", "pi0fast": "pi0_fast", "openvla": "openvla"}


@dataclass
class Episode:
    features: np.ndarray
    action_signals: np.ndarray
    labels: np.ndarray
    success: int
    task: int


def action_signals(chunks, policy):
    actions = chunks[:, :10]
    change = np.zeros(len(actions), dtype=np.float32)
    if policy == "openvla":
        executed = actions[:, 0]
        delta = np.diff(executed, axis=0)
        change[1:] = np.mean(delta * delta, axis=1)
        magnitude = np.sqrt(np.mean(executed ** 2, axis=1))
        channels = (change, magnitude, np.zeros_like(change), np.zeros_like(change))
    else:
        overlap = actions[:-1, 5:] - actions[1:, :5]
        change[1:] = np.linalg.norm(overlap, axis=-1).mean(axis=1)
        magnitude = np.sqrt(np.mean(actions ** 2, axis=(1, 2)))
        roughness = np.linalg.norm(np.diff(actions, axis=1), axis=-1).mean(axis=1)
        executed = np.sqrt(np.mean(actions[:, :5] ** 2, axis=(1, 2)))
        channels = (change, magnitude, roughness, executed)

    columns = []
    for channel in channels:
        moving_average = np.empty_like(channel)
        moving_average[0] = channel[0]
        for step in range(1, len(channel)):
            moving_average[step] = 0.8 * moving_average[step - 1] + 0.2 * channel[step]
        columns.extend((channel, moving_average, np.diff(channel, prepend=channel[0])))
    return np.stack(columns, axis=1)


def load_episodes(data_dir: Path, policy):
    episodes = {}
    for task in range(10):
        for episode_id in range(50):
            key = f"task{task}--ep{episode_id}"
            path = data_dir / POLICY_DIRS[policy] / f"{key}.npz"
            with np.load(path, allow_pickle=False) as record:
                features = record["features"]
                chunks = record["action_chunks"]
                labels = record["timestamp_labels"]
                success = int(record["success"])
                if (int(record["task_id"]), int(record["episode_id"])) != (task, episode_id):
                    raise ValueError(f"Episode ID mismatch in {path}")
                if features.ndim != 2 or len(features) == 0 or labels.shape != (len(features),):
                    raise ValueError(f"Invalid feature or label shape in {path}")
                if len(chunks) != len(features) or success not in (0, 1):
                    raise ValueError(f"Invalid actions or outcome in {path}")
                if not np.isin(labels, (0, 1)).all():
                    raise ValueError(f"Invalid timestamp label in {path}")
            episodes[key] = Episode(features, action_signals(chunks, policy), labels, success, task)
    return episodes


def split_episodes(policy, seen_tasks, fold_seed):
    train, seen, unseen = [], [], []
    for task in (*seen_tasks, *sorted(set(range(10)) - set(seen_tasks))):
        keys = [f"task{task}--ep{i}" for i in range(50)]
        if task not in seen_tasks:
            unseen.extend(keys)
            continue
        offset = 100 * fold_seed + task
        if policy == "openvla":
            draw = np.random.default_rng(718000 + offset).permutation(50)[:30]
        else:
            candidates = np.random.default_rng(707000 + offset).permutation(50)[:32]
            order = np.random.default_rng(707100 + offset).permutation(32)[:30]
            draw = candidates[order]
        selected = [keys[i] for i in draw]
        selected_set = set(selected)
        train.extend(selected)
        seen.extend(key for key in keys if key not in selected_set)
    return {"train": train, "seen": seen, "unseen": unseen}


def weak_targets(episodes, train, policy):
    if policy == "openvla":
        weights = [0.25, 0.30, 0, -0.15, -0.30, 0, 0, 0, 0, 0, 0, 0]
    else:
        weights = [0.30, 0.30, 0, 0.10, 0.10, 0, 0, 0, 0, 0.10, 0.10, 0]
    weights = np.asarray(weights, dtype=np.float32)
    signals = np.concatenate([episodes[key].action_signals for key in train]).astype(np.float64)
    mean = signals.mean(axis=0).astype(np.float32)
    std = signals.std(axis=0)
    std[std < 1e-6] = 1
    std = std.astype(np.float32)
    scores = {key: ((episodes[key].action_signals - mean) / std) @ weights for key in train}
    low, high = np.quantile(np.concatenate(list(scores.values())), [0.01, 0.99])
    if high <= low:
        raise ValueError("Weak targets have no variation in the training pool")
    return {key: np.clip((score - low) / (high - low), 0, 1).astype(np.float32)
            for key, score in scores.items()}
