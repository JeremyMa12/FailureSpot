import numpy as np
import torch
from scipy.special import entr
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.projector = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(),
                                       nn.Linear(256, 1), nn.Sigmoid())

    def forward(self, features):
        return self.projector(features).squeeze(-1)


class LSTM(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 256, batch_first=True)
        self.fc = nn.Linear(256, 1)

    def forward(self, features):
        states, _ = self.lstm(features)
        return torch.sigmoid(self.fc(states)).squeeze(-1)


HEADS = {"mlp": MLP, "lstm": LSTM}


def pack(episodes, keys, targets, device):
    length = max(len(episodes[key].features) for key in keys)
    dim = episodes[keys[0]].features.shape[1]
    features = np.zeros((len(keys), length, dim), dtype=np.float32)
    labels = np.zeros((len(keys), length), dtype=np.float32)
    mask = np.zeros_like(labels)
    for i, key in enumerate(keys):
        episode = episodes[key]
        end = len(episode.features)
        features[i, :end] = episode.features
        labels[i, :end] = targets[key]
        mask[i, :end] = 1
    success = np.array([episodes[key].success for key in keys], dtype=np.float32)
    return tuple(torch.from_numpy(value).to(device) for value in (features, labels, mask, success))


def batch_loss(model, batch, indices):
    indices = indices.to(batch[0].device)
    features, targets, mask, success = (x.index_select(0, indices) for x in batch)
    probabilities = model(features).clamp(1e-6, 1 - 1e-6)
    losses = F.binary_cross_entropy(probabilities, targets, reduction="none")
    episode_loss = (losses * mask).sum(-1) / mask.sum(-1)
    failed_loss = ((success == 0) * episode_loss).sum()
    successful_loss = ((success == 1) * episode_loss).sum()
    return (failed_loss + successful_loss) / len(indices)


def fit(model, batch, learning_rate, weak_batch=None):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    batches = DataLoader(range(len(batch[0])), batch_size=512, shuffle=True)
    if weak_batch is not None:
        weak_batches = DataLoader(range(len(weak_batch[0])), batch_size=512, shuffle=True)
    for _ in range(1000):
        weak_iterator = iter(weak_batches) if weak_batch is not None else None
        for indices in batches:
            loss = batch_loss(model, batch, indices)
            if weak_iterator is not None:
                loss = loss + 0.2 * batch_loss(model, weak_batch, next(weak_iterator))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Training produced a non-finite loss")


@torch.inference_mode()
def predict(model, episodes, keys, device):
    model.eval()
    return {key: model(torch.from_numpy(episodes[key].features).to(device)[None])[0].cpu().numpy()
            for key in keys}


def acquire(probabilities):
    scores = {}
    for key, values in probabilities.items():
        p = values.astype(np.float64)
        entropy = entr(p) + entr(1 - p)
        scores[key] = float(np.sort(entropy)[-35:].mean())

    def order(key):
        task, episode = key.split("--ep")
        return -scores[key], int(task[4:]), int(episode)

    return sorted(scores, key=order)[:23]
