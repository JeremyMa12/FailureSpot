"""Predict per-timestamp failure probabilities for one episode."""
import argparse
from pathlib import Path

import numpy as np
import torch

from detectors import HEADS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True, help="NPZ containing features[T,D]")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained model.pt")
    parser.add_argument("--head", choices=HEADS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New .npy file")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with np.load(args.episode, allow_pickle=False) as episode:
        features = np.asarray(episode["features"], dtype=np.float32)
    if features.ndim != 2 or features.shape[0] == 0:
        parser.error("Expected a nonempty feature matrix with shape [T,D]")
    model = HEADS[args.head](features.shape[1]).to(args.device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        probabilities = model(torch.from_numpy(features).to(args.device)[None])[0].cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.save(stream, probabilities, allow_pickle=False)


if __name__ == "__main__":
    main()
