"""Compare o VAE inicial e o treinado sem usar exemplos vistos no treino.

Uso na raiz do repositório: python -m scripts.evaluate_landscapes runs/paisagens
"""
import argparse
import json
from pathlib import Path

import torch

from visionengine.models import build_vae
from visionengine.train import common as C


@torch.no_grad()
def evaluate(root: Path, count: int = 16) -> dict:
    cfg = json.loads((root / "plan.json").read_text())["config"]
    data = cfg["data"]
    if data["source"] != "landscapes" or count < 1:
        raise ValueError("Use um treino de paisagens e um número positivo de clipes")
    last = data["seed"] + data["synthetic_n"] - 1
    first = max(10000, last + 1)
    held_out = C.build_dataset(dict(data, synthetic_n=count, seed=first))
    device = C.pick_device(cfg["device"])
    C.seed_everything(cfg["seed"])
    vae = build_vae(cfg["model"]["vae"]).to(device).eval()

    def reconstruction_error():
        errors = []
        for i in range(count):
            x = held_out[i]["video"][None].to(device)
            reconstructed, _, _ = vae(x, sample=False)
            errors.append(float((reconstructed - x).abs().mean()))
        return sum(errors) / count

    before = reconstruction_error()
    C.load_weights(vae, root / "model" / "vae.safetensors")
    return {"device": str(device), "held_out_count": count, "held_out_seed": first,
            "first_train_seed": data["seed"], "last_train_seed": last,
            "untrained_l1": before, "trained_l1": reconstruction_error()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Pasta com plan.json e model/")
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.directory, args.count), indent=2, allow_nan=False))
