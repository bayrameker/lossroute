"""Check the contribution of every step in three overlapping action chunks."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torchrl.envs.transforms import ActionChunkTransform
from torchrl.objectives import ACTLoss

from lossroute import Batch, audit, matching_objectives, to_json, to_text, write_html


class ResidualActor(torch.nn.Module):
    """Apply one controlled, nonnegative residual to every action coordinate."""

    def forward(self, observation: torch.Tensor, action_chunk: torch.Tensor):
        zero = torch.zeros_like(observation[..., :1])
        return action_chunk + observation.unsqueeze(-1), zero, zero


def check(use_mask: bool, action_dim: int):
    t = 3
    data = TensorDict(
        {
            "observation": torch.zeros(1, t, t, dtype=torch.float64),
            "action": torch.zeros(1, t, action_dim, dtype=torch.float64),
        },
        batch_size=[1, t],
    )
    chunks = ActionChunkTransform(t)(data)
    pad = chunks.get("action_is_pad")
    batch = Batch(weights=[1] * t, mask=(~pad[0]).tolist())
    assert batch == Batch.from_lengths([3, 2, 1])
    actor = TensorDictModule(
        ResidualActor(),
        in_keys=["observation", "action_chunk"],
        out_keys=["action_pred", "mu", "log_var"],
    )
    criterion = ACTLoss(actor)
    if use_mask:
        criterion.set_keys(pad_mask="action_is_pad")

    def measure(x, batch):
        td = chunks.clone()
        td.set("observation", torch.tensor(x, dtype=torch.float64).unsqueeze(0))
        result = criterion(td)
        assert result["loss_kl"].item() == 0
        return result["loss_reconstruction"].item()

    setting = "pad_mask configured" if use_mask else "default"
    return audit(
        measure,
        batch,
        "sequence_mean",
        name=f"ACTLoss / {setting} / {action_dim} coordinates",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masked", action="store_true", help="requires the pad_mask option")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reports = [check(args.masked, d) for d in (1, 2, 7)]
    print(to_text(reports))
    print("Matching objectives", matching_objectives(reports))
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "act.json").write_text(to_json(reports), encoding="utf-8")
        write_html(args.out / "act.html", reports)
    return int(any(not r.ok for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
