"""One offline gradient check on a reviewed NFS episode; no checkpoint is saved."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from policy.model_util import make_policy
from policy.training_utils import EpisodicDataset, get_norm_stats


def run(path, device):
    torch.manual_seed(17)
    torch.set_num_threads(3)
    meta = json.loads((path / "nfs_episode.json").read_text())
    names = meta["camera_names"]
    stats, lengths = get_norm_stats([str(path)])
    horizon = 40
    dataset = EpisodicDataset(
        None,
        [str(path)],
        names,
        stats,
        [0],
        lengths,
        horizon,
        "Flow",
        width=160,
        height=96,
        observation_name=["qpos"],
    )
    with np.load(path / "arrays.npz") as d:
        close = np.flatnonzero(np.diff(d["action"][:, 15]) > 0.5)
        if not len(close):
            raise ValueError("Reviewed pickup sample has no right closing edge")
        anchor = max(0, int(close[-1]) - 10)
        indices = [anchor, len(d["row"]) - 1]
        images, state, action, pad = next(
            iter(DataLoader(Subset(dataset, indices), batch_size=2))
        )
        for b, i in enumerate(indices):
            n = int((~pad[b]).sum())
            np.testing.assert_allclose(
                action[b, :n].numpy() * stats["action_std"] + stats["action_mean"],
                d["action"][i : i + n],
                atol=1e-5,
            )
            np.testing.assert_allclose(
                state[b].numpy() * stats["qpos_std"] + stats["qpos_mean"],
                d["qpos"][i],
                atol=1e-5,
            )
            assert (d["runs"][i : i + n] == d["runs"][i]).all()
        assert pad[1].sum().item() == horizon - 1
        assert (~pad[0]).sum().item() > 11
        source_rows = d["row"][indices].tolist()
    policy = make_policy(
        "Flow",
        dict(
            lr=1e-4,
            width=160,
            height=96,
            camera_names=names,
            state_dim=16,
            action_dim=16,
            num_queries=horizon,
            hidden_dim=32,
            unet_depth=3,
            training_time_rtc=True,
        ),
    ).to(device)
    result = policy(
        state.to(device), images.to(device), action.to(device), pad.to(device)
    )
    loss = result["loss"]
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        policy.parameters(), float("inf"), error_if_nonfinite=True
    )
    assert loss.isfinite().item() and grad_norm.item() > 0
    print(
        json.dumps(
            dict(
                episode_uid=meta["episode_uid"],
                source_rows=source_rows,
                selected_rows=lengths[0],
                image_shape=list(images.shape),
                action_shape=list(action.shape),
                valid_steps=(~pad).sum(1).tolist(),
                device=str(device),
                loss=loss.item(),
                grad_norm=grad_norm.item(),
                instruction=meta["instruction"],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    run(args.episode, args.device)
