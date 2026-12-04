"""Load a frozen dual-FR3 release for offline Flash ALOHA Flow training."""

import argparse
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Subset

from policy.training_utils import EpisodicDataset


def load_release(
    release,
    *,
    width=160,
    height=96,
    horizon=40,
    data_aug=False,
    frame_store_dir=None,
    frame_store_workers=None,
):
    """Return train, optional validation (None for train-only releases), and stats."""
    release = Path(release)
    report = json.loads((release / "verification.json").read_text())
    with np.load(release / "normalization.npz", allow_pickle=False) as packed:
        stats = dict(packed)
    stats["robot_contract"] = report["robot"]
    seen = set()
    datasets = {}
    if set(report["split"]) not in ({"train"}, {"train", "val"}):
        raise ValueError("Unsupported release split")
    for split in report["split"]:
        rows = [
            json.loads(line)
            for line in (release / f"{split}.jsonl").read_text().splitlines()
        ]
        paths = []
        lengths = []
        for row in rows:
            path = Path(row["path"])
            uid = row["episode_uid"]
            meta = json.loads((path / "nfs_episode.json").read_text())
            if (
                uid in seen
                or row["split"] != split
                or uid != meta["episode_uid"]
                or meta["camera_names"] != report["views"]
                or meta["selected_rows"] != row["dataloader_rows"]
                or meta["schema"] != "nfs-franka-joint-v1"
            ):
                raise ValueError(f"Inconsistent release entry {uid} in {split}")
            seen.add(uid)
            paths.append(str(path))
            lengths.append(meta["selected_rows"])
        if (
            len(rows) != report["split"][split]["episodes"]
            or sum(lengths) != report["split"][split]["rows"]
        ):
            raise ValueError(f"Episode or row count mismatch in {split}")
        dataset = EpisodicDataset(
            None,
            paths,
            report["views"],
            stats,
            list(range(len(paths))),
            lengths,
            horizon,
            "Flow",
            width=width,
            height=height,
            observation_name=["qpos"],
            data_aug=data_aug and split == "train",
            frame_store_dir=frame_store_dir,
            frame_store_workers=frame_store_workers,
        )
        datasets[split] = Subset(dataset, range(int(dataset.cumulative_len[-1])))
    return datasets["train"], datasets.get("val"), stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    train, val, _ = load_release(parser.parse_args().release)
    for split, data in (("train", train), ("val", val)):
        if data is None:
            continue
        batch = next(iter(DataLoader(data, batch_size=2)))
        print(split, len(data), [tuple(t.shape) for t in batch])
