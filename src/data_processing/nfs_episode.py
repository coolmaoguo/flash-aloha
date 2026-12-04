"""Offline reader for NFS Franka joint demonstrations."""

import json
import numpy as np
from data_processing.episode_data import Group


class Jpegs:
    def __init__(self, path, data, name):
        self.indices = data[name + "_index"]
        self.offsets = data[name + "_offsets"]
        self.path = path
        self.key = name + "_jpeg"
        self.payload = None

    def __getitem__(self, row):
        if self.payload is None:
            with np.load(self.path, allow_pickle=False) as packed:
                self.payload = packed[self.key]
        index = self.indices[row]
        start, stop = self.offsets[index : index + 2]
        return self.payload[start:stop]


class NfsEpisode(Group):
    def __init__(self, path):
        meta = json.loads((path / "nfs_episode.json").read_text())
        if meta["schema"] != "nfs-franka-joint-v1":
            raise ValueError("Unsupported NFS episode schema")
        self.filename = str(path)
        self.attrs = dict(meta, compress=True, action_command_style="absolute")
        self.attrs["robot_contract"] = {
            "robot_contract_version": 1,
            "arms": {side: {"model": "Franka FR3"} for side in ("left", "right")},
        }
        with np.load(path / "arrays.npz", allow_pickle=False) as data:
            fields = {
                "observations/qpos": data["qpos"],
                "action": data["action"],
                "continuity_id": data["runs"],
                "recording_timing/robot_index": data["row"],
                "observation_timestamps": data["ns"] * 1e-9,
            }
            for name in meta["camera_names"]:
                fields["observations/images/" + name] = Jpegs(
                    path / "arrays.npz", data, name
                )
        super().__init__(fields)

    def close(self):
        pass
