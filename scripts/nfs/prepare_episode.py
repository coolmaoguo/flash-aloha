"""Build one reviewed NFS training episode from the immutable project release."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

VIEWS = {
    "video_overhead": "base",
    "video_left": "left_wrist",
    "video_right": "right_wrist",
}


def prepare(project, uid, output, review_path=None):
    release = project / "releases/v2"
    (row,) = [
        r
        for r in map(json.loads, (release / "episodes.jsonl").read_text().splitlines())
        if r["episode_uid"] == uid
    ]
    review_path = review_path or project / "reviews/v1.jsonl"
    reviews = list(
        map(json.loads, review_path.read_text().splitlines())
    )
    decisions = [r["decision"] for r in reviews if r["episode_uid"] == uid]
    if decisions != ["candidate_success_demo"]:
        raise ValueError(f"{uid} requires an affirmative task review")
    raw = Path(row["raw_uri"])
    source_meta = Path(row["source_meta_uri"]).read_bytes()
    meta = json.loads(source_meta)
    if (
        hashlib.sha256(source_meta).hexdigest() != row["meta_sha256"]
        or meta["recorder_episode_uuid"] != uid
        or meta["hardware_id"] != row["rig_id"]
        or not row["rig_id"].startswith("dual_franka_fr3_")
    ):
        raise ValueError("Source metadata identity or dual FR3 hardware mismatch")
    task = json.loads((release / "tasks.json").read_text())[row["task_key"]]
    with raw.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["mcap_sha256"]:
            raise ValueError("Raw SHA mismatch")
        stream.seek(0)
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        attachments = {
            a.name: a.data
            for a in reader.iter_attachments()
            if a.name.startswith("aligned/")
        }

        def array(key):
            return np.load(
                io.BytesIO(attachments["aligned/" + key]), allow_pickle=False
            )

        layout = {
            n["path"]: n
            for n in json.loads(attachments["aligned/layout.json"])["nodes"]
        }
        joint = array("actions/joint")
        expected = [
            f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)
        ]
        if json.loads(layout["actions/joint"]["attrs"]["fields"][1]) != expected:
            raise ValueError("Unknown joint command order")
        grip = array("actions/gripper_closure")
        state = array("observations/qpos")
        action = np.column_stack((joint[:, :7], grip[:, 0], joint[:, 7:], grip[:, 1]))
        if state.shape != action.shape or state.shape[1] != 16:
            raise ValueError("Unexpected Franka state or action shape")
        ts = array("timestamps/row_ros_ns").reshape(-1)
        dt = np.diff(ts)
        if np.any(dt <= 0):
            raise ValueError("Non-monotonic robot row clock")
        good = array("validity/training").astype(bool) & (
            array("dagger/control_source") == 2
        )
        for k in (
            "joint_command",
            "gripper_command",
            "gripper_measurement",
            "cameras",
            "qpos",
        ):
            good &= array("validity/" + k).all(axis=1)
        good &= np.isfinite(state).all(axis=1) & np.isfinite(action).all(axis=1)
        if not good.any() or np.any((grip[good] < 0) | (grip[good] > 1)):
            raise ValueError("No valid rows or invalid gripper command")
        keep = np.flatnonzero(good)
        epoch = array("dagger/mode_epoch")
        runs = np.r_[
            0,
            np.cumsum(
                (np.diff(keep) != 1)
                | (np.diff(ts[keep]) > 1.5 * np.median(dt))
                | (epoch[keep[1:]] != epoch[keep[:-1]])
            ),
        ]
        data = dict(
            action=action[keep], qpos=state[keep], row=keep, ns=ts[keep], runs=runs
        )
        for view, camera in VIEWS.items():
            indices = array(f"timestamps/camera/{camera}/source_index").reshape(-1)[
                keep
            ]
            refs = array(f"observations/images/{camera}_camera").reshape(-1)[keep]
            stamps = array(f"timestamps/camera/{camera}/source_ns").reshape(-1)[keep]
            if not np.array_equal(indices, refs):
                raise ValueError(f"{camera} aligned image references disagree")
            frames, times = [], []
            for _, _, msg, decoded in reader.iter_decoded_messages(
                topics=["/mozi/raw/camera/" + camera], log_time_order=False
            ):
                if msg.sequence != len(frames):
                    raise ValueError("Missing or repeated camera frame")
                frames.append(bytes(decoded.data))
                times.append(msg.publish_time)
            if (
                np.any(indices < 0)
                or np.any(indices >= len(times))
                or not np.array_equal(np.asarray(times)[indices], stamps)
            ):
                raise ValueError(f"{camera} frame timestamp mismatch")
            data[view + "_index"] = indices
            data[view + "_ns"] = stamps
            data[view + "_offsets"] = np.cumsum(
                [0] + list(map(len, frames)), dtype=np.int64
            )
            data[view + "_jpeg"] = np.frombuffer(b"".join(frames), dtype=np.uint8)
    meta = dict(
        schema="nfs-franka-joint-v1",
        episode_uid=uid,
        raw_sha256=row["mcap_sha256"],
        instruction=task["instruction"],
        task_key=row["task_key"],
        rig_id=row["rig_id"],
        camera_names=list(VIEWS),
        source_rows=len(ts),
        selected_rows=len(keep),
        fps=1e9 / np.median(dt),
        state="per arm: seven measured joint positions (rad), measured jaw width (m)",
        action="per arm: seven accepted absolute IK targets (rad), closure (0 open, 1 closed)",
    )
    output.mkdir(parents=True, exist_ok=True)
    dest = output / uid
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / uid
        stage.mkdir()
        np.savez(stage / "arrays.npz", **data)
        (stage / "nfs_episode.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2)
        )
        stage.rename(dest)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("uid")
    p.add_argument("output", type=Path)
    p.add_argument("--reviews", type=Path, help="Versioned task-review JSONL")
    a = p.parse_args()
    prepare(a.project, a.uid, a.output, a.reviews)
