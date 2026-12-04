import argparse, csv, io, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from mcap.reader import make_reader


def audit(row):
    keys = [
        "validity/training",
        "validity/joint_command",
        "validity/gripper_command",
        "validity/gripper_measurement",
        "validity/qpos",
        "validity/cameras",
        "dagger/control_source",
        "actions/joint",
        "actions/gripper_closure",
        "observations/qpos",
    ]
    with open(row["raw_uri"], "rb") as stream:
        data = {}
        for a in make_reader(stream).iter_attachments():
            k = a.name.removeprefix("aligned/")
            if k in keys:
                data[k] = np.load(io.BytesIO(a.data))
    mask = data["validity/training"].astype(bool) & (data["dagger/control_source"] == 2)
    for k in (
        "validity/joint_command",
        "validity/gripper_command",
        "validity/gripper_measurement",
        "validity/qpos",
        "validity/cameras",
    ):
        mask &= data[k].all(axis=1)
    for k in ("actions/joint", "actions/gripper_closure", "observations/qpos"):
        mask &= np.isfinite(data[k]).all(axis=1)
    g = data["actions/gripper_closure"][mask]
    return dict(
        episode_uid=row["episode_uid"],
        episode_id=row["episode_id"],
        source_rows=len(mask),
        usable_rows=int(mask.sum()),
        left_gripper_span=float(np.ptp(g[:, 0])) if len(g) else None,
        right_gripper_span=float(np.ptp(g[:, 1])) if len(g) else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Audit numeric supervision availability for each episode; visual success requires review."
    )
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    rows = list(
        map(json.loads, (root / "releases/v2/episodes.jsonl").read_text().splitlines())
    )
    with ThreadPoolExecutor(4) as pool:
        result = list(pool.map(audit, rows))
    dst = root / "verification/flash-joint-audit.csv"
    with dst.open("w") as f:
        w = csv.DictWriter(f, fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
    print(
        len(result),
        sum(x["usable_rows"] for x in result),
        sum(
            x["left_gripper_span"] == 0 and x["right_gripper_span"] == 0 for x in result
        ),
        sum(x["usable_rows"] == 0 for x in result),
    )
