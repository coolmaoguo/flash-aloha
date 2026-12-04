"""Flash ALOHA Flow training on the frozen NFS FR3 release."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
import yaml

from load_release import load_release
from policy.imitate_episodes_train import train_bc

PROJECT = Path("/mnt/nas/gmg/NFS/aloha_posttrain")
RECIPE = Path(__file__).resolve().parents[2] / "src/config/training/bimanual_flow.yaml"


def main():
    recipe = yaml.safe_load(RECIPE.read_text())
    model, training = recipe["model"], recipe["training"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release", type=Path, default=PROJECT / "releases/flash-flow-v2"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New checkpoint directory"
    )
    parser.add_argument("--updates", type=int, default=training["num_steps"])
    parser.add_argument("--batch-size", type=int, default=training["batch_size"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.updates, args.batch_size) < 1 or args.workers < 0:
        parser.error("updates and batch-size must be positive and workers nonnegative")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if args.batch_size % world:
        parser.error("Global batch size must divide evenly across devices")
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    if args.output.exists():
        parser.error("Choose a new output directory for this training run")
    release = args.release.resolve()
    report = json.loads((release / "verification.json").read_text())
    cameras = ["video_overhead", "video_left", "video_right"]
    expected_arms = {side: {"model": "Franka FR3"} for side in ("left", "right")}
    if (
        set(report["split"]) != {"train"}
        or report["views"] != cameras
        or report["robot"]["arms"] != expected_arms
        or not math.isclose(report["rate"], 30, rel_tol=1e-6)
    ):
        raise ValueError(
            "Expected a training-only 30 Hz dual FR3 release with three ordered cameras"
        )
    for line in (release / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((release / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Release checksum mismatch: {name}")
    horizon, width, height = 40, 160, 96
    # Build shared preprocessing entries once before other ranks open them.
    if world > 1 and rank != 0:
        dist.barrier()
    train, val, stats = load_release(
        release,
        horizon=horizon,
        width=width,
        height=height,
        data_aug=training["data_aug"],
        frame_store_dir=PROJECT / "runtime/flow-frame-store",
        frame_store_workers=4,
    )
    if world > 1 and rank == 0:
        dist.barrier()
    if val is not None or any(
        stats[k].shape != (16,)
        for k in ("qpos_mean", "action_mean", "qpos_std", "action_std")
    ):
        raise ValueError(
            "Expected training only and 16-dimensional state and action statistics"
        )
    sampler = DistributedSampler(train, shuffle=True, seed=1) if world > 1 else None
    loader = DataLoader(
        train,
        batch_size=args.batch_size // world,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(1 + rank),
    )
    policy = dict(
        backbone=model["backbone"],
        pretrained_backbone_weights=model["pretrained_backbone_weights"],
        use_separate_rgb_encoder_per_camera=not model["same_backbones"],
        hidden_dim=model["hidden_dim"],
        unet_depth=model["unet_depth"],
        lr=training["lr"],
        training_time_rtc=training["training_time_rtc"],
        precision="bf16",
        state_dim=16,
        action_dim=16,
        state_idx=list(range(16)),
        action_idx=list(range(16)),
        observation_horizon=1,
        num_inference_timesteps=16,
        num_queries=horizon,
        prediction_horizon=horizon,
        action_horizon=horizon,
        width=width,
        height=height,
        camera_names=cameras,
        base_camera_names=cameras,
        crop_shape=None,
        action_command_style="absolute",
    )
    config = dict(
        policy_class="Flow",
        policy_config=policy,
        ckpt_dir=str(args.output.resolve()),
        seed=1,
        num_steps=args.updates - 1,
        save_every=training["save_every"],
        validate_every=training["validate_every"],
        lr_warmup_steps=min(1000, args.updates - 1),
        stdout_log_every=training["wandb_log_every"],
        wandb=False,
        compile=False,
        load_pretrain=False,
        resume_ckpt_path=None,
        control_freq=30,
        camera_names=cameras,
        robot_contract=report["robot"],
        task_name="windup_car_wind_and_catch",
        action_command_style="absolute",
        release=str(release),
        batch_size=args.batch_size,
        world_size=world,
        per_device_batch_size=args.batch_size // world,
        updates=args.updates,
        train_population=report["split"]["train"],
        release_sha256=hashlib.sha256(
            (release / "SHA256SUMS").read_bytes()
        ).hexdigest(),
    )
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, obj in [("config.pkl", config), ("dataset_stats.pkl", stats)]:
            with (args.output / name).open("wb") as f:
                pickle.dump(obj, f)
        (args.output / "training.json").write_text(json.dumps(config, indent=2))
        print(
            f"Flow | {release} | {len(train)} rows | {report['split']['train']['episodes']} episodes | validation off",
            flush=True,
        )
    train_bc(loader, None, config, stats)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("TORCH_HOME", str(PROJECT / "runtime/torch"))
    main()
