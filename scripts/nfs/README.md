# NFS 双 Franka 离线读取验收

从 NAS 项目根目录运行。当前发布版 `releases/flash-flow-v2` 收录全部 55 条合格回合，全部用于训练。读取器返回训练集、`None` 和按全部训练行计算的统计量。

```bash
cd /mnt/nas/gmg/NFS/aloha_posttrain
R="$PWD"
P="$R/runtime/flash-venv/bin/python"
CODE="$R/code/flash-aloha"
export PYTHONPATH="$CODE/src"
"$P" "$CODE/scripts/nfs/load_release.py" "$R/releases/flash-flow-v2"
```

需要单独导出回合时，转换器从 releases/v2 读取原始清单和任务指令，使用 reviews/v2.jsonl 检查任务审核结果。

```bash
R="$PWD"
P="$R/runtime/flash-venv/bin/python"
CODE="$R/code/flash-aloha"
export PYTHONPATH="$CODE/src"
: "${UID_NFS:?请指定已审核的回合 UUID}"
# 首次导出；已生成时从下一行的读取验收继续。
"$P" "$CODE/scripts/nfs/prepare_episode.py" "$R" "$UID_NFS" "$R/derived/flash-joint-v1" --reviews "$R/reviews/v2.jsonl"
"$P" "$CODE/scripts/nfs/smoke_flow.py" "$R/derived/flash-joint-v1/$UID_NFS"
```

每侧的输入依次为 7 个实测关节角（rad）和实测夹爪宽度（m），输出依次为 7 个控制器接受的绝对 IK 关节目标（rad）和夹爪闭合命令（0 开、1 合）。先左后右。按原始人控标记及关节、夹爪、相机有效性选行，保留源行号及时间戳。无效段、控制 epoch 变化或超过 1.5 个采样周期的间隔打断窗口。保留小车自行运动期间的有效观察。

样本保留三个视角的原始 JPEG、序号和时间戳。训练时使用 Flash ALOHA 的图像预处理。读取器从同一行起取绝对动作，40 步约为 1.33 秒。任务文本保存在回合元数据；原生双臂 Flow 由图像和状态条件化。smoke_flow.py 使用已审核回合的拾车窗口和结尾窗口，反归一化比对原始动作、检查末端 padding，并在小模型上检查梯度。单回合统计量仅用于验收。训练读取使用冻结发布版的统计量。

在阿里云 PPU-ZW810E 上，先加载厂商 SDK，再用同一批数据运行加速卡验收。

```bash
source /usr/local/PPU_SDK/envsetup.sh
export UMD_PLATFORM_TYPE=1 HGGC_DRIVER_CANDIDATE=UMD
export PYTHONPATH="$CODE/src" RTC_CACHE_PATH="$R/runtime/ppu-rtc"
"$P" "$CODE/scripts/nfs/smoke_flow.py" "$R/derived/flash-joint-v1/$UID_NFS" --device cuda
```

项目 verification/flash-flow-{cpu,ppu}.json 保存单批结果，verification/flash-joint-audit.csv 保存全量数值审计。

历史发布版 `flash-flow-v1` 保留原有训练和验证划分。两个版本均使用同一批派生回合。上游 README 的 ARX 训练和实机启动示例对应 L5 系列；此处是双 Franka FR3 的离线数据入口。

## 正式训练

在阿里云 PPU 的项目根目录运行以下命令。每次使用新的输出目录。

```bash
cd /mnt/nas/gmg/NFS/aloha_posttrain
source /usr/local/PPU_SDK/envsetup.sh
export UMD_PLATFORM_TYPE=1 HGGC_DRIVER_CANDIDATE=UMD
export RTC_CACHE_PATH="$PWD/runtime/ppu-rtc" PYTHONPATH="$PWD/code/flash-aloha/src"
runtime/flash-venv/bin/python -u code/flash-aloha/scripts/nfs/train_flow.py \
  --output "$PWD/checkpoints/windup-car-flow-001"
```

入口默认读取 flash-flow-v2 的训练清单和冻结统计量，要求发布版只有 train 分区。它调用原生 train_bc，并使用上游 src/config/training/bimanual_flow.yaml 的独立 ResNet18 相机编码器、ImageNet 初始化、三层 U-Net、RTC、图像增强、批量大小和学习率。FR3 使用 30 Hz、16 维关节状态和绝对动作、40 步窗口、三个 160×96 视角。训练使用单张卡和 BF16，关闭编译和在线日志；本地终端会打印训练损失。首次运行会缓存视觉权重与预处理帧。

默认执行 100000 次参数更新，batch size 为 128。可用 `--updates`、`--batch-size` 和 `--workers` 调整。输出目录内的 config.pkl、dataset_stats.pkl 和 policy_last.ckpt 共同描述训练后的策略；optimizer_last.ckpt 保存优化器状态。无验证集时以上游最终权重作为训练结果。
