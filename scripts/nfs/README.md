# NFS 双 Franka 离线读取验收

从项目根目录运行以下命令，使用项目的 Python 环境。输入清单为 releases/v2，项目指令来自同版 tasks.json。转换器要求 reviews/v1.jsonl 对该 UUID 有明确的成功候选记录。

```bash
R="$PWD"
P="$R/runtime/flash-venv/bin/python"
CODE="$R/code/flash-aloha"
export PYTHONPATH="$CODE/src"
: "${UID_NFS:?请指定已审核的回合 UUID}"
# 首次导出；已生成时从下一行的读取验收继续。
"$P" "$CODE/scripts/nfs/prepare_episode.py" "$R" "$UID_NFS" "$R/derived/flash-joint-v1"
"$P" "$CODE/scripts/nfs/smoke_flow.py" "$R/derived/flash-joint-v1/$UID_NFS"
```

每侧的输入依次为 7 个实测关节角（rad）和实测夹爪宽度（m），输出依次为 7 个控制器接受的绝对 IK 关节目标（rad）和夹爪闭合命令（0 开、1 合）。先左后右。按原始人控标记及关节、夹爪、相机有效性选行，保留源行号及时间戳。无效段、控制 epoch 变化或超过 1.5 个采样周期的间隔打断窗口。保留小车自行运动期间的有效观察。

样本保留三个视角的原始 JPEG、序号和时间戳。训练时使用 Flash ALOHA 的图像预处理。读取器从同一行起取绝对动作，40 步约为 1.33 秒。任务文本保存在回合元数据；原生双臂 Flow 由图像和状态条件化。smoke_flow.py 使用已审核回合的拾车窗口和结尾窗口，反归一化比对原始动作、检查末端 padding，并在小模型上检查梯度。单回合统计量仅用于验收。正式配方应按回合划分训练与验证、仅在训练集计算统计量，并确定训练和部署共用的控制周期与动作定义。

在阿里云 PPU-ZW810E 上，先加载厂商 SDK，再用同一批数据运行加速卡验收。

```bash
source /usr/local/PPU_SDK/envsetup.sh
export UMD_PLATFORM_TYPE=1 HGGC_DRIVER_CANDIDATE=UMD
export PYTHONPATH="$CODE/src" RTC_CACHE_PATH="$R/runtime/ppu-rtc"
"$P" "$CODE/scripts/nfs/smoke_flow.py" "$R/derived/flash-joint-v1/$UID_NFS" --device cuda
```

项目 verification/flash-flow-{cpu,ppu}.json 保存单批结果，verification/flash-joint-audit.csv 保存全量数值审计。

批量导出时可用 `--reviews /path/to/reviews.jsonl` 指定该批复核版本。冻结版包含 train.jsonl、val.jsonl、仅用训练回合计算的 normalization.npz 和 verification.json。离线训练使用该版的固定划分和同一份统计量，在项目环境下检查两个真实批次：

```bash
"$P" "$CODE/scripts/nfs/load_release.py" "$R/releases/flash-flow-v1"
```

训练循环可调用 `load_release(path)` 取得两个原生 EpisodicDataset 和统计量，连接双 FR3 的 16 维 Flow。上游实体 ARX 任务 YAML 使用另一套机器人契约。
