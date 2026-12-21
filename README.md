# Microduck 开源策略回放

在 MuJoCo 仿真中运行 Pollen Robotics 发布的 10 个 ONNX 策略，导出 MP4。不需要实体机器人，也不训练。

## 看结果

[示例视频](results/alpha_walking.mp4) · [全部最终视频](results/)

下载仓库后，用浏览器打开 `results/index.html`，可以逐项播放。这里保留的是此前独立环境中 seed=42 的完整最终回放，共 10 项；中间实验和训练检查点不在仓库内。

## 1. 准备电脑

使用 **Linux x86_64、NVIDIA 显卡及可用驱动**。实测为 RTX 4060 Laptop 8GB，Python 3.12、PyTorch 2.9.1、mjlab 1.3.0、MuJoCo 3.10.0。

物理仿真使用 GPU，ONNX 策略推理使用 CPU。MuJoCo 负责计算机器人和地面的物理运动，策略根据机器人状态给出关节目标。

打开系统终端，先检查驱动：

```bash
nvidia-smi
```

应能看到显卡型号和显存占用。如果提示无法连接驱动，先修复驱动再继续。

Ubuntu/Debian 安装系统依赖：

```bash
sudo apt-get update
sudo apt-get install git libegl1 libgl1 libglib2.0-0
```

还需要 [uv](https://docs.astral.sh/uv/getting-started/installation/)，用于创建 Python 环境、安装固定依赖。安装后重新打开终端，执行 `uv --version` 应显示版本号。无需事先安装 Python 3.12，uv 可以下载。

## 2. 下载并安装

以下命令在终端执行，代码块可整段复制：

```bash
git clone https://github.com/istics1998/microduck.git
cd microduck
uv run --python 3.12 python verify.py
export REPLAY_ENV_ROOT="$HOME/.venvs/robot-replay"
bash setup.sh
```

校验显示 `PASS` 后开始安装。脚本将环境放到 `$HOME/.venvs/robot-replay/microduck_rl`；不设置环境变量时，默认放在本仓库的 `.venvs/`。放在用户目录可避开 U 盘文件系统不支持符号链接的问题。两个机器人使用各自的环境，可以共用同一个 `REPLAY_ENV_ROOT`。

安装需要联网访问 PyPI、GitHub，下载依赖所需空间明显大于仓库本身。`upstream/` 已包含本项目需要的上游源码与资源，不用另找网盘附件、不用再次克隆机器人项目，也不需要原电脑上的任何项目文件。安装结束、终端重新出现输入提示且没有报错，再继续。

## 3. 先跑一段

保持在本仓库根目录、同一个终端执行：

```bash
bash run.sh walk --seed 42
```

`walk` 选择动作，`--seed 42` 固定随机种子，方便对照。第一次运行会编译 GPU 内核，启动较慢。脚本不弹出机器人窗口，等命令结束后，用视频播放器打开：

```text
outputs/alpha_walking.mp4
```

视频旁的 JSON 是运行记录，想看动作直接打开 MP4。默认输出为 640×360、25FPS；控制频率为每秒 50 次。

如果关闭了终端，重新进入仓库后，先恢复环境位置再运行，无需重复安装：

```bash
export REPLAY_ENV_ROOT="$HOME/.venvs/robot-replay"
```

## 4. 跑全部 10 项

```bash
bash run_all.sh
"$REPLAY_ENV_ROOT/microduck_rl/bin/python" check_outputs.py
```

看到 `10/10 videos complete` 后，用浏览器打开新生成的 `outputs.html`。检查包括视频解码、帧数、时长及跟踪或预录动作完整性，不等于每个动作都成功。

按顺序运行，每项结束后再开下一项。重跑会覆盖 `outputs/` 中的同名文件，不会改动仓库自带的 `results/` 视频。要保留另一次运行，可以指定新目录：

```bash
bash run.sh walk --seed 42 --output-root "$PWD/outputs/another-run"
```

视频检查工具只检查默认 `outputs/` 目录。

## 动作参数

用下表中的参数替换 `bash run.sh walk --seed 42` 中的 `walk`：

| 参数 | 动作 |
| --- | --- |
| `walk` | 行走 |
| `getup` | 起身 |
| `velstand` | 起身与速度控制 |
| `sitstand` | 坐下起立 |
| `pick` | 低头接近地面 |
| `kick_left` / `kick_right` | 踢球 |
| `roulade` | 翻滚 |
| `roller` | 滑行 |
| `crouch` | 轮滑下蹲 |

## 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 找不到 `run.sh` | 执行 `pwd`，确认位于这个 Git 仓库根目录 |
| 找不到环境里的 `bin/python` | 确认 `setup.sh` 安装成功；重新打开终端后要恢复同一个 `REPLAY_ENV_ROOT` |
| 下载失败或安装超时 | 检查 GitHub 和 Python 软件源的网络连接，修复后重跑安装 |
| CUDA / EGL 初始化失败 | 检查 `nvidia-smi` 和第 1 节的系统渲染库 |
| 显存不足 | 关闭其他占显存程序，只启动一个回放进程 |
| 只有日志，没有机器人窗口 | 正常，脚本在后台渲染，结束后打开 MP4 |
| 视频检查未全部通过 | 查看 `OUTPUT_CHECK.json` 的错误，单独重跑缺失动作后再次检查 |

## 实现与来源

`upstream/` 包含固定版本的任务源码和机器人模型。`assets/` 保存原始 ONNX，未重新训练或修改权重。旧策略的 61 维观测、14 维动作通过关节名接入当前模型；嘴部保持关闭。低头使用阶段指令，踢球使用零速度指令。轮滑姿态表补丁已应用到随仓库提供的源码，原补丁保存在 `patches/`。

`pick` 是低头接近地面，不是抓取。翻滚、踢球等动作的表现以视频为准，脚本成功执行不代表动作在所有条件下成功。

上游：[ pollen-robotics/microduck_rl ](https://github.com/pollen-robotics/microduck_rl)，固定版本 `29fe1f1a50ba2f05f196c3979da8b42622413d21`。源码文件列表及原始 Git blob 记录见 `UPSTREAM.json`，许可与署名见 [THIRD_PARTY.md](THIRD_PARTY.md)。

`VALIDATION.json` 保存此前独立环境的完整回放检查结果。本次整理发布只检查源码、资源、依赖路径、文件哈希和入口，未重新运行仿真。固定种子也不保证不同设备逐帧相同；这里复现的是仿真动作与录像，不涉及实机部署。
