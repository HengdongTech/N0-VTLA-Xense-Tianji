# A800 单机作业管理（不用 Slurm）

## 结论

**可以装 [Slurm](https://slurm.schedmd.com/)，但这台机子不太划算。**

- 机器是**单节点** `a800`，**8×A800**，不是多节点集群。
- Slurm 需要安装 `slurmctld` / `slurmd`、配置节点、管理 cgroup。
- 系统包安装需要 **root / sudo 密码**；当前账号 `sudo` 要密码，无法直接装系统级组件。

对「A 跑完再自动起 B」（例如 g1-paper 结束后续训 Stage 1）这种需求，轻量方案就够用；装完整 Slurm 不会让任务更早开始。

## 更合适的选项（从轻到重）

| 方案 | 适合什么 | 你现在 |
| --- | --- | --- |
| **等卡脚本（已在跑）** | 单队列：A 跑完自动起 B | 已挂 30k → 60k 续训排队 |
| **tmux + 自己写的小队列** | 多任务排队、可看日志 | 机器上已有 `tmux` / `screen` |
| **systemd user timer / 服务** | 开机自启、崩溃重启 | 有 `systemd-run`，不必 root |
| **Slurm 单节点** | 真要 `sbatch` / `squeue` 工作流 | 要 root，维护重 |

## 各方案说明

### 1. 等卡脚本（当前在用）

逻辑：轮询 GPU 是否空闲（以及是否还有占卡进程）→ 空闲后启动指定训练命令。

当前排队：

| 项 | 值 |
| --- | --- |
| 等待脚本 | `/mnt/data/vtla-umi-29d-20261124/logs/wait_and_resume_30k_to_60k.sh` |
| 排队日志 | `/mnt/data/vtla-umi-29d-20261124/logs/launch_huber_resume30k_to60k.log` |
| 续训起点 | `.../stage1-umi-huber-scratch-b384-20261204-1502/step_030000` |
| 目标 | `--steps 60000`（再跑 30k 步） |
| 触发条件 | `g1-paper` 的 `run_arm.py` 退出，且 8 卡显存连续两次确认空闲 |

查看进度：

```bash
tail -f /mnt/data/vtla-umi-29d-20261124/logs/launch_huber_resume30k_to60k.log
```

### 2. tmux + 小队列

适合经常要提交多个实验、边跑边看日志。机器上已有 `tmux` / `screen`，不必装系统调度器。可在此基础上做成简单命令，例如：

```text
gpuqueue submit --gpus 8 -- bash train.sh
gpuqueue status
gpuqueue cancel <id>
```

### 3. systemd user timer / 服务

适合需要**开机自启**或**进程挂了自动拉起**。用 `systemd --user` 即可，一般**不需要 root**。适合把「等卡 + 启动训练」做成常驻用户服务。

### 4. Slurm 单节点

只有在下面情况才值得做：

- 必须和实验室/学校统一使用 `sbatch` / `squeue`；
- 有可用的 sudo / root，并能接受单机上的维护成本。

否则优先用上面的轻量方案。

## 建议

| 时间范围 | 做法 |
| --- | --- |
| 短期 | 继续用已挂好的等卡脚本完成 30k→60k 续训 |
| 中期 | 若经常多任务抢卡，再做一个不需要 root 的用户态 `gpuqueue` |
| 长期 | 仅在明确需要统一 `sbatch` 流程且有 sudo 时，再考虑单节点 Slurm |

## 机器概况（写文档时）

| 项 | 值 |
| --- | --- |
| 主机名 | `a800` |
| GPU | 8 × NVIDIA A800-SXM4-80GB |
| CPU | 128 逻辑核 |
| 内存 | 约 2.0 TiB |
| 数据盘 | `/mnt/data`（ZFS `data/work`） |
| 已有工具 | `tmux`、`screen`、`systemd-run` |
| Slurm | 未安装 |
