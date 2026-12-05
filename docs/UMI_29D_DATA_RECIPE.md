# TacVerse xtac-umi-g1（29 维动作）→ N₀-VTLA Stage 1 训练数据配方

记录日期：2026-11-24。这份数据用于 **N₀-VTLA 的 Stage 1 训练**。它带 PICO 头显位姿，状态和动作都是 29 维。taccap-g1 没有头显位姿，它的动作不使用。

- 工作目录：`/mnt/data/vtla-umi-29d-20261124/`
  - `dataset/`：规范根目录
  - `logs/`：日志
  - `assets/xtac_umi_g1_29d/norm_stats.json`：归一化统计
  - `test_oring_b/`：最小任务的端到端测试根目录
- 脚本（与 taccap 共用目录 `/mnt/data/vtla-stage1-taccap-20261124/scripts/`）：
  - `convert_umi.py`：数据转换
  - `qa_umi.py`：全量质检
  - `reencode_wrist.py`：重编码，用 `--src-root` 指定数据源
  - `split_videos.py`、`check_videos.py`：视频切段与校验
  - `relrot.py`：动作块相对当前状态、旋转用真正相对旋转的正反变换（训练输入、归一化统计、部署输出共用）
  - `compute_norm.py --delta relrot29 --subset ...`：归一化统计
  - `smoke_umi_loader.py`：用仓库数据管线取样自检

---

## 1. 输入数据

| 项 | 值 |
|---|---|
| 源路径 | 只使用公开合集 [TacVerse · XTac-UMI-G1 Head-view](https://huggingface.co/collections/TacVerse/tacverse-xtac-umi-g1-head-view) 的 14 个数据集。本机主仓库副本 `/mnt/data/TacVerse`（约 964 GB）已删除，其中 5 个任务的解码结果也已删除。腕部和 `head_right` 的重编码在删除前完成。四路触觉从 `/mnt/data/TacVerse-headview` 重新解码，共 340 个文件。 |
| 规模 | 12,158 个 episode，19,610,370 帧，30 fps，52 个采集 session |
| 状态 = 动作 | 29 维，19 个任务字段名完全一致：<br>`left_tcp.{x,y,z,r1..r6}`、`left_gripper.pos`<br>`right_tcp.{...}`、`right_gripper.pos`<br>`head.{x,y,z,r1..r6}` |
| RGB | `head_left`、`head_right`（头显双目，只用右眼）、`left_wrist`、`right_wrist`（鱼眼），均为 640×480 |
| 触觉 | 4 路，400×700 |
| 其他 | `observation.tracker_confidence`（2 维）；VLM 自动标注 `meta/annotations.parquet`；`meta/sessions.json` |

源数据约定（TacVerse README §5.2–5.4），转换时已逐条核对：

- `r1..r6` 是旋转矩阵的前两列。全量数据单位正交，误差小于 1e-4，实测约 1e-7。
- 坐标系：X 向前、Y 向左、Z 向上，单位米，重力对齐。
- 左右手 TCP 用 `mirrored-v1`：左手坐标系等于右手坐标系绕 X 转 180°。
- **发布文件里的世界坐标系按 session 设定**（XR 启动时冻结）。转换后的 parquet 不再用这个系，见 [`UMI_EPISODE_HEAD_FRAME.md`](UMI_EPISODE_HEAD_FRAME.md)。
- `action[t] = state[t+1]`。19 个任务全量核对，误差为 0。这是被动手持示教数据，"动作"表示示教者的下一帧位姿，不是控制指令。
- 最后一帧的动作与 README 说的"保持最终状态"不完全一致：它和当帧 state 相差中位数约 2 mm，最大 4 cm，看起来是裁剪前的下一采样点。按原样保留，影响可以忽略。
- `gripper.pos`：0 表示闭合，1 表示该夹爪自身标定的最大张开。

---

## 2. 规范 schema

### 2.1 状态和动作：32 维容器，存 episode 坐标系下的位姿

| 维度 | 内容 | action_mask |
|---|---|---|
| `[0:10]` | 左手 TCP xyz + rot6d + 夹爪 | True |
| `[10:20]` | 右手 TCP xyz + rot6d + 夹爪 | True |
| `[20:29]` | 头显 xyz + rot6d | True |
| `[29:32]` | 补零 | False |

- `[0:20]` 与预训练权重的规范布局完全一致，左右手可以直接继承预训练的动作头语义。
- 头部 9 维放在 `[20:29]`。预训练时这些维度是零填充，所以头部动作需要在后训练中从零学起。
- **parquet 里的位姿是每条 episode 自己的开头头显坐标系**（第 0 帧头显为原点，水平朝向为 X，俯仰侧倾保留），不是 session 世界系，也不是逐帧相对当前头显。动作块相对当前状态的变换留到训练时做（第 4 节）。对照说明见 [`UMI_EPISODE_HEAD_FRAME.md`](UMI_EPISODE_HEAD_FRAME.md)。

### 2.2 图像键映射

| 源键 | 规范键 | 进入模型的槽位 |
|---|---|---|
| `head_right` | `observation.image.third_view` | `base_0_rgb` |
| `head_left` | 不转换 | — |
| `left_wrist` | `observation.image.left_wrist_view` | `left_wrist_0_rgb` |
| `right_wrist` | `observation.image.right_wrist_view` | `right_wrist_0_rgb` |
| `left_tactile_left/right` | `observation.image.left_wrist_{left,right}_tactile` | 触觉编码器 |
| `right_tactile_left/right` | `observation.image.right_wrist_{left,right}_tactile` | 触觉编码器 |

- 模型只有 3 个 RGB 槽位：头部一路加两路腕部。按用户要求，头部用**头显右眼 `head_right`**，左眼 `head_left` 不用。
- 13:52 改为这个映射。此前已经重编码的 64 个 `head_left` 文件没有删除，移到了 `/mnt/data/vtla-umi-29d-20261124/unused_head_left/`；已完成的腕部和触觉文件照常保留。
- 腕部图像不翻转（`flip_wrist_180=False`）。抽帧确认 UMI 鱼眼腕部相机的朝向与 taccap 相同：夹爪在画面下方。

### 2.3 每个 episode 额外记录的元数据

`meta/episodes/chunk-000/file-000.parquet` 中每个 episode 额外记录以下字段：

- `source_task`、`source_episode_index`。
- `source_session`、`session_index`：0..83，用于按世界坐标系分组。
- `annotation_outcome`：取自 VLM 标注的 `completion.task_completed`。

`meta/sessions.json` 是 session 索引表。原始标注复制在 `meta/source_annotations/` 下，包括子任务时间线和 data_issues。

---

## 3. 处理规则

1. **左手 TCP 转成 same-axes**：`state/action[:, 6:9] *= -1`，即把左手的 `r4..r6` 取负，与 taccap 一致。这样做是为了对齐预训练权重的 same-axes 约定。头显不取负。
2. **换到 episode 开头头显坐标系**：对每条 episode，取第 0 帧头显位置 `o` 和水平朝向 `yaw`，对这一条所有帧的左手、右手、头显做 `p' = R_z(−yaw)(p − o)`、`R' = R_z(−yaw)R`。夹爪不变。session 坐标系下的锚点存在 `anchor_head_xyz_session`、`anchor_head_yaw_rad_session`。全量最陡一条开头低头 76.5°，头显 +X 的水平分量仍有 0.23，朝向定义稳定。
3. **数据完整保留**：不裁剪、不重采样、不改变 `action[t]=state[t+1]` 的关系。
4. **每个 episode 写一个 parquet**；任务 t 的视频放在 `chunk-{t:03d}`。
5. **视频重编码**，规则与 taccap 相同：
   - RGB（腕部和头部）缩到 224×168，crf 23；触觉缩到 224×128，crf 18。
   - GOP 30，再切成约 9000 帧一段。
   - 原始视频随机访问很慢：`left_wrist` 前 3000 帧只有 1 个关键帧，触觉 GOP 为 250。
6. **NVDEC 丢帧自动兜底**：GPU 解码完成后，比较输出帧数和源流帧数，不相等就自动改用 CPU 重新解码。taccap 上曾经有 30 个文件因此少了最后 1 帧，这次在编码阶段就会拦下。
7. **转换时的硬校验**（任何一项不通过就中止）：
   - 字段名、fps、`mirrored-v1` 约定；
   - 数据无 NaN 或 Inf；
   - 3 组 rot6d 单位正交；
   - 源数据 `action[t]==state[t+1]`；
   - frame_index 连续，时间戳误差小于 1.1e-5 s；
   - 视频分辨率；
   - 换系后：第 0 帧头显位置为 0、水平朝向为 0；`action[t]` 与下一帧 state 差 < 1e-5；两手间距与换系前差 < 1e-5。

---

## 4. 动作表示：仓库实际做法（澄清"相对动作块首帧 + IK"）

先说结论：有人描述的流程是"每个动作块相对**它自己的第一帧**表示，部署时逆变换回绝对位姿，再用**逆运动学（IK）**转成关节指令"。这和本仓库的代码不一致。

| 问题 | 仓库实际情况 |
|---|---|
| 相对谁？ | 相对**当前观测状态 `s_t`**（`data["state"]`），不是动作块的第一帧。本数据中 `action[0] = state[t+1]`，所以第一步的 delta 是一帧的运动，不是 0。 |
| 怎么相对？ | 现有的规范配置（`config.py` 中 `LeRobotCanonicalTaskTactileDataConfig`）用 `DeltaActions(make_bool_mask(9,-1,9,-1,-12))`：对 xyz **和 rot6d 的 6 个数都逐元素相减**，50 步共用同一个 `s_t`。这不是 SE(3) 相对位姿，夹爪保持绝对值。 |
| 有没有正确的相对旋转？ | `transforms.py` 里有 `ChunkDeltaToCurrentState`（xyz 减 `s_t`，旋转用 `R_a·R_sᵀ`，即世界系下的相对旋转）。但**没有任何配置使用它**，docstring 里写的逆变换 `RelRotAbsoluteActions` 在仓库里**不存在**（只有 `rotation_utils.rot6d_apply_delta_world`），而且它只处理两只手臂，不处理头部。 |
| 部署 | `AbsoluteActions` 把 `s_t` 加回去，得到**绝对的 TCP 位姿 + 夹爪开度**。`DEPLOY.md` 只要求每个动作块 50 步全部执行完再推理。 |
| IK | **仓库里没有任何 IK 代码**。模型输出的是末端位姿，转成关节指令要由机器人侧的控制栈完成，不属于 N₀-VTLA。 |
| loss 是否用 `action_mask` | 不用。`action_mask` 只在 repack 和 `ChunkDeltaToCurrentState` 里出现，flow-matching loss 覆盖全部 32 维。填充维度恒为 0，影响可以忽略。 |

### 本数据采用的动作表示（已定）

1. **坐标系**：parquet 里的状态和动作已经在每条 episode 的开头头显坐标系里（第 2.1 节）。原始发布的 session 世界系在 84 个 session 间差异很大：头部绝对位置标准差 13–20 cm，个别 session 朝向偏到 −32° 和 +81°。换系消掉了这部分差异。
2. **动作块相对当前状态，旋转用真正的相对旋转**（`relrot.py`）。对左手、右手、头显三组位姿，动作块的每一步 k：
   - xyz：`d[k] = a[k] − s_t`
   - 旋转：`R_d[k] = R(a[k]) · R(s_t)ᵀ`，即从当前朝向转到未来朝向的旋转，坐标轴是 episode 坐标系。
   - 夹爪 `[9]`、`[19]` 保持原值，`[29:32]` 补零维不变。
   - 部署逆变换：`a = s_t + d`，`R(a) = R_d · R(s_t)`。
   - 和仓库 `rotation_utils.rot6d_delta_world / rot6d_apply_delta_world` 是同一个定义。仓库里缺的逆变换 `RelRotAbsoluteActions` 在 `relrot.py` 里补上了，并且覆盖头部。
   - 用真实 episode 检查：正反变换往返误差 1.2e-7；头部一步的相对旋转最大约 1°，量级合理。
3. 不再使用仓库默认的逐元素 `DeltaActions(make_bool_mask(9,-1,9,-1,-12))`。N₀ 的 `LeRobotCanonicalTaskTactileDataConfig(relative_pose=True)` 在训练输入上用 `RelRotDeltaActions`，部署输出用 `RelRotAbsoluteActions`，左手、右手、头显都相对**当前状态**。`STAGE1_ASSET_ID` 或 `VTLA_ASSET_ID` 为 `xtac_umi_g1_29d` 时打开这个开关。`taccap_g1` 仍用原来的 20 维逐元素掩码。写进 prompt 的状态不改，仍是 episode 开头头显坐标系下的当前位姿。

---

## 5. 质检结果（`qa_umi.py`，全量 22,960 个 episode）

- 跟踪跳变：相邻帧位移超过 5 cm 或旋转超过 20° 的 episode 数为 **0**。
  - 左右手每帧最大位移中位数约 1 cm，P99 约 3 cm；最大旋转 P99 为 8–10°。
  - 头部每帧最大位移中位数 3 mm，P99 1.1 cm。
- `tracker_confidence`：在最小任务上几乎全是 1.0，只有 2 帧是 2.0，信息量很低。保留该列，不用它做过滤。
- 夹爪：左右手都覆盖 0–1 的全量程。
- VLM 标注的结果分布：
  - success：20,737
  - failure：1,686
  - partial：420
  - unclear：110
  - success_then_undone：7
  - 非成功共约 9.7%。
- **最终决定：只用公开合集的 14 个任务，并只去掉真实失败**。Stage 1 训练使用 `dataset/meta/action_train_episodes.json`，共 11,807 个 episode、19,147,876 帧（177.3 小时）。
  - 这 14 个任务共 12,158 个 episode。标注结果：success 11,770、failure 153、partial 150、unclear 79、success_then_undone 6。
  - 保留 11,807：全部 success，外加 37 个 VLM 判为 failure 或 partial、但 `goal_alignment.matches_given == False` 的 episode。
  - 去掉 351 个。上面第 5 节其余数字是改用合集之前、对 19 个任务（22,960 个 episode）做的质检，其中 `arrange-pen-set` 和 `arrange-desk-items-b` 的失败集中在已排除的 5 个任务里。
  - 19 个任务版本的列表留在 `action_train_episodes.all19.json` 和 `success_episodes.all19.json`。根目录里仍保留全部 19 个任务的 parquet，训练时按这个列表筛选。
  - 训练 prompt 用的是数据集自带的任务文本。
- 改用合集之前，19 个任务里很多 "failure" 是指令不匹配（`goal_alignment.matches_given == False`）：1,686 个 failure 中有 1,361 个。最集中的是已排除的 `arrange-pen-set`（1,082 个）和 `arrange-desk-items-b`（255 个）。
- Episode 长度：最小任务上为 1150–2326 帧，即 38–78 s。

---

## 6. 归一化统计

当前训练用的是 14 个任务、11,807 条 episode 的结果，写在 `assets/xtac_umi_g1_29d/norm_stats.json`（16:52 北京时间完成）。19 个任务、22,169 条的旧结果改名为 `norm_stats.all19.json`，不能用于现在的训练。

`compute_norm.py --subset action_train_episodes.json --delta relrot29 --frame-stride 3 --workers 12`：

- 覆盖全部 11,807 条训练 episode。每条取每第 3 帧（间隔 0.1 s）作为当前时刻；相邻帧几乎相同，统计量与逐帧计算等价，耗时约为三分之一。
- 状态：episode 坐标系下的 32 维。动作：50 步的块，按第 4 节的相对旋转变换。
- 计算方式：两遍并行，第一遍汇总计数、均值、最小和最大值，第二遍在全局范围的固定分箱上统计直方图，合并后交给仓库的 `RunningStats.as_json` 输出。所以分位数规则和常数维处理与 `compute_canonical_norm.py` 一致；补零维 `[29:32]` 会得到恒等统计。
  - 小样本对比（32 条 episode）：均值和标准差与仓库单进程结果相差约 1e-15。q01/q99 相差不超过 0.001，原因是仓库类会随范围扩大重新分箱，这里一开始就用全局范围分箱，更准。
- 输出：`assets/xtac_umi_g1_29d/norm_stats.json`，参数和样本数写在同目录的 `norm_stats.meta.json`。
- 换系之前、逐元素 delta 的旧统计改名为 `norm_stats.stale_session_frame_elementwise.json`，仅作记录，不能使用。

结果（状态向量 6,386,561 个，动作向量 319,328,050 个，全部有限）：

| 量 | 左手 | 右手 | 头显 |
|---|---|---|---|
| 状态 xyz 均值（m） | (0.278, 0.084, −0.447) | (0.301, −0.038, −0.466) | (0.037, 0.007, −0.017) |
| 状态 xyz 标准差（m） | (0.065, 0.070, 0.101) | (0.072, 0.081, 0.099) | (0.046, 0.033, 0.021) |
| 动作 xyz 相对量标准差（m） | (0.019, 0.022, 0.021) | (0.027, 0.030, 0.025) | (0.014, 0.009, 0.006) |
| 动作相对旋转均值 | ≈ (1,0,0,0,1,0) | ≈ (1,0,0,0,1,0) | ≈ (1,0,0,0,1,0) |

- 手平均在开头头显前方约 29 cm、下方约 45 cm，左手偏左、右手偏右，符合佩戴头显俯视桌面的姿势。
- 动作相对位移均值为 0，相对旋转均值是单位旋转，符合预期。
- 夹爪均值：左 0.54，右 0.32；1% 和 99% 分位是 0 和 1。
- 补零维 `[29:32]` 是恒等统计。

---

## 7. 运行命令

```bash
S=/mnt/data/vtla-stage1-taccap-20261124/scripts
W=/mnt/data/vtla-umi-29d-20261124
PY=/home/u/Projects/N0-VTLA/.venv/bin/python

# 1) 转换数据（约 2 分钟）
$PY $S/convert_umi.py --out-root $W/dataset --workers 8

# 2) 全量质检
$PY $S/qa_umi.py --root $W/dataset --out $W/logs/qa_episodes.json

# 3) 重编码 7 路视频（可断点续跑；--workers 是 CPU 进程数，--gpu-workers 是 NVDEC 进程数）
#    也可以运行中修改 $W/dataset/meta/reencode_control.json，例如 {"cpu": 24, "gpu": 16}
$PY $S/reencode_wrist.py --out-root $W/dataset --src-root /mnt/data/TacVerse/xtac-umi-g1 \
    --tactile-src-root /mnt/data/TacVerse-headview \
    --exclude xtac-umi-g1-arrange-desk-items-b,xtac-umi-g1-arrange-pen-set,xtac-umi-g1-insert-locating-pin-b,xtac-umi-g1-install-wire-harness,xtac-umi-g1-remove-wire-harness \
    --kinds wrist,head_right,tactile --workers 24 --gpus 8 --gpu-workers 16

# 4) 跟随重编码切段
$PY $S/split_videos.py --root $W/dataset --workers 6 --follow

# 5) 校验（只检查训练用的 11,807 条 episode）
$PY $S/check_videos.py --root $W/dataset --require-segments --subset $W/dataset/meta/action_train_episodes.json

# 6) 归一化统计（相对旋转，训练 episode 列表）
$PY $S/compute_norm.py --repo $W/dataset --subset $W/dataset/meta/action_train_episodes.json \
    --delta relrot29 --frame-stride 3 --workers 12 --out $W/assets/xtac_umi_g1_29d/norm_stats.json

# 7) 取样自检（走仓库的 repack 和 CanonicalTactileInputs）
#    test_oring_b 还是换系、换 head_right 之前的状态，要先重建再跑
$PY $S/smoke_umi_loader.py $W/test_oring_b
```

---

## 8. 这份数据在 Stage 1 里怎么用

Stage 1 只训练触觉预测器，**不含动作损失**（用户确认）。

| 数据 | Stage 1 是否使用 |
|---|---|
| 4 路触觉（基线帧、当前帧、50 帧后的未来帧） | 用：预测器输入和预测目标 |
| `head_right` 和两路腕部图像 | 用：进冻结的视觉语言主干，给预测器提供上下文 |
| 任务文本 | 用：prompt |
| 状态（32 维，episode 开头头显坐标系） | 用：π0.5 把归一化后的状态离散成 token 放进 prompt，所以**状态的归一化统计在 Stage 1 里是生效的** |
| 动作、相对旋转变换、动作的归一化统计 | 不用：数据管线会读出来，但不进损失。留给后面的动作训练 |

`train_stage1.py` 用环境变量切换数据源，默认值仍是 taccap。第二轮（23:45 决定）从已发布权重开始，不接 taccap 的预测器；重建损失保持 L1，一半样本从每个任务触觉变化最大的 20% 帧里抽；全局 batch 3,072，即每卡 384。20,000 步是这 19,147,876 帧的 3.21 个 epoch，按探测到的 12.5 秒/步约 69 小时。batch 的显存探测和采样细节见 [`TACVERSE_TACCAP_STAGE1_RECIPE.md`](TACVERSE_TACCAP_STAGE1_RECIPE.md) 第 5.4 节和第 6 节。

```bash
STAGE1_DATASET=$W/dataset STAGE1_ASSETS=$W/assets STAGE1_ASSET_ID=xtac_umi_g1_29d STAGE1_OUT=$W/checkpoints \
  /mnt/data/vtla-8card-20261117/env-n0/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  $S/train_stage1.py --exp-name <name> --subset $W/dataset/meta/action_train_episodes.json \
  --recon-loss l1 \
  --focus-score $W/assets/tactile_score/future50.npy --focus-top 0.2 --focus-frac 0.5 \
  --hflip-tactile-tasks xtac-umi-g1-install-compression-spring-b,xtac-umi-g1-operate-tape-measure,xtac-umi-g1-press-rubber-plug,xtac-umi-g1-remove-oring-b \
  --batch-size 3072 --num-workers 14
```

这 4 个任务在公开合集里的触觉帧是左右镜像的（共 3,574 个 episode，占 30.3%），加载时翻转回来。证据见 [`TACVERSE_TACCAP_STAGE1_RECIPE.md`](TACVERSE_TACCAP_STAGE1_RECIPE.md) 5.6 节。

`scripts/launch_umi_stage1.sh` 仍是旧计划（等 taccap 的 `step_020000`，再用 Huber 和 `--init-heads`）。23:43 已停掉，不要再启动。视频和 `relrot29` 归一化统计都已经就绪。

---

## 9. 进度（2026-11-24 17:25 北京时间）

- [x] 19 个任务的数据转换完成，所有硬校验通过（14:40 第三版：episode 开头头显坐标系 + `head_right`）。
- [x] 全量质检。
- [x] 最小任务 `remove-oring-b` 端到端测试（换系和换 `head_right` 之前做的，`test_oring_b` 需要重建后再跑一次）：
  - 34 个视频文件重编码，帧数与源完全一致；
  - 切段并校验通过；
  - 仓库管线取样通过：7 个图像槽位全部有效，动作为 (50, 32)，有效维度 29，delta 往返误差为 0，未来触觉帧掩码有效。
- [ ] 重编码改为只做合集里的 14 个任务。17:20 左右：腕部和 `head_right` 约 260/610；触觉 340 个文件从 `/mnt/data/TacVerse-headview` 重开，14 个任务的旧触觉成片和切段已经不在，不会和这次输出叠在一起。切段进程在跟随。
- [x] 已决定：
  - 头部用 `head_right`；
  - 只去掉真实失败，用 `action_train_episodes.json`（11,807 个 episode；19 个任务的旧列表在 `action_train_episodes.all19.json`）；
  - 位姿在每条 episode 的开头头显坐标系里（用户指定）；
  - 旋转用真正的相对旋转（用户指定）。
  - 训练时动作块减当前状态，parquet 里存的仍是 episode 坐标系下的绝对位姿（用户 15:19 确认）；
  - 头部 9 维和两只手一样做相对化（用户 15:19 确认）；
  - Stage 1 不含动作损失（用户 15:19 确认）。
- [x] 15:13 抽查磁盘上的数据：
  - 22,960 个 parquet 与 episode 表一致，训练列表 22,169 条全部在内；
  - 400 条抽样里第 0 帧头显位置为 0、`action[t]` 等于下一帧 state、补零维为 0、`action_mask` 为 29 维；
  - 用存下的锚点还原 3 条 episode 的发布值，最大误差 3.1e-8。
- [x] 16:40 改为公开合集的 14 个任务。训练列表改为 11,807 个 episode。本机触觉视频是主仓库的编码，和公开合集不是同一份画面（抽 `remove-oring-b` 一帧，逐通道相关约 0.98，但红色通道均值 210 对 144）。触觉改从公开合集重新下载再重编码；腕部和 `head_right` 与公开合集是同一份文件，已完成的重编码保留。不在合集里的 5 个任务停止重编码。
- [x] 归一化统计按 11,807 条重算完成（16:52，`relrot29`）。第 6 节是这一版。22,169 条的旧文件是 `norm_stats.all19.json`。
- [x] 15:21 在真实数据上重跑取样自检（`smoke_umi_loader.py $W/dataset <已就绪 episode 列表>`，当时 792 条训练 episode 的 7 路视频已就绪）：
  - 5 个样本的 7 个图像槽位全部有效，头部槽位来自 `head_right`；
  - 状态 (32,)，动作 (50, 32)，有效维 29；
  - episode 第一帧头显在原点；
  - 相对旋转正反变换往返误差 < 1e-5；未来触觉帧掩码有效。
  - 旧的 `test_oring_b` 不再需要，它还是换系和换右眼之前的状态。
- [x] 17:20 用公开合集核对 `remove-oring-b`：178 条长度一致；抽 3 条，夹爪逐点相同，两手间距和手到头的距离最大差 3e-8；发布数据第 0 帧头显位置等于存下的锚点，转换后第 0 帧头显在原点；发布数据里 `action[t] = state[t+1]`。
- [x] Stage 1 的接法：等 taccap 跑完，用它的预测器在这 11,807 条上接着训。`scripts/launch_umi_stage1.sh` 已在等。taccap 这一轮 17:22 在 step 8,900 / 20,000。
