# 触觉图像左右镜像核查报告

2026-11-24 22:41（北京时间）

## 更正（2026-12-11）

下文说 4 个 UMI 任务「在磁盘上是镜像的」，这和现在的磁盘不符。2026-11-24 21:50（北京时间），这 4 个任务的触觉已经按左右翻转从源文件重编码，替换进了数据集，记录在 `dataset/meta/tactile_hflip_applied.json`（重编码清单在 `hflip_staging/hflip_reencode.jsonl`）。那份记录写明不要再传给 `--hflip-tactile-tasks`。

之后的 UMI Stage 1（从 `stage1-umi-headview-b384-20261124-1545` 起，包括 `stage1-umi-huber-scratch-b384-20261209-1458`）和 Stage 2 `stage2-umi-from-s1-36000-20261210-1442` 仍然带着这 4 个任务的翻转。日志都是 `tactile mirrored back in 3574 episodes`。所以模型看到的这 3,574 个 episode 是镜像的，其余 10 个任务是正常方向。

2026-12-11 的实测（蓝边左减右，正数是正常方向）：

| 位置 | 4 个任务 | 其余任务 |
|---|---|---|
| 磁盘上的训练分段（14 个任务、四路各抽 4 个文件的第一帧） | +23 ～ +133，全部为正 | +5 ～ +141，全部为正 |
| 送进模型的触觉（`restrict_to_episodes` 加 `create_torch_dataset`，基线、当前、未来三帧） | `remove-oring-b` −29 ～ −133，`operate-tape-measure` −31 ～ −101 | `remove-oring-a` +31 ～ +110 |

第 6 节的端到端验证（`remove-oring-b` −55 → +55）是在磁盘替换之前做的，现在方向正好相反。

决定：Stage 2 保持和 Stage 1 同一个翻转，不改训练，两阶段看到的像素一致。部署时如果要和训练对上，这 4 个任务的触觉要左右翻转后再送进模型，其余任务不翻。`scripts/train_stage2_umi.py` 的注释里「mirrored on disk」也是旧说法，没有改脚本。

## 更正（2026-12-11）

下面的核查写于 11 月 24 日 22:41。之后磁盘上的数据变了，文中「磁盘上是镜像的」这一点不再成立。

- **11 月 24 日 13:50（UTC）**，这 4 个 UMI 任务（`install-compression-spring-b`、`operate-tape-measure`、`press-rubber-plug`、`remove-oring-b`）的触觉已按左右翻转重新编码并替换进 `dataset/`，见 `meta/tactile_hflip_applied.json`（184 个文件）。那份记录里写着「不要再传给 `--hflip-tactile-tasks`」。
- **现在磁盘上**：14 个任务、四路触觉的蓝边左减右全部为正（4 个任务是 +55 到 +62，和其余任务同向）。
- **但训练仍带着翻转参数**：`launch_umi_stage1.sh` 和 `launch_umi_stage2.sh` 都对这 4 个任务传了 `HFLIP_TACTILE`，日志里写着 `tactile mirrored back in 3574 episodes`。用 Stage 2 的加载器取样本实测，送进模型的触觉在这 4 个任务上是负的，其余任务是正的：

| 任务 | 是否翻转 | 送进模型的蓝边左减右（四路） |
|---|---|---|
| `remove-oring-b` | 是 | −55、−29、−132、−55 |
| `operate-tape-measure` | 是 | −60、−62、−101、−31 |
| `remove-oring-a` | 否 | +58、+32、+110、+72 |

也就是说，当前训练里这 4 个任务（3,574 个 episode，帧数的 28.7%）的触觉是镜像着送进模型的，其余 10 个任务方向正常。

- **决定**：Stage 1（至 step 36,000）和 Stage 2 用的是同一个翻转函数、同一份任务名单、同样的 3,574 个 episode，两个阶段之间像素一致，所以 Stage 2 保持现状继续跑，不改训练参数。
- **后果**：模型在这 4 个任务上学到的剪切方向与其余任务相反。部署时如果要和训练对上，这 4 个任务的触觉要先左右翻转再送进模型，其余任务不翻。下文第 4、5 节讲的是镜像为什么会有害，仍然适用。
- 第一轮 taccap 的 `operate-shoe-box-b` 没有做过磁盘重编码，下面关于它的描述不受影响。

## 结论

- **UMI 头部视角数据（第二轮 Stage 1）**：14 个任务中有 4 个的触觉帧是左右镜像的，共 3,574 / 11,807 个 episode（30.3%），帧数占 28.7%。公开合集上传的源文件本身就是这样，不是我们重编码引入的。翻转参数已经写进 `scripts/launch_umi_stage1.sh`，等待进程 pid 217237 在跑。第二轮训练还没开始，这 4 个任务还没有进入训练。
- **taccap（第一轮 Stage 1）**：148 个任务中有 1 个是镜像的（`taccap-g1-operate-shoe-box-b`），在第一轮子集里占 69 / 13,179 个 episode（0.52%，帧数 0.74%）。第一轮在 step 12,880 被外部 SIGTERM 打断（最后一次存档是 step 12,000）。22:25 已从 `step_012000` 续训，并带上 `--hflip-tactile-tasks taccap-g1-operate-shoe-box-b`。22:40 在 step 12,220。
- **修复**：`train_stage1.py` 新增 `--hflip-tactile-tasks`，加载时把这些任务的触觉帧（基线、当前、未来三帧）左右翻转回来。另增 `--resume`，用来同时恢复预测器权重和优化器。
- 镜像只能来自驱动或图像处理里的一次翻转（物理上装反只会造成旋转），所以再翻转一次就是精确还原。

UMI 14 个任务各取一个 episode 的第一帧，四列依次是左手左指、左手右指、右手左指、右手右指。红框是镜像任务（蓝色灯带在右侧，整体偏红），最右一列是右手右指左右翻转后的样子，和正常任务一致：

![UMI 14 个任务的触觉第一帧：4 个红框任务是镜像的](media/umi_tactile_14tasks.png)

## 1. 背景

这次核查起因是对照 N₀ 预训练图像，检查我们的训练图像有哪些地方差异最大。N₀ 的预训练数据（NeoData）不在本机，Hugging Face 也连不上，所以以论文 §4.2 的约定为准，用和训练完全相同的数据管线导出模型实际看到的图像来核对。

| 项目 | 结论 |
|---|---|
| 触觉宽高比和方向 | Xense 700×400 横向，缩成 224×128，宽高比 1.75；N₀ 是 640×360，宽高比 1.78。方向一致，没有被压扁 |
| 腕部 RGB | 160° 鱼眼，夹爪在画面下方，画面正立，和 N₀-TacUMI 的鱼眼腕部相机同类。保持 `flip_wrist_180=False` |
| 第三视角槽 `base_0_rgb` | UMI 放的是头戴视角，预训练没见过（TacUMI 没有这一路，机械臂数据是固定的外部相机）。这是之前选定的接法，没改 |
| **触觉左右方向** | **数据内部不一致**，见下文 |

第三视角槽是和预训练差异最大的一项，但它是有意的设计选择。触觉镜像则是数据错误，而且能低成本修复，所以优先处理。

## 2. 现象

这款传感器的打光是固定的：画面边缘有一条蓝色灯带，上方偏绿，右下偏粉。正常任务的蓝带在**左侧**；镜像任务的蓝带在**右侧**，整个画面左右颠倒，UMI 的 4 个镜像任务还整体偏红。

14 个任务的总览见文首的图。同一任务两个批次的对比（左：`remove-oring-a`；中：`remove-oring-b` 原图；右：`remove-oring-b` 左右翻转后）：

![remove-oring-a、remove-oring-b 原图、remove-oring-b 翻转后](media/umi_tactile_hflip.png)

## 3. 判断方法与结果

### 3.1 按任务、按 episode 统计

**指标**：取 episode 第一帧，计算"蓝边左减右"，也就是画面左侧 1/7 的蓝度（B−R）减去右侧 1/7 的蓝度。正数表示蓝边在左（正常），负数表示在右（镜像）。

UMI 每个任务抽 80 个 episode，用左手左指这一路：

| 任务 | 训练用 episode | 镜像 episode（抽样） | 蓝边左减右（最小～最大） | R 通道均值 |
|---|---|---|---|---|
| `install-compression-spring-b` | 1,236 | 80/80 | −63 ～ −52 | 约 205 |
| `operate-tape-measure` | 1,935 | 80/80 | −71 ～ −35 | 约 198 |
| `press-rubber-plug` | 225 | 80/80 | −63 ～ −60 | 约 199 |
| `remove-oring-b` | 178 | 80/80 | −56 ～ −53 | 约 204 |
| `arrange-desk-items-a` | 1,097 | 0/80 | +28 ～ +31 | 约 142 |
| `check-connector-seating` | 2,131 | 0/80 | +64 ～ +68 | 约 143 |
| `flip-bound-document` | 197 | 0/80 | +24 ～ +27 | 约 143 |
| `insert-divider` | 224 | 0/80 | +80 ～ +84 | 约 144 |
| `insert-locating-pin-a` | 592 | 0/80 | +64 ～ +67 | 约 142 |
| `install-compression-spring-a` | 857 | 0/80 | +47 ～ +71 | 约 140 |
| `loosen-cable-gland` | 635 | 0/80 | +28 ～ +31 | 约 142 |
| `place-washer-onto-stud` | 447 | 0/80 | +64 ～ +68 | 约 144 |
| `place-washer-with-tweezers` | 1,164 | 0/80 | +42 ～ +54 | 约 141 |
| `remove-oring-a` | 889 | 0/80 | +55 ～ +68 | 约 141 |

镜像是按整个任务出现的，没有任何一个任务两种方向混在一起，所以按任务名翻转是对的。直接读公开合集的源文件，结果相同（例如 `remove-oring-b` 源文件 −56，`remove-oring-a` +56），所以问题不在我们的重编码。

taccap 148 个任务每个抽 2 个 episode（四路都看），只有 `operate-shoe-box-b` 是负值（−57 ～ −66），R 均值 144，颜色正常。再对 `operate-shoe-box` 逐 episode 检查：`-b` 在子集里的 69 个 episode 全部镜像，`-a` 的 165 个全部正常。

### 3.2 是哪种变换

拿同一任务的 a、b 两个批次，各取前 6 个文件的第一帧平均，把 b 做四种变换后和 a 比较色度布局的相关系数（4 个槽位的范围）：

| 对比 | 不变换 | 左右翻转 | 上下翻转 | 旋转 180° |
|---|---|---|---|---|
| `remove-oring` a 对 b | 0.31–0.40 | **0.87–0.98** | 0.14–0.47 | 0.18–0.26 |
| `install-compression-spring` a 对 b | 0.23–0.42 | **0.89–0.96** | 0.17–0.42 | 0.15–0.24 |
| `remove-oring-a` 对 `install-compression-spring-a`（都正常，作对照） | **0.93–0.98** | 0.28–0.37 | 0.15–0.20 | 0.20–0.40 |

只有左右翻转对得上。

### 3.3 排除"左右手指标签装反"

两块手指传感器本来就互为镜像，所以如果左右指的标签对调，也会看起来像镜像。但这种情况的修复方法应该是交换两路，而不是翻转图像。

每块胶体上标记点的细微瑕疵是独有的，可以用来区分。在 `remove-oring` 上做交叉比对（a 的槽位对 b 左右翻转后的槽位，比较点阵相关）：同一槽位最高，左手左指对左手左指 0.72，左手右指对左手右指 0.78；换成其他槽位只有 0.01–0.22。说明是同一块胶体的图像被镜像，标签没有装反。

## 4. 为什么要修

- 模型输入的是触觉差分图 `tac_t − tac_0`。接触信息体现在标记点往哪个方向移动（剪切方向）和接触落在胶体哪个位置。镜像后，向左的剪切会变成向右，接触位置也左右对调。
- 主干和 DINOv2 触觉编码器都是冻结的，同一种物理接触会编码出两套不同的 token。
- Stage 1 的两个目标也来自镜像图：对比学习的目标 `z*` 是对未来差分的编码，重建目标是未来差分本身。不修的话，预测器在 30% 的样本上学到的映射和另外 70% 相反。
- 第二轮用第一轮的预测器初始化，第一轮学到的是正常方向，镜像样本还会和这个初始化冲突。

## 5. 修复

| 文件 | 改动 |
|---|---|
| `scripts/fast_video.py` | `EpisodeSubset` 新增可选参数 `hflip`（每个 episode 一个布尔值）和 `hflip_keys`。对需要翻转的 episode，把这些键在宽度方向上翻转。默认关闭 |
| `scripts/train_stage1.py` | 新增 `--hflip-tactile-tasks`（逗号分隔的 `source_task`）和 `--resume`（从 `step_NNNNNN` 恢复权重和优化器，和 `--init-heads` 不能同时用）。`restrict_to_episodes` 读取 `source_task` 生成每个 episode 的翻转标记；任务名在数据集里不存在时报错；启动日志打印翻转的 episode 数 |
| `scripts/launch_umi_stage1.sh` | 写死 4 个 UMI 任务，开训命令带 `--hflip-tactile-tasks`。22:28 重新拉起等待进程 pid 217237 |

触觉张量的形状是 `(3, 3, 128, 224)`，第一维是基线、当前、未来三个时刻，所以三帧一起翻转，差分和目标都随之还原。

### 5.1 第二轮：参数已写好，训练还没开始

`scripts/launch_umi_stage1.sh` 第 13 行：

```bash
HFLIP_TACTILE=xtac-umi-g1-install-compression-spring-b,xtac-umi-g1-operate-tape-measure,xtac-umi-g1-press-rubber-plug,xtac-umi-g1-remove-oring-b
```

开训时传给 `train_stage1.py`（同一脚本第 45–48 行）：

```bash
--exp-name "$EXP" --subset "$SUBSET" --init-heads "$HEADS" \
--recon-loss huber --huber-delta 1.0 --hflip-tactile-tasks "$HFLIP_TACTILE" \
--batch-size 512 --num-workers 14
```

这 4 个任务共 3,574 个 episode。加载时翻转它们的触觉三帧，其余 10 个任务不动。

22:41 的状态：等待进程 pid 217237 在跑，日志停在 `waiting for stage1-taccap-sub25-20261123-2347 to exit`。它要等第一轮退出，并且 `step_020000/stage1_heads.safetensors` 存在，才会启动第二轮。所以这 4 个任务的翻转还没有作用到一次训练上。启动后日志里应出现 `tactile mirrored back in 3574 episodes`。

### 5.2 第一轮：已经按修复后续训

第一轮在北京时间 21:19 收到 SIGTERM，停在 step 12,880，最后一次存档是 `step_012000`。22:25 用同一实验名续训：

```bash
--exp-name stage1-taccap-sub25-20261123-2347 \
--subset dataset/meta/stage1_subset.json \
--batch-size 512 --num-workers 14 \
--resume checkpoints/stage1-taccap-sub25-20261123-2347/step_012000 \
--hflip-tactile-tasks taccap-g1-operate-shoe-box-b
```

日志：`resumed 36 tensors and the optimizer from .../step_012000 at step 12000`，以及 `tactile mirrored back in 69 episodes`。22:28 的 step 12,020 loss 为 3.94，和中断前的 3.92 同一水平。22:40 在 step 12,220，8 卡满载。中断前的 12,000 步里这 69 个 episode 是镜像着学的，不从头重跑。

## 6. 验证

用真实数据管线（`restrict_to_episodes` 加仓库的 `create_torch_dataset`）做端到端测试：

| 样本 | 和原始数据比 | 蓝边左减右（原始 → 送进模型，三帧） | 腕部图像 |
|---|---|---|---|
| `remove-oring-b` | 正好是原始数据的左右翻转 | −55 → **+55** | 未改动 |
| `remove-oring-a` | 和原始数据完全相同 | +58 → +58 | 未改动 |

其他检查：

- 加载器报告 11,807 个 episode、19,147,876 帧，其中翻转 3,574 个 episode，和上面的统计一致；
- `train_stage1.py --help` 正常列出 `--hflip-tactile-tasks` 和 `--resume`；
- `check_videos.py --require-segments` 对第二轮的 11,807 个 episode 全部通过；
- 第一轮续训日志确认翻转了 69 个 episode，并从 step 12,000 继续。第二轮的 3,574 个 episode 只在开训前的加载测试里确认过，训练进程还没起来。

## 7. 没有处理的部分

- **偏红的白平衡**：输入是差分，常量偏移会抵消，只剩增益上的小差异，所以没有做颜色校正。
- **第一轮中断前的 12,000 步**：这 69 个 episode 在中断前是镜像着学的。续训之后它们被翻转回来，剩下约 8,000 步按正确方向走。不从头重跑。
- **部署**：真机上的触觉传感器要用同样的方法核对，确保方向和训练时一致（蓝色灯带在画面左侧）。如果真机是镜像的，推理时也要翻转。
- **N₀ 预训练触觉**：传感器硬件不同（胶体和打光都不一样），没法对齐。编码器冻结，用的是差分。

## 8. 复现

```bash
PY=/mnt/data/vtla-8card-20261117/env-n0/bin/python
S=/mnt/data/vtla-stage1-taccap-20261124/scripts
U=/mnt/data/vtla-umi-29d-20261124/dataset
T=/mnt/data/vtla-stage1-taccap-20261124/dataset

# 按任务统计颜色和蓝边位置（四路，每个任务抽 N 个 episode）
$PY $S/tac_domain.py $U $U/meta/action_train_episodes.json 6
$PY $S/tac_domain.py $T $T/meta/stage1_subset.json 2

# 逐 episode 检查方向（左手左指；可加任务名子串过滤）
$PY $S/tac_per_episode.py $U $U/meta/action_train_episodes.json 80
$PY $S/tac_per_episode.py $T $T/meta/stage1_subset.json 400 operate-shoe-box

# 四种变换下的色度和点阵相关（读公开合集源文件，任务对写在脚本里）
$PY $S/tac_geom.py

# 导出模型实际看到的 RGB 和触觉拼图（CPU，不占 GPU）
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu SUBSET=$U/meta/action_train_episodes.json \
  $PY $S/dump_model_view.py $U xtac_umi_g1_29d /tmp/view_umi 4
```

相关文档：[`TACVERSE_TACCAP_STAGE1_RECIPE.md`](TACVERSE_TACCAP_STAGE1_RECIPE.md) 5.6 节，[`UMI_29D_DATA_RECIPE.md`](UMI_29D_DATA_RECIPE.md) 第 8 节。
