# TacVerse taccap-g1 → N₀-VTLA：数据处理配方与 Stage 1 训练

记录日期：2026-11-24，19:30（北京时间）更新。本文档记录把 TacVerse `taccap-g1` 转成 N₀-VTLA 规范格式、并做 Stage 1（潜在触觉预测器预训练）的完整配方，以及当前进度。

**数据选择更新（2026-11-24 晚）**：Stage 1 的主数据改为公开合集 [TacVerse · XTac-UMI-G1 Head-view](https://huggingface.co/collections/TacVerse/tacverse-xtac-umi-g1-head-view) 的 14 个数据集（xtac-umi-g1，带 PICO 头显双目和头显位姿，LeRobot v3.0）。训练用其中 11,807 个 episode、19,147,876 帧，配方见 [`UMI_29D_DATA_RECIPE.md`](UMI_29D_DATA_RECIPE.md)。taccap-g1 不在这个合集里，它在 Stage 1 里的角色变为：

| 轮次 | 数据 | 初始化 | 状态 |
|---|---|---|---|
| 第一轮（本文档） | taccap-g1 的 25% 子集：13,179 个 episode | 已发布权重 | 训练中，见第 7 节 |
| 第二轮 | 合集 14 个数据集：11,807 个 episode | 第一轮 `step_020000/stage1_heads.safetensors`（`--init-heads`） | `launch_umi_stage1.sh` 在等第一轮结束后自动启动 |

所以本文档的数据和第一轮 checkpoint 只作为第二轮的起点。第一轮跑完后，taccap 不再追加训练。

- 工作目录：`/mnt/data/vtla-stage1-taccap-20261124/`
- 脚本：`scripts/{reencode_wrist,convert_taccap,compute_norm,train_stage1}.py`
- 日志：`logs/`
- 转换后的数据：`dataset/`
- 归一化统计：`assets/taccap_g1/norm_stats.json`
- 训练输出：`checkpoints/<exp-name>/`
- Python 环境：`/mnt/data/vtla-8card-20261117/env-n0/bin/python`

---

## 1. 输入数据

| 项 | 值 |
|---|---|
| 源路径 | `/mnt/data/TacVerse/taccap-g1`（148 个任务子目录，LeRobot v3）。**已随 `/mnt/data/TacVerse` 一起删除**（约 964 GB，见 [`UMI_29D_DATA_RECIPE.md`](UMI_29D_DATA_RECIPE.md) 第 1 节）。现在 `dataset/` 是唯一的一份，视频无法再从源重新编码。 |
| 规模 | 55,440 个 episode，120,847,345 帧，30 fps |
| 状态/动作 | 20 维：`left_tcp.{x,y,z,r1..r6}`、`left_gripper.pos`、`right_tcp.{...}`、`right_gripper.pos` |
| 相机 | 左右腕部各 1 路，640×480，**没有第三视角相机** |
| 触觉 | Xense Neutron，每个夹爪的两根手指各 1 个，共 4 路，400×700 |

源数据约定（依据 TacVerse README §5.2–5.4）：

- `r1..r6` 是旋转矩阵的前两列，与仓库中 `matrix_to_rot6d` 的定义一致。
- 位置单位是米。`gripper.pos` 取值 0 表示闭合，1 表示张开。
- `action[t] = state[t+1]`。
- TCP 坐标系是 `mirrored-v1`：左手 TCP 坐标系相对右手绕 X 轴旋转了 180°。

**方向调整（2026-11-24 下午）**：taccap-g1 只用于 Stage 1（触觉预测器），Stage 1 不读动作。taccap-g1 没有 PICO 头部位姿，**它的动作不会用于后续动作训练**。本文档中关于 taccap 动作 32 维、delta 掩码和动作归一化的内容只是转换时的副产物，后续阶段不使用。动作训练使用 `xtac-umi-g1` 的 29 维动作，配方见 [`UMI_29D_DATA_RECIPE.md`](UMI_29D_DATA_RECIPE.md)。

---

## 2. 规范 schema（与预训练权重对齐）

- **32 维状态和动作**
  - `[0:10]`：左手 xyz + rot6d + 夹爪。
  - `[10:20]`：右手，排布相同。
  - `[20:32]`：补零。
- **`action_mask`**：前 20 维为 True，后 12 维为 False。
- **delta 掩码**：`make_bool_mask(9, -1, 9, -1, -12)`。位姿 18 维按增量计算，夹爪按绝对值，填充维度不参与。
- **图像键映射**

| 源键 | 规范键 |
|---|---|
| `observation.images.left_wrist` | `observation.image.left_wrist_view` |
| `observation.images.right_wrist` | `observation.image.right_wrist_view` |
| `observation.images.left_tactile_left` | `observation.image.left_wrist_left_tactile` |
| `observation.images.left_tactile_right` | `observation.image.left_wrist_right_tactile` |
| `observation.images.right_tactile_left` | `observation.image.right_wrist_left_tactile` |
| `observation.images.right_tactile_right` | `observation.image.right_wrist_right_tactile` |
| （缺失） | `observation.image.third_view`、`observation.image.second_third_view` 用零图占位，mask=False |

---

## 3. 处理规则（决策与理由）

### 3.1 TCP 坐标系：转成 same-axes

把左手 `r4..r6`（旋转矩阵第二列）取负，相当于左手坐标系绕 X 轴转 180°，转成与右手同轴向。在规范 32 维中，这对应 `state[:, 6:9] *= -1`，`action` 同样处理。

理由：N₀-VTLA 预训练用的双臂是同一种机器人，两只手的 TCP 约定相同。保留镜像约定会让左手的 rot6d 分布与预训练不一致。

已验证：转换后的旋转矩阵行列式为 1，仍是合法旋转。

这一步和 ego（头显坐标系）无关，详细说明和示意图见 [`LEFT_TCP_SAME_AXES.md`](LEFT_TCP_SAME_AXES.md)。

### 3.2 rot6d：直接复用

源数据的 `r1..r6` 与仓库的 rot6d 都按"旋转矩阵前两列"定义，不需要重新计算。

### 3.3 为什么 rot6d 和 TCP 必须在转换时就定下来

即使 Stage 1 只训练触觉预测器，状态向量仍然会以 256 档量化后写进 prompt（`Task: ..., State: ...;`），预测器读取的 VL prefix 依赖它。所以这两项不能留到后期再改。动作形状的检查可以晚一些，因为 Stage 1 不使用动作损失。

### 3.4 合并成单一根目录，每个 episode 一个 parquet

- 仓库的 `LocalLeRobotV3Dataset` 只有在 `data_path` 中含 `{episode_index` 时才会懒加载。否则会把整个根目录一次性读入内存，1.2 亿帧不可行。
- `prompt_from_task` 在多个 `repo_ids` 下会抛出 `NotImplementedError`，所以 148 个任务合并到一个根目录，每个任务通过 `task_index` 拿到自己的 prompt。
- 任务 `t`（按任务名排序后的序号）的视频放在 `videos/<key>/chunk-{t:03d}/`，`file_index` 和 `from_timestamp` 沿用源数据。

### 3.5 腕部和触觉视频：全部重编码

源视频无法以训练所需的速度随机访问：

- 腕部视频（640×480）的关键帧间隔可达数千帧，其中一个文件 17 万帧只有 1 个关键帧。
- 触觉视频（700×400）的 GOP 是 250。每个 Stage 1 样本要读 12 帧触觉（4 路 × 起始帧/当前帧/未来帧）。随机取一帧平均要先解码约 125 帧，一个样本就要解码约 1500 帧。

最初触觉视频是直接软链接到源文件的。实测单卡冒烟测试中，8 个数据 worker 解码 5 分钟仍凑不齐一个 32 样本的 batch，因此改为和腕部视频一起重编码。

两类视频都缩放到模型 `resize_with_pad(224, 224)` 实际产生的尺寸，所以模型看到的内容不变，只多了一次有损压缩：

| 类型 | 源尺寸 | 输出尺寸 | crf | 实测体积 |
|---|---|---|---|---|
| 腕部 | 640×480 | 224×168 | 23 | 约 700 字节/帧，合计约 170 GB |
| 触觉 | 700×400 | 224×128 | 18（接触信号细微，压缩得轻一些） | 约 295 字节/帧，合计约 140 GB |

- 其余编码参数：PyAV `libx264`，`yuv420p`，GOP 30（`g=30, keyint_min=30, sc_threshold=0`），`preset=veryfast`，`tune=fastdecode`。
- 时间戳：`pts = round(frame.time * 30)`，并断言单调递增，保证与 parquet 的 `timestamp` 一致。pts 没有偏差。有 3 个腕部文件在 NVDEC 解码时少了最后 1 帧（源文件的包数比写出的帧数多 1，最后一帧正好是该文件最后一个 episode 的末帧）。这 3 个文件用 CPU 解码重做，见 3.10。
- 系统没有 `ffmpeg`，`torchcodec` 不可用，因此编码和解码都走 PyAV。
- **性能陷阱**：PyAV 的 `frame.reformat()` 每次调用都会新建 swscale 上下文。实测单线程解码约 1900 帧/秒，加上 `reformat` 只剩约 170 帧/秒。改为复用同一个 `VideoReformatter` 后约 960 帧/秒。全量重编码速度从约 0.53M 帧/分钟提升到约 1.4M 帧/分钟。
- **GPU 只能帮解码**：A800 有硬件解码（NVDEC，PyAV 的 `h264_cuvid`），没有可用的硬件编码（`h264_nvenc` 打不开），所以缩放和 x264 编码仍在 CPU 上，整体受 CPU 限制（64 个物理核）。实测结论：
  - NVDEC 自带的缩放质量不够（触觉差分与 AREA 缩放结果的相关系数只有 0.93），所以只用它解码，缩放仍用 CPU 的 AREA。抽查时 GPU 解码的帧数和 pts 与 CPU 一致，但全量跑起来有 3 个腕部文件少了最后 1 帧，见 3.10。
  - 每张卡挂 20 个左右的解码进程时，进程互相等 GPU，单进程只有约 100 帧/秒，反而比 CPU 解码慢。每张卡 6–7 个进程合适。
  - GPU 解码用在腕部视频上更划算（CPU 解码腕部约 1.1 毫秒/帧，触觉约 0.5 毫秒/帧）。
  - 最终配置：56 个 NVDEC 进程处理腕部，112 个 CPU 进程处理触觉，约 229 万帧/分钟，CPU 占用 95%。此前 200 个进程、75% 走 GPU 的配置只有约 169 万帧/分钟。
  - 进程数可以在运行中通过 `dataset/meta/reencode_control.json`（`{"cpu": N, "gpu": M}`）调整，不用重启。
- 脚本可以断点续跑：先写 `.part` 再 `os.replace`。进度清单分别是 `dataset/meta/wrist_reencode.jsonl` 和 `tactile_reencode.jsonl`。脚本会拒绝写入仍是软链接的输出目录，防止误写进源数据。
- `meta/info.json` 中触觉特征的尺寸已改为 `[128, 224, 3]`。
- 启动训练前用 `scripts/check_videos.py` 校验每个 episode 引用的视频都已重编码、时长盖得住该 episode 的最后一帧，并且（正式训练要求）已经切成小段。

### 3.9 切成小段，并换成按段取帧

重编码之后，打开一个 100 万帧以上的 mp4 仍然要解析整张样本表。实测打开一个 129 万帧的触觉文件要约 0.3 秒，仓库原来的取帧函数对一路触觉（起始帧、当前帧、未来帧）要约 1.2 秒。冒烟测试用的是 1.2 万帧的小文件，所以没有暴露。

`scripts/split_videos.py` 跟在重编码后面，把每个完成的 mp4 按关键帧切成约 9000 帧一段（`file-000.segs/00000.mp4` 加 `index.json`）。只复制码流，不重新编码。切完后删掉原来的大 mp4。在 1.2 万帧的小文件和 129 万帧的大文件上，切分前后逐帧比对都是逐位一致的。

`scripts/fast_video.py` 替换仓库的 `_decode_video_frames_precise_pyav`。视频的 pts 就是帧号除以 30，每个查询只解码自己那一帧。大文件上一路触觉从约 1.2 秒降到约 60 毫秒，取出的像素与仓库原函数一致。`EpisodeSubset` 在 DataLoader worker 里调用 `install()`，所以训练进程会走这条路径。

### 3.10 少 1 帧的 3 个腕部文件

| 文件 | 源帧数 | GPU 重编码帧数 |
|---|---|---|
| `left_wrist_view/chunk-022/file-002.mp4` | 231671 | 231670 |
| `left_wrist_view/chunk-038/file-045.mp4` | 85434 | 85433 |
| `right_wrist_view/chunk-082/file-002.mp4` | 73062 | 73061 |

源文件用 CPU 完整解码，帧数和包数一致，最后一帧的时间就是对应 episode 的最后一帧。缺这一帧时，`check_videos.py` 会报 too short，自动开训不会往下走。修复是用 CPU 解码把这 3 个文件重编码，覆盖原文件并删掉已切的小段，让切分脚本重新切。清单追加一行，后写的帧数覆盖前面的记录。

**后续（19:30 复查）**：全量重编码结束后又发现 27 个同样少 1 帧的腕部文件，在第一轮开训前（北京时间 07:47）用 CPU 修好（`logs/repair27.log`），累计修复 30 个。UMI 的重编码因此加了 NVDEC 丢帧自动兜底。

对全量 55,440 个 episode 再跑 `check_videos.py --require-segments`，还剩 **15 个腕部文件各少最后 1 帧**（3 个 `left_wrist_view`，12 个 `right_wrist_view`）。它们只影响 15 个 episode、50,642 帧，**都不在第一轮的 25% 子集里**，所以正在跑的训练不受影响。源数据已经删除，这 15 个文件无法再从源修复。以后如果要用全量 taccap，把这 15 个 episode 从列表里去掉即可。

### 3.11 第一轮训练只用每个任务约 25% 的 episode

Stage 1 计划跑 2 万步、全局 batch 512，一共约 1024 万个样本，不到全量 1.21 亿帧的十分之一。`scripts/select_subset.py` 在每个任务里贪心地挑 episode：优先挑“还没编码的视频帧数 / episode 帧数”最小的，直到该任务帧数的 25%。结果写在 `dataset/meta/stage1_subset.json`：13,179 个 episode，30,548,548 帧（全量的 25.3%），148 个任务都有。

重编码把这些 episode 用到的文件排在队列前面。其余文件继续编码，训练开始后把重编码降到 16 个 CPU 进程，避免和数据加载抢 CPU。归一化统计仍用全量抽到的 11,088 个 episode，不随子集重算。

全量重编码和切段都已结束：5,347 个视频文件全部就绪并已切段，只有 3.10 节说的 15 个文件少 1 帧。因为 Stage 1 的主数据已经换成合集（见文首），第一轮之后不再用 taccap 的其余 75% 追加训练。

### 3.6 （已废弃）触觉视频软链接

早期版本把 `videos/observation.image.<x>_tactile/chunk-{t:03d}` 软链接到源目录。这些链接已经删除（只删链接本身，源数据未改动），`convert_taccap.py` 也不再创建它们。

### 3.7 parquet 列

| 列 | 内容 |
|---|---|
| `observation.state`, `action` | 32 维 float32 |
| `action_mask` | 32 维 bool |
| `observation.tracker_confidence` | 2 维（保留，不送入模型） |
| `timestamp`, `frame_index` | 源值 |
| `episode_index`, `index` | 全局重新编号 |
| `task_index` | 任务序号 `t` |

episode 元数据还记录了 `source_task` 和 `source_episode_index`，便于追溯到源数据。

### 3.8 归一化统计

- 使用仓库的 `scripts/compute_canonical_norm.py`（由 `scripts/compute_norm.py` 通过 importlib 调用）。
- delta 掩码用 `ROBOT_DELTA_MASKS["aloha"]`（20 维），动作序列长度 50，与训练时的增量动作约定一致。
- 全量统计时每 5 个 episode 取 1 个（`--stride 5`），实际用了 11,088 个 episode、24,120,097 帧。
- 输出格式：`{"norm_stats": {"state": ..., "actions": ...}}`。

---

## 4. 触觉输入规则（N₀-VTLA 论文与代码）

1. **零接触基线**：每路触觉减去本 episode 的起始帧，即 `tac_t − tac_0`。加载时 baseline 的偏移是 `-100000/fps`，加载器会把它截断到 episode 第一帧。
2. **编码器**：差分图像（float，不做 ImageNet 归一化）先经过冻结的 DINOv2-base，再经过可训练的 `tactile_proj`（768→2048）。每路输出 10 个 token（CLS + 3×3 池化）。
3. **预测器**：轻量的 `tactile_kv` 预测器读取触觉 token `g` 和 VL prefix，输出潜在 token `z`。
4. **预测目标**：未来 50 步的触觉变化。
5. **注入方式**：只有 `z` 影响动作专家；当前触觉 token 不直接送进动作专家（`g_to_expert=False`）。
6. **缺失处理**：没有触觉的样本使用可学习的 `null_g`。

---

## 5. Stage 1 训练配方

仓库的训练 forward 只计算动作 MSE。`predictor_loss_weight` 不起作用，`.future` 帧虽然加载了但没有被使用。因此 Stage 1 的损失由 `scripts/train_stage1.py` 自行实现。

### 5.1 数据

- 在每路触觉的 delta timestamps 中加入未来帧：`[-100000/fps, 0, 50/fps]`。
- 未来帧落在 episode 末尾之外时，加载器会截断并设置 `_is_pad`，`CanonicalTactileInputs` 会把该视图的未来掩码置为 False。这样的视图不参与 `z*` 计算。
- repack 映射中加入 `prompt`，并设置 `prompt_from_task=True`。
- 父类 `LeRobotCanonicalTaskTactileDataConfig.create` 会把单一根目录也写成 `repo_ids=(repo_id,)`，导致数据加载器认为有多个根目录并拒绝 `prompt_from_task`。`Stage1DataConfig` 把 `repo_ids` 置回 `None`。

### 5.2 目标与损失

```
g_k    = f_enc(tac_t^k − tac_0^k)                 # 预测器输入
z*     = 1/n Σ_k f_enc(tac_{t+50}^k − tac_t^k)    # 只对 t 和 t+50 都有效的 n 个视图求平均
field* = s · adaptive_avg_pool2d(tac_{t+50} − tac_t, 8)   # 每路 3×8×8 的粗粒度未来差分场，s = 100

L = InfoNCE_sym(mean(z), mean(z*); τ=0.07, 全局 batch 负样本) + λ_rec · L1(field_pred, field*)
```

- InfoNCE：先在 token 维度取平均，再做 L2 归一化。负样本通过 `torch.distributed.nn.functional.all_gather` 从所有卡收集。没有有效目标的行被丢弃。
- 重建头：`LayerNorm(5·2048)` 接 `Linear(5·2048 → 4·3·8·8)`，权重零初始化。L1 只在有效视图上计算。
- **目标缩放 `s = 100`（`--field-scale`）**：在 [-1, 1] 像素单位下，粗粒度差分场的平均绝对值只有约 0.0011（大部分帧没有接触）。第一次冒烟测试中，重建误差为 0.06–0.10，比"全部预测成 0"还差 50 倍以上：Adam 加 L1 作用在 10240 维输入的线性层上，每一步都会让输出整体漂移。乘以 100 后，目标的平均绝对值约为 0.11。
- **重建头学习率 ×0.1（`--recon-lr-scale`）**：进一步抑制这种漂移。
- **第二轮改用 Huber**：第一轮的 `rec_rel` 一直约为 1。诊断发现，这是 L1 对这个目标不敏感造成的，第二轮因此改用 Huber 损失，并新增 `rec_rel_mse` 和 `rec_rel_top` 两个指标，见第 7 节。

#### 监控指标 `rec_rel` 是什么

`rec_rel` 是重建误差相对于"全部预测成 0"的比值。预测 0 就是猜"未来 50 帧触觉不变"：

```
rec_rel = Σ |field_pred − field*| / Σ |0 − field*|        # 只对有效视图求和
```

代码在 `train_stage1.py` 的 `recon_terms` 里。

| 数值 | 含义 |
|---|---|
| < 1 | 比"猜不变"准，`z` 里有能解码出来的未来触觉信息 |
| ≈ 1 | 和"猜不变"一样，重建头没用上 `z` 的信息 |
| > 1 | 比"猜不变"还差 |

为什么用比值而不直接看 `rec`：`rec` 的绝对大小取决于目标本身有多大（taccap 的 `field_abs` 约 0.15，UMI 约 0.26）。除以"预测 0"的误差后，不同数据集、不同时刻可以放在一起比较。

`rec_rel` 按 L1 计算，有一个局限：大部分样本都带一点方向随机的小变化，L1 下"全部预测 0"本来就接近最优，所以它对接触时的大变化不敏感。第一轮一直停在 0.998–1.004，这本身并不能说明 `z` 里没有信息（诊断见第 7 节）。第二轮因此加了两个更敏感的指标，`rec_rel` 保留，用来和第一轮对比：

| 指标 | 定义 | 看什么 |
|---|---|---|
| `rec_rel` | L1 误差 / 预测 0 的 L1 误差 | 和第一轮对比 |
| `rec_rel_mse` | 平方误差 / 预测 0 的平方误差，等于 1 − R² | 整体能否预测出变化，接触时的大变化权重更高 |
| `rec_rel_top` | 同上，但只在目标能量最大的 25% 样本上算（每卡各自统计） | 有接触时预测得准不准 |

三个指标都是越低越好，1 表示和"猜不变"一样。第二轮第 2000 步左右主要看 `rec_rel_mse` 和 `rec_rel_top`：低于约 0.97 或者明显下降，说明重建项开始起作用。

### 5.3 可训练与冻结部分

- **可训练**：`tactile_predictor` 和重建头，两者都用 fp32。DDP 只包裹这两部分。
- **`null_g` 冻结**：它只在样本完全没有触觉时使用。taccap 每个样本都有 4 路触觉，所以 `null_g` 不会进入计算图，DDP 会因为参数没有梯度而报错。冻结后保留预训练值。
- **冻结**：PaliGemma VLM、动作专家、DINOv2 和 `tactile_proj`。
- 初始化：从 `/mnt/data/n0-vtla-base/model.safetensors` 严格加载。DINOv2 来自 `/mnt/data/vtla-8card-20261117/n0_adapter/dinov2-from-n0`。

### 5.4 超参数（默认值）

| 项 | 值 |
|---|---|
| 步数 | 20,000 |
| 全局 batch | 512（8 卡，每卡 64） |
| 优化器 | AdamW，lr 1e-4，betas (0.9, 0.95)，weight decay 0.01 |
| 学习率调度 | 500 步 warmup，然后 cosine 衰减到 1e-5 |
| 梯度裁剪 | 1.0 |
| λ_rec | 1.0（配合 `field-scale=100`） |
| 重建头学习率 | 主学习率 ×0.1 |
| 数据 worker | 每卡 14 个 |
| 保存 | 每 2000 步保存 `stage1_heads.safetensors` 和 `optim.pt`；结束时保存完整的 `model_stage1.safetensors` |

记录的指标有：`loss / nce / rec / rec_rel / rec_rel_mse / rec_rel_top / acc / cos / gnorm / valid_rows / view_mask / field_abs / data_s / step_s / samples/s`，写入 `checkpoints/<exp>/metrics.jsonl`。其中 `data_s` 是等数据的时间，`step_s` 是 GPU 计算的时间。第 0 步会在日志中打印批次自检：每路图像的形状、数值范围和掩码比例，以及 prompt 的 token 长度。

### 5.5 与论文的偏差

| 项 | 论文 | 本配方 |
|---|---|---|
| 潜在 token 数 | `z ∈ R^{10×d}` | `n_latent=5` |
| InfoNCE 的比较粒度 | `z` 与 `z*` 的 token 数相同（都是 10） | 先对 token 取平均，再比较两个向量 |
| 粗粒度重建头 | 只说"辅助 L1 重建粗粒度未来触觉差分场" | 自行设计：LayerNorm + 零初始化 Linear，输出每路 3×8×8 |
| 图像分辨率 | 原始分辨率 | 腕部预先缩放到 224×168，触觉预先缩放到 224×128 |

#### 背景：已发布权重本身没有经过 Stage 1

从已发布权重 `/mnt/data/n0-vtla-base/model.safetensors` 和仓库代码可以确认三件事：

- `tactile_predictor.latent_queries` 的形状是 `[5, 2048]`，即 5 个潜在 token。权重中还有 `vl_query_adapter` 和 `null_g`，说明预测器是 `tactile_kv` 结构：K/V 只来自触觉 token `g`，VL prefix 只用来调制 query。
- `N0VTLAConfig` 的说明是 "Training is unsupervised: there is no z* target and no predictor loss"，`predictor_loss_weight` 不起作用。所以这份权重对应论文中**跳过 Stage 1 的 free-latent 变体**：预测器只通过动作损失端到端学习。
- `z_gate` 的值是 −0.0116。它从 0 开始训练，最后也只打开了一点点，说明动作专家目前对 `z` 的依赖很弱。

这三点决定了下面几处偏差的取舍。

#### 偏差 1：潜在 token 用 5 个，不是论文的 10 个

- **论文**：`z ∈ R^{10×d}`。10 恰好等于每路触觉编码后的 token 数（CLS + 3×3 池化），所以 `z` 和 `z*` 可以逐个 token 对齐。
- **本配方**：保持 `n_latent=5`。
- **原因**：`latent_queries` 是预测器的参数，形状为 `[5, 2048]`。动作专家在预训练中也一直看到 5 个 `z` token 放在 suffix 前面。改成 10 个会带来两个问题：
  - 新增的 5 个 query 只能随机初始化，无法严格加载预训练权重。
  - Stage 2 时动作专家要面对位置和数量都变了的条件块，相当于丢掉一部分预训练成果。
- **代价**：`z` 和 `z*` 不能逐 token 配对，只能在向量层面对齐（见偏差 2）。`z` 的容量也比论文小一半。
- **如果以后要严格复现论文**：把 `n_latent` 改成 10，新增的 query 用已有 5 个的复制或小随机数初始化，并接受预测器需要从更差的起点开始训练。

#### 偏差 2：InfoNCE 先对 token 取平均，再比较向量

- **论文**：`z` 和 `z*` 都是 10×d，可以逐 token 或展平后计算对比损失。
- **本配方**：`q = normalize(mean_tokens(z))`，`k = normalize(mean_tokens(z*))`，然后在全局 batch 上做对称 InfoNCE，温度 0.07。
- **原因**：`z` 有 5 个 token，`z*` 有 10 个，两者之间没有一一对应的关系，强行配对没有意义。取平均后得到的都是 2048 维向量。两者处在同一个空间：`z` 是预测器在 llm_dim 下的输出，`z*` 是冻结的 DINOv2 + `tactile_proj` 的输出，也是 2048 维。代码注释 "z is produced in llm_dim (to match z* for the cosine loss)" 也说明这是设计时预留的对齐方式。
- **代价**：取平均会丢失 token 之间的结构信息，例如 CLS 与空间池化 token 的区别、接触位置的空间分布。这部分信息改由偏差 3 中的粗粒度重建损失来补。
- **负样本**：通过 `all_gather` 把 8 张卡的样本合在一起，每个正样本对应约 511 个负样本。没有有效 `z*` 的行（4 路触觉的未来帧都无效）会被丢弃。

#### 偏差 3：粗粒度重建头是自行设计的

- **论文**：只说加入辅助的 L1 损失，重建"粗粒度的未来触觉差分场"，没有给出网络结构和分辨率。
- **本配方**：
  - 目标：`adaptive_avg_pool2d(tac_{t+50} − tac_t, 8)`，每路 3×8×8，共 4 路。只在未来帧有效的视图上计算 L1。
  - 解码头：把 5 个 `z` token 展平（5×2048），经过 `LayerNorm` 和 `Linear(10240 → 4×3×8×8)`。
  - `Linear` 的权重和偏置都零初始化，因此训练开始时预测值为 0，L1 等于目标的平均绝对值 `field_abs`，不会产生一开始就很大的随机梯度。
- **原因**：
  - 8×8 足够反映"哪里将要接触、按压强度怎么变化"，又不至于让预测器去拟合纹理细节。
  - 解码头刻意做得很浅（一层线性），重建所需的信息必须由 `z` 本身携带，而不是靠一个很强的解码器生成。
  - 重建头只在 Stage 1 使用，不会进入最终的策略模型。
- **待定**：λ_rec 默认取 1.0。触觉差分值在 [-2, 2] 范围内，但大部分像素接近 0，`field_abs` 可能只有 0.01 量级，此时 L1 对总损失几乎没有贡献。冒烟测试后会根据 `field_abs` 调整 λ_rec，让 L1 项与 InfoNCE 项的梯度量级相当。

#### 偏差 4：腕部和触觉图像预先缩放（224×168 和 224×128）

- **论文**：直接使用原始相机图像。
- **本配方**：640×480 的腕部视频重编码为 224×168；700×400 的触觉视频重编码为 224×128（crf 18）。两者都是每 30 帧一个关键帧。
- **原因**：
  - **随机访问**：源视频的关键帧间隔可达数千帧，最极端的一个文件 17 万帧只有 1 个关键帧。随机取一帧需要从头解码，训练时完全不可行。
  - **不损失模型实际看到的信息**：训练流水线中的 `ResizeImages(224, 224)` 调用的是 `resize_with_pad`，640×480（4:3）本来就会被缩放到 224×168，再上下补黑边到 224×224。预先缩放到 224×168 与模型实际看到的内容一致，只多了一次 `crf=23` 的有损压缩。
  - **体积和解码速度**：小分辨率加短 GOP 让解码快得多。腕部加触觉合计约 310 GB。
- **代价**：多一次有损压缩。另外，日后如果要换用更高输入分辨率的模型，需要从源视频重新编码。
- **触觉同理**：触觉图像虽然走 DINOv2 分支，但同样先经过 `resize_with_pad(224, 224)`（见 `canonical_tactile_policy.py` 的说明），700×400 本来就会变成 224×128 再补边。补边在差分 `tac_t − tac_0` 中相互抵消。

#### 由此带来的 Stage 2 注意事项

已发布权重的动作专家是在 free-latent 的 `z` 上学会（弱）使用 `z` 的。Stage 1 之后，`z` 的语义被重新塑造成"未来触觉变化的表示"，分布会发生变化。所以 Stage 1 的权重**不能直接拿去推理**，必须接着做 Stage 2：解冻动作专家和 `z_proj`，用动作损失微调，让专家学会使用新的 `z`。

### 5.6 训练图像与 N₀ 预训练图像的差异核查（11-24 21:00）

触觉镜像问题的完整报告见 [`TACTILE_MIRROR_AUDIT.md`](TACTILE_MIRROR_AUDIT.md)。

N₀ 的预训练数据（NeoData）不在本机，Hugging Face 也连不上，所以没法逐张对比。下面以论文 §4.2 的约定为准，用 `scripts/dump_model_view.py` 走和训练完全相同的数据管线（`CanonicalTactileInputs`），导出模型实际看到的图像来核对。论文 §4.2 的约定：

- 机械臂数据：一个外部第三视角相机、一个腕部相机、左右两路触觉；
- N₀-TacUMI 数据（占轨迹的 57%）：只有鱼眼腕部相机和左右两路触觉，**没有第三视角**；
- 触觉图像是他们自研的传感器，原始分辨率 640×360。

| 项目 | 我们的图像 | 与预训练的差异 | 处理 |
|---|---|---|---|
| **UMI 触觉左右镜像** | 14 个任务中有 4 个（`install-compression-spring-b`、`operate-tape-measure`、`press-rubber-plug`、`remove-oring-b`）的触觉帧，比其余 10 个任务和 taccap 的 147 个任务多了一次左右镜像，白平衡也偏红（R 均值约 200，其余约 142）。公开合集的源文件本身就是这样，不是重编码引入的。共 3,574 / 11,807 个 episode（30.3%） | 差分图靠剪切方向表达接触，左右镜像后剪切方向的符号相反。主干和编码器是冻结的，同一种接触会得到两套相反的特征，和第一轮学到的预测器也矛盾 | **已修**：第二轮加 `--hflip-tactile-tasks`，加载时把这 4 个任务的触觉帧（基线、当前、未来三帧）左右翻转回来 |
| 触觉传感器 | Xense，700×400 横向，缩成 224×128 | 和 N₀ 自研传感器的胶体与打光不同，没法对齐；宽高比 1.75 对 1.78，方向一致，没有被压扁 | 不处理（编码器冻结，用的是差分） |
| 腕部 RGB | 160° 鱼眼，夹爪在画面下方，画面正立 | 和 N₀-TacUMI 的鱼眼腕部相机同类 | 不处理，保持 `flip_wrist_180=False` |
| 第三视角槽 `base_0_rgb` | UMI 放头戴视角 `head_right`（第一人称，能看到人手拿着夹爪）；taccap 没有这一路，被遮掉 | 预训练的 TacUMI 数据没有这一路，机械臂数据是固定的外部相机，没见过头戴视角 | 不改（这是之前选定的接法）。如果 Stage 2 发现头戴视角有害，可以把这一槽遮掉，和 TacUMI 预训练一致 |

镜像的判断方法（`scripts/tac_domain.py` 按任务统计，`scripts/tac_geom.py` 比较翻转）：把两类帧都取 episode 第一帧，分别比较色度布局和标记点阵在"不变、左右翻转、上下翻转、旋转 180°"四种变换下的相关系数。只有左右翻转对得上（色度相关 0.87–0.98，不翻转只有 0.2–0.4）。同一槽位的点阵在左右翻转后相关最高（`remove-oring` 左手左指 0.72、左手右指 0.78），说明是同一块胶体的图像被镜像，不是左右手指的标签装反了。

![remove-oring-a、remove-oring-b 原图、remove-oring-b 左右翻转后](media/umi_tactile_hflip.png)

14 个任务各取一个 episode 的第一帧（红框是镜像任务，最右一列是右手右指翻转后的样子）：

![UMI 14 个任务的触觉第一帧](media/umi_tactile_14tasks.png)

镜像是按整个任务出现的。`scripts/tac_per_episode.py` 每个任务抽 80 个 episode：4 个镜像任务 80/80 都是镜像，其余 10 个任务 0/80。所以按 `source_task` 翻转是对的。

**taccap 也有一个**：148 个任务全部检查后，`taccap-g1-operate-shoe-box-b` 的四路触觉也是镜像的（颜色正常，不偏红）。子集里它的 69 个 episode 全部镜像，同场景的 `operate-shoe-box-a` 165 个全部正常。它在第一轮子集里只占 69 / 13,179 个 episode（0.52%，帧数 0.74%）。第一轮在 step 12,880 被 SIGTERM 打断后，已从 `step_012000` 续训，并带上 `--hflip-tactile-tasks taccap-g1-operate-shoe-box-b`。

偏红的白平衡没有处理：输入是差分 `tac_t − tac_0`，常量偏移会抵消，只剩增益上的差别。

**部署注意**：真机上的触觉传感器用的是哪一种方向，必须按同一方法核对，保证和训练时翻转后的方向（蓝色灯带在画面左侧）一致。

---

## 6. 运行命令

```bash
PY=/mnt/data/vtla-8card-20261117/env-n0/bin/python
cd /mnt/data/vtla-stage1-taccap-20261124

# 第 1、2 步要读 /mnt/data/TacVerse/taccap-g1，源数据已删除，现在不能再跑，只作记录
# 1) 腕部和触觉视频重编码（可断点续跑；--kinds 默认 wrist,tactile）
#    --workers 是 CPU 解码进程数，--gpu-workers 是 NVDEC 解码进程总数
$PY scripts/reencode_wrist.py --out-root dataset --workers 112 --gpus 8 --gpu-workers 56

# 2) 转换成规范 32 维根目录
$PY scripts/convert_taccap.py --out-root dataset --workers 24

# 3) 归一化统计
$PY scripts/compute_norm.py --repo dataset --out assets/taccap_g1/norm_stats.json --stride 5

# 4) 选出每个任务约 25% 的 episode，并切分已完成的视频
$PY scripts/select_subset.py --root dataset --fraction 0.25 --out dataset/meta/stage1_subset.json
$PY scripts/split_videos.py --root dataset --workers 12 --follow

# 5) 校验子集视频（必须已经切段，且盖得住每个 episode 的最后一帧）
$PY scripts/check_videos.py --root dataset --subset dataset/meta/stage1_subset.json --require-segments

# 6) Stage 1 训练（8 卡）。环境里没有 torchrun 可执行文件，用 python -m 调用
PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 \
  $PY -m torch.distributed.run --standalone --nproc_per_node=8 scripts/train_stage1.py \
  --exp-name <name> --subset dataset/meta/stage1_subset.json \
  --batch-size 512 --num-workers 14
```

`scripts/launch_subset.sh` 把第 5、6 步串起来：子集视频全部重编码并切段之后，把重编码降到 16 个 CPU 进程，再启动 8 卡训练。日志写到 `logs/stage1-taccap-sub25-<时间>.log`。`launch_when_ready.sh` 是等全量视频的旧脚本，已经停掉。

第二轮（合集 14 个数据集）由 `scripts/launch_umi_stage1.sh` 自动接上，不需要手动操作。它依次等待：

1. 第一轮 `stage1-taccap-sub25-20261123-2347` 退出，并且 `step_020000/stage1_heads.safetensors` 存在；
2. UMI 的归一化统计是 11,807 条、`relrot29` 的版本；
3. 11,807 条的视频通过 `check_videos.py --require-segments`。

然后用 `--init-heads` 载入第一轮的预测器和重建头，启动 `stage1-umi-headview-from-taccap-<时间>`，并用 `--hflip-tactile-tasks` 把 4 个镜像任务的触觉翻转回来（见 5.6）。日志写到 `/mnt/data/vtla-umi-29d-20261124/logs/`。完整命令见 [`UMI_29D_DATA_RECIPE.md`](UMI_29D_DATA_RECIPE.md) 第 8 节。

两个准备脚本都支持 `--tasks a,b,c`，可以只处理部分任务。`train_stage1.py` 可以通过环境变量 `STAGE1_DATASET` 和 `STAGE1_ASSETS` 指向其他根目录。冒烟测试示例：

```bash
S=smoke
$PY scripts/reencode_wrist.py --out-root $S/dataset --workers 4 --tasks taccap-g1-collect-playing-cards
$PY scripts/convert_taccap.py --out-root $S/dataset --workers 1 --tasks taccap-g1-collect-playing-cards
$PY scripts/compute_norm.py --repo $S/dataset --out $S/assets/taccap_g1/norm_stats.json --stride 1

# 单卡
CUDA_VISIBLE_DEVICES=0 STAGE1_DATASET=$S/dataset STAGE1_ASSETS=$S/assets \
  $PY scripts/train_stage1.py --exp-name smoke2 --batch-size 32 --num-workers 16 \
  --max-steps-smoke 60 --log-every 5 --warmup 10

# 2 卡（验证 DDP、跨卡 InfoNCE 和 checkpoint 保存）
CUDA_VISIBLE_DEVICES=0,1 STAGE1_DATASET=$S/dataset STAGE1_ASSETS=$S/assets \
  $PY -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train_stage1.py \
  --exp-name smoke-ddp --batch-size 32 --num-workers 6 --max-steps-smoke 10 --log-every 5 --warmup 5 --save-every 10
```

---

## 7. 当前进度（2026-11-24 19:30 北京时间）

| 步骤 | 状态 |
|---|---|
| 停止 8 张 A800 上原有的 G1 AMP 训练 | 已完成，显存已释放 |
| 核对 rot6d 定义和 TCP 约定 | 已完成（单任务验证：行列式为 1，时间戳误差约 1e-5） |
| 全量转换 148 个任务 | 已完成：55,440 个 episode，120,847,345 帧，`meta/info.json` 已写出 |
| 腕部和触觉视频重编码 | 已完成（北京时间 06:14）。5,347 个文件全部就绪 |
| 视频切段 | 已完成 |
| 少 1 帧的腕部文件 | 30 个已用 CPU 修复；另有 15 个无法修复（源已删除），都不在 25% 子集里，见 3.10 |
| 全量归一化统计 | 已完成：11,088 个 episode / 24,120,097 帧 |
| 25% 子集 | 已选出：13,179 个 episode / 30,548,548 帧，覆盖 148 个任务 |
| 冒烟测试根目录（collect-playing-cards，10 个 episode / 12,330 帧） | 已生成，腕部和触觉视频都已重编码 |
| 单卡冒烟训练（60 步，小文件） | 已通过 |
| 2 卡 DDP 冒烟训练（10 步，小文件） | 已通过，checkpoint 保存正常 |
| 2 卡真实数据测试（20 步，525 个已就绪 episode，含大触觉文件） | 已通过。取数据约 0.8–1.3 秒/步，GPU 约 3.6 秒/步 |
| 第一轮 8 卡 Stage 1 训练（`stage1-taccap-sub25-20261123-2347`） | 北京时间 21:19 在 step 12,880 被 SIGTERM 打断，最后存档 `step_012000`。22:25 从该存档续训，并翻转 `operate-shoe-box-b` 的触觉。22:28 已在 step 12,020 继续，8 卡满载。剩下约 8,000 步 |
| 源数据 `/mnt/data/TacVerse/taccap-g1` | 已删除，`dataset/` 是唯一副本 |
| 第二轮：合集 14 个数据集（11,807 个 episode） | 7 路视频已全部重编码并切段（19:11），`check_videos.py` 对 11,807 条通过。`launch_umi_stage1.sh` 已改为 Huber 重建损失（20:34 重启），在等第一轮结束。20:35 第一轮在 step 12,080，约 3.3 秒/步，预计 11 月 25 日北京时间 04:00 左右结束 |

### 第一轮训练指标（全局 batch 512）

`acc` 和 InfoNCE 在全局 batch 上计算，有效候选约 500 个，随机水平分别约为 0.2% 和 ln 500 ≈ 6.2。

| step | nce | acc | cos | rec_rel |
|---|---|---|---|---|
| 2,000 | 4.05 | 0.20 | 0.31 | 1.004 |
| 6,000 | 3.88 | 0.25 | 0.33 | 1.001 |
| 10,000 | 3.80 | 0.27 | 0.33 | 0.999 |

- 对比学习部分在学：`acc` 远高于随机水平，并且仍在缓慢上升。
- **重建项没有贡献**：`rec_rel` 从 step 2000 起一直在 0.999–1.004，即重建头的误差和"全部预测成 0"差不多。诊断见下面的"`rec_rel ≈ 1` 的诊断"，第二轮已据此改用 Huber 损失。

### 冒烟测试结果

**批次自检**（单卡，batch 32）：

| 项 | 结果 |
|---|---|
| 主相机槽位 `base_0_rgb` | 全为 -1，掩码 0（taccap 没有第三视角相机），符合预期 |
| 左右腕部相机 | 范围 [-1, 1]，掩码 1 |
| 4 路触觉：当前帧和起始帧 | 范围约 [-1, 0.83]，掩码 1 |
| 4 路触觉：未来帧 | 掩码 0.938，约 6% 的样本落在 episode 末尾，被正确置为无效 |
| prompt | 132–146 个 token，上限 200，没有被截断 |

**训练指标**：

- InfoNCE 从 3.40 降到约 3.0（batch 32 时随机水平是 ln 32 ≈ 3.47）。在 32 个候选中选中正确未来的准确率从约 5% 升到约 12%。
- 加入目标缩放后，`rec_rel` 约为 1.02，不再出现 50 倍的偏差。60 步太短，还看不出重建头是否学到了信息。
- 2 卡测试中，两张卡的样本合在一起做 InfoNCE。初始损失 3.45，接近全局 32 个样本的随机水平，说明跨卡收集负样本是正确的。

**速度**：

- 小文件、CPU 被占满时：GPU 每步约 1.2 秒（全局 batch 32），等数据约 1.6 秒。按这个估 8 卡 2 万步约 13.5 小时，偏低，因为没有碰到大 mp4 的打开成本。
- 真实数据、切段之后（2 卡，每卡 batch 64）：等数据降到 0.8–1.3 秒/步，GPU 约 3.6 秒/步。按同样的每卡 batch，8 卡全局 batch 512、2 万步约 20 小时。仓库已开启 TF32（`set_float32_matmul_precision("high")`）。

**冒烟测试中发现并修复的问题**：

1. 父类数据配置把单一根目录写成 `repo_ids` 元组，导致 `prompt_from_task` 报错（见 5.1）。
2. 触觉视频 GOP 250 导致取数据极慢，改为重编码（见 3.5）。
3. 重建损失尺度不对，加入 `field-scale` 和 `recon-lr-scale`（见 5.2）。
4. 多卡时 `null_g` 没有梯度导致 DDP 报错，已冻结（见 5.3）。
5. 仓库导入时已配置 logging，导致训练脚本日志不输出，改为 `logging.basicConfig(force=True)`。
6. 大 mp4 每次打开都要解析整张样本表。切成约 9000 帧的小段，并只解码目标帧（见 3.9）。
7. NVDEC 有 3 个腕部文件少了最后 1 帧，用 CPU 重做（见 3.10）。之后又修了 27 个，累计 30 个。

### `rec_rel ≈ 1` 的诊断（19:40，CPU 抽样，不占 GPU）

方法：从 taccap 25% 子集和 UMI 11,807 条里各抽 2,000 个时刻，按训练时的方式构造 `field* = 100 · pool8(tac_{t+50} − tac_t)`（4 路，先 pad 到 224×224）。脚本是 `/tmp/recon_diag.py`、`/tmp/recon_dc.py`、`/tmp/gop_noise.py`。

| 量 | taccap | UMI |
|---|---|---|
| `field_abs`（与训练日志的 0.14 对得上） | 0.148 | 0.257 |
| 相隔 1 帧的差分（噪声底） | 0.011 | 0.030 |
| 跨关键帧的相隔 1 帧差分 / GOP 内的相隔 1 帧差分 | 0.0125 / 0.0098 | 0.0288 / 0.0287 |
| 整体亮度偏移（空间均值）占目标能量 | 3.5% | 3.3% |
| 当前无接触（低于中位数）/ 接触最强 10% 时的未来变化 | 0.13 / 0.25 | 0.18 / 0.63 |
| 每格取中位数常数的 `rec_rel` | 1.0007 | 1.0005 |
| 只用当前触觉差分做线性回归的 MSE 相对误差（最好的正则） | 0.99 | ≥ 1.2 |
| 幅度最大 10% 的样本占总 L1 | 22% | 33% |
| 幅度最大 10% 的样本占总 MSE 能量 | 69% | 74% |

结论：

- 目标是真实的触觉变化：比噪声底大 9–14 倍；不是重编码造成的，因为跨不跨关键帧差别很小；也不是整体亮度漂移。有接触时变化明显更大。
- 几乎每个样本都有约 0.13 的小幅变化，方向不可预测。在 L1 下，这部分占了误差的大头，L1 的最优常数就是 0，所以 `rec_rel ≈ 1` 正是"没用上条件信息"时的预期值。这个指标对接触事件不敏感。
- 换成 MSE，七成能量集中在 10% 的接触样本上，损失的重心会落到我们希望 `z` 预测的部分。
- 只看当前触觉，线性模型预测不了未来变化。`z` 要预测它，必须用上 VL 上下文。这一点只有在 GPU 上用 `z` 做探针才能确认。

**决定（20:35，用户确认）**：第二轮把重建损失从 L1 换成 Huber（δ = 1.0，单位是 ×100 之后的场），其余超参数不变（`field-scale 100`、`recon-lr-scale 0.1`、λ_rec 1.0）。

- `train_stage1.py` 新增 `--recon-loss {l1,huber,mse}`（默认 `l1`）和 `--huber-delta`。改动前的文件备份为 `train_stage1.py.bak-20261124-l1`。
- 新增两个指标：`rec_rel_mse`（MSE 与"全部预测 0"之比，即 1 − R²）和 `rec_rel_top`（只在目标能量前 25% 的样本上计算 MSE 比值，每卡各自统计）。`rec_rel` 仍按 L1 计算，可以和第一轮直接对比。
- CPU 单测（`/tmp/test_recon_terms.py`）通过：`l1` 模式与改动前的公式逐位一致；全预测 0 时三个比值都为 1，完美预测时为 0；无效视图不参与；Huber 梯度在 δ 内等于误差、δ 外等于 δ·sign。没有在 GPU 上做冒烟测试，因为 8 卡都被第一轮占着。
- 第一轮不受影响：DataLoader worker 是 `spawn` + `persistent_workers`，已经启动，2 万步也走不完一个 epoch，不会重新导入脚本。改动后第一轮照常在跑。
- `launch_umi_stage1.sh` 先停掉，加上 `--recon-loss huber --huber-delta 1.0` 后，于 20:34 用 `setsid nohup` 重新启动，等待逻辑不变。
- 判断标准：第二轮第 2000 步时，`rec_rel_mse` 低于约 0.97，或者 `rec_rel_top` 明显下降，说明重建项开始起作用。如果仍在 1 附近，说明 `z` 里解码不出未来触觉变化，再考虑设 λ_rec = 0，只保留 InfoNCE。

### 已知风险

- 没有接触的帧，其 `z*` 几乎相同，InfoNCE 可能区分不开。需要观察 `acc` 和 `cos`，必要时按接触强度采样。
- 重建项可能没有贡献。**第一轮已经出现**：`rec_rel` 在 step 10,000 时为 0.999。诊断表明，主要原因是 L1 对这个目标不敏感，而不是 `field-scale` 或学习率，所以第二轮改用 Huber。如果第二轮的 `rec_rel_mse` 和 `rec_rel_top` 也长期停在 1 附近，再考虑设 λ_rec = 0。
- 磁盘：`/mnt/data` 删掉 `/mnt/data/TacVerse` 之后，19:30 剩余约 2.8 TB。每个 checkpoint 约 1.35 GB（10 个共约 14 GB），结束时的完整模型约 7 GB。第二轮的 checkpoint 写到 `/mnt/data/vtla-umi-29d-20261124/checkpoints/`。
