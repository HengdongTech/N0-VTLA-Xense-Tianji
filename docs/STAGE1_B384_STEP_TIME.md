# Stage 1 大 batch 一步为什么要 22 秒

测量日期：2026-12-04  
实验：`stage1-umi-huber-scratch-b384-20261129-1051`  
代码：`/mnt/data/vtla-stage1-taccap-20261124/scripts/train_stage1.py`（仓库 `n0vtla` 提交 `03a0ce4`）

8×A800-80GB，全局 batch 3072（每卡 384），可训练 112.8M，冻结 3707.0M。全程约 141 samples/s，一步墙钟 21.9 秒，20000 步约 5 天。速度从头到尾不变，是这条配置的稳态，不是中途变慢。

11 月 24 日那轮（每卡 batch 64，`docs/STAGE1_GPU_UTILIZATION_REPORT.md`）数据等待只有 0.8 秒，瓶颈在计算。这一轮每卡 batch 提到 384 之后，计算和数据各占一半，`nvidia-smi` 的 100% 不再能说明卡在算。

## 结论

一步 21.9 秒里，GPU 真正在算约 12.2 秒，其余约 9.6 秒花在把 batch 送到 GPU 的路上，而且 8 卡要等最慢的那一张。送数据这段可以在不改变数值的前提下消掉，一步预计降到约 13 秒。

12.2 秒的计算里，绝大部分是冻结 VLM 的前向。当前预测头（`tactile_kv`）只用它输出的一个池化向量。把这个向量离线缓存后，每轮训练可以再短一个数量级，但会去掉 RGB 的随机增强，需要先做对照。

## 一步的时间

功耗高于 250W 记为「在算」（空等时利用率仍显示 100%，功耗只有约 90W）。下图的三段是按这个定义从 90 秒的功耗和管道读取记录里拆出来的，不是日志里 `data_s` / `step_s` 的直接读数。

```mermaid
gantt
    title 一步 21.9 秒（8 卡里一张典型卡）
    dateFormat X
    axisFormat %S
    section GPU
    冻结模型前向，满载        :done, 0, 12200
    section 空等
    主进程串行处理，每步固定   :active, 12200, 17200
    等最慢的卡（步与步之间不等）:crit, 17200, 21900
```

| 段 | 时长 | 怎么得到的 |
|---|---:|---|
| 冻结模型前向 | 12.2 秒 | 8 卡功耗时间线上每步一段稳定的高功耗区间，平均 12.0 秒 |
| 主进程串行开销 | 约 5 秒 | 没有管道读取的步里，相邻两段计算的间隔最短 4.8–5.5 秒，各卡一致 |
| 等最慢的卡 | 平均约 4.7 秒 | 21.9 − 12.2 − 5。哪张卡碰上下面说的「连读」，其余 7 张一起等 |

日志里 rank 0 的 `data_s` 平均 5.46 秒，只是 rank 0 等下一个 batch 的时间，不包含其他卡被它拖住的时间，也不能和上表的 5 秒直接对上。

## 数据怎么走到 GPU

一个样本 15 张 224×224 的 uint8 图，共 2.27MB。一个局部 batch（384）是 0.87GB。

```mermaid
flowchart LR
    subgraph workers ["14 个 worker，CPU"]
        A["取一帧<br/>174 ms"] --> B["collate 成 numpy<br/>0.87 GB"]
    end
    B -->|"pickle 过管道<br/>实测 1.45 秒"| C["主进程"]
    C -->|"uint8 转 float32<br/>实测 3.8 秒"| D["3.47 GB float32<br/>不连续、未锁页"]
    D -->|"拷到 GPU<br/>约 1 秒"| E["前向 12.2 秒"]
    E -->|"InfoNCE all_gather"| F["等另外 7 张卡"]
```

worker 本身跟得上。14 个 worker 每秒能供约 80 个样本，这一步只需要约 18 个，余量约 4.5 倍。CPU 空闲约 70%，磁盘读取每 worker 约 2.3MB/s，IO 等待接近 0。慢在主进程拿到 batch 之后，以及 8 卡之间的等待。

### 1. uint8 在 CPU 上转成 float32

`Observation.from_dict`（`n0vtla/models/model.py`）对 uint8 图像做 `astype(float32) / 255 * 2 - 1`，在主进程、数据到达之后执行。独立进程复现这一步，2 个线程处理一个 batch 要 3.8 秒，GPU 在这期间空闲。转完是 3.47GB 的不连续 float32，没有 `pin_memory`，主机到显卡的拷贝也算在每步的固定开销里。

### 2. numpy batch 走管道，而且一阵一阵地到

`n0vtla/training/data_loader.py` 的 `_collate_fn` 用 `np.stack` 返回 numpy。PyTorch DataLoader 只对 torch 张量走共享内存，numpy 会被整块 pickle 后写进管道。

| 证据 | 数值 |
|---|---|
| 三个 rank 自启动起的累计读取量 | 每步正好 0.87GB，和 batch 体积一致 |
| 同一份数据走管道 vs 走共享内存 | 1.45 秒 vs 0.01 秒（独立进程，各传 4 次） |

更贵的是它不平稳。worker 的结果不按顺序到达，主进程必须先把排在前面的 batch 读完，才能拿到当前这一步要的那个。

两个窗口的对照：

| 窗口 | 8 个 rank 读到的 batch | 一步墙钟 |
|---|---|---|
| 90 秒 | 32 步只用了 5 次管道读取 | 15.5–19 秒 |
| 70 秒 | rank 0 读了 5 个、rank 7 读了 3 个，最慢一步连读 | 约 40 秒 |

连读本身只发生在一张卡上。InfoNCE 的 `all_gather` 要求 8 卡同步，所以这一步的墙钟由最慢的卡决定。这一点是从「管道读取时刻」和「该卡高功耗区间起始时刻」对齐推出来的，没有 attach 到训练进程里看调用栈。

## 12.2 秒里算的是什么

当前预测头是 `tactile_kv`（`n0vtla/models_pytorch/tactile_predictor.py` 的 `_forward_tactile_kv`）。它对 VLM 输出只做一次带 mask 的平均，每个样本得到一个 2048 维向量，触觉 token 才是注意力的 key/value。

为了这个向量，每步每卡仍要跑：

1. 3 路 RGB 的 SigLIP，加上约 968 个 token 的 Gemma 前向；
2. 4 路触觉、每路当前帧和未来帧各一次，共 8 次 DINOv2；
3. 1.1 亿参数的预测头和重建头（唯一需要反传的部分）。

按计算量估计，前向时间约九成在第 1 项，DINOv2 和预测头合计约一成。这是估算：8 张卡显存都占到约 74.5GB / 80GB，测量时没法再起一个进程做分段计时。

同一个冻结特征在 11 月 24 日的 L1 轮和这一轮各算了约 5 天。

## 可以排除的

- 磁盘、解码吞吐、worker 数量。取一帧的 174 毫秒里，parquet 整集读取占 87 毫秒，视频解码占 72 毫秒，但 14 个 worker 的合计吞吐仍是需求的约 4.5 倍。
- 功耗墙。部分卡瞬时超过 400W 会降到 1335MHz（上限 1410MHz），幅度小。
- 训练发散或中途退化。`data_s`、`step_s` 从第 20 步到第 18600 步都在同一水平。

## 改进

按收益排序。第 1 档不改任何张量的数值；第 2 档改训练配方。

### 第 1 档：一步 21.9 秒到约 13 秒

20000 步从约 5 天降到约 3 天。三处都放在 `scripts/`，不必改仓库里的 `n0vtla`：

1. collate 改成返回 `torch.from_numpy(...)`，batch 走共享内存。`/dev/shm` 有 1008GB。
2. 图像保持 uint8 传到 GPU，把 `from_dict` 里的那行转换挪到 `.to(device)` 之后。拷贝量从 3.47GB 降到 0.87GB。
3. DataLoader 打开 `pin_memory=True`，让拷贝和计算重叠。`TorchDataLoader` 没有暴露这个参数，要在 `create_data_loader` 返回后改 `loader._data_loader.torch_loader.pin_memory`。

改完用 `--max-steps-smoke 20` 对照 step 0 的 batch check 和前 20 步的 loss。

### 第 2 档：缓存 VLM 池化向量

1915 万帧各存一个 fp16 的 2048 维向量，约 78GB。8 卡离线算一遍预计 18–20 小时。之后每步只跑 DINOv2 和预测头，GPU 部分预计约 2 秒，瓶颈转到数据侧，一步约 3–4 秒。换损失、换采样的后续轮次都复用这份缓存。

限制：现在每步对非腕部 RGB 做随机裁剪、旋转和颜色抖动（`n0vtla/models_pytorch/preprocessing_pytorch.py`）。缓存后这些增强消失，要先跑短对照，看 acc 和 `rec_rel` 是否退步。只在 VLM 冻结且预测头是 `tactile_kv` 时成立；换成 `joint_kv` 或解冻 VLM 就不能用。

### 第 3 档：做完第 2 档再看

- `_get_item` 每取一帧就把整条 episode 的 parquet 读入并转成 Python 列表（`n0vtla/training/data_loader.py`）。现在被 worker 余量盖住，缓存之后会变成数据侧的大头。
- DINOv2 目前是 float32。改 bf16 估计再省约 1 秒，但会改变 `z*` 的数值，优先级低。

## 测量边界

- 功耗时间线和 `/proc/<pid>/io` 的 `rchar` 是对正在跑的 8 个 rank 采的，训练没有被暂停或改过。
- 1.45 秒、0.01 秒、3.8 秒、174 毫秒来自一个 `CUDA_VISIBLE_DEVICES=""` 的独立进程，用同样的数据集和 `train_stage1.py` 里的数据集封装复现，没有碰 GPU。
- 12.2 秒内部的九成 / 一成、第 2 档的 2 秒和 18–20 小时是按计算量推的，不是分段实测。
