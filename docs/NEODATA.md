# NeoData

记录日期：2026-12-09。

公开页面没有逐条原始视频。OpenNeoData 在 Hugging Face 与 ModelScope 上都要人工授权，本机读取返回 403。能画下来的是论文给出的样本构成：一条轨迹里对齐了什么，以及各本体和已公布的物体各占多少。图在 `docs/media/neodata_*.png`，重画用 `notebooks/neodata_composition.ipynb`。

数字来自 [N₀-Foundation 项目页](https://research.neoteai.com/n0-foundation) 和论文 Figure 4、§4.1–§4.2（[arXiv:2608.29601](https://arxiv.org/abs/2608.29601)）。可下载子集的字段来自 [OpenNeoData README](https://huggingface.co/datasets/NeoteAIEmbodied/OpenNeoData)。

## 一条样本里有什么

一条样本是同一时刻对齐的视觉、左右触觉和动作。全库按 30 fps 记录，触觉图像原生分辨率 640×360。

论文 §4.2 把轨迹分成两类：

| | 五台机器人 | N₀-TacUMI |
|---|---|---|
| 视觉 | 外部第三人称 RGB，腕部 RGB | 160° 鱼眼腕部 RGB |
| 触觉 | 左、右各一路 | 左、右各一路 |
| 动作 | 工具坐标系下的末端增量，加下一时刻的关节目标。旋转用 6D | 当前帧到未来帧的相对末端运动，加目标夹爪开度 |

OpenNeoData 把这套流写成 LeRobot v3.0，每个本体一个文件夹。图像键是 `observation.images.third_view`、`observation.images.{left,right}_wrist_view`、`observation.images.{left,right}_wrist_{left,right}_tactile`。视频是 HEVC，640×360，30 fps。

| 文件夹 | 本体 | 手臂 | 每帧视频路数 | `state` / `action` | `eef_pose` |
|---|---|---|---|---|---|
| `umi_single` | 单手 UMI | 1 | 3 = 腕部 + 2 触觉 | 10 | 无，state 已是末端 |
| `umi` | 双手 UMI | 2 | 6 = 2 腕部 + 4 触觉 | 20 | 无 |
| `ur` | UR5e / UR7e | 1 | 4 = 外部 + 腕部 + 2 触觉 | 7 | 10 |
| `flexiv` | Flexiv Rizon 4s | 1 | 4 | 8 | 10 |
| `arx5_single` | ARX-5 单臂 | 1 | 4 | 7 | 10 |
| `arx5` | ARX-5 双臂 | 2 | 7 = 外部 + 2 腕部 + 4 触觉 | 14 | 20 |
| `aloha` | ALOHA 双臂 | 2 | 7 | 14 | 20 |

每个手臂的 10 维末端是 `[x, y, z, rot6d(6), gripper]`，左手在前。rot6d 是旋转矩阵前两列，按列展开：`[R00, R10, R20, R01, R11, R21]`。UMI 没有关节编码器，所以 `state` 和 `action` 直接是这条末端轨迹。

![三条轨迹模板](media/neodata_trajectories.png)

![单臂 UMI 动作的 10 维](media/neodata_action_layout.png)

横条表示这条轨迹从头到尾都有这条流，竖线是其中对齐的一帧。末端 xyz 曲线要等数据集授权之后才能从 parquet 里画。

## 同一帧的画面和触觉

OpenNeoData 的原始帧下不下来。论文附录 F 把 NeoSim 的 12 个任务印成同一帧：左边 480×320 是 RGB，右边每块 160×160 是一路粒子凝胶触觉。单臂两条，双臂四条。论文没有标明每一块对应哪根手指。原图在 `docs/media/neodata_samples/`。

![单臂：画面和两路触觉](media/neodata_rgb_tactile_single.png)

![双臂：画面和四路触觉](media/neodata_rgb_tactile_dual.png)

真机凝胶原图没有公开文件。N₀-VTLA 首页图里有一对很低分辨率的真实画面和凝胶触觉（Insert the Gears）。Figure 8 的真机画面旁边是力场，不是凝胶原图。

![首页图里的一对真实画面和触觉](media/neodata_teaser_pair.png)

![Figure 8：画面、力场、NeoForce 预测](media/neodata_figure8.png)

## 规模

| | 全库 NeoData | 可下载的 OpenNeoData |
|---|---|---|
| 时长 | 超过 3 万小时 | 5,000 小时以上 |
| 轨迹 | 140 万条以上 | 20 万条以上 |
| 时间步 | 33 亿 | README 未单列 |
| RGB | 80 亿帧 | 与触觉同一时刻 |
| 触觉 | 100 亿帧 | 每个夹爪两路，30 fps |
| 本体 | 6 | 6 类本体，7 个文件夹（UMI 分成单手和双手） |
| 任务 | 450 个以上 | 257 种任务说明；论文写超过 250 个任务、200 项技能 |
| 采集 | 近 100 名操作员；附录写 90 人以上 | — |

## 本体占比

Figure 4(a) 给的是全库轨迹占比。五项机器人加起来是 43%，和 TacUMI 的 57% 合成 100%。

| 本体 | 轨迹占比 |
|---|---|
| N₀-TacUMI | 57% |
| ARX X5 | 17% |
| UR5e | 11% |
| Flexiv Rizon 4s | 8% |
| Piper | 6% |
| Franka Research 3 | 1% |

![本体占比](media/neodata_embodiment.png)

这张饼和 OpenNeoData 的文件夹不是同一份清单。全库写的是 TacUMI、ARX X5、UR5e、Flexiv、Piper、Franka。公开子集的文件夹是 `umi`、`umi_single`、`arx5`、`arx5_single`、`ur`、`flexiv`、`aloha`。各文件夹的条数没有公布，不能把 57% 直接套到 `umi` 上。

## 物体

Figure 4(b) 画了出现次数最多的十二类物体。正文只写出前四名：

| 物体 | 条数 |
|---|---|
| 杯子 cups | 3.38 万 |
| 盒子 boxes | 3.26 万 |
| 试管 test tubes | 2.23 万 |
| 积木 building blocks | 2.11 万 |

![前四名物体](media/neodata_objects.png)

另外八类没有数字。场景（桌面、工作台、洗衣、厨房、实验台、架子或抽屉）和时长直方图也没有分箱数字。时长只说峰值在 80 秒附近、右尾很长，平均时长约 80 秒。这三样都没有画进 notebook。

## 重画

```bash
cd /home/u/Projects/N0-VTLA
MPLBACKEND=Agg .venv/bin/python - << 'PY'
import json
from pathlib import Path
import matplotlib.pyplot as plt
nb = json.loads(Path("notebooks/neodata_composition.ipynb").read_text())
plt.show = lambda *a, **k: plt.close("all")
ns = {}
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        exec("".join(cell["source"]), ns)
PY
```

图写到 `docs/media/neodata_embodiment.png`、`neodata_objects.png`、`neodata_trajectories.png`、`neodata_action_layout.png`。
