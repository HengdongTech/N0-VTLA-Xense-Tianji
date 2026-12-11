# 训练触觉视频是怎么编码出来的

记录日期：2026-12-11。

这份文档把训练触觉从源视频到模型输入的每一步写出来，并给出每一步的实测。I 帧、P 帧、B 帧和每秒台阶的含义见 [`TACTILE_DEPLOY_ENCODING.md`](TACTILE_DEPLOY_ENCODING.md)。下面的实测用的是 `xtac-umi-g1-arrange-desk-items-a` 的左手左指（chunk 0，file 0）。

## 整条链路

```text
TacVerse-headview 源视频（700×400，H.264，GOP 250）
  │ reencode_wrist.py：PyAV 解码 → AREA 缩到 224×128 → libx264 编码
  ▼
dataset/videos/<触觉键>/chunk-XXX/file-XXX.mp4（224×128，H.264，GOP 30 + 源 I 帧）
  │ split_videos.py / fast_video.split_file：按 I 帧切段，流拷贝，不重新编码
  ▼
file-XXX.segs/00000.mp4、00001.mp4 ……（每段约 9,000 帧）
  │ 训练数据加载：解码 → uint8 → resize_with_pad 补边到 224×224 → [-1, 1]
  ▼
_build_g：当前帧 − 第 0 帧 → DINOv2
```

脚本在 `/mnt/data/vtla-stage1-taccap-20261124/scripts/`。

## 第 1 步：源视频

| 项 | 值 |
|---|---|
| 路径 | `/mnt/data/TacVerse-headview/<任务>/videos/observation.images.left_tactile_left/chunk-000/file-000.mp4` |
| 编码 | H.264，700×400，yuv420p，30 fps |
| 帧数 | 1,241,497 |
| I 帧 | 0、145、395、645、895……、2128、2378、2628 |

源视频大约每 250 帧一个 I 帧，episode 起点也是 I 帧（第 1 个 episode 从第 2128 帧开始）。2128 之后的 I 帧是 2378、2628，即从 episode 起点每 250 帧一个。这层压缩是 TacVerse 发布时做的，训练帧在它之上又压了一次。

## 第 2 步：解码和缩放

`reencode_wrist.py` 的 `encode_one`：

```python
for frame, seconds in decoded_frames(ic, ist, gpu):
    pts = round(seconds * FPS)
    ...
    out = scaler.reformat(frame, width=width, height=height, format="yuv420p", interpolation="AREA")
    if hflip:
        out = _hflip_yuv420p(out)
    out.pts = pts
    out.time_base = Fraction(1, FPS)
    for packet in ost.encode(out):
        oc.mux(packet)
```

- 解码可以走 CPU 或 NVDEC，缩放一律在 CPU 上用 AREA。脚本注释写了原因：NVDEC 自带的缩放明显更差，触觉差分相关系数只有 0.93。
- 尺寸 224×128 等于模型 `resize_with_pad(224, 224)` 对 700×400 缩放后的尺寸，所以训练时补边这一步不再缩放。
- 时间戳按 30 fps 取整成帧号，要求严格递增，并记录和顺序编号不一致的帧数（`pts_mismatched`）。
- 有 4 个任务的触觉在发布版上做过左右翻转，记录在 `meta/tactile_hflip_applied.json`。

## 第 3 步：libx264 编码

脚本里设的参数：

```python
ost = oc.add_stream("libx264", rate=FPS)
ost.width, ost.height, ost.pix_fmt = width, height, "yuv420p"
ost.codec_context.thread_count = 1
ost.options = {"g": "30", "keyint_min": "30", "sc_threshold": "0", "crf": crf,
               "preset": "veryfast", "tune": "fastdecode"}
```

触觉的 `crf` 是 18，腕部和头部相机是 23。

x264 会把实际生效的参数写进码流。从训练分段里取出来：

```text
cabac=0 ref=1 deblock=0:0:0 analyse=0x3:0x113 me=hex subme=2 psy=1 psy_rd=1.00:0.00
mixed_ref=0 me_range=16 chroma_me=1 trellis=0 8x8dct=1 ... threads=1 lookahead_threads=1
bframes=3 b_pyramid=2 b_adapt=1 b_bias=0 direct=1 weightb=0 open_gop=0 weightp=0
keyint=30 keyint_min=16 scenecut=0 intra_refresh=0 rc_lookahead=10 rc=crf mbtree=1 crf=18.0
qcomp=0.60 qpmin=0 qpmax=69 qpstep=4 ip_ratio=1.40 aq=1:1.00
```

| 参数 | 实际值 | 从哪来 | 含义 |
|---|---|---|---|
| `keyint` | 30 | `g=30` | 最多 30 帧一个 I 帧 |
| `keyint_min` | 16 | 设的是 30，x264 限制在 `keyint/2+1` 以内 | 场景切换关闭后不起作用 |
| `scenecut` | 0 | `sc_threshold=0` | 画面突变时不临时插 I 帧 |
| `bframes` | 3 | `veryfast` | 两个参考帧之间最多 3 个 B 帧 |
| `b_pyramid` | 2 | `veryfast` | 中间那个 B 帧也被别的 B 帧参考 |
| `rc_lookahead` | 10 | `veryfast` | 码率控制向前看 10 帧 |
| `mbtree` | 1 | `veryfast` | 按后面的帧有多依赖它来分配码率 |
| `cabac`、`deblock`、`weightp`、`weightb` | 全关 | `tune=fastdecode` | 解码更快，压缩率低一点 |
| `ref` | 1 | `veryfast` | P 帧只参考 1 帧 |
| `open_gop` | 0 | 默认 | 每个 I 帧都是 IDR，后面的帧不参考它之前的帧 |
| `crf` | 18 | 脚本 | 恒定质量，数字越小越清晰 |

## 第 4 步：I 帧落在哪

I 帧有两个来源：

1. **x264 自己每 30 帧插一个。**
2. **源视频的 I 帧被原样带进来。** 每个源 I 帧在训练视频里也是 IDR，x264 的 30 帧计数从这里重新开始。脚本没有专门设这一项，应该是解码出的帧带着源的帧类型，libx264 把源的 I 帧当成了强制关键帧。这是从结果推出来的，没有在编码器里单独验证。

在 `file-000.segs/00000.mp4` 的前 9,000 帧里核对：源视频的 38 个 I 帧全部出现在训练视频里；其余 285 个 I 帧都落在离上一个源 I 帧整 30 帧的位置上，没有例外。所以训练视频的 I 帧是：

```text
0, 30, 60, 90, 120, 145, 175, ..., 385, 395, 425, ...
                     ↑ 源 I 帧        ↑ 源 I 帧（离 385 只有 10 帧）
```

`fast_video.split_file` 的注释里写的也是这件事。

episode 起点是 I 帧，是因为源视频在那里有 I 帧，不是重编码脚本专门设的。核对了 0、2128、4273、6474、8578 五个起点。在一个 episode 里，I 帧大致是从起点开始每 30 帧一个，每 250 帧再从源 I 帧重新对齐一次。

## 第 5 步：GOP 内部的结构

第一个 GOP 和第二个 GOP 开头的帧类型，按显示顺序：

```text
帧  0–29：I B B B P B B B P B B B P B B B P B B B P B B B P B B B P P
帧 30–59：I B P B B B P B B B P B B B P B B B P B B B P B B B P B B P
帧 60：  I ...
```

文件里存储（解码）的顺序是：

```text
0, 4, 2, 1, 3, 8, 6, 5, 7, 12, 10, 9, 11, ...
```

先存 I（0），再存 P（4），然后是中间的 B：2 先存，因为 1 和 3 要参考它（`b_pyramid=2`）。这就是 B 帧需要等后面的帧：编第 1 帧之前，第 4 帧必须已经到了。

前 602 帧里有 21 个 I、159 个 P、422 个 B。

## 第 6 步：切段

`split_videos.py` 调 `fast_video.split_file`，把每个 `file-XXX.mp4` 按 I 帧流拷贝成约 9,000 帧一段，不重新编码，所以切段不改变像素。切点取「离上一段起点至少 9,000 帧之后的第一个 IDR」，`index.json` 记每段的起始帧。

## 第 7 步：进模型

1. 训练加载器解码分段，帧转成 \([0, 1]\) 浮点。
2. `CanonicalTactileInputs` 的 `_parse_image` 转回 HWC uint8。
3. `ResizeImages(224, 224)` 即 `resize_with_pad`：224×128 不再缩放，上下补黑边到 224×224。
4. `Observation.from_dict` 映射到 \([-1, 1]\)。
5. 触觉在 `_preprocess_observation` 里先被取出，不做数据增强。
6. `_build_g` 里当前帧减第 0 帧，不做 ImageNet 归一化，送进 DINOv2。

差分里 1 个灰度是 \(2/255\)。补的黑边两帧都有，相减抵消。

## 训练时怎么按帧号取帧

加载器把仓库自带的解码函数换成了 `fast_video.decode`（`EpisodeSubset.__getitem__` 里调用 `install()`）。取一帧的流程：

1. 目标帧号 = `round(时间戳 × 30)`。
2. 用 `index.json` 里每段的起始帧号做二分，找到这一帧落在哪一段，换算成段内帧号。
3. 在这一段里 `seek` 到目标前 3 帧。seek 按 dts 定位，dts 比 pts 早一个 B 帧延迟，所以提前几帧，保证落到的 I 帧不会在目标之后。
4. 往后解码，按 `round(pts × 30)` 匹配，到目标帧就只把这一帧转成 RGB；同一段里的后一个目标如果在 30 帧内，接着往下解，不重新 seek。
5. 找不到或一上来就越过目标时，再往前退最多 4 个 GOP 重试；仍然失败就回退到仓库自带的解码函数。
6. 转成 \([0, 1]\) 浮点，形状 `(3, H, W)`。

B 帧乱序不会取错帧，因为按 pts 匹配，不按解码顺序数。

核对：取 `remove-oring-b` 左手左指前两段（18,000 帧）里 64 帧，包括 0、第 2 段前一帧、第 2 段首帧和随机帧，把 `fast_video.decode` 的结果和整段顺序解码的结果逐像素比，0 个不一致。

## 解码之后的左右翻转

有 4 个任务（`install-compression-spring-b`、`operate-tape-measure`、`press-rubber-plug`、`remove-oring-b`）的发布版触觉是镜像的。11 月 24 日 13:50（UTC）它们已按左右翻转重新编码并替换进 `dataset/`，所以磁盘上方向已经正常。但 Stage 1 和 Stage 2 的启动脚本仍对这 4 个任务传了 `HFLIP_TACTILE`，`EpisodeSubset` 在解码之后对触觉三帧再翻一次，结果是：

| 位置 | 这 4 个任务 | 其余 10 个任务 |
|---|---|---|
| 磁盘（`dataset/videos`） | 方向正常 | 方向正常 |
| 送进模型（解码 + `EpisodeSubset`） | 左右镜像 | 方向正常 |

实测见 [`TACTILE_MIRROR_AUDIT.md`](TACTILE_MIRROR_AUDIT.md) 开头的更正。Stage 1（至 step 36,000）和 Stage 2 用同一个函数、同一份任务名单，两阶段像素一致，所以 Stage 2 保持现状。部署时这 4 个任务的触觉要先左右翻转再送进模型，其余任务不翻。

翻转在解码和 `CanonicalTactileInputs` 之间发生，所以前面「进模型」一节的六步要在第 1 步和第 2 步之间加一步：对这 4 个任务的触觉三帧在宽度方向翻转。

## 自己核对

用 `/home/u/Projects/N0-VTLA/.venv/bin/python`（带 PyAV）。

取 x264 参数：

```bash
head -c 2000000 <分段>.mp4 | strings | grep -m1 "x264 - core"
```

数 I、P、B 帧并打出显示顺序：

```python
import av
c = av.open(seg)
names = {1: "I", 2: "P", 3: "B"}
seq = [names[int(f.pict_type)] for f in c.decode(video=0)]
print("".join(seq[:62]), {k: seq[:602].count(k) for k in "IPB"})
```

列出 I 帧位置（按显示帧号）：

```python
def keyframes(path, limit):
    c = av.open(path); s = c.streams.video[0]; out = []
    for p in c.demux(s):
        if p.pts is None:
            continue
        t = round(float(p.pts * s.time_base) * 30)
        if t >= limit:
            break
        if p.is_keyframe:
            out.append(t)
    return sorted(out)
```

对源视频和训练分段各调一次，就能看出源 I 帧都在训练视频里。
