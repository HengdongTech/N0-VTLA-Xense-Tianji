# 将冻结的 Sparsh Teacher 接入 N0

使用配置 `vtla_sparsh_tactile_posttrain` 和训练入口 `scripts/train_n0vtla.py`。通用 N0 配置的默认编码器保持不变。

## 输入与模型

- 将 174 张量的 ViT-B/16 Teacher 放在仓库下的 `models/sparsh/best_teacher_backbone.safetensors`，或在导入配置前设置 `SPARSH_TEACHER_CKPT`。配置固定了本次 Teacher 的 SHA256，文件不进 Git。
- 每指取同一 episode 的无接触首帧、当前帧和约 100 ms 前的历史帧。输入为千觉原生 RGB（高 400、宽 700）。训练和在线推理都先在原始分辨率做差分。对当前帧和历史帧分别计算 `uint8(clip(int32(frame) - int32(bg) + 127, 0, 255))`。该公式对 8 位 RGB 与 Teacher 缓存的 `uint8(clip((frame-bg)/255+0.5,0,1)*255)` 等价。无变化值为 127。
- 横图顺时针旋转 90° 至高 700、宽 400，竖图保持方向。整幅图按 0.64 等比缩放，使用 `cv2.resize(diff, (256, 448), interpolation=cv2.INTER_LINEAR)`。OpenCV 接收宽、高，缩放前后均为 uint8。随后除以 255，按当前、历史的 RGB 顺序拼成 float32，模型输入为 `[B,6,448,256]`。无中心裁切、补边或 224 中转。有效帧的长短边比必须为 7:4，其他比例报错。RGB 相机仍单独走 224×224。
- 以原生帧为数据源。旧 320×240 六通道缓存必须重新生成。ViT 保留预训练位置编码基准网格 20×15，前向时插值到 28×16。每指 448 个 patch，池化后接口不变。优先在 CPU 数据侧预计算 `.sparsh6`，直接传入 GPU 原始帧会因 OpenCV 处理发生主机往返。
- 本地 LeRobot 按同一 episode 的 Parquet 时间戳查找最接近当前时刻前 100 ms 的帧，等距取较早帧。原始样本的 `tactile_prev_dt_s` 记录实际时间差，默认容差 40 ms。外部 LeRobot 后端自行采样，不保证同样的时间检查。
- 历史查询越过 episode 起点时取首帧。整个视角缺失或基线无效时屏蔽该视角。有效视角中途丢失历史帧会报错。若显式打开 `allow_missing_prev_fallback`，则复制当前帧，并在策略的 `_last_prev_fallback_count` 记录回退行数。
- 每个视角由 1 个 register 和 4×3 个平均池化 token 构成。LayerNorm 和 Linear 将 768 维映射到 2048 维，按传感器 ID 加入视角嵌入。四个槽位共 52 个 token，缺失槽位由 mask 排除。Arch-C 只把触觉用于 K/V，视觉语言上下文经 detach 后调制查询。5 个 latent 经过 z_proj 和零初始化的标量门进入专家，输出 50×32 的动作块。

## 任务文本和动作监督

- 优先使用非空 `prompt`，其次使用本地数据集按 `task_index` 解析的 `task`，都没有时才使用 `VTLA_DEFAULT_PROMPT`。
- 训练样本必须提供 `action_mask[D]` 和 `action_is_pad[H]`。二者组合成 `action_loss_mask[H,D]`，只保留非补帧的有效维度。全空样本报错。加噪前将无效动作目标清零，在每个样本内对有效位置的均方误差取平均，再做样本筛选和批次平均。每个保留的样本权重相同。推理不需要提供动作标签。

## 本机功能检查

用 Python 3.11 和项目指定的 Transformers 4.53.2 补丁。以下命令从仓库根目录运行。

```bash
python -m scripts.check_sparsh_policy
python scripts/verify_sparsh_tactile_encoder.py
python -m scripts.check_sparsh_data
```

第一条使用真实 Teacher 和缩小的 SigLIP、Gemma、动作专家。输入为合成帧及固定文本 ID，离线走请求转换、数据变换、两次反向、一次临时参数更新、采样和权重重载。第二条覆盖 2048 维触觉投影及合成 N0 权重迁移。第三条使用 PyArrow 和项目数据加载环境，写入临时 Parquet 和缓存帧，检查两种加载路径、时间抖动、任务文本和动作掩码。均不启动训练作业或连接机器人。

## 权重与阶段

- Phase A 使用 `SPARSH_PHASE=phase_a` 和指向原始 N0 目录的 `VTLA_PRETRAINED_CHECKPOINT`。只迁移主体权重，保留 Teacher，重新初始化融合分支。冻结 VLM。默认前 500 步只更新融合分支，动作专家参与反向传播，梯度在裁剪前清空，AdamW 不更新专家参数和动量。第 500 步起开放专家更新，VL dropout 从 0 线性升到第 2000 步的 0.15。分别用 `SPARSH_ALIGNMENT_STEPS` 和 `SPARSH_PHASE_A_STEPS` 控制两个边界，训练步从 0 计数。设 `SPARSH_EXPERT_LR=0` 可持续冻结专家。
- 训练日志按记录间隔给出门值与梯度、触觉投影、Predictor 和 z_proj 各自的梯度范数、门控前后 z 的 RMS 和当前批次的历史回退数。门值为零时额外的注意力位置仍存在。π0.5 的 VL dropout 会同时屏蔽动作后缀对状态、语言和图像前缀的直接注意力。
- Phase B 使用新的实验目录，设置 `SPARSH_PHASE=phase_b`，将 `VTLA_PRETRAINED_CHECKPOINT` 指向 Phase A 的具体步数目录。载入模型权重，解冻 VLM，重建优化器与学习率日程。VL dropout 直接使用 0.15。
- 同阶段中断续训才用 `--resume`。恢复及推理需要配套的 `sparsh_metadata.json`，并校验 Teacher、视角顺序、池化、时间窗、输入尺寸和差分配方。新格式为 schema 2，旧的 320×240 策略不能直接续训或推理。原始 Teacher 与 N0 基座仍可用于初始化。部署还需对应的资产归一化统计。
- 数据目录使用 `VTLA_DATASET_PATH`，统计资产使用 `VTLA_ASSET_ID`。在训练环境使用 `CONFIG_NAME=vtla_sparsh_tactile_posttrain CHECK_ONLY=1 bash train.sh` 检查依赖与路径。该命令不执行训练。

## 离线请求契约

每个 episode 先发 `reset`。第一个有效的 `observe_tactile` 或首个 `predict` 必须在无接触时**一次传齐本轮所用传感器**，无接触由采集端保证。首个 `predict` 即使没有触觉也会锁定本轮基线。迟到视角持续屏蔽，在 `tactile_ring_telemetry.uncalibrated_views` 列出，须在无接触状态下重新 `reset` 才能加入。使用 `observation/left_wrist_left_tactile` 等明确的传感器 ID，传入原始 RGB 和以秒为单位、使用同一时间基准的 `capture_timestamp`。动作执行期间可发 `cmd=observe_tactile` 更新历史，`predict` 需要同时传入当前相机、触觉和状态。目标历史误差上限为 40 ms。不可用客户端或服务端的 224×224 预压缩。两指简写仅指左腕，右腕必须写明传感器 ID。每次 `predict` 计算一次 z，期间的 `observe_tactile` 只更新历史，不改变已下发的动作。
