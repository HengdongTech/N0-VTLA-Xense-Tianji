# 将冻结的 Sparsh Teacher 接入 N0

使用配置 `vtla_sparsh_tactile_posttrain` 和训练入口 `scripts/train_n0vtla.py`。通用 N0 配置的默认编码器保持不变。

## 输入与模型

- 将 174 张量的 ViT-B/16 Teacher 放在仓库下的 `models/sparsh/best_teacher_backbone.safetensors`，或在导入配置前设置 `SPARSH_TEACHER_CKPT`。配置固定了本次 Teacher 的 SHA256，文件不进 Git。
- 使用原始尺寸的 Xense RGB 帧。对每个传感器取同一 episode 的无接触初始帧、当前帧、约 100 ms 前的帧。先相对初始帧计算两组背景差分，再旋转、中心裁切和缩放，按照当前、历史顺序拼成 float32 的 320×240×6。RGB 相机单独走 224×224。
- 历史查询越过 episode 起点时取首帧。整个视角缺失或基线无效时屏蔽该视角。有效视角中途丢失历史帧会报错。若显式打开 `allow_missing_prev_fallback`，则复制当前帧，并在策略的 `_last_prev_fallback_count` 记录回退行数。
- 每个视角由 1 个 register 和 4×3 个平均池化 token 构成。LayerNorm 和 Linear 将 768 维映射到 2048 维，按传感器 ID 加入视角嵌入。四个槽位共 52 个 token，缺失槽位由 mask 排除。Arch-C 只把触觉用于 K/V，视觉语言上下文经 detach 后调制查询。5 个 latent 经过 z_proj 和零初始化的标量门进入专家，输出 50×32 的动作块。

## 本机功能检查

用 Python 3.11 和项目指定的 Transformers 4.53.2 补丁。以下命令从仓库根目录运行。

```bash
python -m scripts.check_sparsh_policy
python scripts/verify_sparsh_tactile_encoder.py
```

第一条使用真实 Teacher 和缩小的 SigLIP、Gemma、动作专家。输入为合成帧及固定文本 ID，离线走请求转换、数据变换、两次反向、一次临时参数更新、采样和权重重载。第二条覆盖 2048 维触觉投影及合成 N0 权重迁移。均不启动训练作业或连接机器人。

## 权重与阶段

- Phase A 使用 `SPARSH_PHASE=phase_a` 和指向原始 N0 目录的 `VTLA_PRETRAINED_CHECKPOINT`。只迁移主体权重，保留 Teacher，重新初始化融合分支。冻结 VLM，默认更新动作专家和融合分支。
- Phase B 使用新的实验目录，设置 `SPARSH_PHASE=phase_b`，将 `VTLA_PRETRAINED_CHECKPOINT` 指向 Phase A 的具体步数目录。载入模型权重，解冻 VLM，重建优化器与学习率日程。
- 同阶段中断续训才用 `--resume`。恢复及推理需要配套的 `sparsh_metadata.json`，并校验 Teacher、视角顺序、池化及时间窗。部署还需对应的资产归一化统计。
- 数据目录使用 `VTLA_DATASET_PATH`，统计资产使用 `VTLA_ASSET_ID`。在训练环境使用 `CONFIG_NAME=vtla_sparsh_tactile_posttrain CHECK_ONLY=1 bash train.sh` 检查依赖与路径。该命令不执行训练。

## 离线请求契约

每个 episode 先发 `reset`。首帧必须处于无接触状态。使用 `observation/left_wrist_left_tactile` 等明确的传感器 ID，传入原始 RGB 和以秒为单位、使用同一时间基准的 `capture_timestamp`。动作执行期间可发 `cmd=observe_tactile` 更新历史，`predict` 需要同时传入当前相机、触觉和状态。目标历史误差上限为 40 ms。不可用客户端或服务端的 224×224 预压缩。两指简写仅指左腕，右腕必须写明传感器 ID。
