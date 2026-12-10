# Stage 2 训练记录：UMI 29 维动作后训练

记录时间：2026-12-10 22:00（北京时间）。这一轮还在跑，下面的 loss 是开头几百步，不是最终结果。

## 状态

| 项 | 值 |
| --- | --- |
| 实验名 | `stage2-umi-from-s1-36000-20261210-1352` |
| 启动 | 2026-12-10 21:52（北京时间），8×A800 |
| 配置 | `vtla_tactile_posttrain` |
| 起点 | Stage 1 `step_036000` 的触觉预测器，并进完整 `model.safetensors` |
| 步数 | 20,000（写文档时约 step 195 / 20000） |
| 全局 batch | 64（每卡 8） |
| 学习率 | 500 步线性 warmup 到 `2e-5`，再 cosine 到 `2e-6` |
| 写文档时 | step 195，loss **0.066**，lr `7.8e-6`（还在 warmup） |
| 速度 | 约 1.4 秒/step。按这个速度，大约 **12 月 11 日早上 6 点（北京时间）** 跑完 |
| 日志 | `/mnt/data/vtla-umi-29d-20261124/logs/stage2-umi-from-s1-36000-20261210-1352.log` |
| checkpoint | `/mnt/data/vtla-umi-29d-20261124/checkpoints/vtla_tactile_posttrain/stage2-umi-from-s1-36000-20261210-1352/` |
| 启动脚本 | `/mnt/data/vtla-umi-29d-20261124/launch_umi_stage2.sh` |

第一次启动（21:45，实验名带 `1345`）在建数据集时退出：`prompt_from_task` 被单元素的 `repo_ids` 当成多数据集，直接抛了 `NotImplementedError`。改完配置后于 21:52 重新拉起，就是现在这一轮。权重加载没有缺键。`embed_tokens.weight` 因为和 `lm_head` 绑在一起，在 safetensors 里多存了一份，加载时被记成 unexpected，数值与 `lm_head` 相同。

## 从哪一份 Stage 1 来

Stage 1 实验 `stage1-umi-huber-scratch-b384-20261209-1458` 在 step 36400 被停掉，最后一份完整存档是 **step 36000**（nce 3.679，acc 0.727）。重建头没有进策略模型。

| 文件 | 作用 |
| --- | --- |
| `.../saved/stage1-umi-huber-scratch-b384-20261209-1458-step036000/step_036000/` | 原始 `stage1_heads.safetensors` + `optim.pt` 的拷贝 |
| `.../checkpoints/stage2-init-from-s1-step036000/model.safetensors` | 9,307,167,884 字节，1075 个张量。预测器 32 个张量来自 step 36000，重建头 4 个张量未写入 |

导出脚本：`/mnt/data/vtla-stage1-taccap-20261124/scripts/export_stage1_for_stage2.py`。它从 `/mnt/data/n0-vtla-base/model.safetensors` 严格加载，再把 `predictor.*` 写进 `tactile_predictor.*`。

## 数据和损失

和 Stage 1 同一套 UMI 数据，但损失换成动作的 flow matching，不再算 InfoNCE 和粗重建。

| 项 | 值 |
| --- | --- |
| 数据 | `/mnt/data/vtla-umi-29d-20261124/dataset` |
| 子集 | `action_train_episodes.json`：11,807 个 episode，19,147,876 帧 |
| 触觉翻转 | 4 个任务、3,574 个 episode，加载时左右翻转，与 Stage 1 相同 |
| 归一化 | `assets/xtac_umi_g1_29d/norm_stats.json`（11,807 条，`relrot29`） |
| 动作 | `VTLA_ASSET_ID=xtac_umi_g1_29d` 时走相对旋转：左手、右手、头显相对当前状态；夹爪保持原值 |
| prompt | 每条 episode 自己的任务文本 |
| 触觉通路 | 预测器学习率是主学习率的 0.1（`VTLA_PREDICTOR_LR_SCALE`），不冻结。`predictor_loss_weight=0`，没有单独的预测器损失 |
| 注意力 | eager，`VTLA_PREFIX_CACHE=1` |
| worker | 每卡 14 个 |

焦点采样（`focus_frac=0.5`）只属于 Stage 1，这一轮不用。

## 为了能开这一轮改过的代码

仓库 `n0vtla/training/config.py`（未提交）：

- `vtla_tactile_posttrain` 打开 `prompt_from_task`。14 个任务不能共用一句 `"Perform the task."`。
- repack 保留 `prompt`。样本里没有 prompt 时 `OptionalRepack` 会丢掉这个键，单任务数据仍回退到 `VTLA_DEFAULT_PROMPT`。
- 单个数据集不再包成单元素的 `repo_ids`。否则加载器走多根目录分支，并拒绝 `prompt_from_task`。

机器上新增、不在 git 仓库里的脚本：

- `scripts/train_stage2_umi.py`：等同 `scripts/train_n0vtla.py`，另外套上 Stage 1 的 episode 子集和触觉翻转。
- `scripts/export_stage1_for_stage2.py`：把 Stage 1 预测器并进完整权重。
- `/mnt/data/vtla-umi-29d-20261124/launch_umi_stage2.sh`：8 卡启动。

归一化统计通过符号链接接到仓库要求的路径：

`/home/u/Projects/N0-VTLA/assets/vtla_tactile_posttrain/xtac_umi_g1_29d` → `/mnt/data/vtla-umi-29d-20261124/assets/xtac_umi_g1_29d`

## 开头的 loss

warmup 还没走完，loss 从 step 0 的 0.68 降到 step 195 附近的 0.05–0.16，单步跳动很大。8 卡利用率 100%，每卡显存约 36 GB。要等 warmup 结束（step 500）之后再看趋势。
