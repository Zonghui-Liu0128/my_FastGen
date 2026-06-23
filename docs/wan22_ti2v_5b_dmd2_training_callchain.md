# Wan2.2-TI2V-5B DMD2 训练调用链速读

配套图：`docs/wan22_ti2v_5b_dmd2_training.excalidraw`

## 一句话总结DMD2

- 当前 DMD2 训练不是让 student 逐步复刻 teacher 的采样轨迹，而是让 student 的生成分布对齐 teacher/真实数据分布：teacher 给质量方向，fake_score 跟踪 student 当前生成分布，discriminator 用真实视频特征做裁判，最终把 Wan2.2-TI2V-5B 压成 2-step 快速生成器。

- 参考：DMD2 论文 “Improved Distribution Matching Distillation for Fast Image Synthesis” <https://arxiv.org/abs/2405.14867>。

## DMD2实现介绍

### 0. 训练启动入口

I2V 配置：

```bash
torchrun --nproc_per_node=<N> train.py \
  --config=fastgen/configs/experiments/WanI2V/config_dmd2_wan22_5b.py \
  - trainer.fsdp=True log_config.name=<run_name>
```

T2V 同底座配置：

```bash
torchrun --nproc_per_node=<N> train.py \
  --config=fastgen/configs/experiments/WanT2V/config_dmd2_wan22_5b.py \
  - trainer.fsdp=True log_config.name=<run_name>
```

### 1. 主调用链

1. `train.py` 解析配置，实例化 `config.model_class`，然后调用 `Trainer.run(model)`。
2. `setup()` 载入 Python config、应用命令行覆盖、初始化 DDP/FSDP、设置输出目录。
3. `Trainer.run()` 初始化 callback/checkpointer/model/optimizer/dataloader，进入 iteration loop。
4. 每个 iteration：`data = next(loader)` -> `preprocess_data()` -> `train_step()`。
5. `train_step()` 在 autocast 下调用 `model_ddp.single_train_step(data, iteration)`，再对 `loss_map["total_loss"]` backward。
6. `DMD2Model.single_train_step()` 根据 `iteration % student_update_freq` 选择更新 student，或更新 fake_score/discriminator。

### 2. Wan2.2 5B 配置重点

- 模型底座：`Wan-AI/Wan2.2-TI2V-5B-Diffusers`，在代码里分别封装为 `Wan22_I2V_5B_Config` 和 `Wan22_T2V_5B_Config`。
  - TODO: 确定当前框架是否支持`Wan-AI/Wan2.2-TI2V-5B`模型, 二者有什么区别, 可以混用吗?

- DMD2 I2V 配置继承 `config_dmd2.create_config()`，再覆盖 Wan2.2 5B 参数。
- latent shape：`[B, C, T, H, W]=[1, 48, 21, 44, 80]`, 对应pixel shape: `[1, 3, 81, 704, 1280]`
- 2-step student：`student_sample_steps=2`，`t_list=[0.999, 0.833, 0.0]`，`student_sample_type="ode"`。
  - TODO: 如何修改训练的推理步数, 例如4-step/3-step/2-step? 
  - TODO: `student_sample_type="ode"`是什么意思? 还有其它type吗? 在哪里设置?

- DMD2/GAN：`gan_loss_weight_gen=0.03`，`fake_score_pred_type="x0"`，`guidance_scale=5.0`。
  - TODO: DMD和DMD2的区别是什么, 结合当前代码仓实现和DMD、DMD2的论文解释

- discriminator：`Discriminator_Wan22_5B_Config`，实验配置取 teacher 第 `[15, 22, 29]` 层 feature，并用 `multiscale_down_mlp_large`。
  - TODO: 这是什么意思? 不懂discriminator设置及其含义/motivation


#### 2.1 支持的config及其含义

FastGen 里“config”不是单一文件，而是分层叠加：先由 `--config` 指向一个实验入口文件，再继承方法级默认配置，最后可用命令行 `- key=value` 覆盖任意字段。

| config 层级 | 典型位置/字段 | 作用 | Wan2.2-TI2V-5B DMD2 中的含义 |
|---|---|---|---|
| 实验入口 config | `fastgen/configs/experiments/WanI2V/config_dmd2_wan22_5b.py` | I2V 训练的推荐入口；把通用 DMD2 方法绑定到 Wan2.2 5B I2V wrapper、视频 dataloader 和 Wan 判别器 | 用原始视频和 prompt 训练；`preprocess_data()` 在线编码视频 latent、文本 embedding、首帧条件 |
| 实验入口 config | `fastgen/configs/experiments/WanT2V/config_dmd2_wan22_5b.py` | T2V 训练入口；同一 Wan2.2-TI2V-5B 底座，但 wrapper 是 `Wan` 而不是 `WanI2V` | 只使用文本条件，不注入首帧条件；batch size 和 log group 与 I2V 配置不同 |
| 方法级 DMD2 config | `fastgen/configs/methods/config_dmd2.py` | 定义 DMD2 的默认 schema 和默认训练方法 | `model_class=DMD2Model`；新增 `fake_score_optimizer/scheduler`、`discriminator_optimizer/scheduler`、`student_update_freq`、`gan_loss_weight_gen`、`fake_score_pred_type`、R1 正则等 |
| 通用 BaseConfig | `fastgen/configs/config.py` | 所有训练共享的配置容器 | 包含 `log_config`、`trainer`、`model`、`dataloader_train`、`dataloader_val`、`eval`；`train.py` 和 `Trainer` 主要消费这些字段 |
| 模型/网络 config | `config.model.net = Wan22_I2V_5B_Config` 或 `Wan22_T2V_5B_Config` | 决定 student/teacher/fake_score 使用哪个 backbone wrapper | 两者都指向 `Wan-AI/Wan2.2-TI2V-5B-Diffusers`；I2V wrapper 会额外处理 `first_frame_cond` |
| teacher config | `config.model.teacher` | 可选；当 teacher 架构不同于 student 时使用 | Wan2.2 DMD2 默认不设置，因此 teacher 与 student 使用同一个 `config.model.net` |
| DMD2 训练目标 config | `config.model.student_update_freq`、`gan_loss_weight_gen`、`gan_use_same_t_noise`、`fake_score_pred_type`、`gan_r1_reg_weight` | 控制 DMD2 两类 update、GAN 强度、fake score DSM 空间和判别器正则 | 默认每 5 次 iteration 更新一次 student；Wan2.2 覆盖 `gan_loss_weight_gen=0.03`、`fake_score_pred_type="x0"`、`gan_use_same_t_noise=True` |
| student 采样 config | `config.model.student_sample_steps`、`student_sample_type`、`sample_t_cfg.t_list` | 控制 distilled student 的训练/可视化采样步数和每步时间点 | Wan2.2 当前配置为 2-step：`student_sample_steps=2`，`student_sample_type="ode"`，`t_list=[0.999, 0.833, 0.0]` |
| timestep 采样 config | `config.model.sample_t_cfg.time_dist_type/min_t/max_t/shift` | 控制 DMD2 损失里对 `t` 的采样分布 | Wan2.2 使用 `time_dist_type="shifted"`，并把训练噪声时间限制到 `[0.001, 0.999]` |
| discriminator config | `config.model.discriminator = Discriminator_Wan22_5B_Config`，以及 `disc_type/feature_indices` | 决定 GAN 分支如何从 teacher 中间 features 判断 real/fake | Wan2.2 使用 30-layer video DiT 判别器配置，实验覆盖为 `feature_indices=[15,22,29]`、`disc_type="multiscale_down_mlp_large"` |
| optimizer/scheduler config | `net_optimizer`、`fake_score_optimizer`、`discriminator_optimizer` 及对应 scheduler | 控制三类可训练模块的优化器与学习率 | Wan2.2 三个 optimizer 的 LR 都设为 `1e-5`；student update 只 step `net_optimizer`，其他 iteration step `fake_score_optimizer` 和 `discriminator_optimizer` |
| dataloader config | `config.dataloader_train = VideoLoaderConfig` | 决定 batch 中有哪些 key、是否读原始视频还是 latent | Wan2.2 DMD2 用原始视频：`key_map={"real":"mp4","condition":"txt"}`，`neg_condition` 由 preset 提供 |
| trainer/runtime config | `config.trainer.max_iter/logging_iter/save_ckpt_iter/ddp/fsdp/grad_accum_rounds/checkpointer` | 控制训练循环、分布式、日志、保存、恢复 | Wan2.2 I2V 覆盖 `max_iter=5000`、`logging_iter=100`、`save_ckpt_iter=500`；大模型通常命令行加 `trainer.fsdp=True` |
| log config | `config.log_config.group/name/project` | 控制输出目录和 W&B 分组 | 输出会落到 `$FASTGEN_OUTPUT_ROOT/{project}/{group}/{name}/`，Wan2.2 I2V group 是 `wan22_5b_i2v_dmd2` |
| 命令行覆盖 config | `python train.py --config=... - key=value nested.key=value` | 不改 Python 文件，临时覆盖任意 config 字段 | 常用于覆盖 `trainer.fsdp=True`、`log_config.name=...`、`dataloader_train.datatags=...`、步数/LR/batch 等 |

### 3. 模块职责

- `student / net`：真正要训练出来的快速生成器。Wan2.2 5B 配置里是 2-step generator。
- `teacher`：冻结的 Wan2.2 teacher，提供 x0/score 方向和中间 features。
- `fake_score`：可训练的 fake distribution critic，初始化自 teacher，通过 DSM 跟踪 student 生成分布。
- `discriminator`：在 teacher features 上做 real/fake 判别，引入真实数据监督。
- `VideoWDSLoader + preprocess_data()`：把 mp4/prompt 转成 latent/text embedding；I2V 额外生成 `first_frame_cond`。

## 两类 iteration

`iteration % student_update_freq == 0` 时更新 student，默认 `student_update_freq=5`，所以大约 1/5 iteration 更新 student。

student update：

1. student 从 `input_student/t_student` 生成 `gen_data`。
2. 对 `gen_data` 加噪得到 `perturbed_data`。
3. frozen `fake_score` 预测 `fake_score_x0`，frozen `teacher` 预测 `teacher_x0`，可叠加 CFG。
4. `variational_score_distillation_loss()` 用 `fake_score_x0 - teacher_x0` 构造伪目标。
5. 如果启用 GAN，再加 `gan_loss_weight_gen * gan_loss_gen`。
6. 只 step `net_optimizer`。

其他 iteration 更新 fake_score/discriminator：

1. student 在 `no_grad()` 下生成 `gen_data`。
2. 对 fake 数据加噪得到 `x_t_sg`。
3. `fake_score` 用 DSM 拟合 fake 数据分布。
4. teacher 分别从 fake/real noised latent 提取 features。
5. discriminator 学会区分 real features 和 fake features。
6. step `fake_score_optimizer` 和 `discriminator_optimizer`。

## 关键源码索引

- 训练入口：`train.py:23`
- Wan2.2 I2V DMD2 配置：`fastgen/configs/experiments/WanI2V/config_dmd2_wan22_5b.py:12`
- Wan2.2 TI2V 底座模型 ID：`fastgen/configs/net.py:161`、`fastgen/configs/net.py:191`
- Trainer iteration loop：`fastgen/trainer.py:180`
- `Trainer.train_step()`：`fastgen/trainer.py:285`
- `Trainer.preprocess_data()`：`fastgen/trainer.py:375`
- DMD2 模块初始化：`fastgen/methods/distribution_matching/dmd2.py:40`
- DMD2 分支入口：`fastgen/methods/distribution_matching/dmd2.py:423`
- student update：`fastgen/methods/distribution_matching/dmd2.py:190`
- fake_score/discriminator update：`fastgen/methods/distribution_matching/dmd2.py:341`
- VSD loss：`fastgen/methods/common_loss.py:63`
- Wan2.2 I2V 首帧条件注入：`fastgen/networks/WanI2V/network.py:276`

## 讲给领导的顺序

1. 先讲目标：把大 teacher 的很多步采样压缩成 2-step student，降低推理成本。
2. 再讲四个角色：student 是被训练对象；teacher 是质量老师；fake_score 是学生分布跟踪器；discriminator 是真实数据裁判。
3. 然后讲训练节奏：大多数 step 先训练 fake_score/discriminator 跟上 student，少数 step 才更新 student。
4. 最后讲为什么有效：DMD2 做分布对齐，不绑死 teacher 的逐步轨迹；GAN 引入真实数据，能修正 teacher score 的近似误差。
