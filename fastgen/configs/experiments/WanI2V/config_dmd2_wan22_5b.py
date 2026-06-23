# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from fastgen.configs.discriminator import Discriminator_Wan22_5B_Config
import fastgen.configs.methods.config_dmd2 as config_dmd2_default
from fastgen.configs.data import VideoLoaderConfig
from fastgen.configs.net import Wan22_I2V_5B_Config

""" Configs for the DMD2 model on Wan-2.2-5B model. """


def create_config():
    config = config_dmd2_default.create_config()
    config.model.fsdp_meta_init = True  # 大模型加载优化: rank 0 正常加载权重，其它 rank 用 meta tensor 初始化，之后由 FSDP 同步，避免每个 rank 都读权重。

    config.trainer.max_iter = 5000
    config.trainer.logging_iter = 100   # log保存在哪里?
    config.trainer.save_ckpt_iter = 500

    config.model.net_optimizer.lr = 1e-5
    config.model.discriminator_optimizer.lr = 1e-5
    config.model.fake_score_optimizer.lr = 1e-5

    config.model.precision = "bfloat16"
    # VAE compress ratio: (1+T/4) * H / 16 * W / 16
    config.model.input_shape = [48, 21, 44, 80] # 704x1280@81
    config.model.discriminator = Discriminator_Wan22_5B_Config
    config.model.discriminator.disc_type = "multiscale_down_mlp_large"  # 把默认轻量 dit_simple_conv3d 改成大容量 multiscale head。它使用 scales [1,2,4,8,16]、不降 channel、MLP hidden 1024，代码注释估计约 50M 参数。优点是判别力更强，代价是显存和计算更高。
    config.model.discriminator.feature_indices = [15, 22, 29]   # 从 Wan transformer 的第 15、22、29 个 block 抽中间特征做判别
    config.model.gan_loss_weight_gen = 0.03 # student loss 中 GAN generator loss 的权重
    config.model.gan_use_same_t_noise = True    # 判别器训练时 real 和 fake 使用同一组 t 与 eps 扰动。这样 real/fake 判别更聚焦在内容分布差异，而不是噪声时间步差异
    config.model.fake_score_pred_type = "x0"    # fake score model 预测 x0，并和student的clean latent做对比，计算 MSE loss
    config.model.student_sample_type = "ode"
    config.model.guidance_scale = 5.0   # CFG
    config.model.net = Wan22_I2V_5B_Config  # I2V 条件不是拼 mask，而是直接把 latent 第 0 帧替换成首帧条件，并对第 0 帧 timestep 做 mask。

    config.model.sample_t_cfg.time_dist_type = "shifted"
    config.model.sample_t_cfg.min_t = 0.001 # t=0 是数据，t≈1 是纯噪声。这里避开精确 0 和 1，减少数值问题
    config.model.sample_t_cfg.max_t = 0.999

    # setting for 2-step training
    config.model.student_sample_steps = 2
    config.model.sample_t_cfg.t_list = [0.999, 0.833, 0.0]

    config.dataloader_train = VideoLoaderConfig # 使用raw video loader, 不是事先提取latent的方式
    config.dataloader_train.batch_size = 2  # 每卡 dataloader batch size 为 2

    # 720p(1280x704) resolution / 480p (832x480) resolution
    config.dataloader_train.img_size = (config.model.input_shape[-1] * 16, config.model.input_shape[-2] * 16)
    config.dataloader_train.sequence_length = (config.model.input_shape[1] - 1) * 4 + 1

    config.log_config.group = "wan22_5b_i2v_dmd2"
    config.log_config.name = "diffusers_720p_2steps_1e-5lr"
    config.log_config.wandb_mode = "offline"  # 先离线记录 wandb
    return config
