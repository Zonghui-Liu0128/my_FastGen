from copy import deepcopy

from fastgen.configs.data import VideoLatentLoaderConfig
from fastgen.configs.experiments.WanI2V.config_dmd2_wan22_5b import create_config as create_base_config


LATENT_DIR = "/root/autodl-tmp/fastgen_data/vipe_short_latents"
MODEL_DIR = "/root/autodl-tmp/fastgen_models/Wan2.2-TI2V-5B-Diffusers"


def create_config():
    config = create_base_config()

    config.model.net.model_id_or_local_path = MODEL_DIR
    config.model.enable_preprocessors = False

    config.dataloader_train = deepcopy(VideoLatentLoaderConfig)
    config.dataloader_train.datatags = [f"WDS:{LATENT_DIR}"]
    config.dataloader_train.batch_size = 1
    config.dataloader_train.num_workers = 1
    config.dataloader_train.key_map = {
        "real": "latent.pth",
        "condition": "txt_emb.pth",
        "first_frame_cond": "first_frame_cond.pth",
    }
    config.dataloader_train.files_map = {
        "neg_condition": f"{LATENT_DIR}/neg_prompt_emb.npy",
    }

    # The Trainer loop runs range(1, max_iter), so max_iter=6 gives five
    # actual train steps and reaches the first student update at iteration 5.
    config.trainer.max_iter = 6
    config.trainer.logging_iter = 1
    config.trainer.save_ckpt_iter = 10_000_000
    config.trainer.validation_iter = 1_000_000
    config.trainer.resume = False
    config.trainer.ddp = False
    config.trainer.fsdp = True
    config.trainer.checkpointer.save_optimizer = False
    config.trainer.callbacks.pop("wandb", None)

    config.log_config.group = "autodl_smoke"
    config.log_config.name = "wan22_i2v_dmd2_latent_000000"
    config.log_config.wandb_mode = "disabled"
    return config
