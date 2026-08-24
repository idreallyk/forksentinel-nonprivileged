"""Forklift dock fine-tuning configs (ForkSentinel OpenVLA-OFT vs pi0.5 comparison).

Drop into ``<openpi>/src/openpi/training/misc/forklift_config.py`` (done by
apply_openpi_patches.py).  Imports are lazy so this module can be imported from
config.py while that module is still initializing (same pattern as
polaris_config / roboarena_config).

Configs:

* ``pi05_forklift_lora`` -- primary arm of the comparison. pi0.5 base, LoRA on
  both the PaliGemma backbone and the action expert, action_horizon=8 to match
  the OpenVLA-OFT chunk size, quantile normalization from the same train split.
* ``pi05_forklift_full`` -- optional full fine-tune arm (needs >70 GB VRAM).
"""


def get_forklift_configs():
    import openpi.models.pi0_config as pi0_config
    import openpi.policies.forklift_policy as forklift_policy
    import openpi.training.config as _config
    import openpi.training.optimizer as _optimizer
    import openpi.training.weight_loaders as weight_loaders
    import openpi.transforms as _transforms

    repo_id = "local/forklift_dock"

    repack = _transforms.Group(inputs=[
        _transforms.RepackTransform({
            "observation/image": "image",
            "observation/state": "state",
            "actions": "actions",
            "prompt": "prompt",
        })
    ])

    def data_transforms(model_config):
        return _transforms.Group(
            inputs=[forklift_policy.ForkliftInputs(model_type=model_config.model_type)],
            outputs=[forklift_policy.ForkliftOutputs()],
        )

    def make_data_config():
        return _config.SimpleDataConfig(
            repo_id=repo_id,
            data_transforms=data_transforms,
            base_config=_config.DataConfig(
                repack_transforms=repack,
                prompt_from_task=True,
            ),
        )

    lora_model = pi0_config.Pi0Config(
        pi05=True, action_horizon=8, discrete_state_input=False,
        paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    full_model = pi0_config.Pi0Config(
        pi05=True, action_horizon=8, discrete_state_input=False)

    return [
        _config.TrainConfig(
            name="pi05_forklift_lora",
            model=lora_model,
            data=make_data_config(),
            weight_loader=weight_loaders.CheckpointWeightLoader(
                "gs://openpi-assets/checkpoints/pi05_base/params"),
            freeze_filter=lora_model.get_freeze_filter(),
            ema_decay=None,
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1_000, peak_lr=2.5e-5,
                decay_steps=20_000, decay_lr=2.5e-6),
            num_train_steps=20_000,
            batch_size=32,
            save_interval=2_500,
            keep_period=2_500,
            log_interval=50,
            num_workers=4,
        ),
        _config.TrainConfig(
            name="pi05_forklift_full",
            model=full_model,
            data=make_data_config(),
            weight_loader=weight_loaders.CheckpointWeightLoader(
                "gs://openpi-assets/checkpoints/pi05_base/params"),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1_000, peak_lr=5e-5,
                decay_steps=1_000_000, decay_lr=5e-5),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            ema_decay=0.999,
            num_train_steps=20_000,
            batch_size=32,
            save_interval=2_500,
            keep_period=2_500,
            log_interval=50,
            num_workers=4,
        ),
    ]
