#!/bin/bash
set -eux
source /root/autodl-tmp/envs/oft/bin/activate
python -m pip install wandb==0.16.6
python -m pip install protobuf==3.20.3 tensorflow-metadata==1.14.0
export FORKLIFT_DOCK_DATA=/root/autodl-tmp/forklift_insert_v1
export TFDS_DATA_DIR=/root/autodl-tmp/tensorflow_datasets
export TMPDIR=/root/autodl-tmp/tmp
export TFDS_OFFLINE=1
export NO_GCE_CHECK=true
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/hf
export TRANSFORMERS_CACHE=/root/autodl-tmp/hf
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/hf
export HF_HUB_DISABLE_XET=1
export WANDB_MODE=offline
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
mkdir -p "$TMPDIR" "$TFDS_DATA_DIR" /root/autodl-tmp/oft_runs /root/autodl-tmp/logs
# Drop the old dock_linear RLDS so 1.1.0 rebuilds cleanly.
rm -rf /root/autodl-tmp/tensorflow_datasets/forklift_dock
python /root/autodl-tmp/build_forklift_tfds.py
echo TFDS_BUILD_OK
cd /root/autodl-tmp/src/openvla-oft
torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py \
  --vla_path openvla/openvla-7b \
  --data_root_dir /root/autodl-tmp/tensorflow_datasets \
  --dataset_name forklift_dock \
  --run_root_dir /root/autodl-tmp/oft_runs \
  --use_l1_regression True \
  --num_images_in_input 1 \
  --use_proprio True \
  --batch_size 8 \
  --grad_accumulation_steps 2 \
  --learning_rate 5e-4 \
  --num_steps_before_decay 30000 \
  --max_steps 40000 \
  --save_freq 5000 \
  --use_val_set True --val_freq 2500 \
  --image_aug True \
  --shuffle_buffer_size 80000
echo TRAIN_OFT_DONE
