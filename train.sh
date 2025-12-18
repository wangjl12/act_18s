#!/bin/bash

# 训练（加载训练集）
python imitate_episodes.py \
--task_name custom_dexterous_hand \
--ckpt_dir ./custom_ckpt \
--policy_class ACT \
--kl_weight 10 \
--chunk_size 100 \
--hidden_dim 512 \
--batch_size 8 \
--dim_feedforward 3200 \
--num_epochs 2000 \
--lr 1e-5 \
--seed 0 \
--split train  # 新增：指定加载训练集