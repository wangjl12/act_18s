import os
import h5py
import random
import glob
import numpy as np

# 配置参数
hdf5_root = "/home/ubuntu/dataHDF5/flip_pillbox_1022/"  # 生成的60个HDF5文件所在目录
train_ratio = 0.9  # 9:1划分
random_seed = 42   # 固定随机种子，保证划分结果可复现

# 步骤1：遍历所有HDF5文件，获取时间步长和路径
episode_info = []  # 元素：(episode_idx, hdf5_path, timesteps)
hdf5_paths = sorted(glob.glob(os.path.join(hdf5_root, "episode_*.hdf5")))

for hdf5_path in hdf5_paths:
    # 提取episode索引（如episode_0.hdf5 → 0）
    episode_idx = int(os.path.basename(hdf5_path).split("_")[1].split(".")[0])
    
    # 读取HDF5文件，获取时间步长
    with h5py.File(hdf5_path, "r") as f:
        qpos = f["observations/qpos"][:]  # shape: (T, 9)
        timesteps = qpos.shape[0]  # 时间步长T
    
    episode_info.append((episode_idx, hdf5_path, timesteps))
    print(f"Episode {episode_idx}: 时间步长 = {timesteps}")

# 步骤2：统计所有episode的时间步长（可选）
all_timesteps = [info[2] for info in episode_info]
print(f"\n所有episode时间步长统计：")
print(f"平均步长：{np.mean(all_timesteps):.1f}")
print(f"最小步长：{np.min(all_timesteps)}")
print(f"最大步长：{np.max(all_timesteps)}")

# 步骤3：按9:1划分训练/测试集
random.seed(random_seed)
np.random.seed(random_seed)

# 打乱episode列表（先打乱再划分，避免顺序偏差）
random.shuffle(episode_info)

# 计算划分边界
total_episodes = len(episode_info)
train_size = int(total_episodes * train_ratio)
train_episodes = episode_info[:train_size]
test_episodes = episode_info[train_size:]

print(f"\n划分结果：")
print(f"总episode数：{total_episodes}")
print(f"训练集：{len(train_episodes)}个（{train_ratio*100}%）")
print(f"测试集：{len(test_episodes)}个（{(1-train_ratio)*100}%）")

# 步骤4：保存划分结果（方便后续训练加载）
# 保存训练/测试集的episode索引和路径
train_info = [(info[0], info[1]) for info in train_episodes]
test_info = [(info[0], info[1]) for info in test_episodes]

# 保存为txt文件（可选，方便查看）
with open(os.path.join(hdf5_root, "train_list.txt"), "w") as f:
    for idx, path in train_info:
        f.write(f"{idx}\t{path}\n")

with open(os.path.join(hdf5_root, "test_list.txt"), "w") as f:
    for idx, path in test_info:
        f.write(f"{idx}\t{path}\n")

print(f"\n划分列表已保存至：")
print(f"训练集列表：{os.path.join(hdf5_root, 'train_list.txt')}")
print(f"测试集列表：{os.path.join(hdf5_root, 'test_list.txt')}")

