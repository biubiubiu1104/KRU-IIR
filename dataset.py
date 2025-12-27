from torch.utils import data
import numpy as np
import torch
import os

from utils import data_augmentation
from tree_util import tree_build, tree_label
from lnn_tree_generator import LNNTreeGenerator


class Dataset_processing(data.Dataset):
    def __init__(self, data_path, dataset_name, is_test, end_centered=True,
                 data_flip=True, data_scaling=None, obs_len=8, pred_len=12,
                 split_interval=4, degree=3, thea=6, use_lnn_tree=False, device='cpu'):

        suffix = "test" if is_test else "train"
        file_path = os.path.join(data_path, dataset_name, suffix)

        all_trajs = []

        for filename in os.listdir(file_path):
            full_data_path = os.path.join(file_path, filename)

            trajs = {}
            with open(full_data_path, 'r') as f:
                for line in f:
                    line_data = line.strip().split()

                    if len(line_data) > 4:
                        label = line_data[4]
                        if label != 'Pedestrian':
                            continue

                    # 正常的坐标读取逻辑
                    try:
                        # time, id, x, y
                        time, ped_id, x, y = map(float, line_data[:4])
                    except ValueError:
                        continue

                    if ped_id not in trajs:
                        trajs[ped_id] = []
                    trajs[ped_id].append([time, x, y])

            for traj in trajs.values():
                traj = sorted(traj, key=lambda x: x[0])
                if len(traj) >= obs_len + pred_len:
                    traj_xy = np.array([[x, y] for _, x, y in traj[:obs_len + pred_len]])
                    all_trajs.append(traj_xy)

        if len(all_trajs) == 0:
            raise ValueError(f"No valid trajectories found in {file_path}")

        all_trajs = np.stack(all_trajs, axis=0)  # [N, T, 2]
        print(f"[Dataset] Loaded {all_trajs.shape[0]} trajectories from {file_path}")

        coords = all_trajs.reshape(-1, 2)
        coords = coords[np.isfinite(coords).all(axis=1)]
        if len(coords) == 0:
            self.dataset_std = np.array([1.0, 1.0], dtype=np.float32)
        else:
            self.dataset_std = coords.std(axis=0).astype(np.float32) + 1e-6

        # if dataset_name == 'hotel':
        #     self.dataset_std = np.array([1.0, 1.0], dtype=np.float32)

        # Apply obs_end centering + dataset scaling to all_trajs
        centered_all = []
        for seq in all_trajs:
            origin = seq[obs_len - 1].copy()
            centered = (seq - origin) / self.dataset_std[None, :]
            centered_all.append(centered)
        centered_all = np.stack(centered_all, axis=0)  # [N, T, 2]

        # trajs_new = data_augmentation(all_trajs, end_centered, data_flip, data_scaling, standardize=True)
        trajs_new = data_augmentation(centered_all,
                                      end_centered=False,
                                      is_flip=data_flip,
                                      data_scaling=data_scaling,
                                      standardize=False,
                                      dataset_name=dataset_name)
        self.trajectory_batches = torch.tensor(trajs_new, dtype=torch.float32)  # [N, T, 2]

        if use_lnn_tree:
            print("[Dataset] Using LNN to generate trajectory tree...")
            # Build tree from original absolute obs_traj but then center+scale to same referential
            obs_traj_abs = all_trajs[:, :obs_len, :]  # absolute coords
            generator = LNNTreeGenerator(
                obs_len=obs_len,
                pred_len=pred_len,
                device=device,
                degree=degree,  # 传入 tree_degree (4)
                split_interval=split_interval  # 传入 split_temporal_interval (4)
            )
            with torch.no_grad():
                traj_tree_abs = generator(torch.from_numpy(obs_traj_abs).float().to(device)).cpu().numpy()
            print("轨迹树的shape为", traj_tree_abs.shape)
            # center+scale tree by each sample's obs_end and dataset_std
            tree_centered = []
            for i in range(traj_tree_abs.shape[0]):
                origin = all_trajs[i, obs_len - 1]  # absolute origin
                tree_c = (traj_tree_abs[i] - origin[None, None, :]) / self.dataset_std[None, None, :]
                tree_centered.append(tree_c)
            tree_centered = np.stack(tree_centered, axis=0)  # [N, num_paths, pred_len, 2]
        else:
            raise NotImplementedError("Only LNN tree currently supported.")

        self.traj_tree_batches = torch.tensor(tree_centered, dtype=torch.float32)

        if not is_test:
            closest_branch_index_batches, coarse_gt_list = tree_label(
                self.traj_tree_batches.clone(), trajs_new.copy()
            )
            self.closest_branch_index_batches = torch.tensor(closest_branch_index_batches, dtype=torch.long)
            self.coarse_gt_batches = torch.tensor(np.array(coarse_gt_list), dtype=torch.float32)

        self.is_test = is_test
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.use_lnn_tree = use_lnn_tree

    def __len__(self):
        return self.trajectory_batches.shape[0]

    def __getitem__(self, index):
        traj = self.trajectory_batches[index]  # [T, 2]
        tree = self.traj_tree_batches[index]  # [D^K, pred+1, 2]

        if not self.is_test:
            coarse_gt = self.coarse_gt_batches[index]  # [pred+1, 2]
            label = self.closest_branch_index_batches[index]
            return traj, tree, coarse_gt.reshape(-1), label
        else:
            return traj, tree
