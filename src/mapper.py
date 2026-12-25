import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
from typing import Optional, Tuple, Union

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from munch import munchify
from colorama import Fore, Style
from torch.multiprocessing import Lock
from scipy.ndimage import binary_erosion
from multiprocessing.connection import Connection
import torch.multiprocessing as mp

from thirdparty.gaussian_splatting.utils.image_utils import psnr
from thirdparty.gaussian_splatting.utils.system_utils import mkdir_p
from thirdparty.gaussian_splatting.gaussian_renderer import render
from thirdparty.gaussian_splatting.utils.general_utils import (
    rotation_matrix_to_quaternion,
    quaternion_multiply,
)
from thirdparty.gaussian_splatting.scene.gaussian_model import GaussianModel
from thirdparty.gaussian_splatting.utils.graphics_utils import (
    getProjectionMatrix2,
    getWorld2View2,
)
from src.depth_video import DepthVideo
from src.octree_map import OctreeFeatureMap
from src.octree_renderer import render_octree
from src.utils.datasets import get_dataset, load_metric_depth, load_img_feature
from src.utils.common import as_intrinsics_matrix, setup_seed
from src.utils.Printer import Printer, FontColor
from src.utils.pose_utils import update_pose
from src.utils.slam_utils import (
    get_loss_mapping,
    get_loss_mapping_uncertainty,
    get_loss_octree_mapping,
    get_loss_tracking,
)
from src.utils.camera_utils import Camera
from src.utils.dyn_uncertainty import mapping_utils as map_utils
from src.utils.dyn_uncertainty.median_filter import MedianPool2d
from src.utils.plot_utils import create_gif_from_directory
from src.gui import gui_utils

class Mapper(object):
    """
    Mapper thread.

    """

    def __init__(
        self, slam, pipe: Connection, uncer_network: Optional[nn.Module] = None, 
        q_main2vis: Optional[mp.Queue] = None, q_vis2main: Optional[mp.Queue] = None
    ):
        # setup seed
        setup_seed(slam.cfg["setup_seed"])

        self.config = slam.cfg
        # Inject tracking's use_metric_depth into mapping config for slam_utils to read
        self.config["mapping"]["use_metric_depth"] = self.config["tracking"].get("use_metric_depth", True)
        self.printer: Printer = slam.printer
        self.pipe = pipe
        self.verbose = slam.verbose
        self.device = torch.device(self.config["device"])
        self.video: DepthVideo = slam.video
        self.use_octree = self.config["mapping"].get("use_octree", True)
        self._munet_trained = False

        # Set scene representation (OctreeFeatureMap or legacy GaussianModel)
        self.model_params = munchify(self.config["mapping"]["model_params"])
        self.opt_params = munchify(self.config["mapping"]["opt_params"])
        self.pipeline_params = munchify(self.config["mapping"]["pipeline_params"])
        use_spherical_harmonics = self.config["mapping"]["Training"][
            "spherical_harmonics"
        ]
        self.model_params.sh_degree = 3 if use_spherical_harmonics else 0
        if self.use_octree:
            self.gaussians = OctreeFeatureMap(config=self.config, device=self.device)
        else:
            self.gaussians = GaussianModel(self.model_params.sh_degree, config=self.config)
            self.gaussians.init_lr(6.0)
            self.gaussians.training_setup(self.opt_params)

        # Set background color
        bg_color = [0, 0, 0]
        self.background = torch.tensor(
            bg_color, dtype=torch.float32, device=self.device
        )

        # Set hyperparams
        self._set_hyperparams()

        # Set frame reader (where we get the input dataset)
        self.frame_reader = get_dataset(self.config, device=self.device)
        self.intrinsics = as_intrinsics_matrix(self.frame_reader.get_intrinsic()).to(
            self.device
        )

        # Prepare projection matrix
        if self.config["mapping"]["full_resolution"]:
            intrinsic_full = self.frame_reader.get_intrinsic_full_resol()
            fx, fy, cx, cy = [intrinsic_full[i].item() for i in range(4)]
            W_out, H_out = self.frame_reader.W_out_full, self.frame_reader.H_out_full
        else:
            fx, fy, cx, cy = (
                self.frame_reader.fx,
                self.frame_reader.fy,
                self.frame_reader.cx,
                self.frame_reader.cy,
            )
            W_out, H_out = self.frame_reader.W_out, self.frame_reader.H_out

        projection_matrix = getProjectionMatrix2(
            znear=0.01,
            zfar=100.0,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            W=W_out,
            H=H_out,
        ).transpose(0, 1)
        self.projection_matrix = projection_matrix.to(device=self.device)

        # Setup for uncertainty-aware mapping
        self.vis_uncertainty_online = False
        self.uncer_params = munchify(self.config["mapping"]["uncertainty_params"])
        self.uncertainty_aware = self.uncer_params["activate"]
        if self.uncertainty_aware:
            self.uncer_network = uncer_network
            # Fast MLP: base LR — reacts per-frame to kinematic signals.
            # Slow MLP: 0.6x LR — consolidates conservatively into LTM.
            base_lr = self.uncer_params["lr"]
            base_wd = self.uncer_params.get("weight_decay", 1e-5)
            self.uncer_optimizer = torch.optim.Adam([
                                                    {'params': list(self.uncer_network.net_fast.parameters()), 
                                                    'lr': base_lr, 
                                                    'weight_decay': base_wd}
                                                    ])

            self.vis_uncertainty_online = self.uncer_params["vis_uncertainty_online"]

        # Setup queue object for gui communication
        self.q_main2vis = q_main2vis
        self.q_vis2main = q_vis2main
        self.pause = False
        # Video writer for online showcase video streaming
        self.showcase_video_writer = None
        
    def run(self):
        """
        Trigger mapping process, get estimated pose and depth from tracking process,
        send continue signal to tracking process when the mapping of the current frame finishes.
        """
        import time
        overall_start = time.time()
        wait_time = 0.0
        
        # Initialize list to keep track of Keyframes
        # In short, for any idx "i",
        # self.video.timestamp[video_idx[i]] = self.frame_idxs[i]
        self.frame_idxs = []  # the indices of keyframes in the original frame sequence
        self.video_idxs = []  # keyframe numbering (I sometimes call it kf_idx)

        while True:
            if self.config['gui']:
                if self.q_vis2main.empty():
                    if self.pause:
                        continue
                else:
                    data_vis2main = self.q_vis2main.get()
                    self.pause = data_vis2main.flag_pause
                    if self.pause:
                        self.printer.print("You have paused the process", FontColor.MAPPER)
                        continue
                    else:
                        self.printer.print("You have resume the process", FontColor.MAPPER)

            wait_start = time.time()
            frame_info = self.pipe.recv()
            wait_time += (time.time() - wait_start)
            
            frame_idx, video_idx = frame_info["timestamp"], frame_info["video_idx"]
            is_init, is_finished = frame_info["just_initialized"], frame_info["end"]

            if is_finished:
                self.printer.print("Done with Mapping and Tracking", FontColor.MAPPER)
                break

            if self.verbose:
                self.printer.print(f"\nMapping Frame {frame_idx} ...", FontColor.MAPPER)

            if is_init:
                self.printer.print("Initializing the mapping", FontColor.MAPPER)
                self.initialize_mapper(video_idx)
                self.pipe.send("continue")
                continue

            viewpoint, invalid = self._get_viewpoint(video_idx, frame_idx)

            if invalid:
                # Only happens when not using metric depth for tracking regularization
                self.printer.print("WARNING: Too few valid pixels from droid depth", FontColor.MAPPER)
                self.is_kf[video_idx] = False
                self.pipe.send("continue")
                continue  # too few valid pixels from droid depth
            
            # Update the map if depth/pose of any keyframe has been updated
            self._update_keyframes_from_frontend()
            self.frame_idxs.append(frame_idx)
            self.video_idxs.append(video_idx)

            if self.use_octree:
                if self.uncertainty_aware and viewpoint.features is not None:
                    feat_16 = self.gaussians.project_features(viewpoint.features)
                else:
                    feat_16 = torch.zeros(
                        (
                            max(1, viewpoint.image_height // 14),
                            max(1, viewpoint.image_width // 14),
                            self.gaussians.feat_dim,
                        ),
                        dtype=torch.float32,
                        device=self.device,
                    )

                # Step 1: Render-Before-Fuse MUNet update
                curr_visibility = None
                if self.uncertainty_aware and self.gaussians.get_xyz.shape[0] > 0:
                    self.uncer_optimizer.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        render_pkg = self._render(viewpoint, render_features=True)
                    _, loss_uncer_pre = get_loss_octree_mapping(
                        self.config["mapping"],
                        render_pkg,
                        viewpoint,
                        feat_16,
                        self.uncer_network,
                        initialization=False,
                        polish_rgb=False,
                    )
                    if loss_uncer_pre.requires_grad:
                        loss_uncer_pre.backward()
                        self._step_uncer_optimizer()
                    if render_pkg["n_touched"].numel() > 0:
                        curr_visibility = (render_pkg["n_touched"] > 0).long()

                self.cameras[video_idx] = viewpoint
                self.is_kf[video_idx] = True
                self.depth_dict[video_idx] = torch.tensor(viewpoint.depth).to(self.device)
                self.frame_count_log[video_idx] = 0

                added_to_window = False
                if curr_visibility is not None:
                    self.current_window, _ = self._add_to_window(
                        video_idx,
                        curr_visibility,
                        self.occ_aware_visibility,
                        self.current_window,
                    )
                    added_to_window = True

                # Step 2: Fuse into Octree + Sky Shell
                w_static = self._compute_static_weight(video_idx, viewpoint)
                c2w = self._viewpoint_c2w(viewpoint)
                self.gaussians.fuse_keyframe(viewpoint, video_idx, c2w, w_static, feat_16)

                if not added_to_window:
                    with torch.no_grad():
                        render_pkg = self._render(viewpoint, render_features=False)
                    curr_visibility = (render_pkg["n_touched"] > 0).long()
                    self.current_window, _ = self._add_to_window(
                        video_idx,
                        curr_visibility,
                        self.occ_aware_visibility,
                        self.current_window,
                    )

                # Conditionally unblock the tracker before micro-polish
                if self.config["mapping"].get("async_tracker", True):
                    self.pipe.send("continue")

                self._rebuild_keyframe_optimizers(self.current_window)

                # Step 3: Fast Micro-Polish (NO densify_and_prune)
                self.map_opt_octree(
                    self.current_window, iters=self.octree_mapping_iters
                )
            else:
                # Legacy GaussianModel online mapping path
                render_pkg = self._render(viewpoint, render_features=False)
                curr_visibility = (render_pkg["n_touched"] > 0).long()

                self.cameras[video_idx] = viewpoint
                self.current_window, _ = self._add_to_window(
                    video_idx,
                    curr_visibility,
                    self.occ_aware_visibility,
                    self.current_window,
                )
                self.is_kf[video_idx] = True
                self.depth_dict[video_idx] = torch.tensor(viewpoint.depth).to(self.device)
                self.frame_count_log[video_idx] = 0

                self.gaussians.extend_from_pcd_seq(
                    viewpoint, kf_id=video_idx, init=False, depthmap=viewpoint.depth
                )

                if self.config["mapping"].get("async_tracker", True):
                    self.pipe.send("continue")

                self._rebuild_keyframe_optimizers(self.current_window)

                if self.config["fast_mode"]:
                    if video_idx % 4 == 0:
                        gaussian_split = self.map_opt_online(
                            self.current_window, iters=self.mapping_itr_num
                        )
                    else:
                        self._update_occ_aware_visibility(self.current_window)
                        gaussian_split = False
                else:
                    gaussian_split = self.map_opt_online(
                        self.current_window, iters=self.mapping_itr_num
                    )

                if gaussian_split:
                    self.map_opt_online(self.current_window, iters=1)
                torch.cuda.empty_cache()

            if self.config['gui']:
                self._send_to_gui(video_idx)

            # (Online video streaming has been removed in favor of a single post-refine offline pass)

            if not self.config['mapping'].get('async_tracker', True):
                self.pipe.send("continue")

        self.active_time = (time.time() - overall_start) - wait_time

    """
    Utility functions
    """

    def _set_hyperparams(self):
        self.cameras_extent = 6.0
        mapping_config = self.config["mapping"]

        self.init_itr_num = mapping_config["Training"]["init_itr_num"]
        self.init_gaussian_update = mapping_config["Training"]["init_gaussian_update"]
        self.init_gaussian_reset = mapping_config["Training"]["init_gaussian_reset"]
        self.init_gaussian_th = mapping_config["Training"]["init_gaussian_th"]
        self.init_gaussian_extent = (
            self.cameras_extent * mapping_config["Training"]["init_gaussian_extent"]
        )
        self.mapping_itr_num = mapping_config["Training"]["mapping_itr_num"]
        self.gaussian_update_every = mapping_config["Training"]["gaussian_update_every"]
        self.gaussian_update_offset = mapping_config["Training"][
            "gaussian_update_offset"
        ]
        self.gaussian_th = mapping_config["Training"]["gaussian_th"]
        self.gaussian_extent = (
            self.cameras_extent * mapping_config["Training"]["gaussian_extent"]
        )
        self.gaussian_reset = mapping_config["Training"]["gaussian_reset"]
        self.size_threshold = mapping_config["Training"]["size_threshold"]
        self.window_size = mapping_config["Training"]["window_size"]

        self.save_dir = self.config["data"]["output"] + "/" + self.config["scene"]

        self.deform_gaussians = self.config["mapping"]["deform_gaussians"]
        self.online_plotting = self.config["mapping"]["online_plotting"]

        oct_cfg = mapping_config.get("octree_params", {})
        self.octree_init_iters = oct_cfg.get(
            "octree_init_iters", mapping_config.get("octree_init_iters", 30)
        )
        self.octree_mapping_iters = oct_cfg.get(
            "octree_mapping_iters", mapping_config.get("octree_mapping_iters", 15)
        )
        self.octree_final_iters = oct_cfg.get(
            "octree_final_iters", mapping_config.get("final_refine_iters", 20000)
        )

    def _render(
        self,
        viewpoint: Camera,
        render_features: bool = False,
        render_feature_rgb: bool = False,
    ):
        if self.use_octree:
            return render_octree(
                viewpoint,
                self.gaussians,
                self.pipeline_params,
                self.background,
                render_features=render_features,
                render_feature_rgb=render_feature_rgb,
            )
        return render(
            viewpoint, self.gaussians, self.pipeline_params, self.background
        )

    def _step_uncer_optimizer(self):
        if not self.uncertainty_aware:
            return
        with getattr(self.video, "uncer_lock", Lock()):
            self.uncer_optimizer.step()
            self.uncer_optimizer.zero_grad(set_to_none=True)
            if hasattr(self.video, "increment_munet_version"):
                self.video.increment_munet_version()
        self._munet_trained = True

    def _viewpoint_c2w(self, viewpoint: Camera) -> torch.Tensor:
        w2c = torch.eye(4, dtype=torch.float32, device=self.device)
        w2c[:3, :3] = viewpoint.R
        w2c[:3, 3] = viewpoint.T
        return torch.linalg.inv(w2c)

    def _rebuild_keyframe_optimizers(self, kf_indices):
        opt_params = []
        for kf_idx in kf_indices:
            if kf_idx == 0:
                continue
            vp = self.cameras[kf_idx]
            opt_params.append(
                {
                    "params": [vp.exposure_a],
                    "lr": 0.01,
                    "name": f"exposure_a_{vp.uid}",
                }
            )
            opt_params.append(
                {
                    "params": [vp.exposure_b],
                    "lr": 0.01,
                    "name": f"exposure_b_{vp.uid}",
                }
            )
        self.keyframe_optimizers = (
            torch.optim.Adam(opt_params) if len(opt_params) > 0 else None
        )

    def _get_spatial_prior_weight(
        self, kf_idx: int, require_mature: bool = True
    ) -> Optional[torch.Tensor]:
        """Fetch mature Tracker static weight W in [0.01, 1.0] for Spatially Adaptive Prior."""
        if not self.uncertainty_aware:
            return None
        uncer_cfg = self.config["mapping"]["uncertainty_params"]
        if not uncer_cfg.get("use_spatial_prior", True):
            return None
        geom_weights = getattr(self.video, "geom_uncertainty_weights", None)
        if geom_weights is None or kf_idx < 0 or kf_idx >= geom_weights.shape[0]:
            return None
        if require_mature:
            maturity_gating = int(uncer_cfg.get("maturity_gating", 25))
            is_mature = kf_idx < (self.video.counter.value - maturity_gating)
            if not (is_mature and getattr(self.video, "is_initialized_fully", False)):
                return None
        w = geom_weights[kf_idx]
        if float(w[0, 0].item()) < 0.0:
            return None
        return w.detach().clone()

    @torch.no_grad()
    def _compute_static_weight(self, video_idx: int, viewpoint: Camera) -> torch.Tensor:
        target_shape = (viewpoint.image_height, viewpoint.image_width)
        if not self.uncertainty_aware:
            return torch.ones(target_shape, dtype=torch.float32, device=self.device)

        if self._munet_trained and viewpoint.features is not None:
            with getattr(self.video, "uncer_lock", Lock()):
                u_map, _ = self.uncer_network(viewpoint.features.to(self.device))
            train_frac = self.config["mapping"]["uncertainty_params"].get("train_frac_fix", 0.3)
            data_rate = 1.0 + map_utils.compute_bias_factor(train_frac, 0.8)
            u_proc = torch.clamp(u_map, min=0.1) + 1e-3
            u_adj = (u_proc - 0.1) * data_rate + 0.1
            u_map_resized = map_utils.resample_tensor_to_shape(u_adj, target_shape)
            return torch.clamp(0.5 / (u_map_resized ** 2), 0.0, 1.0)

        uncer_inv = getattr(self.video, "uncertainties_inv", None)
        if uncer_inv is not None:
            w_track_raw = uncer_inv[video_idx].to(self.device).float()
            return torch.clamp(
                map_utils.resample_tensor_to_shape(w_track_raw, target_shape), 0.0, 1.0
            )
        return torch.ones(target_shape, dtype=torch.float32, device=self.device)

    def _get_viewpoint(self, video_idx: int, frame_idx: int) -> Tuple[Camera, bool]:
        """
        Create and initialize a Camera object for a given frame.

        Args:
            video_idx (int): Index in the video class (keyframe idx).
            frame_idx (int): Index in the original frame sequences.

        Returns:
            Tuple[Camera, bool]: Initialized Camera object and an invalid flag.
        """
        # Load color image based on resolution configuration
        if self.config["mapping"]["full_resolution"]:
            color = (
                self.frame_reader.get_color_full_resol(frame_idx)
                .to(self.device)
                .squeeze()
            )
            load_feature_suffix = "full"
        else:
            color = self.frame_reader.get_color(frame_idx).to(self.device).squeeze()
            load_feature_suffix = ""

        # Load metric depth
        if self.config['tracking'].get('use_metric_depth', True):
            metric_depth = load_metric_depth(frame_idx, self.save_dir).to(self.device)
        else:
            metric_depth = None

        # Load features if uncertainty-aware (keep on CPU inside Camera to save VRAM and avoid IPC pinning)
        if self.uncertainty_aware:
            features = None
            dino_shared = getattr(self.video, "dino_feats", None)
            if (
                not self.config["mapping"]["full_resolution"]
                and dino_shared is not None
                and video_idx < dino_shared.shape[0]
            ):
                cached_feat = dino_shared[video_idx]
                if bool(cached_feat.any()):
                    features = cached_feat.clone().cpu()
            if features is None:
                features = load_img_feature(
                    frame_idx, self.save_dir, suffix=load_feature_suffix
                ).cpu()
        else:
            features = None

        # Get estimated depth and camera pose
        est_depth, est_w2c, invalid = self.get_w2c_and_depth(
            video_idx, frame_idx, metric_depth
        )

        # Prepare data dictionary for Camera initialization
        camera_data = {
            "idx": video_idx,
            "gt_color": color,
            "est_depth": est_depth.cpu().numpy(),
            "est_pose": est_w2c,
            "features": features,
        }

        # Initialize Camera object
        viewpoint = Camera.init_from_dataset(
            self.frame_reader,
            camera_data,
            self.projection_matrix,
            full_resol=self.config["mapping"]["full_resolution"],
        )

        # Update camera pose and compute gradient mask
        # The Camera class is based on MonoGS and
        # init_from_dataset function only updates the ground truth pose
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)
        viewpoint.compute_grad_mask(self.config)

        return viewpoint, invalid

    def _update_keyframes_from_frontend(self):
        """
        Update keyframe information based on the latest frontend data.
        This includes updating camera poses, depths, and mapping points (deform gaussians)
        for all keyframes.
        """
        any_pose_changed = False
        c2w_dict = {}

        for keyframe_idx, frame_idx in zip(self.video_idxs, self.frame_idxs):
            # Get updated pose and depth
            if self.video.metric_depth_reg:
                c2w_updated = self.video.get_pose(keyframe_idx, self.device)
                w2c_updated = torch.linalg.inv(c2w_updated)
                depth_updated = None
                invalid = False
            else:
                if self.config["tracking"].get("use_metric_depth", True):
                    metric_depth = load_metric_depth(frame_idx, self.save_dir).to(
                        self.device
                    )
                else:
                    metric_depth = None
                depth_updated, w2c_updated, invalid = self.get_w2c_and_depth(
                    keyframe_idx, frame_idx, metric_depth
                )
                c2w_updated = torch.linalg.inv(w2c_updated)

            if self.is_kf.get(keyframe_idx, False):
                c2w_dict[int(keyframe_idx)] = torch.linalg.inv(w2c_updated)

            # Get old pose
            w2c_old = torch.eye(4, device=self.device)
            w2c_old[:3, :3] = self.cameras[keyframe_idx].R
            w2c_old[:3, 3] = self.cameras[keyframe_idx].T

            pose_unchanged = torch.allclose(w2c_old, w2c_updated, atol=1e-6)
            if pose_unchanged and depth_updated is None:
                continue

            if not pose_unchanged:
                any_pose_changed = True

            # Update camera
            self.cameras[keyframe_idx].update_RT(
                w2c_updated[:3, :3], w2c_updated[:3, 3]
            )
            if depth_updated is not None:
                self.cameras[keyframe_idx].depth = depth_updated.cpu().numpy()

            # Legacy per-KF deformation path
            if not self.use_octree and self.deform_gaussians and self.is_kf[keyframe_idx]:
                if invalid or depth_updated is None:
                    self._update_mapping_points(
                        keyframe_idx,
                        w2c_updated,
                        w2c_old,
                        depth_updated,
                        self.depth_dict[keyframe_idx],
                        method="rigid",
                    )
                else:
                    self._update_mapping_points(
                        keyframe_idx,
                        w2c_updated,
                        w2c_old,
                        depth_updated,
                        self.depth_dict[keyframe_idx],
                    )

            if depth_updated is not None:
                self.depth_dict[keyframe_idx] = depth_updated

        if self.use_octree and any_pose_changed and self.deform_gaussians and len(c2w_dict) > 0:
            self.gaussians.sync_local_from_world()
            self.gaussians.deform_from_poses(c2w_dict)
            if len(self.current_window) > 0:
                self._update_occ_aware_visibility(self.current_window)

    def _update_mapping_points(
        self, frame_idx, w2c, w2c_old, depth, depth_old, method=None
    ):
        """Refer to splat-slam"""
        if method == "rigid":
            # just move the points according to their SE(3) transformation without updating depth
            frame_idxs = (
                self.gaussians.unique_kfIDs
            )  # idx which anchored the set of points
            frame_mask = frame_idxs == frame_idx  # global variable
            if frame_mask.sum() == 0:
                return
            # Retrieve current set of points to be deformed
            # But first we need to retrieve all mean locations and clone them
            means = self.gaussians.get_xyz.detach()
            # Then move the points to their new location according to the new pose
            # The global transformation can be computed by composing the old pose
            # with the new pose
            transformation = torch.linalg.inv(torch.linalg.inv(w2c_old) @ w2c)
            pix_ones = torch.ones(frame_mask.sum(), 1).cuda().float()
            pts4 = torch.cat((means[frame_mask], pix_ones), dim=1)
            means[frame_mask] = (transformation @ pts4.T).T[:, :3]
            # put the new means back to the optimizer
            self.gaussians._xyz = self.gaussians.replace_tensor_to_optimizer(
                means, "xyz"
            )["xyz"]
            # transform the corresponding rotation matrices
            rots = self.gaussians.get_rotation.detach()
            # Convert transformation to quaternion
            transformation = rotation_matrix_to_quaternion(transformation.unsqueeze(0))
            rots[frame_mask] = quaternion_multiply(
                transformation.expand_as(rots[frame_mask]), rots[frame_mask]
            )

            with torch.no_grad():
                self.gaussians._rotation = self.gaussians.replace_tensor_to_optimizer(
                    rots, "rotation"
                )["rotation"]
        else:
            # Update pose and depth by projecting points into the pixel space to find updated correspondences.
            # This strategy also adjusts the scale of the gaussians to account for the distance change from the camera
            depth = depth.to(self.device)
            frame_idxs = (
                self.gaussians.unique_kfIDs
            )  # idx which anchored the set of points
            frame_mask = frame_idxs == frame_idx  # global variable
            if frame_mask.sum() == 0:
                return

            # Retrieve current set of points to be deformed
            means = self.gaussians.get_xyz.detach()[frame_mask]

            # Project the current means into the old camera to get the pixel locations
            pix_ones = torch.ones(means.shape[0], 1).cuda().float()
            pts4 = torch.cat((means, pix_ones), dim=1)
            pixel_locations = (self.intrinsics @ (w2c_old @ pts4.T)[:3, :]).T
            pixel_locations[:, 0] /= pixel_locations[:, 2]
            pixel_locations[:, 1] /= pixel_locations[:, 2]
            pixel_locations = pixel_locations[:, :2].long()
            height, width = depth.shape
            # Some pixels may project outside the viewing frustum.
            # Assign these pixels the depth of the closest border pixel
            pixel_locations[:, 0] = torch.clamp(
                pixel_locations[:, 0], min=0, max=width - 1
            )
            pixel_locations[:, 1] = torch.clamp(
                pixel_locations[:, 1], min=0, max=height - 1
            )

            # Extract the depth at those pixel locations from the new depth
            depth = depth[pixel_locations[:, 1], pixel_locations[:, 0]]
            depth_old = depth_old[pixel_locations[:, 1], pixel_locations[:, 0]]
            # Next, we can either move the points to the new pose and then adjust the
            # depth or the other way around.
            # Lets adjust the depth per point first
            # First we need to transform the global means into the old camera frame
            pix_ones = torch.ones(frame_mask.sum(), 1).cuda().float()
            pts4 = torch.cat((means, pix_ones), dim=1)
            means_cam = (w2c_old @ pts4.T).T[:, :3]

            rescale_scale = (1 + 1 / (means_cam[:, 2]) * (depth - depth_old)).unsqueeze(
                -1
            )  # shift
            # account for 0 depth values - then just do rigid deformation
            rigid_mask = torch.logical_or(depth == 0, depth_old == 0)
            rescale_scale[rigid_mask] = 1
            if (rescale_scale <= 0.0).sum() > 0:
                rescale_scale[rescale_scale <= 0.0] = 1

            rescale_mean = rescale_scale.repeat(1, 3)
            means_cam = rescale_mean * means_cam

            # Transform back means_cam to the world space
            pts4 = torch.cat((means_cam, pix_ones), dim=1)
            means = (torch.linalg.inv(w2c_old) @ pts4.T).T[:, :3]

            # Then move the points to their new location according to the new pose
            # The global transformation can be computed by composing the old pose
            # with the new pose
            transformation = torch.linalg.inv(torch.linalg.inv(w2c_old) @ w2c)
            pts4 = torch.cat((means, pix_ones), dim=1)
            means = (transformation @ pts4.T).T[:, :3]

            # reassign the new means of the frame mask to the self.gaussian object
            global_means = self.gaussians.get_xyz.detach()
            global_means[frame_mask] = means
            # print("mean nans: ", global_means.isnan().sum()/global_means.numel())
            self.gaussians._xyz = self.gaussians.replace_tensor_to_optimizer(
                global_means, "xyz"
            )["xyz"]

            # update the rotation of the gaussians
            rots = self.gaussians.get_rotation.detach()
            # Convert transformation to quaternion
            transformation = rotation_matrix_to_quaternion(transformation.unsqueeze(0))
            rots[frame_mask] = quaternion_multiply(
                transformation.expand_as(rots[frame_mask]), rots[frame_mask]
            )
            self.gaussians._rotation = self.gaussians.replace_tensor_to_optimizer(
                rots, "rotation"
            )["rotation"]

            # Update the scale of the Gaussians
            scales = self.gaussians._scaling.detach()
            scales[frame_mask] = scales[frame_mask] + torch.log(rescale_scale)
            self.gaussians._scaling = self.gaussians.replace_tensor_to_optimizer(
                scales, "scaling"
            )["scaling"]

    @torch.no_grad()
    def _update_occ_aware_visibility(self, current_window):
        self.occ_aware_visibility = {}
        for kf_idx in current_window:
            viewpoint = self.cameras[kf_idx]
            render_pkg = self._render(viewpoint, render_features=False)
            self.occ_aware_visibility[kf_idx] = (
                render_pkg["n_touched"] > 0
            ).long()

    def get_w2c_and_depth(self, video_idx, idx, mono_depth, print_info=False):
        est_frontend_depth, valid_depth_mask, c2w = self.video.get_depth_and_pose(
            video_idx, self.device
        )
        c2w = c2w.to(self.device)
        w2c = torch.linalg.inv(c2w)

        if self.video.metric_depth_reg:
            return est_frontend_depth, w2c, False

        # The following is only useful when no metric depth used for tracking regularization
        # Code is from Splat-SLAM
        if print_info:
            self.printer.print(
                f"valid depth number: {valid_depth_mask.sum().item()}, "
                f"valid depth ratio: {(valid_depth_mask.sum()/(valid_depth_mask.shape[0]*valid_depth_mask.shape[1])).item()}",
                FontColor.MAPPER
            )

        if valid_depth_mask.sum() < 100:
            invalid = True
            self.printer.print(
                f"Skip mapping frame {idx} at video idx {video_idx} because of not enough valid depth ({valid_depth_mask.sum()}).", FontColor.MAPPER
            )
        else:
            invalid = False

        est_frontend_depth[~valid_depth_mask] = 0
        if not self.config['tracking'].get('use_metric_depth', True):
            # Completely rely on DROID-SLAM sparse depth; do not attempt to fill holes with mono_depth
            return est_frontend_depth, w2c, invalid
            
        if not invalid and mono_depth is not None:
            mono_depth[mono_depth > 4 * mono_depth.mean()] = 0
            mono_depth = mono_depth.cpu().numpy()
            binary_image = (mono_depth > 0).astype(int)
            # Add padding around the binary_image to protect the borders
            iterations = 5
            padded_binary_image = np.pad(
                binary_image, pad_width=iterations, mode="constant", constant_values=1
            )
            structure = np.ones((3, 3), dtype=int)
            # Apply binary erosion with padding
            eroded_padded_image = binary_erosion(
                padded_binary_image, structure=structure, iterations=iterations
            )
            # Remove padding after erosion
            eroded_image = eroded_padded_image[
                iterations:-iterations, iterations:-iterations
            ]
            # set mono depth to zero at mask
            mono_depth[eroded_image == 0] = 0

            if (mono_depth == 0).sum() > 0:
                mono_depth = torch.from_numpy(
                    cv2.inpaint(
                        mono_depth,
                        (mono_depth == 0).astype(np.uint8),
                        inpaintRadius=3,
                        flags=cv2.INPAINT_NS,
                    )
                ).to(self.device)
            else:
                mono_depth = torch.from_numpy(mono_depth).to(self.device)

            valid_mask = (
                torch.from_numpy(eroded_image).to(self.device) * valid_depth_mask
            )  # new

            cur_wq = self.video.get_depth_scale_and_shift(
                video_idx, mono_depth, est_frontend_depth, valid_mask
            )
            mono_depth_wq = mono_depth * cur_wq[0] + cur_wq[1]

            est_frontend_depth[~valid_depth_mask] = mono_depth_wq[~valid_depth_mask]

        return est_frontend_depth, w2c, invalid

    def _add_to_window(
        self, cur_frame_idx, cur_frame_visibility_filter, occ_aware_visibility, window
    ):
        """Refer to MonoGS"""
        N_dont_touch = 2
        window = [cur_frame_idx] + window
        # remove frames which has little overlap with the current frame
        curr_frame = self.cameras[cur_frame_idx]
        to_remove = []
        removed_frame = None
        for i in range(N_dont_touch, len(window)):
            kf_idx = window[i]
            if (
                kf_idx not in occ_aware_visibility
                or occ_aware_visibility[kf_idx].shape != cur_frame_visibility_filter.shape
            ):
                with torch.no_grad():
                    occ_pkg = self._render(self.cameras[kf_idx], render_features=False)
                occ_aware_visibility[kf_idx] = (occ_pkg["n_touched"] > 0).long()
            # szymkiewicz–simpson coefficient
            intersection = torch.logical_and(
                cur_frame_visibility_filter, occ_aware_visibility[kf_idx]
            ).count_nonzero()
            denom = min(
                cur_frame_visibility_filter.count_nonzero(),
                occ_aware_visibility[kf_idx].count_nonzero(),
            )
            point_ratio_2 = (intersection / denom) if denom > 0 else 0.0
            cut_off = (
                self.config["mapping"]["Training"]["kf_cutoff"]
                if "kf_cutoff" in self.config["mapping"]["Training"]
                else 0.4
            )
            if point_ratio_2 <= cut_off:
                to_remove.append(kf_idx)

        if to_remove:
            window.remove(to_remove[-1])
            removed_frame = to_remove[-1]
        kf_0_WC = torch.linalg.inv(getWorld2View2(curr_frame.R, curr_frame.T))

        if len(window) > self.window_size:
            # we need to find the keyframe to remove...
            inv_dist = []
            for i in range(N_dont_touch, len(window)):
                inv_dists = []
                kf_i_idx = window[i]
                kf_i = self.cameras[kf_i_idx]
                kf_i_CW = getWorld2View2(kf_i.R, kf_i.T)
                for j in range(N_dont_touch, len(window)):
                    if i == j:
                        continue
                    kf_j_idx = window[j]
                    kf_j = self.cameras[kf_j_idx]
                    kf_j_WC = torch.linalg.inv(getWorld2View2(kf_j.R, kf_j.T))
                    T_CiCj = kf_i_CW @ kf_j_WC
                    inv_dists.append(1.0 / (torch.norm(T_CiCj[0:3, 3]) + 1e-6).item())
                T_CiC0 = kf_i_CW @ kf_0_WC
                k = torch.sqrt(torch.norm(T_CiC0[0:3, 3])).item()
                inv_dist.append(k * sum(inv_dists))

            idx = np.argmax(inv_dist)
            removed_frame = window[N_dont_touch + idx]
            window.remove(removed_frame)

        return window, removed_frame
    
    def _send_to_gui(self, video_idx):
        """Send data to the GUI for visualization without leaking GPU Camera tensors over IPC."""
        from types import SimpleNamespace
        import queue

        viewpoint = self.cameras[video_idx]

        render_pkg = self._render(
            viewpoint, render_features=False, render_feature_rgb=self.use_octree
        )
        rendered_img = render_pkg["render"].detach()
        feat_rgb = render_pkg.get("feat_rgb")
        if feat_rgb is not None:
            feat_map = feat_rgb.detach().cpu().numpy()
            ssim_map = None
        else:
            gt_image = viewpoint.original_image.to(self.device)
            feat_map = None
            ssim_map = torch.abs(rendered_img - gt_image).mean(dim=0).cpu().numpy()
        rendered_img = rendered_img.cpu().numpy()

        u_map, u_track = self.get_viewpoint_uncertainty_no_grad(viewpoint)
        u_map = u_map.cpu().squeeze(0).numpy()
        u_track = u_track.cpu().squeeze(0).numpy()

        current_window_dict = {}
        current_window_dict[self.current_window[0]] = self.current_window[1:]

        def _cam_proxy(cam):
            return SimpleNamespace(
                uid=cam.uid,
                R=cam.R.detach().cpu(),
                T=cam.T.detach().cpu(),
                R_gt=cam.R_gt.detach().cpu(),
                T_gt=cam.T_gt.detach().cpu(),
            )

        keyframes = [
            _cam_proxy(self.cameras[kf_idx])
            for kf_idx in self.cameras.keys()
            if self.is_kf.get(kf_idx, False)
        ]

        # Drain unread stale packets so CUDA IPC memory blocks are released promptly
        while True:
            try:
                old_pkt = self.q_main2vis.get_nowait()
                del old_pkt
            except queue.Empty:
                break

        self.q_main2vis.put(
            gui_utils.GaussianPacket(
                current_frame=_cam_proxy(viewpoint),
                gaussians=self.gaussians,
                gtcolor=viewpoint.original_image.detach().cpu().squeeze(),
                gtdepth=viewpoint.depth,
                rendered_img=rendered_img,
                feat_map=feat_map,
                ssim_map=ssim_map,
                u_map=u_map,
                u_track=u_track,
                keyframes=keyframes,
                kf_window=current_window_dict,
            )
        )


    def _pretrain_munet_all_pairs_warmup(
        self, kf_indices, feats_stack: torch.Tensor
    ) -> None:
        """
        Pre-train MUNet across all (i, j) pairs of warmup keyframes using centered 32D DINO
        cross-projection mismatch (ignoring occluded target views, zero free-space heuristics)
        before fusing a single voxel into the Octree.
        """
        n_w = len(kf_indices)
        if n_w < 3 or not self.uncertainty_aware:
            return

        with torch.no_grad():
            hf, wf, _ = feats_stack.shape[1:]
            p_cnt = hf * wf
            vp0 = self.cameras[kf_indices[0]]
            h_img, w_img = int(vp0.image_height), int(vp0.image_width)
            fx, fy, cx, cy = float(vp0.fx), float(vp0.fy), float(vp0.cx), float(vp0.cy)

            feat_pca = self.gaussians.project_features(feats_stack)  # [N_w, Hf, Wf, D]
            feat_chw = feat_pca.permute(0, 3, 1, 2).contiguous()

            ys = torch.clamp(
                (torch.arange(hf, device=self.device, dtype=torch.float32) + 0.5)
                * (float(h_img) / float(hf))
                - 0.5,
                0.0,
                float(h_img - 1),
            )
            xs = torch.clamp(
                (torch.arange(wf, device=self.device, dtype=torch.float32) + 0.5)
                * (float(w_img) / float(wf))
                - 0.5,
                0.0,
                float(w_img - 1),
            )
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")

            depths_list, c2w_list = [], []
            for k in kf_indices:
                d_k = torch.as_tensor(
                    self.cameras[k].depth, dtype=torch.float32, device=self.device
                )
                if d_k.ndim == 3:
                    d_k = d_k.squeeze(0)
                if d_k.shape != (h_img, w_img):
                    d_k = F.interpolate(
                        d_k.unsqueeze(0).unsqueeze(0), size=(h_img, w_img), mode="nearest"
                    ).squeeze(0).squeeze(0)
                depths_list.append(d_k)
                c2w_list.append(self._viewpoint_c2w(self.cameras[k]))

            depths_full = torch.stack(depths_list, dim=0)
            c2w_stack = torch.stack(c2w_list, dim=0)
            w2c_stack = torch.linalg.inv(c2w_stack)

            d_patch = depths_full[:, yy.round().long(), xx.round().long()]
            d_valid = torch.where(d_patch > 0.1, d_patch, torch.full_like(d_patch, 1e6))
            d_min_patch = -F.max_pool2d(
                -d_valid.unsqueeze(1), kernel_size=3, stride=1, padding=1
            ).squeeze(1)

            x_cam = torch.stack(
                [
                    (xx.unsqueeze(0) - cx) / fx * d_patch,
                    (yy.unsqueeze(0) - cy) / fy * d_patch,
                    d_patch,
                ],
                dim=-1,
            ).reshape(n_w, p_cnt, 3)
            x_world = torch.bmm(
                x_cam, c2w_stack[:, :3, :3].transpose(1, 2)
            ) + c2w_stack[:, :3, 3].unsqueeze(1)

            r_j = w2c_stack[:, :3, :3]
            t_j = w2c_stack[:, :3, 3]
            x_ij = torch.einsum("ipd,jkd->ijpk", x_world, r_j) + t_j[None, :, None, :]
            z_ij = x_ij[..., 2]
            u_ij = (x_ij[..., 0] / z_ij.clamp_min(1e-4)) * fx + cx
            v_ij = (x_ij[..., 1] / z_ij.clamp_min(1e-4)) * fy + cy

            gx = 2.0 * ((u_ij + 0.5) / float(w_img)) - 1.0
            gy = 2.0 * ((v_ij + 0.5) / float(h_img)) - 1.0
            grid_ji = torch.stack([gx, gy], dim=-1).permute(1, 0, 2, 3).contiguous()

            feat_tgt = F.grid_sample(
                feat_chw, grid_ji, mode="bilinear", padding_mode="zeros", align_corners=False
            )
            feat_tgt = F.normalize(feat_tgt.permute(2, 0, 3, 1), p=2, dim=-1, eps=1e-6)
            dmin_tgt = (
                F.grid_sample(
                    d_min_patch.unsqueeze(1),
                    grid_ji,
                    mode="nearest",
                    padding_mode="border",
                    align_corners=False,
                )
                .squeeze(1)
                .permute(1, 0, 2)
            )

            not_self = ~torch.eye(n_w, dtype=torch.bool, device=self.device).unsqueeze(-1)
            d_src = d_patch.reshape(n_w, 1, p_cnt)
            in_bounds = (
                (d_src > 0.1)
                & (z_ij > 0.1)
                & (u_ij >= 4.0)
                & (u_ij <= float(w_img - 5))
                & (v_ij >= 4.0)
                & (v_ij <= float(h_img - 5))
            )
            not_occluded = (dmin_tgt >= 1e5) | (z_ij <= 1.18 * dmin_tgt)
            valid_ij = not_self & in_bounds & not_occluded

            feat_src = feat_pca.reshape(n_w, 1, p_cnt, -1)
            d_feat = torch.clamp(1.0 - (feat_src * feat_tgt).sum(dim=-1), 0.0, 2.0)
            err_masked = torch.where(valid_ij, d_feat, torch.full_like(d_feat, -1.0))
            sorted_err, _ = torch.sort(err_masked, dim=1, descending=True)
            n_unocc = valid_ij.sum(dim=1)
            k_top = torch.clamp((n_unocc + 2) // 3, min=2, max=4)
            ranks = torch.arange(n_w, device=self.device).view(1, n_w, 1)
            use_rank = (ranks < k_top.unsqueeze(1)) & (sorted_err >= 0.0)
            top_mean = torch.where(
                use_rank, sorted_err, torch.zeros_like(sorted_err)
            ).sum(dim=1) / use_rank.sum(dim=1).clamp_min(1).float()
            top_mean = torch.where(n_unocc >= 2, top_mean, torch.zeros_like(top_mean))
            r_warm = (
                torch.clamp(6.5 * torch.relu(top_mean - 0.18), 0.0, 5.0)
                .reshape(n_w, hf, wf)
                .detach()
            )

        stride = self.config["mapping"]["uncertainty_params"]["reg_stride"]
        reg_mult = self.config["mapping"]["uncertainty_params"]["reg_mult"]
        flat_all = feats_stack.reshape(-1, feats_stack.shape[-1])
        n_reg = min(max(64, flat_all.shape[0] // (stride ** 4)), flat_all.shape[0])

        for _ in range(80):
            self.uncer_optimizer.zero_grad(set_to_none=True)
            u_w, _ = self.uncer_network(feats_stack)
            u_w = torch.clamp(u_w, min=0.1) + 1e-3
            loss_w = (r_warm / (u_w ** 2) + torch.log(u_w)).mean()
            perm = torch.randperm(flat_all.shape[0], device=self.device)[:n_reg]
            sf = flat_all[perm].unsqueeze(0)
            su, _ = self.uncer_network(sf)
            loss_w = loss_w + reg_mult * map_utils.compute_dino_regularization_loss(su, sf)
            loss_w.backward()
            self._step_uncer_optimizer()

    def initialize_mapper(self, cur_video_idx):
        self.printer.print("Resetting the mapper", FontColor.MAPPER)

        self.iteration_count = 0
        self.iterations_after_densify_or_reset = 0
        self.occ_aware_visibility = {}
        self.frame_count_log = {}
        self.current_window = []
        self.keyframe_optimizers = None
        self.is_kf = {}
        self.depth_dict = {}
        self.cameras = {}
        self.frame_idxs = []
        self.video_idxs = []
        self._munet_trained = False

        if self.use_octree:
            self.gaussians.reset()
        else:
            self.gaussians.prune_points(self.gaussians.unique_kfIDs >= 0)

        for video_idx in range(cur_video_idx + 1):
            frame_idx = int(self.video.timestamp[video_idx])
            self.frame_idxs.append(frame_idx)
            self.video_idxs.append(video_idx)

            viewpoint, invalid = self._get_viewpoint(video_idx, frame_idx)
            self.cameras[video_idx] = viewpoint

            if invalid:
                self.printer.print("WARNING: Too few valid pixels from droid depth", FontColor.MAPPER)
                self.is_kf[video_idx] = False
                continue

            self.depth_dict[video_idx] = torch.tensor(viewpoint.depth).to(self.device)
            self.is_kf[video_idx] = True
            self.frame_count_log[video_idx] = 0
            self.current_window.append(video_idx)

            if not self.use_octree:
                self.gaussians.extend_from_pcd_seq(
                    viewpoint, kf_id=video_idx, init=True, depthmap=viewpoint.depth
                )

        if self.use_octree:
            valid_kf_indices = [
                idx for idx in self.current_window if self.cameras[idx].features is not None
            ]
            if self.uncertainty_aware and len(valid_kf_indices) > 0:
                feats_stack = torch.stack(
                    [self.cameras[idx].features.to(self.device) for idx in valid_kf_indices],
                    dim=0,
                )
                self.gaussians.fit_pca(feats_stack)
                self._pretrain_munet_all_pairs_warmup(valid_kf_indices, feats_stack)

            for video_idx in self.current_window:
                vp = self.cameras[video_idx]
                w_static = self._compute_static_weight(video_idx, vp)
                if self.uncertainty_aware and vp.features is not None:
                    feat_16 = self.gaussians.project_features(vp.features)
                else:
                    feat_16 = torch.zeros(
                        (
                            max(1, vp.image_height // 14),
                            max(1, vp.image_width // 14),
                            self.gaussians.feat_dim,
                        ),
                        dtype=torch.float32,
                        device=self.device,
                    )
                c2w = self._viewpoint_c2w(vp)
                self.gaussians.fuse_keyframe(
                    vp,
                    video_idx,
                    c2w,
                    w_static,
                    feat_16,
                    allow_coarsen=False,
                    init_mode=not self._munet_trained,
                )

            self._rebuild_keyframe_optimizers(self.current_window)
            self.map_opt_octree(
                self.current_window,
                iters=self.octree_init_iters,
                initialization=True,
                train_munet=True,
            )
            self.gaussians.prune_low_opacity(min_logit=-2.0)
            self.current_window = self.current_window[-self.window_size :]
            self._update_occ_aware_visibility(self.current_window)
            self.printer.print("Initialized octree map", FontColor.MAPPER)

            if self.online_plotting:
                plot_dir = self.save_dir + "/online_plots"
                for cur_idx in self.current_window:
                    self.save_fig_everything(cur_idx, plot_dir, "_init")
        else:
            self._rebuild_keyframe_optimizers(self.current_window)
            self.initialize_map_opt()
            self.current_window = self.current_window[-self.window_size :]
            self._update_occ_aware_visibility(self.current_window)

        if self.config['gui']:
            self._send_to_gui(cur_video_idx)

    def refine_pose_non_key_frame(
        self, frame_idx: int, w2c_init: torch.Tensor, features: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Optimize the pose for a non-key frame.

        Args:
            frame_idx (int): Camera index.
            w2c_init (torch.Tensor): Initial world-to-camera transformation.
            features (torch.Tensor, optional): Image features for uncertainty estimation.

        Returns:
            torch.Tensor: Refined world-to-camera transformation.
        """
        # We always use the downsampled image for tracking.
        # Full resolution only for the mapping even if it's activated.
        color = self.frame_reader.get_color(frame_idx).to(self.device).squeeze()

        data = {
            "idx": frame_idx,
            "gt_color": color.squeeze(),
            "est_depth": None,
            "est_pose": w2c_init,
            "features": features,
        }

        # Using uncertainty only when uncertainty-aware tracking is activated and features are provided
        if self.video.uncertainty_aware and features is not None:
            with torch.no_grad():
                uncer, _ = self.uncer_network(features.to(color.device))
                uncer = torch.clip(uncer, min=0.1) + 1e-3
                uncer_resized = F.interpolate(
                    uncer.unsqueeze(0).unsqueeze(0),
                    size=color.shape[-2:],
                    mode="bilinear",
                ).squeeze()
                data_rate = 1 + 1 * map_utils.compute_bias_factor(
                    self.config["mapping"]["uncertainty_params"]["train_frac_fix"], 0.8
                )
                uncer_resized = (uncer_resized - 0.1) * data_rate + 0.1
        else:
            uncer_resized = None

        viewpoint = Camera.init_from_dataset(
            self.frame_reader,
            data,
            self.projection_matrix,
        )
        viewpoint.compute_grad_mask(self.config)
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)

        opt_params = [
            {
                "params": [viewpoint.cam_rot_delta],
                "lr": self.config["mapping"]["Training"]["lr"]["cam_rot_delta"],
                "name": f"rot_{viewpoint.uid}",
            },
            {
                "params": [viewpoint.cam_trans_delta],
                "lr": self.config["mapping"]["Training"]["lr"]["cam_trans_delta"],
                "name": f"trans_{viewpoint.uid}",
            },
            {
                "params": [viewpoint.exposure_a],
                "lr": 0.01,
                "name": f"exposure_a_{viewpoint.uid}",
            },
            {
                "params": [viewpoint.exposure_b],
                "lr": 0.01,
                "name": f"exposure_b_{viewpoint.uid}",
            },
        ]

        pose_optimizer = torch.optim.Adam(opt_params)
        tracking_itr_num = 100  # This number is taken from monoGS
        for _ in range(tracking_itr_num):
            render_pkg = self._render(viewpoint, render_features=False)
            image, depth, opacity = (
                render_pkg["render"],
                render_pkg["depth"],
                render_pkg["opacity"],
            )
            pose_optimizer.zero_grad()
            loss_tracking = get_loss_tracking(
                self.config["mapping"],
                image,
                depth,
                opacity,
                viewpoint,
                uncertainty=uncer_resized,
            )
            loss_tracking.backward()

            with torch.no_grad():
                pose_optimizer.step()
                converged = update_pose(viewpoint)

            if converged:
                break

        w2c_refined = torch.eye(4, device=viewpoint.R.device)
        w2c_refined[:3, :3] = viewpoint.R
        w2c_refined[:3, 3] = viewpoint.T

        return w2c_refined

    """
    Map Optimization functions (init, online, final_refine)
    """
    def initialize_map_opt(self):
        viewpoint_stack = []
        viewpoint_id_stack = []
        for kf_idx in self.current_window:
            viewpoint = self.cameras[kf_idx]
            viewpoint_stack.append(viewpoint)
            viewpoint_id_stack.append(kf_idx)

        for mapping_iteration in range(self.init_itr_num):
            self.iteration_count += 1
            self.iterations_after_densify_or_reset += 1
            # randomly select a viewpoint from the first K keyframes
            cam_idx = np.random.choice(range(len(viewpoint_stack)))
            viewpoint = viewpoint_stack[cam_idx]
            kf_idx = viewpoint_id_stack[cam_idx]

            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )
            if not self.uncertainty_aware:
                loss_init = get_loss_mapping(
                    self.config["mapping"],
                    image,
                    depth,
                    viewpoint,
                    opacity,
                    initialization=True,
                )
            else:
                train_frac = self.uncer_params["train_frac_fix"]
                ssim_frac = self.uncer_params["train_frac_fix"]
                if self.config["mapping"]["full_resolution"]:
                    depth = F.interpolate(
                        depth.unsqueeze(0), viewpoint.depth.shape, mode="bicubic"
                    ).squeeze(0)

                current_uncertainty, loss_init = get_loss_mapping_uncertainty(
                    self.config["mapping"],
                    image,
                    depth,
                    viewpoint,
                    opacity,
                    self.uncer_network,
                    train_frac,
                    ssim_frac,
                    initialization=True,
                    tracker_weight=self._get_spatial_prior_weight(
                        viewpoint.uid, require_mature=False
                    ),
                )

                stride = self.config["mapping"]["uncertainty_params"]["reg_stride"]
                feature_buffer = [
                    viewpoint.features[::stride, ::stride].to(device=image.device),
                ]
                uncer_buffer = [
                    current_uncertainty[::stride, ::stride].unsqueeze(-1),
                ]
                loss_init += self.config["mapping"]["uncertainty_params"][
                    "reg_mult"
                ] * map_utils.compute_dino_regularization_loss(
                    uncer_buffer, feature_buffer
                )


            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss_init += 10 * isotropic_loss.mean()

            loss_init.backward()

            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )
                if mapping_iteration % self.init_gaussian_update == 0:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.init_gaussian_th,
                        self.init_gaussian_extent,
                        None,
                    )
                    self.iterations_after_densify_or_reset = 0

                if self.iteration_count == self.init_gaussian_reset:
                    self.gaussians.reset_opacity()
                    self.iterations_after_densify_or_reset = 0

                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(self.iteration_count)
                if self.keyframe_optimizers is not None:
                    self.keyframe_optimizers.step()
                    self.keyframe_optimizers.zero_grad(set_to_none=True)
                self._step_uncer_optimizer()


                self.frame_count_log[kf_idx] += 1

            self.occ_aware_visibility[kf_idx] = (n_touched > 0).long()
        self.printer.print("Initialized map", FontColor.MAPPER)

        # online plotting
        if self.online_plotting:
            plot_dir = self.save_dir + "/online_plots"
            suffix = "_init"
            for cur_idx in self.current_window:
                self.save_fig_everything(cur_idx, plot_dir, suffix)

        return render_pkg

    def map_opt_octree(
        self,
        current_window,
        iters: int = 15,
        initialization: bool = False,
        uniform_all: bool = False,
        final_refine: bool = False,
        train_munet: bool = True,
    ):
        viewpoint_stack, viewpoint_kf_idx_stack = [], []
        for kf_idx, viewpoint in self.cameras.items():
            if self.is_kf.get(kf_idx, False):
                viewpoint_stack.append(viewpoint)
                viewpoint_kf_idx_stack.append(kf_idx)

        n_total = len(viewpoint_stack)
        if n_total == 0 or iters <= 0:
            return

        cur_idx = (
            current_window[np.array(current_window).argmax()]
            if (current_window is not None and len(current_window) > 0)
            else viewpoint_kf_idx_stack[-1]
        )
        if self.online_plotting and not initialization and not uniform_all:
            plot_dir = self.save_dir + "/online_plots"
            self.save_fig_everything(cur_idx, plot_dir, "_before_opt")

        window_set = set(current_window) if current_window is not None else set()
        n_win = sum(1 for kf_idx in viewpoint_kf_idx_stack if kf_idx in window_set)
        n_hist = n_total - n_win

        if uniform_all or initialization or n_win == 0 or n_hist == 0:
            prob = np.full(n_total, 1.0 / n_total, dtype=np.float64)
        else:
            cur_window_prob = 0.5
            prob = np.array(
                [
                    (cur_window_prob / n_win)
                    if (kf_idx in window_set)
                    else ((1.0 - cur_window_prob) / n_hist)
                    for kf_idx in viewpoint_kf_idx_stack
                ],
                dtype=np.float64,
            )
            prob /= prob.sum()

        xyz_anchor = None
        cached_weights_map = {}
        if final_refine:
            xyz_anchor = self.gaussians.get_xyz.detach().clone()
            if self.uncertainty_aware:
                train_frac = self.config["mapping"]["uncertainty_params"].get("train_frac_fix", 0.3)
                data_rate = 1.0 + map_utils.compute_bias_factor(train_frac, 0.8)
                with torch.no_grad():
                    for vp, kf_i in zip(viewpoint_stack, viewpoint_kf_idx_stack):
                        if vp.features is None:
                            continue
                        u_m, _ = self.uncer_network(vp.features.to(self.device))
                        u_p = torch.clamp(u_m, min=0.1) + 1e-3
                        u_res = map_utils.resample_tensor_to_shape(
                            u_p, (vp.image_height, vp.image_width)
                        )
                        u_res = (u_res - 0.1) * data_rate + 0.1
                        raw_w = torch.clamp(0.5 / (u_res.unsqueeze(0) ** 2), max=1.0)
                        w_clean = torch.where(raw_w < 0.1, torch.zeros_like(raw_w), raw_w)
                        cached_weights_map[kf_i] = w_clean.to(dtype=torch.float16)

        iterator = tqdm(range(iters)) if (uniform_all and iters >= 50) else range(iters)
        for cur_iter in iterator:
            self.iteration_count += 1
            if final_refine and iters > 1:
                self.gaussians.update_learning_rate(cur_iter / float(iters - 1))

            if self.gaussians.optimizer is not None:
                self.gaussians.optimizer.zero_grad(set_to_none=True)
            if self.keyframe_optimizers is not None and not initialization:
                self.keyframe_optimizers.zero_grad(set_to_none=True)
            if self.uncertainty_aware and train_munet and not final_refine:
                self.uncer_optimizer.zero_grad(set_to_none=True)

            cam_idx = int(np.random.choice(n_total, p=prob))
            viewpoint = viewpoint_stack[cam_idx]
            kf_idx = viewpoint_kf_idx_stack[cam_idx]

            need_feat_render = self.uncertainty_aware and train_munet and not final_refine
            render_pkg = self._render(viewpoint, render_features=need_feat_render)
            if need_feat_render and viewpoint.features is not None:
                feat_16 = self.gaussians.project_features(viewpoint.features)
            else:
                feat_16 = None

            use_uncer_net = (
                self.uncer_network
                if (self.uncertainty_aware and (train_munet or final_refine))
                else None
            )
            prior_w = (
                self._get_spatial_prior_weight(kf_idx, require_mature=not final_refine)
                if (self.uncertainty_aware and train_munet and not final_refine)
                else None
            )
            _, loss_mapping = get_loss_octree_mapping(
                self.config["mapping"],
                render_pkg,
                viewpoint,
                feat_16,
                use_uncer_net,
                initialization=initialization,
                polish_rgb=True,
                freeze_uncertainty=(final_refine or not train_munet),
                cached_weights=cached_weights_map.get(kf_idx) if final_refine else None,
                cached_ref_depth=self.depth_dict.get(kf_idx) if final_refine else None,
                tracker_weight=prior_w,
            )

            # DINO variance regularization every 5th iter (online mapping only; MUNet is frozen in final_refine)
            if self.uncertainty_aware and train_munet and (not final_refine) and (cur_iter % 5 == 0):
                stride = self.config["mapping"]["uncertainty_params"]["reg_stride"]
                reg_mult = self.config["mapping"]["uncertainty_params"]["reg_mult"]
                reg_feats = [
                    viewpoint_stack[reg_idx].features.to(self.device)
                    for reg_idx in range(max(0, cam_idx - 2), min(n_total, cam_idx + 3))
                    if viewpoint_stack[reg_idx].features is not None
                ]
                if len(reg_feats) > 0:
                    feat_dim = reg_feats[0].shape[-1]
                    flat_feats = torch.stack(reg_feats).view(-1, feat_dim)
                    num_samples = min(
                        max(16, flat_feats.shape[0] // (stride ** 4)),
                        flat_feats.shape[0],
                    )
                    perm = torch.randperm(flat_feats.shape[0], device=self.device)[
                        :num_samples
                    ]
                    sampled_feature = flat_feats[perm].unsqueeze(0)
                    sampled_uncer, _ = self.uncer_network(sampled_feature)
                    loss_mapping = (
                        loss_mapping
                        + reg_mult
                        * map_utils.compute_dino_regularization_loss(
                            sampled_uncer, sampled_feature
                        )
                    )

            if loss_mapping.requires_grad:
                loss_mapping.backward()
                with torch.no_grad():
                    if self.gaussians.optimizer is not None:
                        self.gaussians.optimizer.step()
                        self.gaussians.clamp_params(
                            xyz_anchor=xyz_anchor, refine_mode=final_refine
                        )
                        self.gaussians.optimizer.zero_grad(set_to_none=True)
                    if self.keyframe_optimizers is not None and not initialization:
                        self.keyframe_optimizers.step()
                        self.keyframe_optimizers.zero_grad(set_to_none=True)
                    if not final_refine and train_munet:
                        self._step_uncer_optimizer()

            self.frame_count_log[kf_idx] = self.frame_count_log.get(kf_idx, 0) + 1
            if final_refine and self.config.get("gui", False) and (cur_iter + 1) % 2500 == 0:
                self._send_to_gui(cur_idx)

        del cached_weights_map
        del xyz_anchor
        if not initialization and not final_refine:
            self.gaussians.prune_low_opacity(min_logit=-2.2)
        self.gaussians.sync_local_from_world()

        if (
            current_window is not None
            and len(current_window) > 0
            and not initialization
            and not uniform_all
        ):
            self._update_occ_aware_visibility(current_window)

        if self.online_plotting and not initialization and not uniform_all:
            plot_dir = self.save_dir + "/online_plots"
            self.save_fig_everything(cur_idx, plot_dir, "_after_opt")

        if self.vis_uncertainty_online and not initialization and not uniform_all:
            self._vis_uncertainty_mask_all()

    def map_opt_online(self, current_window, iters=1):
        if len(current_window) == 0:
            raise ValueError("No keyframes in the current window")

        # Online plot before optimization
        cur_idx = current_window[np.array(current_window).argmax()]
        if self.online_plotting:
            plot_dir = self.save_dir + "/online_plots"
            suffix = "_before_opt"
            self.save_fig_everything(cur_idx, plot_dir, suffix)

        viewpoint_stack, viewpoint_kf_idx_stack = [], []
        for kf_idx, viewpoint in self.cameras.items():
            if self.is_kf[kf_idx]:
                viewpoint_stack.append(viewpoint)
                viewpoint_kf_idx_stack.append(kf_idx)

        n_total = len(viewpoint_stack)
        window_set = set(current_window)
        n_win = sum(1 for kf_idx in viewpoint_kf_idx_stack if kf_idx in window_set)
        n_hist = n_total - n_win
        if n_win == 0 or n_hist == 0:
            prob = np.full(n_total, 1.0 / n_total, dtype=np.float64)
        else:
            cur_window_prob = 0.5
            prob = np.array(
                [
                    (cur_window_prob / n_win)
                    if (kf_idx in window_set)
                    else ((1.0 - cur_window_prob) / n_hist)
                    for kf_idx in viewpoint_kf_idx_stack
                ],
                dtype=np.float64,
            )
            prob /= prob.sum()

        for cur_iter in range(iters):
            self.iteration_count += 1
            self.iterations_after_densify_or_reset += 1

            loss_mapping = 0

            cam_idx = np.random.choice(np.arange(len(viewpoint_stack)), p=prob)
            viewpoint = viewpoint_stack[cam_idx]
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )

            if self.config["mapping"]["full_resolution"]:
                depth = F.interpolate(
                    depth.unsqueeze(0), viewpoint.depth.shape, mode="bicubic"
                ).squeeze(0)
            if not self.uncertainty_aware:
                loss_mapping += get_loss_mapping(
                    self.config["mapping"], image, depth, viewpoint, opacity
                )
            else:
                train_frac = self.uncer_params["train_frac_fix"]
                ssim_frac = self.uncer_params["train_frac_fix"]

                (
                    current_uncertainty,
                    current_loss_mapping,
                ) = get_loss_mapping_uncertainty(
                    self.config["mapping"],
                    image,
                    depth,
                    viewpoint,
                    opacity,
                    self.uncer_network,
                    train_frac,
                    ssim_frac,
                    tracker_weight=self._get_spatial_prior_weight(
                        viewpoint_kf_idx_stack[cam_idx], require_mature=True
                    ),
                )
                loss_mapping += current_loss_mapping


                # Dino_regularization loss
                if self.iterations_after_densify_or_reset >= 20:
                    stride = self.config["mapping"]["uncertainty_params"]["reg_stride"]
                    reg_multi = self.config["mapping"]["uncertainty_params"]["reg_mult"]

                    viewpoint = viewpoint_stack[cam_idx]
                    feature_buffer = [
                        viewpoint_stack[reg_cam_idx].features.to(device=image.device)
                        for reg_cam_idx in range(
                            max(0, cam_idx - 2), min(len(viewpoint_stack), cam_idx + 3)
                        )
                    ]
                    feat_dim = feature_buffer[0].shape[-1]
                    feature_buffer = torch.stack(feature_buffer).view(-1, feat_dim)
                    num_samples = feature_buffer.shape[0] // (stride ** 4)
                    sampled_feature = feature_buffer[
                        torch.randperm(feature_buffer.shape[0])[:num_samples]
                    ].unsqueeze(0)
                    sampled_uncer, _ = self.uncer_network(sampled_feature)
                    loss_mapping += (
                        reg_multi
                        * map_utils.compute_dino_regularization_loss(
                            sampled_uncer, sampled_feature
                        )
                    )

            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss_mapping += 10 * isotropic_loss.mean()

            loss_mapping.backward()
            gaussian_split = False
            # Deinsifying / Pruning Gaussians
            with torch.no_grad():
                if cur_iter == iters - 1:
                    self._update_occ_aware_visibility(current_window)

                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )

                update_gaussian = (
                    self.iteration_count % self.gaussian_update_every
                    == self.gaussian_update_offset
                )
                if update_gaussian:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.gaussian_th,
                        self.gaussian_extent,
                        self.size_threshold,
                    )
                    gaussian_split = True
                    self.iterations_after_densify_or_reset = 0
                    self.printer.print("Densify and prune the Gaussians", FontColor.MAPPER)

                ## Opacity reset
                if (self.iteration_count % self.gaussian_reset) == 0 and (
                    not update_gaussian
                ):
                    self.printer.print(
                        "Resetting the opacity of non-visible Gaussians",
                        FontColor.MAPPER,
                    )
                    self.gaussians.reset_opacity_nonvisible([visibility_filter])
                    gaussian_split = True
                    self.iterations_after_densify_or_reset = 0

                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(self.iteration_count)
                if self.keyframe_optimizers is not None:
                    self.keyframe_optimizers.step()
                    self.keyframe_optimizers.zero_grad(set_to_none=True)
                self._step_uncer_optimizer()


            self.frame_count_log[viewpoint_kf_idx_stack[cam_idx]] += 1

        # Online plotting
        if self.online_plotting:
            plot_dir = self.save_dir + "/online_plots"
            suffix = "_after_opt"
            self.save_fig_everything(cur_idx, plot_dir, suffix)

        # online plot the uncertainty mask
        if self.vis_uncertainty_online:
            self._vis_uncertainty_mask_all()
        return gaussian_split

    def final_refine(self, iters=26000):
        self.printer.print("Starting final refinement", FontColor.MAPPER)

        # Do final update of depths and poses
        self._update_keyframes_from_frontend()

        if self.use_octree:
            all_valid_kfs = [
                kf_idx for kf_idx in self.cameras.keys() if self.is_kf.get(kf_idx, False)
            ]
            # Backfill unmapped static gaps (opacity < 0.5) & carve residual foreground ghosts using Final-BA poses + MUNet
            if self.uncertainty_aware and self._munet_trained:
                with torch.no_grad():
                    for kf_idx in all_valid_kfs:
                        vp = self.cameras[kf_idx]
                        occ_pkg = self._render(vp, render_features=False)
                        ren_op = occ_pkg["opacity"].squeeze(0)
                        ren_d = occ_pkg["depth"].squeeze(0)
                        ref_d = torch.as_tensor(vp.depth, dtype=torch.float32, device=self.device)
                        if ref_d.ndim == 3:
                            ref_d = ref_d.squeeze(0)
                        need_fill_or_carve = ((ren_op < 0.5) | (ren_d < 0.80 * ref_d)).float()
                        w_static = self._compute_static_weight(kf_idx, vp) * need_fill_or_carve
                        if vp.features is not None:
                            feat_16 = self.gaussians.project_features(vp.features)
                        else:
                            feat_16 = torch.zeros(
                                (
                                    max(1, vp.image_height // 14),
                                    max(1, vp.image_width // 14),
                                    self.gaussians.feat_dim,
                                ),
                                dtype=torch.float32,
                                device=self.device,
                            )
                        c2w = self._viewpoint_c2w(vp)
                        self.gaussians.fuse_keyframe(
                            vp, kf_idx, c2w, w_static, feat_16, allow_coarsen=False
                        )

            self.gaussians._refresh_optimizer()
            self._rebuild_keyframe_optimizers(all_valid_kfs)
            refine_iters = int(iters) if iters is not None else int(self.octree_final_iters)
            self.map_opt_octree(
                self.current_window,
                iters=refine_iters,
                initialization=False,
                uniform_all=True,
                final_refine=True,
            )
            if self.vis_uncertainty_online:
                self._vis_uncertainty_mask_all(is_final=True)
            if self.config["gui"] and len(self.current_window) > 0:
                self._send_to_gui(
                    self.current_window[np.array(self.current_window).argmax()]
                )
            self.printer.print("Final refinement done", FontColor.MAPPER)
            return

        random_viewpoint_stack, random_viewpoint_kf_idx_stack = [], []
        for kf_idx, viewpoint in self.cameras.items():
            if self.is_kf[kf_idx]:
                random_viewpoint_stack.append(viewpoint)
                random_viewpoint_kf_idx_stack.append(kf_idx)

        for _ in tqdm(range(iters)):
            self.iteration_count += 1
            self.iterations_after_densify_or_reset += 1

            loss_mapping = 0
            viewspace_point_tensor_acm = []
            visibility_filter_acm = []
            radii_acm = []
            n_touched_acm = []

            uncer_buffer, feature_buffer = [], []

            rand_idx = np.random.choice(range(len(random_viewpoint_stack)))
            random_viewpoint_kf_idxs = []

            viewpoint = random_viewpoint_stack[rand_idx]
            random_viewpoint_kf_idxs.append(random_viewpoint_kf_idx_stack[rand_idx])
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )
            if self.config["mapping"]["full_resolution"]:
                depth = F.interpolate(
                    depth.unsqueeze(0), viewpoint.depth.shape, mode="bicubic"
                ).squeeze(0)
            if not self.uncertainty_aware:
                loss_mapping += get_loss_mapping(
                    self.config["mapping"], image, depth, viewpoint, opacity
                )
            else:
                train_frac = self.uncer_params["train_frac_fix"]
                ssim_frac = self.uncer_params["train_frac_fix"]

                (
                    current_uncertainty,
                    loss_mapping_this_frame,
                ) = get_loss_mapping_uncertainty(
                    self.config["mapping"],
                    image,
                    depth,
                    viewpoint,
                    opacity,
                    self.uncer_network,
                    train_frac,
                    ssim_frac,
                    tracker_weight=self._get_spatial_prior_weight(
                        random_viewpoint_kf_idx_stack[rand_idx], require_mature=False
                    ),
                )
                loss_mapping += loss_mapping_this_frame


                stride = self.config["mapping"]["uncertainty_params"]["reg_stride"]
                uncer_buffer.append(
                    current_uncertainty[::stride, ::stride].unsqueeze(-1)
                )
                feature_buffer.append(
                    viewpoint.features[::stride, ::stride].to(device=image.device)
                )

            if self.uncertainty_aware and self.iterations_after_densify_or_reset >= 200:
                stride = self.config["mapping"]["uncertainty_params"]["reg_stride"]
                reg_multi = self.config["mapping"]["uncertainty_params"]["reg_mult"]
                viewpoint = random_viewpoint_stack[rand_idx]
                feature_buffer = [
                    random_viewpoint_stack[reg_cam_idx].features.to(device=image.device)
                    for reg_cam_idx in range(
                        max(0, rand_idx - 2),
                        min(len(random_viewpoint_stack), rand_idx + 3),
                    )
                ]
                feat_dim = feature_buffer[0].shape[-1]
                feature_buffer = torch.stack(feature_buffer).view(-1, feat_dim)
                num_samples = feature_buffer.shape[0] // (stride ** 4)
                sampled_feature = feature_buffer[
                    torch.randperm(feature_buffer.shape[0])[:num_samples]
                ].unsqueeze(0)
                sampled_uncer, _ = self.uncer_network(sampled_feature)
                loss_mapping += reg_multi * map_utils.compute_dino_regularization_loss(
                    sampled_uncer, sampled_feature
                )

            viewspace_point_tensor_acm.append(viewspace_point_tensor)
            visibility_filter_acm.append(visibility_filter)
            radii_acm.append(radii)
            n_touched_acm.append(n_touched)

            scaling = self.gaussians.get_scaling
            isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
            loss_mapping += 10 * isotropic_loss.mean()
            loss_mapping.backward()

            with torch.no_grad():
                self.gaussians.optimizer.step()
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(self.iteration_count)
                # Optimize the exposure compensation
                if self.keyframe_optimizers is not None:
                    self.keyframe_optimizers.step()
                    self.keyframe_optimizers.zero_grad(set_to_none=True)
                self._step_uncer_optimizer()


            for kf_idx in random_viewpoint_kf_idxs:
                self.frame_count_log[kf_idx] += 1

        if self.vis_uncertainty_online:
            self._vis_uncertainty_mask_all(is_final=True)
        
        if self.config['gui']:
            self._send_to_gui(self.current_window[np.array(self.current_window).argmax()])

        self.printer.print("Final refinement done", FontColor.MAPPER)

    """
    Viusalization functions
    """

    @torch.no_grad()
    def _get_uncertainty_ssim_loss_vis(
        self, gt_image: torch.Tensor, rendered_img: torch.Tensor, opacity: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculates and visualizes the SSIM-based uncertainty loss.
        Note that this is the Nerf-on-the-go version of SSIM. Only use this for visualization.

        Parameters:
        - gt_image (torch.Tensor): Ground truth image.
        - rendered_img (torch.Tensor): Rendered image from the model.
        - opacity (torch.Tensor): Opacity values for the rendered image.

        Returns:
        - torch.Tensor: Nerf-on-the-go version of SSIM-based uncertainty loss map (scaled).
        """
        ssim_frac = self.uncer_params["train_frac_fix"]
        l, c, s = map_utils.compute_ssim_components(
            gt_image,
            rendered_img,
            window_size=self.config["mapping"]["uncertainty_params"][
                "ssim_window_size"
            ],
        )
        ssim_loss = torch.clip(
            (100 + 900 * map_utils.compute_bias_factor(ssim_frac, 0.8))
            * (1 - l)
            * (1 - s)
            * (1 - c),
            max=5.0,
        )
        median_filter = MedianPool2d(
            kernel_size=self.config["mapping"]["uncertainty_params"][
                "ssim_median_filter_size"
            ],
            stride=1,
            padding=0,
            same=True,
        )
        ssim_loss = (
            median_filter(ssim_loss.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
        )
        opacity_th = self.config["mapping"]["uncertainty_params"][
            "opacity_th_for_uncer_loss"
        ]
        ssim_loss[opacity < opacity_th] = 0

        return ssim_loss

    @torch.no_grad()
    def get_viewpoint_uncertainty_no_grad(self, viewpoint: Camera):
        """
        Compute the uncertainty for a given viewpoint without gradient computation.
        Returns (stm, ltm) all as resized, adjusted tensors.
        """
        target_shape = (viewpoint.image_height, viewpoint.image_width)
        if not self.uncertainty_aware or viewpoint.features is None:
            ones = torch.ones(target_shape, dtype=torch.float32, device=self.device)
            return ones, ones

        features = viewpoint.features.to(self.device)
        train_frac = self.uncer_params["train_frac_fix"]
        data_rate = 1 + map_utils.compute_bias_factor(train_frac, 0.8)

        def _process(raw):
            raw = torch.clip(raw, min=0.1) + 1e-3
            resized = map_utils.resample_tensor_to_shape(raw, target_shape)
            adjusted = (resized - 0.1) * data_rate + 0.1
            return adjusted ** 2

        with getattr(self.video, "uncer_lock", Lock()):
            u_fast, _ = self.uncer_network(features)
            stm = _process(u_fast)
            uncer_inv = getattr(self.video, "uncertainties_inv", None)
            if uncer_inv is not None:
                # Read the actual BA weights (uncertainties_inv) which range from 0.01 (dynamic) to 1.0 (static)
                w_uncer = uncer_inv[viewpoint.uid].to(self.device)
                ltm_raw = 1.0 - w_uncer
                ltm = map_utils.resample_tensor_to_shape(ltm_raw, target_shape)
            else:
                ltm = torch.zeros(target_shape, dtype=torch.float32, device=self.device)

        return stm, ltm

    @torch.no_grad()
    def save_fig_everything(self, keyframe_idx: int, plot_dir: str, suffix: str = "", depth_max: float = 10.0, metrics: dict = None, precomputed_render: dict = None):
        """
        Saves various visualizations for a specific keyframe.

        This function renders the scene from a given viewpoint, compares the rendered image
        and depth to ground truth, calculates quality metrics, and saves visualizations.
        If uncertainty-aware mode is enabled, it also includes uncertainty visualizations.

        Parameters:
        - keyframe_idx (int): Index of the keyframe to visualize.
        - plot_dir (str): Directory where the visualizations will be saved.
        - suffix (str, optional): Additional string to append to the saved filename. Defaults to "".
                                  The saved image will be named as "{keyframe_idx}{suffix}.png".
        - depth_max (float, optional): Maximum depth value for visualization. Defaults to 10.0.
        """
        viewpoint = self.cameras[keyframe_idx]
        if precomputed_render is None:
            render_pkg = self._render(
                viewpoint, render_features=False, render_feature_rgb=self.use_octree
            )
        else:
            render_pkg = precomputed_render
        (rendered_img, rendered_depth,) = (
            render_pkg["render"].detach(),
            render_pkg["depth"].detach(),
        )
        feat_rgb = render_pkg.get("feat_rgb")
        if feat_rgb is not None:
            feat_rgb = torch.clamp(feat_rgb.detach(), 0.0, 1.0)
        if self.config["mapping"]["full_resolution"]:
            rendered_depth = F.interpolate(
                rendered_depth.unsqueeze(0), viewpoint.depth.shape, mode="bicubic"
            ).squeeze(0)
        gt_image = viewpoint.original_image
        gt_depth = viewpoint.depth

        rendered_img = torch.clamp(rendered_img, 0.0, 1.0)
        gt = (gt_image.cpu().numpy().transpose((1, 2, 0)) * 255).astype(np.uint8)
        pred = (rendered_img.detach().cpu().numpy().transpose((1, 2, 0)) * 255).astype(
            np.uint8
        )
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)
        mask = gt_image > 0
        psnr_score = psnr(
            (rendered_img[mask]).unsqueeze(0), (gt_image[mask]).unsqueeze(0)
        )
        diff_rgb=np.abs(gt - pred)
        diff_depth_l1 = torch.abs(rendered_depth.detach().cpu() - gt_depth)
        diff_depth_l1 = diff_depth_l1 * (gt_depth > 0)
        depth_l1 = diff_depth_l1.sum() / (gt_depth > 0).sum()
        diff_depth_l1 = diff_depth_l1.cpu().squeeze(0)

        if self.uncertainty_aware:
            # Add plotting 2x3 grid with additional figures for uncertainty
            u_map, u_track = self.get_viewpoint_uncertainty_no_grad(viewpoint)
            u_map = u_map.cpu().squeeze(0)
            u_track = u_track.cpu().squeeze(0)

            if feat_rgb is None:
                # Legacy fallback when semantic octree feature map is unavailable
                opacity = render_pkg["opacity"].detach().squeeze()
                ssim_loss = self._get_uncertainty_ssim_loss_vis(
                    gt_image, rendered_img, opacity
                )
                ssim_loss = ssim_loss.cpu().squeeze(0)
            else:
                ssim_loss = None
        else:
            # All white
            u_map = torch.ones_like(rendered_img[0])
            u_track = torch.ones_like(rendered_img[0])
            ssim_loss = torch.ones_like(rendered_img[0]) if feat_rgb is None else None

        # Make the plot
        # Determine Plot Aspect Ratio
        aspect_ratio = gt_image.shape[2] / gt_image.shape[1]
        fig_height = 8
        fig_width = 12
        fig_width = fig_width * aspect_ratio

        # Plot 2x3 grid: GT RGB, Rendered RGB, Rendered Feature Map (PCA), Depth, u_map, u_track
        fig, axs = plt.subplots(2, 3, figsize=(fig_width, fig_height))
        axs[0, 0].imshow(gt_image.cpu().permute(1, 2, 0))
        axs[0, 0].set_title("Ground Truth RGB", fontsize=16)
        
        axs[0, 1].imshow(rendered_img.cpu().permute(1, 2, 0))
        if metrics is not None:
            psnr_val = metrics.get('psnr', 0.0)
            ssim_val = metrics.get('ssim', 0.0)
            lpips_val = metrics.get('lpips', 0.0)
            axs[0, 1].set_title(f"Rendered RGB\nPSNR: {psnr_val:.2f}, SSIM: {ssim_val:.3f}, LPIPS: {lpips_val:.3f}", fontsize=12)
        else:
            axs[0, 1].set_title("Rendered RGB, PSNR: {:.2f}".format(psnr_score.item()), fontsize=16)
        
        if feat_rgb is not None:
            axs[0, 2].imshow(feat_rgb.cpu().permute(1, 2, 0))
            axs[0, 2].set_title("Rendered Feature Map (PCA)", fontsize=16)
        else:
            axs[0, 2].imshow(ssim_loss, cmap='jet', vmin=0, vmax=5)
            axs[0, 2].set_title("SSIM Loss", fontsize=16)

        # Plot the rendered depth
        axs[1, 0].imshow(rendered_depth.cpu().squeeze(), cmap='jet', vmin=0, vmax=depth_max)
        axs[1, 0].set_title("Rendered Depth", fontsize=16)
        
        axs[1, 1].imshow(u_map, cmap='jet', vmin=0, vmax=5)
        axs[1, 1].set_title("Mapping Uncertainty", fontsize=16)
        
        axs[1, 2].imshow(u_track, cmap='jet', vmin=0, vmax=1.0)
        axs[1, 2].set_title("Tracking Uncertainty", fontsize=16)
        
        for i in range(2):
            for j in range(3):
                axs[i, j].axis('off')
                axs[i, j].grid(False)

        frame_idx = int(self.video.timestamp[keyframe_idx])
        fig.suptitle(f"Key Frame idx ({keyframe_idx}), Frame idx ({frame_idx}), Plot{suffix}", y=0.95, fontsize=20)
        fig.tight_layout()

        os.makedirs(plot_dir, exist_ok=True)
        save_path = os.path.join(plot_dir, f"video_idx_{keyframe_idx}_kf_idx_{frame_idx}{suffix}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()

    def save_all_kf_figs(
        self,
        save_dir: str,
        iteration: Union[str, float] ="after_refine",
    ): 
        """
        Save figures for all keyframes in the specified directory.

        This function saves figures for each keyframe in the video sequence,
        creates a directory for plots, and generates a gif from the saved figures.

        Args:
            save_dir (str): The base directory where figures will be saved.
            iteration (Union[str, float]): A string or float representing the 
                                        iteration or stage of the process. 
                                        Default is "after_refine".
        """
        video_idxs = self.video_idxs

        plot_dir = os.path.join(save_dir, "plots_" + iteration)
        mkdir_p(plot_dir)

        for kf_idx in video_idxs:
            self.save_fig_everything(kf_idx, plot_dir)
        # Create gif (duration=300ms -> 3.3 fps)
        create_gif_from_directory(plot_dir, plot_dir + '/output.gif', duration=300, online=True)

    @torch.no_grad()
    def eval_mapping_metrics(self, suffix="", plot_dir=None):
        import json
        import csv
        from thirdparty.gaussian_splatting.utils.image_utils import psnr
        from thirdparty.gaussian_splatting.utils.loss_utils import ssim_masked
        
        step_name = f" ({suffix})" if suffix else ""
        self.printer.print(f"Evaluating Mapping Metrics{step_name}...", FontColor.INFO)
        
        if plot_dir is not None:
            from thirdparty.gaussian_splatting.utils.system_utils import mkdir_p
            mkdir_p(plot_dir)
        
        import lpips as lpips_lib
        cal_lpips = lpips_lib.LPIPS(net="alex", spatial=True).to(self.device)
        psnr_array, ssim_array, lpips_array = [], [], []
        
        dataset_root = self.config["data"]["input_folder"]
        mask_folder = os.path.join(dataset_root, "mask_final")
        
        for kf_idx in self.video_idxs:
            viewpoint = self.cameras[kf_idx]
            render_pkg = self._render(
                viewpoint,
                render_features=False,
                render_feature_rgb=(plot_dir is not None and self.use_octree),
            )
            rendered_img = torch.clamp(render_pkg["render"].detach(), 0.0, 1.0)
            gt_image = viewpoint.original_image
            
            # Load dynamic mask (1 for dynamic object, 0 for background)
            # We want to evaluate metrics on the background (unmasked) pixels
            color_path = self.frame_reader.color_paths[viewpoint.uid]
            filename = os.path.basename(color_path)
            # The new masks are always saved as .png to avoid compression artifacts
            mask_filename = os.path.splitext(filename)[0] + ".png"
            mask_path = os.path.join(mask_folder, mask_filename)
            
            mask = None
            if os.path.exists(mask_path):
                # Load mask, assume 255/1 is dynamic object
                loaded_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if loaded_mask is not None:
                    # Invert mask: True for background (pixels to keep), False for dynamic object
                    mask = (loaded_mask == 0)
                    mask = torch.from_numpy(mask).to(self.device)
                    # Resize mask if config expects lower resolution
                    if not self.config["mapping"]["full_resolution"]:
                        mask = mask.unsqueeze(0).unsqueeze(0).float()
                        mask = F.interpolate(mask, size=(gt_image.shape[1], gt_image.shape[2]), mode="nearest").squeeze() > 0.5
            
            if mask is None:
                # If no mask, assume all pixels are valid (static background)
                mask = torch.ones((gt_image.shape[1], gt_image.shape[2]), dtype=torch.bool, device=self.device)
                
            if mask.sum() == 0:
                # The whole image is masked out, skip metric calculation
                continue
            
            psnr_score = psnr(rendered_img[:, mask].unsqueeze(0), gt_image[:, mask].unsqueeze(0)).item()
            
            # SSIM: sliding-window metric, must compute on full image then average over background
            ssim_score = ssim_masked(rendered_img.unsqueeze(0), gt_image.unsqueeze(0), mask)
            
            # LPIPS: use spatial=True to get per-pixel map [1, 1, H, W], then mask at averaging
            # Input must be in [-1, 1] for lpips library
            lpips_map = cal_lpips(rendered_img.unsqueeze(0) * 2 - 1, gt_image.unsqueeze(0) * 2 - 1)  # [1, 1, H, W]
            # Safety: LPIPS spatial map may differ slightly in resolution from the input
            if lpips_map.shape[2:] != (mask.shape[0], mask.shape[1]):
                lpips_map = F.interpolate(lpips_map, size=(mask.shape[0], mask.shape[1]), mode='bilinear', align_corners=False)
            lpips_score = lpips_map.squeeze()[mask].mean().item()
            
            psnr_array.append(psnr_score)
            ssim_array.append(ssim_score)
            lpips_array.append(lpips_score)
            
            if plot_dir is not None:
                metrics = {
                    'psnr': psnr_score,
                    'ssim': ssim_score,
                    'lpips': lpips_score
                }
                self.save_fig_everything(kf_idx, plot_dir, metrics=metrics, precomputed_render=render_pkg)
            
        mean_psnr = float(np.mean(psnr_array)) if psnr_array else 0.0
        mean_ssim = float(np.mean(ssim_array)) if ssim_array else 0.0
        mean_lpips = float(np.mean(lpips_array)) if lpips_array else 0.0
        
        self.printer.print(f'Mapping{step_name} - Mean PSNR: {mean_psnr:.4f}, SSIM: {mean_ssim:.4f}, LPIPS: {mean_lpips:.4f}', FontColor.INFO)
        
        # Save to csv
        csv_name = f"mapping_metrics_{suffix}.csv" if suffix else "mapping_metrics.csv"
        metrics_csv = os.path.join(self.save_dir, csv_name)
        with open(metrics_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["PSNR", "SSIM", "LPIPS"])
            writer.writerow([mean_psnr, mean_ssim, mean_lpips])
            
        if plot_dir is not None:
            from src.utils.plot_utils import create_gif_from_directory
            create_gif_from_directory(plot_dir, plot_dir + '/output.gif', duration=300, online=True)

    @torch.no_grad()
    def _vis_uncertainty_mask_all(self, n_rows=9, n_cols=8, is_final=False):
        """Used to inspect the uncertainty"""
        assert (
            n_rows % 3 == 0
        )  # one row for imgs, one for u_map, one for u_track

        n_img = int(n_rows * n_cols / 3)
        if n_img >= len(self.cameras):
            keyframe_idxs = list(self.cameras.keys())
        else:
            keyframe_idxs = (
                list(self.cameras.keys())[:n_cols]
                + list(self.cameras.keys())[-(n_img - n_cols) :]
            )

        h = self.cameras[keyframe_idxs[0]].image_height
        w = self.cameras[keyframe_idxs[0]].image_width
        all_white = (np.ones((h, w, 3)) * 255).astype(np.uint8)

        aspect_ratio = w / h
        fig_height = 8
        fig_width = 8.5
        fig, axs = plt.subplots(
            n_rows,
            n_cols,
            figsize=(n_cols * fig_width * aspect_ratio, n_rows * fig_height),
        )
        for i in range(0, n_rows // 3):
            for j in range(n_cols):
                idx = i * n_cols + j
                if idx >= len(keyframe_idxs):
                    axs[3 * i, j].imshow(all_white)
                    axs[3 * i + 1, j].imshow(all_white)
                    axs[3 * i + 2, j].imshow(all_white)
                else:
                    viewpoint = self.cameras[keyframe_idxs[idx]]
                    rgb = viewpoint.original_image.cpu().permute(1, 2, 0).numpy()
                    rgb = (rgb * 255.0).astype(np.uint8)
                    uncer_map, uncer_track = self.get_viewpoint_uncertainty_no_grad(viewpoint)
                    uncer_map = uncer_map.cpu().squeeze(0)
                    uncer_track = uncer_track.cpu().squeeze(0)

                    axs[3 * i, j].imshow(rgb)
                    if keyframe_idxs[idx] in self.current_window:
                        # used for highlight
                        rect = patches.Rectangle(
                            (0, 0),
                            1,
                            1,
                            linewidth=30,
                            edgecolor="red",
                            facecolor="none",
                            transform=axs[3 * i, j].transAxes,
                        )
                        axs[3 * i, j].add_patch(rect)
                    axs[3 * i + 1, j].imshow(
                        uncer_map, cmap="jet", vmin=0, vmax=5
                    )
                    axs[3 * i + 1, j].grid(False)
                    axs[3 * i + 2, j].imshow(
                        uncer_track, cmap="jet", vmin=0, vmax=1.0
                    )
                    axs[3 * i + 2, j].grid(False)
                axs[3 * i, j].axis("off")
                axs[3 * i + 1, j].axis("off")
                axs[3 * i + 2, j].axis("off")

        fig.tight_layout()
        cur_idx = self.current_window[np.array(self.current_window).argmax()]
        os.makedirs(os.path.join(self.save_dir, "online_uncer"), exist_ok=True)
        if is_final:
            save_path = os.path.join(
                self.save_dir, "online_uncer", f"after_final_refine.png"
            )
        else:
            save_path = os.path.join(self.save_dir, "online_uncer", f"{cur_idx}.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

    def _stream_showcase_frame(self, video_idx: int, frame_idx: int):
        """
        Streams a single frame to the showcase video.
        This completely eliminates the need to save .ply files to disk.
        """
        import cv2
        import numpy as np
        import torch
        import imgviz
        from src.utils.camera_utils import Camera
        from src.utils.datasets import load_img_feature
        
        output_path = os.path.join(self.save_dir, "showcase_video.mp4")

        # 1. Retrieve GT color
        _, color_data, _, _ = self.frame_reader[frame_idx]
        gt_color = color_data.to(self.device).squeeze()
        H_orig, W_orig = gt_color.shape[1], gt_color.shape[2]

        # 2. Get pose
        c2w = self.video.get_pose(video_idx, self.device)
        w2c = torch.inverse(c2w)

        # 3. Load features
        load_feature_suffix = "full" if self.config["mapping"]["full_resolution"] else ""
        features = None
        dino_shared = getattr(self.video, "dino_feats", None)
        if (
            not self.config["mapping"]["full_resolution"]
            and dino_shared is not None
            and video_idx < dino_shared.shape[0]
        ):
            cached_feat = dino_shared[video_idx]
            if bool(cached_feat.any()):
                features = cached_feat.clone().to(self.device)
        if features is None:
            try:
                features = load_img_feature(
                    frame_idx, self.save_dir, suffix=load_feature_suffix
                ).to(self.device)
            except Exception:
                features = None

        camera_data = {
            "idx": video_idx,
            "gt_color": gt_color,
            "est_depth": np.zeros((H_orig, W_orig)),
            "est_pose": w2c,
            "features": features,
        }
        camera = Camera.init_from_dataset(
            self.frame_reader,
            camera_data,
            self.projection_matrix,
            full_resol=self.config["mapping"]["full_resolution"],
        )
        camera.update_RT(camera.R_gt, camera.T_gt)

        # --- SPECTATOR VIEW (TRAILING BEHIND, EXACT SAME LEVEL) ---
        spectator_c2w = c2w.clone()
        
        T_offset = torch.eye(4, device=self.device)
        # Very close behind the camera (-0.1m back), exact same height (0.0)
        T_offset[0:3, 3] = torch.tensor([0.0, 0.0, -0.1], device=self.device)
        
        spectator_c2w = spectator_c2w @ T_offset
        spectator_w2c = torch.inverse(spectator_c2w)
        
        spectator_camera_data = camera_data.copy()
        spectator_camera_data["est_pose"] = spectator_w2c
        spectator_camera = Camera.init_from_dataset(
            self.frame_reader, spectator_camera_data, self.projection_matrix, 
            full_resol=self.config["mapping"]["full_resolution"]
        )
        spectator_camera.update_RT(spectator_camera.R_gt, spectator_camera.T_gt)
        
        with torch.no_grad():
            spectator_render = self._render(spectator_camera, render_features=False)["render"]
            
        spec_img = spectator_render.detach().cpu().permute(1, 2, 0).numpy()
        spec_img = (np.clip(spec_img, 0, 1) * 255).astype(np.uint8)
        
        target_h = 1080
        scale_factor = target_h / H_orig
        target_w = int(W_orig * scale_factor)
        spec_img_resized = cv2.resize(spec_img, (target_w, target_h))
        
        # Project trajectory onto spectator view
        traj_pts = []
        for past_vid in self.video_idxs:
            if past_vid <= video_idx:
                past_c2w = self.video.get_pose(past_vid, self.device)
                traj_pts.append(past_c2w[:3, 3].cpu().numpy())
            
        if len(traj_pts) > 1:
            traj_pts = np.vstack(traj_pts)
            pts_hmg = np.hstack([traj_pts, np.ones((traj_pts.shape[0], 1))])
            pts_cam = (spectator_w2c.cpu().numpy() @ pts_hmg.T).T[:, :3]
            
            valid = pts_cam[:, 2] > 0.01
            u = (pts_cam[:, 0] * spectator_camera.fx / np.clip(pts_cam[:, 2], 1e-5, None)) + spectator_camera.cx
            v = (pts_cam[:, 1] * spectator_camera.fy / np.clip(pts_cam[:, 2], 1e-5, None)) + spectator_camera.cy
            
            u = u * (target_w / W_orig)
            v = v * (target_h / H_orig)
            points_2d = np.stack([u, v], axis=-1).astype(np.int32)
            
            for i in range(1, len(points_2d)):
                if valid[i] and valid[i-1]:
                    cv2.line(spec_img_resized, tuple(points_2d[i-1]), tuple(points_2d[i]), (0, 255, 0), 2, cv2.LINE_AA)
            
        # Draw current camera frustum
        s = 0.08
        frustum_local = np.array([
            [0.0, 0.0, 0.0],
            [s, s, s*2],
            [-s, s, s*2],
            [-s, -s, s*2],
            [s, -s, s*2]
        ])
        
        frustum_hmg = np.hstack([frustum_local, np.ones((5, 1))])
        frustum_world = (c2w.cpu().numpy() @ frustum_hmg.T).T[:, :3]
        frustum_world_hmg = np.hstack([frustum_world, np.ones((5, 1))])
        frustum_cam = (spectator_w2c.cpu().numpy() @ frustum_world_hmg.T).T[:, :3]
        
        valid_frustum = frustum_cam[:, 2] > 0.01
        u_f = (frustum_cam[:, 0] * spectator_camera.fx / np.clip(frustum_cam[:, 2], 1e-5, None)) + spectator_camera.cx
        v_f = (frustum_cam[:, 1] * spectator_camera.fy / np.clip(frustum_cam[:, 2], 1e-5, None)) + spectator_camera.cy
        
        u_f = u_f * (target_w / W_orig)
        v_f = v_f * (target_h / H_orig)
        pts_f = np.stack([u_f, v_f], axis=-1).astype(np.int32)
        
        if np.all(valid_frustum):
            color = (0, 165, 255)
            thickness = 2
            for i in range(1, 5):
                cv2.line(spec_img_resized, tuple(pts_f[0]), tuple(pts_f[i]), color, thickness, cv2.LINE_AA)
            cv2.line(spec_img_resized, tuple(pts_f[1]), tuple(pts_f[2]), color, thickness, cv2.LINE_AA)
            cv2.line(spec_img_resized, tuple(pts_f[2]), tuple(pts_f[3]), color, thickness, cv2.LINE_AA)
            cv2.line(spec_img_resized, tuple(pts_f[3]), tuple(pts_f[4]), color, thickness, cv2.LINE_AA)
            cv2.line(spec_img_resized, tuple(pts_f[4]), tuple(pts_f[1]), color, thickness, cv2.LINE_AA)
        elif len(traj_pts) > 0 and valid[-1]:
            cv2.circle(spec_img_resized, tuple(points_2d[-1]), 6, (0, 0, 255), -1, cv2.LINE_AA)

        # --- EGOCENTRIC GRID (RIGHT SIDE) ---
        with torch.no_grad():
            render_pkg = self._render(
                camera, render_features=False, render_feature_rgb=self.use_octree
            )
        rendered_image = render_pkg["render"]
        feat_rgb_t = render_pkg.get("feat_rgb")

        gt_img = gt_color.cpu().permute(1, 2, 0).numpy()
        gt_img = (np.clip(gt_img, 0, 1) * 255).astype(np.uint8)

        rend_img = rendered_image.detach().cpu().permute(1, 2, 0).numpy()
        rend_img = (np.clip(rend_img, 0, 1) * 255).astype(np.uint8)

        if feat_rgb_t is not None:
            feat_img = feat_rgb_t.detach().cpu().permute(1, 2, 0).numpy()
            feat_img = (np.clip(feat_img, 0, 1) * 255).astype(np.uint8)
            rend_depth = render_pkg["depth"].detach().cpu().squeeze().numpy()
            valid_d = rend_depth[rend_depth > 0]
            d_max = float(np.clip(np.percentile(valid_d, 98), 2.0, 50.0)) if valid_d.size > 0 else 10.0
            depth_colored = imgviz.depth2rgb(rend_depth, min_value=0.0, max_value=d_max, colormap="jet")
        else:
            feat_img = None
            depth_colored = None

        if features is not None and self.uncertainty_aware:
            try:
                uncer_map, uncer_track = self.get_viewpoint_uncertainty_no_grad(camera)
                uncer_m = uncer_map.cpu().squeeze().numpy()
                uncer_m_colored = imgviz.depth2rgb(uncer_m, min_value=0.0, max_value=5.0, colormap="jet")
                uncer_t = uncer_track.cpu().squeeze().numpy()
            except Exception:
                uncer_m_colored = np.zeros_like(gt_img)
                uncer_t = np.zeros((H_orig, W_orig), dtype=np.float32)
        else:
            uncer_m_colored = np.zeros_like(gt_img)
            uncer_t = np.zeros((H_orig, W_orig), dtype=np.float32)

        grid_w_total = 720
        pad_left = 40
        half_w = grid_w_total // 2
        n_rows_right = 3 if feat_img is not None else 2
        half_h = min(int(half_w * (H_orig / W_orig)), target_h // n_rows_right)
        
        gt_img = cv2.resize(gt_img, (half_w, half_h))
        rend_img = cv2.resize(rend_img, (half_w, half_h))
        uncer_t_resized = cv2.resize(uncer_t, (half_w, half_h))
        uncer_m_colored = cv2.resize(uncer_m_colored, (half_w, half_h))

        # Overlay tracking uncertainty as semi-transparent red on original image
        uncer_t_alpha = np.clip(uncer_t_resized, 0, 1)[..., np.newaxis]
        alpha = uncer_t_alpha * 0.6  # Max opacity of 60%
        red_canvas = np.zeros_like(gt_img)
        red_canvas[:, :, 0] = 255  # Red channel in RGB
        
        uncer_t_overlay = (gt_img * (1 - alpha) + red_canvas * alpha).astype(np.uint8)

        top_row = np.hstack((gt_img, rend_img))
        bot_row = np.hstack((uncer_t_overlay, uncer_m_colored))
        if feat_img is not None:
            depth_colored = cv2.resize(depth_colored, (half_w, half_h))
            feat_img = cv2.resize(feat_img, (half_w, half_h))
            mid_row = np.hstack((depth_colored, feat_img))
            right_grid_tight = np.vstack((top_row, mid_row, bot_row))
        else:
            right_grid_tight = np.vstack((top_row, bot_row))
        
        right_canvas = np.zeros((target_h, grid_w_total + pad_left, 3), dtype=np.uint8)
        y_offset = (target_h - right_grid_tight.shape[0]) // 2
        right_canvas[y_offset:y_offset+right_grid_tight.shape[0], pad_left:pad_left+grid_w_total] = right_grid_tight

        composite = np.hstack((spec_img_resized, right_canvas))

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale_main = 0.8
        font_scale_small = 0.5
        thick_main = 2
        thick_small = 1

        def _put_label(img, text, pos, scale, thick):
            cv2.putText(img, text, pos, font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(img, text, pos, font, scale, (255, 255, 255), thick, cv2.LINE_AA)

        _put_label(composite, '3D Map Construction (Final Refined Map)', (20, 40), font_scale_main, thick_main)
        _put_label(composite, 'Ground Truth', (target_w + pad_left + 10, y_offset + 20), font_scale_small, thick_small)
        _put_label(composite, 'Rendered Image', (target_w + pad_left + half_w + 10, y_offset + 20), font_scale_small, thick_small)
        if feat_img is not None:
            _put_label(composite, 'Rendered Depth', (target_w + pad_left + 10, y_offset + half_h + 20), font_scale_small, thick_small)
            _put_label(composite, 'Rendered Feature Map (PCA)', (target_w + pad_left + half_w + 10, y_offset + half_h + 20), font_scale_small, thick_small)
            _put_label(composite, 'Tracking Uncertainty', (target_w + pad_left + 10, y_offset + 2 * half_h + 20), font_scale_small, thick_small)
            _put_label(composite, 'Mapping Uncertainty', (target_w + pad_left + half_w + 10, y_offset + 2 * half_h + 20), font_scale_small, thick_small)
        else:
            _put_label(composite, 'Tracking Uncertainty', (target_w + pad_left + 10, y_offset + half_h + 20), font_scale_small, thick_small)
            _put_label(composite, 'Mapping Uncertainty', (target_w + pad_left + half_w + 10, y_offset + half_h + 20), font_scale_small, thick_small)
        
        info_text = f'KF {video_idx} | Frame {frame_idx} | Gaussians: {self.gaussians.get_xyz.shape[0]}'
        cv2.putText(composite, info_text, (20, target_h - 20), font, font_scale_main, (200, 255, 200), thick_main, cv2.LINE_AA)

        composite_bgr = cv2.cvtColor(composite, cv2.COLOR_RGB2BGR)

        if self.showcase_video_writer is None:
            h, w = composite_bgr.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.showcase_video_writer = cv2.VideoWriter(output_path, fourcc, 5, (w, h))

        self.showcase_video_writer.write(composite_bgr)
        
    def generate_refined_showcase_video(self):
        """
        Streams a single pass of the showcase video after final refinement.
        Uses the fully refined map and uncertainties.
        """
        self.printer.print("Generating showcase video (Final Refined)...", FontColor.MAPPER)
        for video_idx, frame_idx in tqdm(zip(self.video_idxs, self.frame_idxs), total=len(self.video_idxs)):
            self._stream_showcase_frame(video_idx, frame_idx)

    def close_showcase_video(self):
        if self.showcase_video_writer is not None:
            self.showcase_video_writer.release()
            self.showcase_video_writer = None
            self.printer.print(f"Showcase video fully saved!", FontColor.MAPPER)


