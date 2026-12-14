import numpy as np
import torch
import lietorch
import droid_backends
import mfc_backends
import src.geom.ba
from torch.multiprocessing import Value
from torch.multiprocessing import Lock
import torch.nn.functional as F
    
from src.modules.droid_net import cvx_upsample
import src.geom.projective_ops as pops
from src.utils.common import align_scale_and_shift
from src.utils.Printer import FontColor
from src.utils.dyn_uncertainty import mapping_utils as map_utils


class DepthVideo:
    ''' store the estimated poses and depth maps, 
        shared between tracker and mapper '''
    def __init__(self, cfg, printer, uncer_network=None):
        self.cfg =cfg
        self.output = f"{cfg['data']['output']}/{cfg['scene']}"
        ht = cfg['cam']['H_out']
        self.ht = ht
        wd = cfg['cam']['W_out']
        self.wd = wd
        self.counter = Value('i', 0) # current keyframe count
        self.uncer_lock = Lock()
        self.munet_version = Value('i', 0)
        buffer = cfg['tracking']['buffer']
        self.printer = printer
        self.metric_depth_reg = cfg['tracking']['backend']['metric_depth_reg'] and cfg['tracking'].get('use_metric_depth', True)
        if not self.metric_depth_reg:
            self.printer.print(f"Metric depth for regularization is not activated.",FontColor.INFO)
            self.printer.print(f"This should not happen for SCOUT-SLAM unless you are doing ablation study",FontColor.INFO)
        self.mono_thres = cfg['tracking']['mono_thres']
        self.device = cfg['device']
        self.down_scale = 8
        self.slice_h = slice(self.down_scale // 2 - 1, ht//self.down_scale*self.down_scale+1, self.down_scale)
        self.slice_w = slice(self.down_scale // 2 - 1, wd//self.down_scale*self.down_scale+1, self.down_scale)
        ### state attributes ###
        self.timestamp = torch.zeros(buffer, device=self.device, dtype=torch.float).share_memory_()
        # To save gpu ram, we put images to cpu as it is never used
        self.images = torch.zeros(buffer, 3, ht, wd, device='cpu', dtype=torch.float32)

        # whether the valid_depth_mask is calculated/updated, if dirty, not updated, otherwise, updated
        self.dirty = torch.zeros(buffer, device=self.device, dtype=torch.bool).share_memory_() 
        # whether the corresponding part of pointcloud is deformed w.r.t. the poses and depths 
        self.npc_dirty = torch.zeros(buffer, device=self.device, dtype=torch.bool).share_memory_()

        self.poses = torch.zeros(buffer, 7, device=self.device, dtype=torch.float).share_memory_()
        self.disps = torch.ones(buffer, ht//self.down_scale, wd//self.down_scale, device=self.device, dtype=torch.float).share_memory_()
        self.zeros = torch.zeros(buffer, ht//self.down_scale, wd//self.down_scale, device=self.device, dtype=torch.float).share_memory_()
        self.disps_up = torch.zeros(buffer, ht, wd, device=self.device, dtype=torch.float).share_memory_()
        self.intrinsics = torch.zeros(buffer, 4, device=self.device, dtype=torch.float).share_memory_()
        self.mono_disps = torch.zeros(buffer, ht//self.down_scale, wd//self.down_scale, device=self.device, dtype=torch.float).share_memory_()
        self.mono_disps_up = torch.zeros(buffer, ht, wd, device=self.device, dtype=torch.float).share_memory_()
        self.mono_disps_mask_up = torch.ones(buffer, ht, wd, device=self.device, dtype=torch.bool).share_memory_()
        self.depth_scale = torch.zeros(buffer,device=self.device, dtype=torch.float).share_memory_()
        self.depth_shift = torch.zeros(buffer,device=self.device, dtype=torch.float).share_memory_()
        self.valid_depth_mask = torch.zeros(buffer, ht, wd, device=self.device, dtype=torch.bool).share_memory_()
        self.valid_depth_mask_small = torch.zeros(buffer, ht//self.down_scale, wd//self.down_scale, device=self.device, dtype=torch.bool).share_memory_()        
        ### feature attributes ###
        self.fmaps = torch.zeros(buffer, 1, 128, ht//self.down_scale, wd//self.down_scale, dtype=torch.half, device=self.device).share_memory_()
        self.nets = torch.zeros(buffer, 128, ht//self.down_scale, wd//self.down_scale, dtype=torch.half, device=self.device).share_memory_()
        self.inps = torch.zeros(buffer, 128, ht//self.down_scale, wd//self.down_scale, dtype=torch.half, device=self.device).share_memory_()

        # initialize poses to identity transformation
        self.poses[:] = torch.as_tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.float, device=self.device)
        self.printer = printer
        
        self.uncertainty_aware = cfg['tracking']["uncertainty_params"]['activate']
        self.uncer_network = uncer_network
        if self.uncertainty_aware:
            n_features = self.cfg["mapping"]["uncertainty_params"]['feature_dim']
            
            # This check is to ensure the size of self.dino_feats
            if self.cfg["mono_prior"]["feature_extractor"] not in ["dinov2_reg_small_fine", "dinov2_small_fine","dinov2_vits14", "dinov2_vits14_reg"]:
                raise ValueError("You are using a new feature extractor, make sure the downsample factor is 14")
            
            # CPU shared DINO features [buffer, H//14, W//14, C] for Mapper;
            # pre-L2-normalized FP16 GPU features [buffer, C, H//8, W//8] for Tracker SCE & TUA.
            self.dino_feats = torch.zeros(buffer, ht//14, wd//14, n_features, device='cpu', dtype=torch.float).share_memory_()
            self.dino_feats_resize = torch.zeros(buffer, n_features, ht//self.down_scale, wd//self.down_scale, device=self.device, dtype=torch.float16).share_memory_()
            self.uncertainties_inv = torch.ones(buffer, ht//self.down_scale, wd//self.down_scale, device=self.device, dtype=torch.float).share_memory_()
            self.mapping_uncertainties_inv = torch.ones(buffer, ht//self.down_scale, wd//self.down_scale, device=self.device, dtype=torch.float).share_memory_()
            init_buf = max(32, int(cfg['tracking'].get('warmup', 12)) + 8)
            self.init_sce_residual = torch.zeros(init_buf, ht//self.down_scale, wd//self.down_scale, device=self.device, dtype=torch.float).share_memory_()
            self._uncertainty_initialized = torch.zeros(buffer, dtype=torch.bool).share_memory_()

            self._sce_ba_call_count = 0
            self._sce_new_frame_pending = False
            self._synced_munet_version = -1
            
            self.use_sce_init_gate = cfg['tracking']["uncertainty_params"].get('use_sce_init_gate', False)
            self.cached_sce_f = None
            self.cached_ii_filtered = None
            self.cached_jj_filtered = None

            from src.utils.dyn_uncertainty.uncertainty_model import LoRATrackerNet, SmallTrackerMLP
            self.use_lora = cfg['tracking']['uncertainty_params'].get('use_lora', True)
            lora_rank = cfg['tracking']['uncertainty_params'].get('lora_rank', 8)
            lora_alpha = cfg['tracking']['uncertainty_params'].get('lora_alpha', 8.0)
            lora_lr = cfg['tracking']['uncertainty_params'].get('lora_lr', 4e-7)
            lora_wd = cfg['tracking']['uncertainty_params'].get('lora_wd', 0.1)
            
            if self.use_lora:
                self.tracker_net = LoRATrackerNet(base_net=self.uncer_network.net_fast, rank=lora_rank, alpha=lora_alpha).to(self.device)
                # Only optimize the LoRA parameters (A and B matrices)
                tracker_params = [p for n, p in self.tracker_net.named_parameters() if 'lora_' in n]
            else:
                self.tracker_net = SmallTrackerMLP(input_dim=384, hidden_dim=8, output_dim=1).to(self.device)
                tracker_params = self.tracker_net.parameters()
                
            self.tracker_optimizer = torch.optim.AdamW(
                tracker_params, lr=lora_lr, weight_decay=lora_wd
            )
        

            self._tracker_net_trained = False
            self.is_initialized = False
            self.is_initialized_fully = False

        else:
            self.dino_feats = None
            self.dino_feats_resize = None

    def get_lock(self):
        return self.counter.get_lock()

    def increment_munet_version(self):
        with self.munet_version.get_lock():
            self.munet_version.value += 1

    def __item_setter(self, index, item):
        if isinstance(index, int) and index >= self.counter.value:
            self.counter.value = index + 1
        
        elif isinstance(index, torch.Tensor) and index.max().item() > self.counter.value:
            self.counter.value = index.max().item() + 1

        self.timestamp[index] = item[0]
        self.images[index] = item[1].cpu()

        if item[2] is not None:
            self.poses[index] = item[2]

        if item[3] is not None:
            self.disps[index] = item[3]


        if item[4] is not None:
            max_mono_depth = self.cfg['tracking'].get('max_mono_depth', 80.0)
            mono_depth = item[4][..., self.slice_h, self.slice_w]
            self.mono_disps[index] = torch.where(mono_depth > 0, 1.0 / mono_depth, 0)
            self.mono_disps_up[index] = torch.where(item[4] > 0, 1.0 / item[4], 0)
            self.mono_disps_mask_up[index] = ((item[4] > 0) & (item[4] <= max_mono_depth)).to(self.device)

        if item[5] is not None:
            self.intrinsics[index] = item[5]

        if len(item) > 6 and item[6] is not None:
            self.fmaps[index] = item[6]

        if len(item) > 7 and item[7] is not None:
            self.nets[index] = item[7]

        if len(item) > 8 and item[8] is not None:
            self.inps[index] = item[8]

        if len(item) > 9 and item[9] is not None:
            self.dino_feats[index] = item[9].cpu()

            feat_gpu = item[9].to(device=self.device, dtype=torch.float32)
            if feat_gpu.dim() == 3:
                feat_nchw = feat_gpu.permute(2, 0, 1).unsqueeze(0)
            else:
                feat_nchw = feat_gpu.permute(0, 3, 1, 2)
            feat_resized = F.interpolate(
                feat_nchw,
                size=self.disps.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
            # Keep raw FiT3D LayerNorm feature scale (~sqrt(384)) so MUNet & LoRATrackerNet
            # receive identical input norms; cosine normalization happens inside sce_indexed_warp.
            if feat_gpu.dim() == 3:
                feat_resized = feat_resized.squeeze(0)
            self.dino_feats_resize[index] = feat_resized.to(dtype=torch.float16)
            if hasattr(self, '_uncertainty_initialized'):
                self._uncertainty_initialized[index] = False

    def __setitem__(self, index, item):
        with self.get_lock():
            self.__item_setter(index, item)

    def __getitem__(self, index):
        """ index the depth video """

        with self.get_lock():
            # support negative indexing
            if isinstance(index, int) and index < 0:
                index = self.counter.value + index

            item = (
                self.poses[index],
                self.disps[index],
                self.intrinsics[index],
                self.fmaps[index],
                self.nets[index],
                self.inps[index])

        return item

    def append(self, *item):
        with self.get_lock():
            self.__item_setter(self.counter.value, item)


    ### geometric operations ###

    @staticmethod
    def format_indicies(ii, jj):
        """ to device, long, {-1} """

        if not isinstance(ii, torch.Tensor):
            ii = torch.as_tensor(ii)

        if not isinstance(jj, torch.Tensor):
            jj = torch.as_tensor(jj)

        ii = ii.to(device="cuda", dtype=torch.long).reshape(-1)
        jj = jj.to(device="cuda", dtype=torch.long).reshape(-1)

        return ii, jj

    def upsample(self, ix, mask):
        """ upsample disparity """

        disps_up = cvx_upsample(self.disps[ix].unsqueeze(-1), mask)
        self.disps_up[ix] = disps_up.squeeze()

    def normalize(self):
        """ normalize depth and poses """

        with self.get_lock():
            s = self.disps[:self.counter.value].mean()
            self.disps[:self.counter.value] /= s
            self.poses[:self.counter.value,:3] *= s
            self.set_dirty(0,self.counter.value)


    def reproject(self, ii, jj):
        """ project points from ii -> jj """
        ii, jj = DepthVideo.format_indicies(ii, jj)
        Gs = lietorch.SE3(self.poses[None])

        coords, valid_mask = \
            pops.projective_transform(Gs, self.disps[None], self.intrinsics[None], ii, jj)

        return coords, valid_mask

    def distance(self, ii=None, jj=None, beta=0.3, bidirectional=True):
        """ frame distance metric """

        return_matrix = False
        if ii is None:
            return_matrix = True
            N = self.counter.value
            ii, jj = torch.meshgrid(torch.arange(N), torch.arange(N),indexing="ij")
        
        ii, jj = DepthVideo.format_indicies(ii, jj)

        if bidirectional:

            poses = self.poses[:self.counter.value].clone()

            d1 = droid_backends.frame_distance(
                poses, self.disps, self.intrinsics[0], ii, jj, beta)

            d2 = droid_backends.frame_distance(
                poses, self.disps, self.intrinsics[0], jj, ii, beta)

            d = .5 * (d1 + d2)

        else:
            d = droid_backends.frame_distance(
                self.poses, self.disps, self.intrinsics[0], ii, jj, beta)

        if return_matrix:
            return d.reshape(N, N)

        return d
    
    def project_images_with_mask(self, images, pixel_positions, masks=None):
        """ 
            Project images/depths from the input pixel positions using bilinear interpolation.
            This function will automatically return the mask where the given pixel positions are out of the images
        Args:
            images (torch.Tensor): A tensor of shape [B, C, H, W] representing the images/depths.
            pixel_positions (torch.Tensor): A tensor of shape [B, H, W, 2] containing float 
                                            pixel positions for interpolation. Note that [:,:,:,0]
                                            is width and [:,:,:,1] is height.
            masks (torch.Tensor, optional): A boolean tensor of shape [B, H, W]. If provided, 
                                            specifies valid pixels. Default is None, which 
                                            results in all pixels being valid at the begining.
        
        Returns:
            torch.Tensor: A tensor of shape [B, C, H, W] containing the projected images/depths, 
                        where invalid pixels are set to 0.
            torch.Tensor: The combined mask that filters out invalid positions and applies
                      the original mask.
        """
        B, C, H, W = images.shape
        device = images.device

        # If masks are not provided, create a mask of all ones (True) with the same shape as the images
        if masks is None:
            masks = torch.ones(B, H, W, dtype=torch.bool, device=device)
        
        # Normalize pixel positions to range [-1, 1]
        grid = pixel_positions.clone()
        grid[..., 0] = 2.0 * (grid[..., 0] / (W - 1)) - 1.0
        grid[..., 1] = 2.0 * (grid[..., 1] / (H - 1)) - 1.0

        projected_image = F.grid_sample(images, grid, mode='bilinear', align_corners=True)

        # Mask out invalid positions where x or y are out of bounds and combine it with the initial mask
        valid_mask = (pixel_positions[..., 0] >= 0) & (pixel_positions[..., 0] < W) & \
                    (pixel_positions[..., 1] >= 0) & (pixel_positions[..., 1] < H)
        valid_mask &= masks

        # Apply the combined mask: set to 0 where combined mask is False
        projected_image = projected_image.permute(0, 2, 3, 1)  # conver to [B, H, W, C]
        projected_image = projected_image * valid_mask.unsqueeze(-1)
        
        return projected_image.permute(0, 3, 1, 2), valid_mask  # Return to [B, C, H, W]

    @torch.no_grad()
    def filter_high_err_mono_depth(self, idx, ii, jj):
        nb_frame = self.cfg['tracking']['nb_ref_frame_metric_depth_filtering']

        jj = jj[ii==idx]
        for j in torch.arange(idx-1, max(0,idx-nb_frame)-1, -1):
            if jj.shape[0] >= nb_frame:
                break
            if j not in jj:
                jj = torch.cat((jj, j.unsqueeze(0).to(jj.device)))

        if jj.shape[0] == 0:
            return

        ii = torch.tensor(idx).repeat(jj.shape[0])

        # all frames share the same intrinsics
        X0, _ = pops.iproj(self.mono_disps_up[jj].unsqueeze(0), 
                      self.intrinsics[0].unsqueeze(0).repeat(1,jj.shape[0],1)*self.down_scale, 
                      jacobian=False)
        Gs = lietorch.SE3(self.poses[None])
        Gji = Gs[:,ii] * Gs[:,jj].inv()
        X1, _ = pops.actp(Gji, X0, jacobian=False)
        x1, _ = pops.proj(X1, self.intrinsics[0].unsqueeze(0).repeat(1,jj.shape[0],1)*self.down_scale, jacobian=False, return_depth=True)

        i_disp = self.mono_disps_up[idx]
        accurate_count = torch.zeros_like(i_disp)
        inaccurate_count = torch.zeros_like(i_disp)

        x1_rounded = torch.round(x1[..., :2]).long()
        # x1 is the 3d poisition (x,y,z)
        # projected point is valid only if its inside the image range and the depth is greater than 0
        valid_mask = (x1_rounded[..., 1] >= 0) & (x1_rounded[..., 1] < x1.shape[2]) & \
                    (x1_rounded[..., 0] >= 0) & (x1_rounded[..., 0] < x1.shape[3]) & (x1[...,2]>0)

        # Normalize reference features [E, 384, H_feat, W_feat]
        feats_jj = self.dino_feats[jj.cpu()].permute(0, 3, 1, 2).contiguous().to(self.device)
        feats_jj.div_(feats_jj.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12))

        # Normalize current keyframe feature once and broadcast across E edges
        feat_i = self.dino_feats[idx].permute(2, 0, 1).unsqueeze(0).contiguous().to(self.device)
        feat_i.div_(feat_i.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12))
        feats_ii = feat_i.expand(len(jj), -1, -1, -1)

        # x1 is [1, E, H_full, W_full, 3] -> [E, H_full, W_full, 3]
        x1_b = x1[0].contiguous()
        valid_mask_b = valid_mask[0].contiguous()

        # Execute fused zero-VRAM CUDA operation to get similarity > 0.9 mask!
        # Remember: we pass feats_jj first (sampled at px,py) and feats_ii second (sampled at w,h)
        matching_mask = mfc_backends.sce_feature_warp_full_res(
            feats_jj, 
            feats_ii, 
            x1_b,
            valid_mask_b
        )

        # matching_mask is [E, H, W]
        # For each E, we have a set of matched pixels in frame i.
        # The coordinates in frame i are x1_rounded[..., 0] and x1_rounded[..., 1].
        x1_rounded = torch.round(x1_b[..., :2]).long()
        
        for j_id in range(jj.shape[0]):
            m_mask = matching_mask[j_id] & valid_mask_b[j_id]
            
            # Extract the 2D spatial planes for coordinates and depth
            x_coords = x1_rounded[j_id, ..., 0]
            y_coords = x1_rounded[j_id, ..., 1]
            depth_plane = x1_b[j_id, ..., 2]
            
            # Apply the boolean mask to get valid 1D arrays
            valid_x = x_coords[m_mask]
            valid_y = y_coords[m_mask]
            depth_j = depth_plane[m_mask]
            
            # We compare depth_j against i_disp at (valid_x, valid_y)
            depth_i = i_disp[valid_y, valid_x]
            
            error = torch.abs(1.0 / depth_j - depth_i) * depth_j
            correct_mask = error < 0.02
            
            ones = torch.ones_like(valid_y[correct_mask], dtype=accurate_count.dtype)
            accurate_count.index_put_((valid_y[correct_mask], valid_x[correct_mask]), ones, accumulate=True)
            
            ones_inacc = torch.ones_like(valid_y[~correct_mask], dtype=inaccurate_count.dtype)
            inaccurate_count.index_put_((valid_y[~correct_mask], valid_x[~correct_mask]), ones_inacc, accumulate=True)

        self.mono_disps_mask_up[idx][(accurate_count<=1)&(inaccurate_count>0)&(self.mono_disps_up[idx]>0)] = False
        

    def ba(self, target, weight, eta, ii, jj, t0=1, t1=None, iters=2, lm=1e-4, ep=0.1,
           motion_only=False, global_ba=False):

        if self.uncertainty_aware:
            is_init = getattr(self, 'is_initialized', False)
            if not is_init or not self._tracker_net_trained:
                u_inv_i = self.mapping_uncertainties_inv[ii][None, :, :, :, None]
                weight *= u_inv_i
            elif motion_only:
                use_mapper_only = self.cfg['tracking']["uncertainty_params"].get('use_mapper_only_for_filler', False)
                if not use_mapper_only:
                    u_inv_i = self.uncertainties_inv[ii][None, :, :, :, None]
                else:
                    u_inv_i = self.mapping_uncertainties_inv[ii][None, :, :, :, None]
                weight *= u_inv_i
            else:
                u_inv_i = self.uncertainties_inv[ii][None, :, :, :, None] 
                weight *=  u_inv_i

            # Init-phase edge-level SCE gate (Optional)
            if self.use_sce_init_gate and self.cached_sce_f is not None and not self.is_initialized_fully:
                H_s = self.ht // self.down_scale
                W_s = self.wd // self.down_scale
                E_ba = len(ii)

                match = (
                    (ii[:, None] == self.cached_ii_filtered[None, :]) &
                    (jj[:, None] == self.cached_jj_filtered[None, :])
                )
                has_match = match.any(dim=1)
                edge_sce = torch.zeros(E_ba, H_s, W_s, device=self.device)
                if has_match.any():
                    match_idx = match.float().argmax(dim=1)
                    edge_sce[has_match] = self.cached_sce_f[match_idx[has_match]]

                # Conservative SCE gate: down-weight max by 50% instead of dropping completely
                sce_gate = (1.0 - 0.5 * edge_sce)[None, ..., None]
                weight *= sce_gate

            elif self.cached_sce_f is not None and self.is_initialized_fully:
                self.cached_sce_f = None
                self.cached_ii_filtered = None
                self.cached_jj_filtered = None


        with self.get_lock():
            # [t0, t1] window of bundle adjustment optimization
            if t1 is None:
                t1 = max(ii.max().item(), jj.max().item()) + 1

            target = target.view(-1, self.ht//self.down_scale, self.wd//self.down_scale, 2).permute(0,3,1,2).contiguous()
            weight = weight.view(-1, self.ht//self.down_scale, self.wd//self.down_scale, 2).permute(0,3,1,2).contiguous()

            if not self.metric_depth_reg:
                droid_backends.ba(self.poses, self.disps, self.intrinsics[0], self.zeros,
                    target, weight, eta, ii, jj, t0, t1, iters, lm, ep, motion_only, False)
            else:
                mono_valid_mask = self.mono_disps_mask_up[:,self.slice_h,self.slice_w].clone().to(self.device)
                
                droid_backends.ba(self.poses, self.disps, self.intrinsics[0], self.mono_disps*mono_valid_mask,
                    target, weight, eta, ii, jj, t0, t1, iters, lm, ep, motion_only, False)
            
            self.disps.clamp_(min=1e-5)

            # ── Semantic Consistency Error (SCE) & Tracker Uncertainty Adaptation (TUA) ──
            if self.uncertainty_aware and not global_ba and not motion_only:
                sce_stride = max(1, int(self.cfg['tracking']['uncertainty_params'].get('sce_stride', 1)))
                _is_new_kf = self._sce_new_frame_pending
                _run_sce = (sce_stride <= 1) or _is_new_kf or (self._sce_ba_call_count % sce_stride == 0)
                self._sce_ba_call_count += 1

                if _run_sce:
                    self._sce_new_frame_pending = False
                    with torch.no_grad():
                        window_mask = (ii >= 0) & (jj >= 0) & (ii < t1) & (jj < t1)
                        ii_filtered = ii[window_mask]
                        jj_filtered = jj[window_mask]

                        if len(ii_filtered) > 0 and self.dino_feats_resize is not None:
                            W_s = self.wd // self.down_scale
                            H_s = self.ht // self.down_scale

                            poses_se3 = lietorch.SE3(self.poses)
                            Gij = poses_se3[jj_filtered] * poses_se3[ii_filtered].inv()
                            self_edges = (ii_filtered == jj_filtered)
                            if self_edges.any():
                                Gij.data[self_edges] = torch.as_tensor(
                                    [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                                    dtype=Gij.data.dtype,
                                    device=self.device,
                                )

                            if hasattr(mfc_backends, 'sce_indexed_warp'):
                                sce_f, geom_valid = mfc_backends.sce_indexed_warp(
                                    self.dino_feats_resize,
                                    self.disps,
                                    Gij.data,
                                    self.intrinsics[0],
                                    ii_filtered,
                                    jj_filtered,
                                )
                            else:
                                MIN_DEPTH_SCE = 0.25
                                X0, _ = pops.iproj(
                                    self.disps[None, ii_filtered],
                                    self.intrinsics[None, ii_filtered],
                                )
                                X1, _ = pops.actp(lietorch.SE3(Gij.data[None]), X0)
                                x1, _ = pops.proj(X1, self.intrinsics[None, jj_filtered])
                                X1 = X1.squeeze(0)
                                x1 = x1.squeeze(0)

                                disp_src = self.disps[ii_filtered]
                                Z_target = X1[..., 2] / disp_src.clamp_min(1e-5)
                                u_coord = x1[..., 0]
                                v_coord = x1[..., 1]
                                geom_valid = (
                                    (disp_src > 1e-5) &
                                    (Z_target >= MIN_DEPTH_SCE) &
                                    (u_coord >= 0.0) & (u_coord <= W_s - 1.0) &
                                    (v_coord >= 0.0) & (v_coord <= H_s - 1.0)
                                )

                                grid = x1.clone()
                                grid[..., 0] = 2.0 * grid[..., 0] / (W_s - 1) - 1.0
                                grid[..., 1] = 2.0 * grid[..., 1] / (H_s - 1) - 1.0

                                d_tgt_sample = F.grid_sample(
                                    self.disps[jj_filtered].unsqueeze(1),
                                    grid,
                                    mode='nearest',
                                    padding_mode='zeros',
                                    align_corners=True,
                                ).squeeze(1)
                                not_occluded = (
                                    (ii_filtered[:, None, None] == jj_filtered[:, None, None])
                                    | (d_tgt_sample <= 1e-5)
                                    | (Z_target <= (1.20 / d_tgt_sample.clamp_min(1e-5)))
                                )
                                geom_valid = geom_valid & not_occluded

                                chunk_size = 200
                                sce_f_list = []
                                for start_idx in range(0, len(ii_filtered), chunk_size):
                                    end_idx = min(start_idx + chunk_size, len(ii_filtered))
                                    feats_ii_chunk = F.normalize(
                                        self.dino_feats_resize[ii_filtered[start_idx:end_idx]].float(),
                                        p=2, dim=1, eps=1e-6
                                    )
                                    feats_jj_chunk = F.normalize(
                                        self.dino_feats_resize[jj_filtered[start_idx:end_idx]].float(),
                                        p=2, dim=1, eps=1e-6
                                    )
                                    sce_f_chunk = mfc_backends.sce_feature_warp(
                                        feats_ii_chunk,
                                        feats_jj_chunk,
                                        grid[start_idx:end_idx],
                                        geom_valid[start_idx:end_idx],
                                    )
                                    sce_f_list.append(sce_f_chunk)
                                sce_f = torch.cat(sce_f_list, dim=0)

                            if self.use_sce_init_gate and not self.is_initialized_fully:
                                self.cached_sce_f = sce_f.detach().clone()
                                self.cached_ii_filtered = ii_filtered.clone()
                                self.cached_jj_filtered = jj_filtered.clone()

                            if not self.is_initialized and self._sce_ba_call_count >= 4:
                                # Frame-0 dynamic bootstrap: use cross-frame occlusion-gated SCE across warmup KFs
                                # to downweight moving actors during Stage-1 BA AND seed MUNet before first Octree fusion.
                                cross = ii_filtered != jj_filtered
                                if cross.any():
                                    ii_c = ii_filtered[cross]
                                    sce_c = torch.clamp(6.0 * torch.relu(sce_f[cross] - 0.12), 0.0, 5.0)
                                    val_c = geom_valid[cross].float()
                                    u_srcs, inv_c = torch.unique(ii_c, return_inverse=True)
                                    n_u = len(u_srcs)
                                    S_init = torch.zeros((n_u, H_s, W_s), dtype=torch.float32, device=self.device)
                                    V_init = torch.zeros((n_u, H_s, W_s), dtype=torch.float32, device=self.device)
                                    S_init.index_add_(0, inv_c, sce_c * val_c)
                                    V_init.index_add_(0, inv_c, val_c)
                                    r_init = torch.where(
                                        V_init > 0.5,
                                        S_init / V_init.clamp_min(1.0),
                                        torch.zeros_like(S_init),
                                    )
                                    in_buf = u_srcs < self.init_sce_residual.shape[0]
                                    if in_buf.any():
                                        self.init_sce_residual[u_srcs[in_buf]] = r_init[in_buf]
                                    train_frac = self.cfg['mapping']['uncertainty_params']['train_frac_fix']
                                    data_rate = 1.0 + map_utils.compute_bias_factor(train_frac, 0.8)
                                    u_init = torch.clamp(torch.sqrt(2.0 * r_init + 1e-6), min=0.1)
                                    u_init_adj = (u_init - 0.1) * data_rate + 0.1
                                    w_init = torch.clamp(0.5 / (u_init_adj ** 2 + 1e-6), min=0.05, max=1.0)
                                    self.mapping_uncertainties_inv[u_srcs] = w_init
                                    self.uncertainties_inv[u_srcs] = w_init

                            if hasattr(self, 'tracker_net') and self.is_initialized:
                                # Take an exact snapshot of MUNet on every BA call (zero-alloc GPU buffer copy)
                                if (
                                    self.use_lora
                                    and self.cfg['tracking']['uncertainty_params'].get('freeze_base', True)
                                ):
                                    with self.uncer_lock:
                                        self.tracker_net.sync_base_weights(self.uncer_network.net_fast)
                                        self._synced_munet_version = self.munet_version.value

                                unique_srcs, inv_idx = torch.unique(ii_filtered, return_inverse=True)
                                if len(unique_srcs) > 0:
                                    n_unique = len(unique_srcs)
                                    valid_f = geom_valid.float()
                                    sce_clean = torch.clamp(6.0 * torch.relu(sce_f - 0.12), 0.0, 5.0)
                                    S_sum = torch.zeros((n_unique, H_s, W_s), dtype=torch.float32, device=self.device)
                                    V_cnt = torch.zeros((n_unique, H_s, W_s), dtype=torch.float32, device=self.device)
                                    S_sum.index_add_(0, inv_idx, sce_clean * valid_f)
                                    V_cnt.index_add_(0, inv_idx, valid_f)
                                    feats_bhwc = self.dino_feats_resize[unique_srcs].float().permute(0, 2, 3, 1)

                                    with torch.enable_grad():
                                        self.tracker_net.train()
                                        u = self.tracker_net(feats_bhwc)
                                        # Pure textbook NLL matching Mapper scale (occluded background pixels have V_cnt=0 -> decay to MUNet W_0)
                                        total_loss = (
                                            (S_sum / (u ** 2 + 1e-6) + V_cnt * torch.log(u + 1e-6)).sum(dim=(1, 2))
                                            / V_cnt.sum(dim=(1, 2)).clamp_min(1.0)
                                        ).sum()
                                        self.tracker_optimizer.zero_grad(set_to_none=True)
                                        total_loss.backward()
                                        self.tracker_optimizer.step()

                                    self.tracker_net.eval()
                                    self._tracker_net_trained = True

                                    with torch.no_grad():
                                        u_eval = self.tracker_net(feats_bhwc)
                                        train_frac = self.cfg['mapping']['uncertainty_params']['train_frac_fix']
                                        data_rate = 1.0 + map_utils.compute_bias_factor(train_frac, 0.8)
                                        u_adj = (torch.clamp(u_eval, min=0.1) - 0.1) * data_rate + 0.1
                                        w_uncers = torch.clamp(0.5 / (u_adj ** 2 + 1e-6), min=0.01, max=1.0)
                                        self.uncertainties_inv[unique_srcs] = w_uncers


    def get_depth_scale_and_shift(self,index, mono_depth:torch.Tensor, est_depth:torch.Tensor, weights:torch.Tensor):
        '''
        index: int
        mono_depth: [B,H,W]
        est_depth: [B,H,W]
        weights: [B,H,W]
        '''
        scale,shift,_ = align_scale_and_shift(mono_depth,est_depth,weights)
        self.depth_scale[index] = scale
        self.depth_shift[index] = shift
        return [self.depth_scale[index], self.depth_shift[index]]

    def get_pose(self,index,device):
        w2c = lietorch.SE3(self.poses[index].clone()).to(device) # Tw(droid)_to_c
        c2w = w2c.inv().matrix()  # [4, 4]
        return c2w

    def get_depth_and_pose(self,index,device):
        with self.get_lock():
            if self.metric_depth_reg:
                est_disp = self.mono_disps_up[index].clone().to(device)  # [h, w]
                est_depth = torch.where(est_disp>0.0, 1.0 / (est_disp), 0.0)
                depth_mask = torch.ones_like(est_disp,dtype=torch.bool).to(device)
                c2w = self.get_pose(index,device)
            else:
                est_disp = self.disps_up[index].clone().to(device)  # [h, w]
                est_depth = 1.0 / (est_disp)
                depth_mask = self.valid_depth_mask[index].clone().to(device)
                c2w = self.get_pose(index,device)
        return est_depth, depth_mask, c2w
    
    @torch.no_grad()
    def update_valid_depth_mask(self,up=True):
        '''
        For each pixel, check whether the estimated depth value is valid or not 
        by the two-view consistency check, see eq.4 ~ eq.7 in the paper for details

        up (bool): if True, check on the orignial-scale depth map
                   if False, check on the downsampled depth map
        '''
        if up:
            with self.get_lock():
                dirty_index, = torch.where(self.dirty.clone())
            if len(dirty_index) == 0:
                return
        else:
            curr_idx = self.counter.value-1
            dirty_index = torch.arange(curr_idx+1).to(self.device)
        # convert poses to 4x4 matrix
        disps = torch.index_select(self.disps_up if up else self.disps, 0, dirty_index)
        common_intrinsic_id = 0  # we assume the intrinsics are the same within one scene
        intrinsic = self.intrinsics[common_intrinsic_id].detach() * (self.down_scale if up else 1.0)
        depths = 1.0/disps
        thresh = self.cfg['tracking']['multiview_filter']['thresh'] * depths.mean(dim=[1,2]) 
        count = droid_backends.depth_filter(
            self.poses, self.disps_up if up else self.disps, intrinsic, dirty_index, thresh)
        filter_visible_num = self.cfg['tracking']['multiview_filter']['visible_num']
        multiview_masks = (count >= filter_visible_num) 
        depths[~multiview_masks]=torch.nan
        depths_reshape = depths.view(depths.shape[0],-1)
        depths_median = depths_reshape.nanmedian(dim=1).values
        masks = depths < 3*depths_median[:,None,None]
        if up:
            self.valid_depth_mask[dirty_index] = masks 
            self.dirty[dirty_index] = False
        else:
            self.valid_depth_mask_small[dirty_index] = masks 

    @torch.no_grad()
    def init_keyframe_uncertainty(self, idx):
        if not self.uncertainty_aware or self.uncer_network is None:
            return

        feat_hwc = self.dino_feats_resize[idx].float().permute(1, 2, 0)
        with self.uncer_lock:
            u_map_raw, _ = self.uncer_network(feat_hwc)
            u_map = u_map_raw.clone()

        train_frac = self.cfg['mapping']['uncertainty_params']['train_frac_fix']
        u_map = torch.clamp(u_map, min=0.1) + 1e-3
        data_rate = 1 + 1 * map_utils.compute_bias_factor(train_frac, 0.8)
        u_map = (u_map - 0.1) * data_rate + 0.1
        w_inv = torch.clamp(0.5 / (u_map ** 2), 0.0, 1.0)

        self.mapping_uncertainties_inv[idx] = w_inv
        if self._tracker_net_trained and hasattr(self, 'tracker_net'):
            if (
                self.use_lora
                and self.cfg['tracking']['uncertainty_params'].get('freeze_base', True)
            ):
                with self.uncer_lock:
                    self.tracker_net.sync_base_weights(self.uncer_network.net_fast)
                    self._synced_munet_version = self.munet_version.value
            u_t = self.tracker_net(feat_hwc)
            u_t_adj = (torch.clamp(u_t, min=0.1) - 0.1) * data_rate + 0.1
            self.uncertainties_inv[idx] = torch.clamp(0.5 / (u_t_adj ** 2 + 1e-6), 0.01, 1.0)
        else:
            self.uncertainties_inv[idx] = w_inv
        self._uncertainty_initialized[idx] = True

    @torch.no_grad()
    def update_all_uncertainty_mask(self):
        if not self.uncertainty_aware:
            # we only estimate uncertainty when we activate the mode
            raise Exception('This function should not be called if uncertainty aware is not activated')

        i = 0
        n_kf = self.counter.value
        while i * 20 < n_kf:
            batch = slice(i * 20, min((i + 1) * 20, n_kf))
            dino_feat_batch = self.dino_feats[batch].to(self.device)

            with self.uncer_lock:
                u_map_raw, _ = self.uncer_network(dino_feat_batch)
                u_map = u_map_raw.clone()

            train_frac = self.cfg['mapping']['uncertainty_params']['train_frac_fix']

            h = self.images.shape[2]
            w = self.images.shape[3]

            u_map = torch.clip(u_map, min=0.1) + 1e-3
            u_map = u_map.unsqueeze(1)
            u_map = F.interpolate(u_map, size=(h, w), mode="bilinear", align_corners=False).squeeze(1).detach()
            data_rate = 1 + 1 * map_utils.compute_bias_factor(train_frac, 0.8)
            u_map = u_map[:, self.slice_h, self.slice_w]
            u_map = (u_map - 0.1) * data_rate + 0.1
            self.mapping_uncertainties_inv[batch, :, :] = torch.clamp(0.5 / u_map ** 2, 0.0, 1.0)

            i += 1

        if n_kf > 0:
            self._uncertainty_initialized[:n_kf] = True

    @torch.no_grad()
    def update_uncertainty_mask_given_index(self, idxs):
        if not self.uncertainty_aware:
            # we only estimate uncertainty when we activate the mode
            raise Exception('This function should not be called if uncertainty aware is not activated')

        dino_feat_batch = self.dino_feats[idxs, :, :, :].to(self.device)

        with self.uncer_lock:
            u_map_raw, _ = self.uncer_network(dino_feat_batch)
            u_map = u_map_raw.clone()

        train_frac = self.cfg['mapping']['uncertainty_params']['train_frac_fix']

        h = self.images.shape[2]
        w = self.images.shape[3]
        u_map = torch.clip(u_map, min=0.1) + 1e-3

        if u_map.dim() == 2:
            u_map = u_map.unsqueeze(0)

        u_map = u_map.unsqueeze(1)
        u_map = F.interpolate(u_map, size=(h, w), mode="bilinear", align_corners=False).squeeze(1).detach()
        data_rate = 1 + 1 * map_utils.compute_bias_factor(train_frac, 0.8)

        u_map = u_map[:, self.slice_h, self.slice_w]
        u_map = (u_map - 0.1) * data_rate + 0.1

        self.mapping_uncertainties_inv[idxs, :, :] = torch.clamp(0.5 / u_map ** 2, 0.0, 1.0)
        self._uncertainty_initialized[idxs] = True
        

    def set_dirty(self,index_start, index_end):
        self.dirty[index_start:index_end] = True
        self.npc_dirty[index_start:index_end] = True

    def save_video(self,path:str):
        poses = []
        depths = []
        timestamps = []
        valid_depth_masks = []
        for i in range(self.counter.value):
            depth, depth_mask, pose = self.get_depth_and_pose(i,'cpu')
            timestamp = self.timestamp[i].cpu()
            poses.append(pose)
            depths.append(depth)
            timestamps.append(timestamp)
            valid_depth_masks.append(depth_mask)
        poses = torch.stack(poses,dim=0).numpy()
        depths = torch.stack(depths,dim=0).numpy()
        timestamps = torch.stack(timestamps,dim=0).numpy() 
        valid_depth_masks = torch.stack(valid_depth_masks,dim=0).numpy()       
        
        save_dict = {
            "poses": poses,
            "depths": depths,
            "timestamps": timestamps,
            "valid_depth_masks": valid_depth_masks
        }
        if self.uncertainty_aware:
            self.update_all_uncertainty_mask()
            save_dict["tracking_uncertainty"] = self.uncertainties_inv[:self.counter.value].cpu().numpy()
            save_dict["mapping_uncertainty"] = self.mapping_uncertainties_inv[:self.counter.value].cpu().numpy()

        np.savez(path, **save_dict)
        self.printer.print(f"Saved final depth video: {path}",FontColor.INFO)


    def eval_depth_l1(self, npz_path, stream, global_scale=None):
        """This is from splat-slam, not used in WildGS-SLAM
        """
        # Compute Depth L1 error
        depth_l1_list = []
        depth_l1_list_max_4m = []
        mask_list = []

        # load from disk
        offline_video = dict(np.load(npz_path))
        video_timestamps = offline_video['timestamps']

        for i in range(video_timestamps.shape[0]):
            timestamp = int(video_timestamps[i])
            mask = self.valid_depth_mask[i]
            if mask.sum() == 0:
                print("WARNING: mask is empty!")
            mask_list.append((mask.sum()/(mask.shape[0]*mask.shape[1])).cpu().numpy())
            disparity = self.disps_up[i]
            depth = 1/(disparity)
            depth[mask == 0] = 0
            # compute scale and shift for depth
            # load gt depth from stream
            depth_gt = stream[timestamp][2].to(self.device)
            mask = torch.logical_and(depth_gt > 0, mask)
            if global_scale is None:
                scale, shift, _ = align_scale_and_shift(depth.unsqueeze(0), depth_gt.unsqueeze(0), mask.unsqueeze(0))
                depth = scale*depth + shift
            else:
                depth = global_scale * depth
            diff_depth_l1 = torch.abs((depth[mask] - depth_gt[mask]))
            depth_l1 = diff_depth_l1.sum() / (mask).sum()
            depth_l1_list.append(depth_l1.cpu().numpy())

            # update process but masking depth_gt > 4
            # compute scale and shift for depth
            mask = torch.logical_and(depth_gt < 4, mask)
            disparity = self.disps_up[i]
            depth = 1/(disparity)
            depth[mask == 0] = 0
            if global_scale is None:
                scale, shift, _ = align_scale_and_shift(depth.unsqueeze(0), depth_gt.unsqueeze(0), mask.unsqueeze(0))
                depth = scale*depth + shift
            else:
                depth = global_scale * depth
            diff_depth_l1 = torch.abs((depth[mask] - depth_gt[mask]))
            depth_l1 = diff_depth_l1.sum() / (mask).sum()
            depth_l1_list_max_4m.append(depth_l1.cpu().numpy())

        return np.asarray(depth_l1_list).mean(), np.asarray(depth_l1_list_max_4m).mean(), np.asarray(mask_list).mean()