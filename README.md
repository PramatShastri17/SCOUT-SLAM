<p align="center">
  <h1 align="center">SCOUT-SLAM: Structurally-Coupled Dual Uncertainty-Aware 3DGS SLAM in the Wild</h1>
</p>

<br>

<!-- TABLE OF CONTENTS -->
<details open="open" style='padding: 10px; border-radius:5px 30px 30px 5px; border-style: solid; border-width: 1px;'>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#installation">Installation</a></li>
    <li><a href="#quick-demo">Quick Demo</a></li>
    <li><a href="#run">Run</a></li>
    <li><a href="#evaluation--runtime-reporting">Evaluation &amp; Runtime Reporting</a></li>
    <li><a href="#acknowledgement">Acknowledgement</a></li>
    <li><a href="#citation">Citation</a></li>
  </ol>
</details>

---

## Installation

1. **Clone the repository with submodules (`--recursive`)**:
```bash
git clone --recursive https://github.com/PramatShastri17/SCOUT-SLAM.git
cd SCOUT-SLAM
```
*(If you already cloned without `--recursive`, initialize the submodules via `git submodule update --init --recursive`.)*

2. **Create and activate the Conda environment with Python 3.12, CUDA 13.0, and GCC 12** *(installing them together in one solve prevents Conda `defaults` from pulling CUDA 13.4 + GCC 14 or dropping `python` across channels)*:
```bash
conda create --name scout-slam -c "nvidia/label/cuda-13.0.1" -c conda-forge \
  python=3.12 pip "cuda-toolkit=13.0.*" "gcc_linux-64=12.*" "gxx_linux-64=12.*" -y
conda activate scout-slam
```

3. **Install PyTorch packages**:
```bash
pip install uv
uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install torch-scatter -f https://data.pyg.org/whl/torch-2.10.0+cu130.html
uv pip install -U xformers==0.0.34 --index-url https://download.pytorch.org/whl/cu130
```

4. **Pin `setuptools` for editable CUDA extension builds** *(see [WildGS-SLAM#50](https://github.com/GradientSpaces/WildGS-SLAM/issues/50))*:
```bash
pip install setuptools==78.1.1 ninja
```

5. **Build and install all CUDA extensions** (`lietorch`, `diff-gaussian-rasterization-w-pose`, `simple-knn`, `droid_backends`, and `mfc_backends`):
```bash
bash install_extensions.sh
```
`install_extensions.sh` automatically detects your active GPU compute capability and `nvcc` version to set a compatible `TORCH_CUDA_ARCH_LIST` (preventing `ValueError: Unknown CUDA arch` errors without modifying third-party submodules). To override manually:
```bash
SCOUT_CUDA_ARCH="8.9+PTX" bash install_extensions.sh
```

6. **Verify CUDA extensions**:
```bash
python -c "import torch, lietorch, simple_knn, diff_gaussian_rasterization, droid_backends, mfc_backends; print('CUDA available:', torch.cuda.is_available())"
```

7. **Install remaining Python dependencies**:
```bash
python -m pip install -r requirements.txt --no-build-isolation
```

8. **Install `mmcv` (required by Metric3D v2)**:
```bash
# If prebuilt wheels are unavailable for your CUDA/PyTorch combination, build from source outside this repo:
git clone https://github.com/open-mmlab/mmcv.git ../mmcv
cd ../mmcv
python -m pip install --no-build-isolation -e .
cd ../SCOUT-SLAM
```

9. **Download pretrained weights**:
   - Download [droid.pth](https://drive.google.com/file/d/1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh/view?usp=sharing) and place it under `./pretrained/droid.pth`.
   - On a fresh machine, populate the local `torch.hub` cache for **FiT3D** and **Metric3D v2** once (subsequent runs load offline from `torch.hub.get_dir()`):
     ```bash
     python -c "import torch; torch.hub.load('ywyue/FiT3D', 'dinov2_reg_small_fine'); torch.hub.load('yvanyin/metric3d', 'metric3d_vit_large', pretrain=True)"
     ```
   - *(Optional, if using Depth-Anything-V2 metric priors such as `dpt2_vitl_hypersim_20`)* Place the checkpoint at `./pretrained/depth_anything_v2_metric_{dataset}_{encoder}.pth`.

---

## Quick Demo

Download the `crowd` demo sequence from the Wild-SLAM Mocap dataset:
```bash
bash scripts_downloading/download_demo_data.sh
```

Run SCOUT-SLAM:
```bash
python run.py ./configs/Dynamic/Wild_SLAM_Mocap/crowd_demo.yaml
```

If you encounter a CUDA out-of-memory error on smaller GPUs, lower the output resolution in your config YAML:
```yaml
cam:
  H_out: 240
  W_out: 400
```

---

## Run

### Wild-SLAM Mocap Dataset ([Hugging Face](https://huggingface.co/datasets/gradient-spaces/Wild-SLAM/tree/main/Mocap))
Download the 10 dynamic sequences:
```bash
bash scripts_downloading/download_wild_slam_mocap_scene1.sh
bash scripts_downloading/download_wild_slam_mocap_scene2.sh
```
Run a single sequence or all dynamic sequences:
```bash
python run.py ./configs/Dynamic/Wild_SLAM_Mocap/{config_file}
bash scripts_run/run_wild_slam_mocap_all.sh
```

### Wild-SLAM iPhone Dataset ([Hugging Face](https://huggingface.co/datasets/gradient-spaces/Wild-SLAM/tree/main/iPhone))
Download and run on casual handheld iPhone sequences (no ground-truth poses):
```bash
bash scripts_downloading/download_wild_slam_iphone.sh
python run.py ./configs/Dynamic/Wild_SLAM_iPhone/{config_file}
```

### Bonn Dynamic Dataset
Download the 8 dynamic sequences into `./Datasets/Bonn` (additional sequences are available on the [Bonn Dynamic Dataset website](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html)):
```bash
bash scripts_downloading/download_bonn.sh
```
Run a single sequence or all 8 sequences:
```bash
python run.py ./configs/Dynamic/Bonn/{config_file}
bash scripts_run/run_bonn_all.sh
```
*(When creating a custom Bonn config, inherit from `bonn_dynamic.yaml` or set `dataset: 'bonn_dynamic'`.)*

### TUM RGB-D Dynamic Dataset
Download the 9 dynamic sequences into `./Datasets/TUM_RGBD`:
```bash
bash scripts_downloading/download_tum.sh
```
Run a single sequence or all 9 dynamic sequences:
```bash
python run.py ./configs/Dynamic/TUM_RGBD/{config_file}
bash scripts_run/run_tum_dynamic_all.sh
```

### Outdoor / Custom Monocular Sequences (`DROID-W`, `YouTube`, or Your Own Data)
Configs for **DROID-W** (`./configs/Dynamic/DROIDW/`) and **YouTube** (`./configs/Dynamic/YouTube/`) are also provided. To run on your own monocular RGB sequence:
1. Place RGB frames under:
```text
{Path_to_your_data}/
  └── rgb/
        ├── frame_00000.png
        ├── frame_00001.png
        └── ...
```
2. Copy `./configs/Custom/custom_template.yaml`, update `input_folder`, `scene`, and camera intrinsics `cam`, and run:
```bash
python run.py {Path_to_your_config}
```

---

## Evaluation & Runtime Reporting

Each run writes its outputs to `{output}/{scene}/`:

- **Camera Trajectory Accuracy (ATE RMSE)**:
  - Automatically evaluated whenever ground-truth poses are available and saved to `{save_dir}/traj/metrics_full_traj.txt` and `{save_dir}/traj/est_poses_full.txt` ([TUM format](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)).
  - Consolidate ATE RMSE `[cm]` across all evaluated scenes in `./output`:
    ```bash
    python scripts_run/summarize_pose_eval.py
    ```
- **Static Map & Rendering Quality (PSNR / SSIM / LPIPS)**:
  - Keyframe rendering metrics are saved to `{save_dir}/mapping_metrics_before_refine.csv` and `{save_dir}/mapping_metrics_after_refine.csv`, alongside `{save_dir}/final_gs.ply`, `{save_dir}/showcase_video.mp4`, and rendered plots under `{save_dir}/plots_after_refine/`.
  - Consolidate PSNR / SSIM / LPIPS across all evaluated scenes per dataset in `./output`:
    ```bash
    python scripts_run/summarize_mapping_eval.py
    ```
  - For Novel View Synthesis evaluation on Wild-SLAM Mocap:
    ```bash
    python eval_map/nvs_wild_slam.py
    ```
- **Runtime (FPS / Latency) & Peak GPU VRAM**:
  - Automatically logged to `{save_dir}/fps_stats.txt`, reporting online **`Overall FPS`**, **`ms/frame`**, **`Tracking FPS` (`ms/KF`)**, **`Mapping FPS` (`ms/KF`)**, per-process and combined **Peak Allocated / Reserved VRAM**, and offline Global BA / 20k refinement timings.
  - Consolidate per-scene and per-dataset FPS, per-frame latency, and VRAM tables/CSVs across `./output`:
    ```bash
    python scripts_run/summarize_fps_stats.py
    ```
  - For headless benchmarking, set `gui: False` and `online_plotting: False` in [configs/wildgs_slam.yaml](configs/wildgs_slam.yaml).

---

## Acknowledgement
We build upon several excellent open-source projects, including [WildGS-SLAM](https://github.com/GradientSpaces/WildGS-SLAM), [MonoGS](https://github.com/muskie82/MonoGS), [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM), [Splat-SLAM](https://github.com/google-research/Splat-SLAM), [GlORIE-SLAM](https://github.com/zhangganlin/GlORIE-SLAM), [NeRF On-the-go](https://github.com/cvg/nerf-on-the-go), [FiT3D](https://github.com/ywyue/FiT3D), and [Metric3D v2](https://github.com/YvanYin/Metric3D). We thank the authors for making their code publicly available.

## Citation

If you find our code or paper useful, please cite:
```bibtex
@article{karthik2026scout,
  title={SCOUT-SLAM: Structurally-Coupled Dual Uncertainty-Aware 3DGS SLAM in the Wild},
  author={Karthik, Kumaran and Jois, Pramat Shastri and Sundaram, Suresh},
  journal={arXiv preprint arXiv:2609.14634},
  year={2026}
}
```
