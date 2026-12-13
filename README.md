<p align="center">

  <h1 align="center">SCOUT-SLAM: Structurally-COupled UncertainTy-Aware 3DGS SLAM in the Wild</h1>

<p align="center">
TBD
</p>
<br>



<br>
<!-- TABLE OF CONTENTS -->
<details open="open" style='padding: 10px; border-radius:5px 30px 30px 5px; border-style: solid; border-width: 1px;'>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#installation">Installation</a>
    </li>
    <li>
      <a href="#quick-demo">Quick Demo</a>
    </li>
    <li>
      <a href="#run">Run</a>
    </li>
    <li>
      <a href="#evaluation">Evaluation</a>
    </li>
    <li>
      <a href="#acknowledgement">Acknowledgement</a>
    </li>
    <li>
      <a href="#citation">Citation</a>
    </li>
    <li>
      <a href="#contact">Contact</a>
    </li>
  </ol>
</details>


## Installation

1. First you have to make sure that you clone the repo with the `--recursive` flag.
The simplest way to do so, is to use [anaconda](https://www.anaconda.com/). 
```bash
git clone --recursive SCOUT-SLAM
cd DART-SLAM
```
2. Creating a new conda environment. 
```bash
conda create --name scout-slam python=3.12
conda activate scout-slam
```
3. Install CUDA 13.0 and torch-related pacakges
```bash
pip install uv # effecient package manager
conda install --channel "nvidia/label/cuda-13.0.1" cuda-toolkit
uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install torch-scatter -f https://data.pyg.org/whl/torch-2.10.0+cu130.html
uv pip install -U xformers==0.0.34 --index-url https://download.pytorch.org/whl/cu130
```
4. Install setuptools with a specific version. The latest version will cause some errors for steps 5 and 7. You can also skip this step and do step 5 and 7 without edit mode (remove ``-e``), see [issue](https://github.com/GradientSpaces/WildGS-SLAM/issues/50)
```bash
pip install setuptools==78.1.1
```
5. Install the CUDA extensions (`lietorch`, `diff-gaussian-rasterization-w-pose`, `simple-knn`, `droid_backends`, and `mfc_backends`).
```bash
bash install_extensions.sh
```
`install_extensions.sh` automatically detects your GPU compute capability and `nvcc` version and exports a compatible `TORCH_CUDA_ARCH_LIST` before installing all extensions (avoiding `ValueError: Unknown CUDA arch` errors on newer GPUs or mismatched `TORCH_CUDA_ARCH_LIST` environments without editing any submodules).

If you prefer installing manually (or overriding the target architecture, e.g. `8.9+PTX` or `9.0+PTX` under CUDA 11.8):
```bash
TORCH_CUDA_ARCH_LIST="8.9+PTX" python -m pip install --no-build-isolation \
  -e thirdparty/lietorch/ \
  -e thirdparty/diff-gaussian-rasterization-w-pose/ \
  thirdparty/simple-knn/ \
  -e .
```
6. Check installation.
```bash
python -c "import torch; import lietorch; import simple_knn; import diff_gaussian_rasterization; import droid_backends; import mfc_backends; print(torch.cuda.is_available())"
```
7. Install the remaining Python requirements.
```bash
python -m pip install -r requirements.txt --no-build-isolation
```
8. Install MMCV (used by metric depth estimator)
```bash
# Build from source for cu130 (latest is v2.2.0). Not available directly.
git clone https://github.com/open-mmlab/mmcv.git # Anywhere else
# Ensure in activate conda env
cd mmcv
python setup.py develop
```
9. Download the pretained models [droid.pth](https://drive.google.com/file/d/1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh/view?usp=sharing), put it inside the `pretrained` folder.

## Quick Demo
First download and zip the crowd sequence of Wild-SLAM dataset
```bash
bash scripts_downloading/download_demo_data.sh
```
Then, run WildGS-SLAM by the following command:
```
python run.py  ./configs/Dynamic/Wild_SLAM_Mocap/crowd_demo.yaml
```

If you encounter a CUDA out-of-memory error, a quick fix is to lower the image resolution. For example, add the following lines to your ```configs/Dynamic/Wild_SLAM_Mocap/crowd_demo.yaml``` file:
```bash
cam:
  H_out: 240
  W_out: 400
```

## Run

### Wild-SLAM Mocap Dataset ([🤗 Hugging Face](https://huggingface.co/datasets/gradient-spaces/Wild-SLAM/tree/main/Mocap))
Download the dataset by the following command. Although WildGS-SLAM is a monocular SLAM system, we also provide depth frames for other RGB-D SLAM methods. The following command only downloads the 10 dynamic sequences. However, we also provide some static sequences. Please check the huggingface page to download them if you are interested in testing with these sequences.
```bash
bash scripts_downloading/download_wild_slam_mocap_scene1.sh
bash scripts_downloading/download_wild_slam_mocap_scene2.sh
```
You can run WildGS-SLAM via the following command:
```bash
python run.py  ./configs/Dynamic/Wild_SLAM_Mocap/{config_file} #run a single sequence
bash scripts_run/run_wild_slam_mocap_all.sh #run all dynamic sequences
```

### Wild-SLAM iPhone Dataset ([🤗 Hugging Face](https://huggingface.co/datasets/gradient-spaces/Wild-SLAM/tree/main/iPhone))
Download the dataset by the following command:
```bash
bash scripts_downloading/download_wild_slam_iphone.sh
```

You can run WildGS-SLAM on any of the sequences via the following command:
```bash
python run.py  ./configs/Dynamic/Wild_SLAM_iPhone/{config_file} #run a single sequence
```
The data is collected by an iPhone and no GT camera pose is available. Therefore, it will be no files related to pose evaluation saved.

### Bonn Dynamic Dataset
Download the data as below and the data is saved into the `./Datasets/Bonn` folder. Note that the script only downloads the 8 sequences reported in the paper. To get other sequences, you can download from the [webiste of Bonn Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html).
```bash
bash scripts_downloading/download_bonn.sh
```
You can run WildGS-SLAM via the following command:
```bash
python run.py  ./configs/Dynamic/Bonn/{config_file} #run a single sequence
bash scripts_run/run_bonn_all.sh #run all dynamic sequences
```
We have prepared config files for the 8 sequences. Note that this dataset needs preprocessing the pose. We have implemented that in the dataloader. If you want to test with sequences other than the ones provided, don't forget to specify ```dataset: 'bonn_dynamic'``` in your config file. The easiest way is to inherit from ```bonn_dynamic.yaml```.

### TUM RGB-D (dynamic) Dataset
Download the data (9 dynamic sequences) as below and the data is saved into the `./Datasets/TUM_RGBD` folder. 
```bash
bash scripts_downloading/download_tum.sh
```
The config files for 9 dynamic sequences of this dataset can be found under ```./configs/Dynamic/TUM_RGBD```. You can run WildGS-SLAM as the following:
```bash
python run.py  ./configs/Dynamic/TUM_RGBD/{config_file} #run a single sequence
bash scripts_run/run_tum_dynamic_all.sh #run all dynamic sequences
```

### Your own dataset
1. Organize your image frames in the following structure:
```yaml
- {Path_to_your_data}
  - rgb
    - frame_00000.png
    - frame_00001.png
    - ...
```

2. Set up your config file using the template at: ``./configs/Custom/custom_template.yaml``. 
Modify the path to your input_folder and change the scene name.
Update the intrinsic parameters to match your dataset.

3. Run WildGS-SLAM!
```bash
python run.py {Path_to_your_config}
```

 ## Evaluation
 TBD
<!--
### Camera poses
The camera trajectories will be automatically evaluated after each run of WildGS-SLAM (if GT pose is provided). Statistics of the results are summarized in ```{save_dir}/traj/metrics_full_traj.txt```. The estimated camera poses are saved in ```{save_dir}/traj/est_poses_full.txt``` following the [TUM format](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).

We provide a python script to summarize the RMSE of ATE [cm]:
```bash
python scripts_run/summarize_pose_eval.py
```

### Novel View Synthesis
Only support for Wild-SLAM Mocap dataset.
```bash
python eval_map/nvs_wild_slam.py
``` -->

## Acknowledgement
We adapted some codes from some awesome repositories including [MonoGS](https://github.com/muskie82/MonoGS), [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM), [Splat-SLAM](https://github.com/google-research/Splat-SLAM), [GIORIE-SLAM](https://github.com/zhangganlin/GlORIE-SLAM), [nerf-on-the-go](https://github.com/cvg/nerf-on-the-go) and [Metric3D V2](https://github.com/YvanYin/Metric3D). Thanks for making codes publicly available. 

## Citation

If you find our code or paper useful, please cite
```bibtex
@article{karthik2026scout,
  title={SCOUT-SLAM: Structurally-Coupled Dual Uncertainty-Aware 3DGS SLAM in the Wild},
  author={Karthik, Kumaran and Jois, Pramat Shastri and Sundaram, Suresh},
  journal={arXiv preprint arXiv:2609.14634},
  year={2026}
}
```

## Contact
TBD
