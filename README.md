

# Official Repository for (CCF CAD/CG 2025) paper

#  [*Adaptive mesh-aligned Gaussian Splatting for monocular human avatar reconstruction*](https://www.sciencedirect.com/science/article/pii/S1524070325000475?via%3Dihub)



<!-- - Framework -->
<img src="assets/framwork.jpg" width="800"/> 



## Getting Started
- Create conda env with pytorch.
```
conda create -n meshavatar python=3.9
conda activate splatting

# pytorch 1.13.1+cu117 is tested
pip install torch==1.13.1 torchvision torchaudio functorch --extra-index-url https://download.pytorch.org/whl/cu117

# pytorch3d
git clone https://github.com/facebookresearch/pytorch3d.git
cd pytorch3d
pip install -e .

# install other dependencies
pip install tqdm omegaconf opencv-python libigl
pip install trimesh plyfile imageio chumpy lpips
pip install packaging pybind11
pip install numpy==1.23.1
```

- Clone this repo *recursively*. Install Gaussian Splatting's submodules.
```
git clone --recursive https://github.com/initialneil/SplattingAvatar.git
cd aliend_mesh_avatar

cd submodules/diff-gaussian-rasterization
pip install .

cd ../submodules/simple-knn
pip install .

cd ..
```

- Install `simple_phongsurf` for *walking on triangles*.
```
cd model/simple_phongsurf
pip install -e .
```

- Download [FLAME model](https://flame.is.tue.mpg.de/download.php), choose **FLAME 2020** and unzip it, copy 'generic_model.pkl' into `./model/imavatar/FLAME2020`,

- Download [SMPL model](https://smpl.is.tue.mpg.de/download.php) (1.0.0 for Python 2.7 (10 shape PCs)) and move them to the corresponding places:
```
mv /path/to/smpl/models/basicModel_f_lbs_10_207_0_v1.0.0.pkl model/smplx_utils/smplx_models/smpl/SMPL_FEMALE.pkl
mv /path/to/smpl/models/basicmodel_m_lbs_10_207_0_v1.0.0.pkl model/smplx_utils/smplx_models/smpl/SMPL_MALE.pkl
```

## Preparing dataset
We provide the preprocessed data of the 10 subjects used in the paper.

We use [Yolov8](https://github.com/Owen718/Head-Detection-Yolov8.git) for human facial detection.

We adopt [GCFSR](https://github.com/hejingwenhejingwen/GCFSR.git) for facial image super-resolution.

We utilize [face-parsing](https://github.com/zllrunning/face-parsing.PyTorch.git) to obtain facial semantic maps.

We leverage [metrical-tracker](https://github.com/Zielon/metrical-tracker) for FlAME parameter estimation.

We employ [FlashAvatar](https://github.com/USTC3DV/FlashAvatar-code.git) for head model reconstruction.

```
flamedata/          # FLAME dataset structure
├── alpha/        # Image Alpha channel files (e.g., transparent channel masks, foreground separation results)
	└── 000000.jpg
├── checkpoint/   # Predicted parameters from metrical-tracker
	└── 00001.frame
├── imgs/         # Head images detected by YOLO
	└── 00000.jpg
└── parsing/      # Semantic segmentation data
	├── 00000_mouth.png
	├── 00000_neckhead.png
	└── 00000_only_face.png

flamedata/
├── alpha/        # Image Alpha channel files (e.g., transparent channel masks, foreground separation results)
	└── 000000.jpg
├── checkpoint/   # Predicted parameters from metrical-tracker
	└── 00001.frame
├── imgs/         # Head images detected by YOLO
	└── 00000.jpg
├── parsing/      # Semantic segmentation data
	├── 00000_mouth.png
	├── 00000_neckhead.png
	└── 00000_only_face.png
└── crop_info.csv # Image coordinates of the detected images

smpldata/         # SMPL human body data
├── images
	└── image_0000.png
├── masks
	└── mask_0000.png
├── camera.pny     # Camera parameters
├── config.json    # Configuration file for SplattingAvatar
└── poses.npy      # SMPL pose parameters
```


## Training
```
python train_splatting_avatar.py --config configs/splatting_avatar.yaml --dat_dir <path/to/subject>
# for example:
python train_splatting_avatar.py --config configs/splatting_avatar.yaml --dat_dir /path-to/bala
```
## Evaluation
```
# Evaluate Body
python eval_splatting_avatar.py --config configs/splatting_avatar.yaml --dat_dir /path-to/bala/output-splatting/last_checkpoint

# Evaluate face
python eval_face_eval.py --config configs/splatting_avatar.yaml --dat_dir data/peoplesnapshot/female-4-casual --pc_dir female-4-casual/output-splatting/point_cloud/iteration_30000 --face_param data/female4  # Note: You also need to modify the FlashAvatar model on line 180
```

## GPU requirement
We conducted our experiments on a single NVIDIA RTX 3090 with 24GB.
Training with less GPU memory can be achieved by setting a maximum number of Gaussians.

```
# in configs/splatting_avatar.yaml
model:
  max_n_gauss: 300000 # or less as needed
```
or set by command line
```
python train_splatting_avatar.py --config configs/splatting_avatar.yaml --dat_dir <path/to/subject> model.max_n_gauss=300000
```



We thank the following authors for their excellent works!

- [instant-nsr-pl](https://github.com/bennyguo/instant-nsr-pl)
- [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [IMavatar](https://github.com/zhengyuf/IMavatar)
- [INSTA](https://github.com/Zielon/INSTA)
- [SplattingAvatar](https://github.com/initialneil/SplattingAvatar.git)
- [FlashAvatar](https://github.com/USTC3DV/FlashAvatar-code)
- [GCFSR](https://github.com/hejingwenhejingwen/GCFSR.git)
- [metrical-tracker](https://github.com/Zielon/metrical-tracker)

## License
Adaptive mesh-aligned Gaussian Splatting for monocular human avatar reconstruction
<br>
The code is released under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International Public License](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode) for Noncommercial use only. Any commercial use should get formal permission first.

[Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md)
<br>
**Inria** and **the Max Planck Institut for Informatik (MPII)** hold all the ownership rights on the *Software* named **gaussian-splatting**. The *Software* is in the process of being registered with the Agence pour la Protection des Programmes (APP).  
