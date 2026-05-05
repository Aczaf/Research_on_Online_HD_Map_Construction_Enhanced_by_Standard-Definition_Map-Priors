# SD-MapTR: Enhancing Online HD Map Construction with SD Map Priors 🚗🗺️

This repository contains the official implementation for the undergraduate thesis: ***Research on Online High-Definition Map Algorithms Based on Standard-Definition Map Prior Enhancement***. 

Built upon the state-of-the-art pure-vision framework [MapTR](https://github.com/hustvl/MapTR), **SD-MapTR** introduces low-cost, widely accessible Standard-Definition (SD) maps (e.g., OpenStreetMap) as global topological priors. By leveraging Cross-Attention mechanisms and high-frequency sinusoidal encoding, this project successfully tackles the "weak alignment" (GPS drift) problem, significantly improving the robustness and accuracy of online vectorized HD map construction.

## ✨ Main Features

- **Ego-Centric Alignment Pipeline:** Automatically converts WGS84 coordinates (longitude/latitude) from OSM into ego-centric Euclidean coordinates, solving the spatial scale mismatch.
- **High-Frequency Sinusoidal Encoding (SMERF Encoder):** Maps discrete 2D absolute coordinates into high-dimensional representations to overcome the spectral bias of standard MLPs, capturing complex geometric shapes.
- **Cross-Attention Soft-Alignment:** Replaces rigid channel concatenation with a dynamic addressing mechanism, inherently resisting up to 3~5 meters of real-world GPS drift.
- **Engineering Robustness Design:** Features an adaptive `NaN`-prevention masking strategy for areas without SD Map coverage, and a Prior Dropout strategy to prevent modality laziness during training.

## 📊 Performance (nuScenes val set)

Models are evaluated under the Chamfer Distance threshold (0.5m, 1.0m, 1.5m). All models use ResNet-50 backbone and are trained for 24 epochs.

| Model | SD Map Prior | Divider AP | Ped_Crossing AP | Boundary AP | **mAP** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MapTR (Baseline) | ✖ | 0.5296 | **0.4801** | 0.5358 | 0.5151 |
| **SD-MapTR (Ours)** | ✔ | **0.5641** | 0.4717 | **0.5495** | **0.5285 (+1.34%)** |

> *Note: Our model demonstrates significant improvements (+3.45% AP) on strong-topology elements like lane dividers.*

## 🛠️ Getting Started

### 1. Installation
The environment requirements are identical to the original [MapTR](https://github.com/hustvl/MapTR). Please refer to their `docs/install.md` for detailed instructions (PyTorch, MMDetection3D, etc.).

### 2. Data Preparation
- Download the **nuScenes** dataset.
- Place the downloaded **OSM** (`.shp`) files in `data/data_osm/`.
- Ensure your `data/` folder structure looks like this:
```text
SD-MapTR/data/
├── nuscenes/
├── can_bus/
└── data_osm/
    ├── osm/          # .shp files (singapore-onenorth, boston-seaport, etc.)
    └── geo_opensfm.py # Projection utils
```

### 3. Training
To train the model on 4 GPUs with our optimized configuration (with Prior Dropout and CP enabled):
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 ./tools/dist_train.sh projects/configs/maptr/maptr_tiny_r50_24e_sdmap.py 4
```

### 4. Evaluation & Testing
To evaluate a trained model and reproduce the `52.85%` mAP:
```bash
CUDA_VISIBLE_DEVICES=0 python tools/test.py projects/configs/maptr/maptr_tiny_r50_24e_sdmap.py path/to/your/epoch_24.pth --eval chamfer
```
*(To test GPS drift robustness, simply modify the `ERROR_RADIUS` inside `projects/mmdet3d_plugin/datasets/pipelines/load_sdmap.py`.)*

## 🙏 Acknowledgements
This project is deeply inspired by and built upon the following excellent open-source works:
- [MapTR](https://github.com/hustvl/MapTR) (Base Framework)
- [SMERF](https://github.com/NVlabs/SMERF) (Sinusoidal Encoding concept)
- [P-MapNet](https://github.com/jike5/P-MapNet) (OSM Data Extractor & Projection)

We thank the authors for their contributions to the autonomous driving community.