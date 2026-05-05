# SD-MapTR: Enhancing Online HD Map Construction with SD Map Priors 🚗🗺️

This repository contains the official implementation for the undergraduate thesis: ***Research on Online High-Definition Map Algorithms Based on Standard-Definition Map Prior Enhancement***. 

Built upon the state-of-the-art pure-vision framework [MapTR](https://github.com/hustvl/MapTR), **SD-MapTR** introduces low-cost, widely accessible Standard-Definition (SD) maps (e.g., OpenStreetMap) as global topological priors. By leveraging Cross-Attention mechanisms and high-frequency sinusoidal encoding, this project successfully tackles the "weak alignment" (GPS drift) problem, significantly improving the robustness and accuracy of online vectorized HD map construction.

## 🙏 Acknowledgements
This project is deeply inspired by and built upon the following excellent open-source works:
- [MapTR](https://github.com/hustvl/MapTR) (Base Framework)
- [SMERF](https://github.com/NVlabs/SMERF) (Sinusoidal Encoding concept)
- [P-MapNet](https://github.com/jike5/P-MapNet) (OSM Data Extractor & Projection)

We thank the authors for their contributions to the autonomous driving community.
