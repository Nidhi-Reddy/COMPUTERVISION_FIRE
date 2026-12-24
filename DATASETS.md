# Datasets, pretrained weights and licences

Every dataset below is real, publicly released, and used under its stated licence.
Synthetic or simulated parts are labelled as such everywhere: the weather corruptions (fog, night, rain, glare, haze),
the fire-spread simulation, the response simulation, the disruptions (wind shift, unit failure, second fire) and the alerts.
Hotspots, terrain, land cover and camera images are real (observed). They are produced by
`src/firevision/weather.py` and are marked as synthetic in every table.
No dataset is redistributed in this zip. `scripts/` download them from the original or mirror location.

| # | Dataset | Used for | Size used | Licence | Source |
|---|---------|----------|-----------|---------|--------|
| 1 | **D-Fire** (Gaia Solutions on Demand) | image classifier + YOLO detector (train/val/test) | 21,527 images (official 17,221 train / 4,306 test); our train/val split is a hash split of the official train set | **CC0 1.0** for the collection (LICENSE file in the official repo). Images whose names start with `PublicDataset` come from HPWREN, FESB (Univ. of Split) and FireNet and keep their providers' terms | https://github.com/gaiasd/DFireDataset; HF mirror used for download: `hanvithSai/gavin-dfire-raw` |
| 2 | **PYRONEAR-2025 video sequences** (`pyronear/wildfires2025`, `videos/pyronear2025.zip`) | temporal / video early smoke detection (val + test sequences) | 59 val + 63 test sequences, 21,444 frames, YOLO smoke labels per frame | **Apache-2.0** (dataset card). Frames from HPWREN FIgLib are also CC BY-NC 4.0 ("Data courtesy of HPWREN, University of California San Diego"). Frames from ALERTWildfire keep their providers' terms. Academic, non-commercial use only | https://huggingface.co/datasets/pyronear/wildfires2025 |
| 3 | NASA **FIRMS** active fire (VIIRS S-NPP / NOAA-20 NRT) | LIVE satellite detection in the command app (needs MAP_KEY) | queried live | NASA open data; credit NASA FIRMS/LANCE | https://firms.modaps.eosdis.nasa.gov/ |
| 4 | NASA **FIRMS** VIIRS S-NPP standard processing archive, 2013-01 to 2026-09, box 76–77 E, 11–12 N | offline "replay" detection (demo: real fire of 19 Apr 2026, Nilgiris) | 9,904 hotspot rows, bundled in `data/firms_archive/` | NASA open data policy (acknowledgement requested) | Schroeder et al. (2014); https://firms.modaps.eosdis.nasa.gov/ |
| 5 | **Copernicus DEM GLO-30** | elevation, slope, aspect, hillshade of the incident area (read on demand from the AWS open-data bucket; Nilgiris grid bundled) | 64×64 km window per incident | Copernicus DEM licence (free use with attribution: "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved") | https://registry.opendata.aws/copernicus-dem/ |
| 6 | **ESA WorldCover 10 m 2021 v200** | land cover → estimated fuel model, non-burnable mask, built-up (settlements to protect) | same window | **CC BY 4.0** | Zanaga et al. (2022), doi:10.5281/zenodo.7254221 |
| 7 | **Open-Meteo** forecast API | live wind speed/direction, temperature, humidity for the incident (optional; manual entry otherwise) | queried live | data **CC BY 4.0** ("Weather data by Open-Meteo.com") | https://open-meteo.com/ |
| 8 | **ERA5 hourly reanalysis** via the Open-Meteo archive API | real weather of past fires (demo replay; spread validation §8.1) | queried per fire | Copernicus/ECMWF (Copernicus licence); Open-Meteo data CC BY 4.0 | Hersbach et al. (2020); https://open-meteo.com/en/docs/historical-weather-api |
| 9 | **OpenStreetMap** (optional, via `scripts/28_fetch_osm_resources.py`) | fire stations, helipads, water points, roads | not bundled | **ODbL**, "© OpenStreetMap contributors" | https://www.openstreetmap.org/copyright |
| 10 | **Sentinel-2 L2A** (optional, `scripts/29_sentinel2_burn_scar.py`) | burn-scar (dNBR) validation | not bundled | Copernicus Sentinel data licence (free, attribution) | https://registry.opendata.aws/sentinel-2-l2a-cogs/ |
| 11 | **FLAME 2** (optional, `scripts/21_rgb_thermal_fusion.py`) | RGB + thermal fusion | not downloaded (host unreachable here) | CC BY 4.0 | IEEE DataPort, doi:10.21227/swyw-6j78 |
| 12 | **NASA POWER** hourly point data (MERRA-2 based) | fallback weather for the spread calibration when the Open-Meteo archive quota is exhausted (WS10M, WD10M, T2M, RH2M) | queried per fire, cached | NASA open data (no restrictions; acknowledgement requested: "These data were obtained from the NASA Langley Research Center POWER Project funded through the NASA Earth Science Directorate Applied Science Program.") | https://power.larc.nasa.gov/ |

Datasets we reviewed but did not use, and why:
- **FLAME 2 / IGNITE (RGB + thermal):** these are the right datasets for RGB+thermal fusion. FLAME 2 is hosted on Clemson/IEEE DataPort, which this build environment could not reach. IGNITE is 26 GB, and its fire mask is *derived from the thermal image itself*, so a thermal-vs-RGB comparison on it would be circular. RGB+thermal fusion is kept as future work, with an optional thermal-image input rule in the app (see docs).
- **FASDD:** licence on the Science Data Bank record could not be verified from here, so it was left out.
- **athkot/fire-and-smoke-synthetic-10k (CC BY 4.0):** a candidate synthetic set. It was not needed because the real data was sufficient.

## Pretrained weights (transfer learning)
| Model | Weights | Licence |
|---|---|---|
| EfficientNet-B0 | timm `efficientnet_b0.ra_in1k` (ImageNet-1k) | Apache-2.0 (timm) |
| ConvNeXt-Tiny | timm `convnext_tiny.fb_in22k_ft_in1k` | MIT (ConvNeXt, Meta) |
| DINOv2 ViT-S/14 | timm `vit_small_patch14_dinov2.lvd142m` | Apache-2.0 (Meta) |
| ResNet-50 | timm `resnet50.a1_in1k` | Apache-2.0 (timm) |
| YOLO11n | Ultralytics `yolo11n.pt` (COCO) | AGPL-3.0 (Ultralytics). Fine for academic use; commercial use needs an Ultralytics licence |

## Citations
1. Han, R., Li, J., Liu, Y., Liu, H. (2026). Forest fire object detection based on multi-task model and extreme weather simulation algorithm. *Engineering Applications of Artificial Intelligence*, 163, 113099. https://doi.org/10.1016/j.engappai.2025.113099 *(reference paper)*
2. de Venâncio, P.V.A.B., Lisboa, A.C., Barbosa, A.V. (2022). An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices. *Neural Computing and Applications*. https://doi.org/10.1007/s00521-022-07467-z *(D-Fire)*
3. Lostanlen, M., Isla, N., Guillen, J., Zanca, R., Veith, F., Buc, C., Barriere, V. Constructing a Real-World Benchmark for Early Wildfire Detection with the New PYRONEAR-2025 Dataset. arXiv:2402.05349 (v3, 2025). *(video sequences)*
4. Dewangan, A., et al. (2022). FIgLib & SmokeyNet: Dataset and Deep Learning Model for Real-Time Wildland Fire Smoke Detection. *Remote Sensing*, 14(4), 1007. Data courtesy of HPWREN, University of California San Diego.
5. Tan, M., Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML.
6. Liu, Z., et al. (2022). A ConvNet for the 2020s. CVPR. *(ConvNeXt)*
7. Oquab, M., et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. TMLR.
8. He, K., et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
9. Jocher, G., Qiu, J. (2024). Ultralytics YOLO11. https://github.com/ultralytics/ultralytics
10. NASA FIRMS. Fire Information for Resource Management System, LANCE. https://firms.modaps.eosdis.nasa.gov/
11. Schroeder, W., Oliva, P., Giglio, L., Csiszar, I. A. (2014). The New VIIRS 375 m active fire detection data product: algorithm description and initial assessment. *Remote Sensing of Environment*, 143, 85–96.
12. Rothermel, R. C. (1972). A mathematical model for predicting fire spread in wildland fuels. USDA Forest Service Research Paper INT-115. *(spread physics)*
13. Byram, G. M. (1959). Combustion of forest fuels. In K. P. Davis (Ed.), *Forest Fire: Control and Use*. McGraw-Hill. *(fireline intensity → which units can attack)*
14. Zanaga, D., et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo. https://doi.org/10.5281/zenodo.7254221
15. European Space Agency / Airbus. Copernicus DEM GLO-30. https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM
16. Zippenfenig, P. Open-Meteo.com Weather API (Zenodo, versioned records). Licence and attribution: https://open-meteo.com/en/license
17. Farnebäck, G. (2003). Two-frame motion estimation based on polynomial expansion. SCIA. *(optical flow for smoke drift)*
18. Demo sample images in `demo/images/` are four D-Fire test images (CC0); demo videos are Pyronear test frames (Apache-2.0).
19. Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146, 1999–2049. https://doi.org/10.1002/qj.3803
20. Fosberg, M. A. (1978). Weather in wildland fire management: the fire weather index. Proc. Conf. on Sierra Nevada Meteorology, AMS. *(fire weather index shown in the app)*
21. Key, C. H., Benson, N. C. (2006). Landscape Assessment: ground measure of severity, the Composite Burn Index; and remote sensing of severity, the Normalized Burn Ratio. USDA FS RMRS-GTR-164-CD. *(dNBR thresholds)*
22. Simard, A. J. (1968). The moisture content of forest fuels. Canadian Department of Forestry, Information Report FF-X-14. *(equilibrium moisture content)*
23. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV. *(explainability)*
24. Zhang, J., et al. (2018). Top-down Neural Attention by Excitation Backprop. IJCV 126, 1084–1102. *(pointing-game evaluation of saliency maps)*
25. NASA Langley Research Center POWER Project. Prediction Of Worldwide Energy Resources, hourly API. https://power.larc.nasa.gov/docs/services/api/temporal/hourly/ *(fallback weather)*
26. Gelaro, R., et al. (2017). The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2). *Journal of Climate*, 30, 5419–5454. https://doi.org/10.1175/JCLI-D-16-0758.1
27. Hartley, R., Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press. *(pinhole camera, ray projection, triangulation)*
28. Telegram Bot API documentation. https://core.telegram.org/bots/api *(field alert bot; software interface, no data)*
