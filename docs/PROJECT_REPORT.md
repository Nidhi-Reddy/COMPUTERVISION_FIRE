# FireVision: Multi-Model, Temporal and Weather-Robust Forest Fire and Smoke Detection from Images and Video

*M.Tech project report. Follow-up to Han et al. (2026), "Forest fire object detection based on multi-task model and extreme weather simulation algorithm", Engineering Applications of Artificial Intelligence 163, 113099.*

Every number in this report comes from a script in `scripts/` and a file in `results/`. Nothing was typed in by hand.
Test sets were used only once, for final reporting. Thresholds and model choices were tuned on validation data only.

---

## 1. Abstract

Early forest-fire warning from cameras needs three things. It must detect smoke and flames accurately, it must not raise false alarms on clouds, fog and sunsets, and it must work on continuous video in changing weather.
The reference paper (YOLOv7 multi-task model with simulated weather) works on single images, evaluates on its own collected dataset, and tests weather only with simulated images.
We built and compared a family of models on public, licensed data:

1. **Model selection by experiment.** Four pretrained backbones (ResNet-50, EfficientNet-B0, ConvNeXt-Tiny, DINOv2 ViT-S/14) were compared on D-Fire (21,527 real images, CC0). The best single model, ConvNeXt-Tiny, reaches **0.961 test mAP**.
2. **Two-model integration.** Concatenating ConvNeXt-Tiny and DINOv2 features raises test mAP to **0.973** (+0.012, 95% CI +0.009 to +0.014, paired bootstrap). False alarms drop from 7.6% to 5.9% and misses drop from 9.2% to 5.9%. A 4-model average is no better on validation (0.975 vs 0.975), so we keep the simpler 2-model system.
3. **Temporal (video) detection.** On 52 real wildfire test sequences, the false-alarm rate on pre-smoke frames was capped at ≤10% (threshold tuned on separate validation videos). Under that cap, a causal **GRU** over per-frame scores detected **46/52 fires (88%)**. A single-frame detector caught 27/52 (52%). The GRU had a 2.4% pre-smoke false-alarm rate. Tiling each frame (full + 2×2) improved frame AP from 0.765 to 0.817, and the GRU raised it to 0.847.
4. **Weather robustness.** Night and rain hurt most: mAP falls from 0.972 to 0.887 and 0.925. Weather-augmented training recovers **+0.033 (night)** and **+0.022 (rain)** mAP and halves missed fires at night, at the cost of more false alarms.
5. **Localisation.** A YOLO11n detector, trained only briefly on CPU (box mAP50 0.506), draws boxes. Fusing its score with the classifier did not raise mAP (+0.0001, not significant), so it is used for localisation only (§6.5).
6. **From detection to response (FireVision Command).** A command-centre app turns a camera or satellite detection into a simulated incident. It detects fires from images, video or NASA FIRMS hotspots. It extracts CV variables (severity → initial fire size, camera bearing → fire location, smoke drift → wind direction, growth rate). It builds terrain and fuel for any location from Copernicus DEM and ESA WorldCover, and forecasts spread with wind, slope and fuel. It also estimates the resources needed, compares four dispatch strategies, and handles wind shifts, unit failures and second fires live. Finally it issues alerts and a briefing (§7). The response part is simulated and labelled as such.
7. **Third-round additions (§8.4–8.8).** A box-supervised segmenter gives fire and smoke areas (fire pixel precision 0.65 vs 0.18 for a colour rule). Grad-CAM shows where the model looks (peak inside the fire box 62% vs 31% for a centre guess). Camera geometry on the 30 m terrain model gives distance and plume height, multi-camera triangulation gives a position with an error ellipse, and drone telemetry maps detections and burning area on the ground. Calibrating spread speed on 88 older FIRMS fires cut the timing error on 77 held-out newer fires from 0.77 to 0.65 (95% CI of the change −0.20 to −0.05), but direction skill stayed at chance. A Telegram bot sends operator-confirmed alerts to the field.

## 2. Reference paper and the gaps we address

The reference paper proposes a YOLOv7-based multi-task network with these parts: detection, segmentation and classification heads; TFFM, MFANM and CAFM modules; SIoU loss; and image-level simulation of fog, strong light, night and rain. Its data is a 25,433-image collected dataset. It reports +5.5% mAP over YOLOv7 at 36 FPS on an RTX 4070.

| Gap in the reference paper | What we did | Evidence |
|---|---|---|
| One architecture, no systematic model comparison | Compared 4 modern backbones under an identical protocol, plus 8 ensembles | §6.1, §6.2 |
| No test of whether combining models helps | Early fusion (feature concatenation) and late fusion (probability averaging), with a significance test | §6.2 |
| Single images only; fire is a temporal process | Video sequences, persistence rules, and a learned GRU temporal model | §6.4 |
| Weather tested only with simulation; no train-vs-test separation of the effect | Measured the per-condition drop, and the effect of weather-augmented *training*, on held-out real images | §6.3 |
| Small or distant smoke | Frame tiling (full + 2×2), measured on real camera footage | §6.4 |
| Evaluated on its own data | Public, licensed datasets (D-Fire, PYRONEAR-2025). Videos come from different camera networks than the training images | §3 |
| No satellite or other independent evidence | NASA FIRMS hotspot corroboration in the app | §7 |

We do **not** claim to beat the reference paper's numbers. The datasets and metrics differ: they report box mAP on their own data, while our headline is image-level mAP on D-Fire. The comparison that matters is *within* this report: same data, same split, different methods.

## 3. Data

Full licences and citations are in `DATASETS.md`.

| Dataset | Role | Split used |
|---|---|---|
| **D-Fire** (CC0 1.0) | train / val / test for classifiers and the YOLO detector | Official test set: **4,306** images, untouched. Official train set (17,221) split by file-name hash into **15,515 train / 1,706 val**. Classifier heads were trained on a fixed random 6,000-image subset of train (CPU budget). |
| **PYRONEAR-2025 video sequences** (Apache-2.0; HPWREN frames CC BY-NC 4.0) | temporal experiments | Official **val** (59 sequences) for training the GRU and tuning thresholds. Official **test** (63 sequences, 58 with ≥4 frames, 52 containing smoke) for reporting. Up to 40 evenly spaced frames per sequence. Sources: HPWREN 31, ALERTWildfire 16, Pyronear 6, Force06 4, ADF 1. |
| NASA FIRMS VIIRS NRT | live satellite corroboration | queried on demand |
| Synthetic weather corruptions | augmentation and robustness test only | generated by `src/firevision/weather.py`, seeded, always marked *synthetic* |

**Labels.** D-Fire YOLO boxes are converted to two image-level labels, *fire* and *smoke*, which may both be present. The test distribution is: none 2,005; smoke only 1,186; fire+smoke 895; fire only 220.

**Leakage note.** D-Fire's official train/test split was made by the D-Fire authors. Some `AoF` surveillance images are consecutive frames from the same cameras, so train and test may contain visually similar frames. This can inflate the absolute D-Fire numbers for all models equally. It does not change the ranking. The video experiment is a stronger generalisation test: different camera networks and countries, and whole sequences.

## 4. System architecture

```
                 ┌──────────────── image or video frame ────────────────┐
                 │                                                       │
        full frame + 2x2 tiles (5 crops, 224 px)                 YOLO11n detector
                 │                                               (fire/smoke boxes)
     ┌───────────┴───────────┐                                         │
 ConvNeXt-Tiny            DINOv2 ViT-S/14                              │
 (ImageNet-22k)           (self-supervised)                            │
     └──── feature concatenation (768+384) ──┐                         │
             logistic-regression head         │                        │
             P(fire), P(smoke) per crop → max │                        │
                 │                            │                        │
                 ├── image verdict ◄──────────┴─── optional fusion ◄───┘
                 │
     video: per-frame crop probabilities (5x2) + their change
                 │
          causal GRU (32 units) → alert probability per frame → ALERT
                 │
     NASA FIRMS hotspots within R km of the camera → CONFIRMED / CAMERA ONLY / SATELLITE ONLY
```

## 5. Methods

**5.1 Backbones (transfer learning).** All four backbones come from `timm`. Their pretrained weights are frozen, and a standardised logistic-regression head is trained per label. The regularisation C is chosen from {0.01, 0.05, 0.2, 1} on validation AP.
Frozen-feature probing makes the comparison fair and cheap: all models see identical data and identical heads. It ran on a 4-core CPU.

**5.2 Ensembles.**
- *Late fusion*: average the probabilities of 2 or 4 models.
- *Early fusion*: concatenate the features of the top-2 models and train one head on them.

We test every pair, plus all four models. The ensemble is selected on **validation** mAP. The gain over the best single model is tested with a paired bootstrap on the test set (1,000 resamples).

**5.3 Thresholds.** For each label, the decision threshold maximises F1 on the validation set. This gives precision, recall, F1, false-alarm rate (an alarm on an image with no fire and no smoke) and miss rate (no alarm on an image with fire or smoke).

**5.4 Weather corruptions** (`weather.py`):
- fog: depth-graded airlight plus low-frequency noise
- night: gamma, exposure drop, cool tint and sensor noise
- rain: streaks, dimming and lens blur
- glare: sun flare and over-exposure
- haze: contrast loss and desaturation

The *robust* model's head is trained on clean features plus one randomly weather-corrupted copy of every training image. Test corruptions are seeded per image, so every model sees identical inputs. Evaluation uses a fixed random subset of 2,000 test images per condition (CPU budget).

**5.5 Temporal model.** Each frame becomes 5 crops: the full frame and four quarters. The quarters keep small, distant smoke from vanishing when a 3,000-pixel frame is shrunk to 224. Each crop gets fire and smoke probabilities, giving a 10-value vector per frame. We add its first difference (how much the scores *changed*), for 20 inputs per frame.
A 1-layer causal GRU (32 hidden units) is trained with per-frame labels on the validation sequences only. Its alert threshold comes from 5-fold out-of-fold predictions on those same validation sequences.
All rules are tuned under the same operating constraint: **≤10% of pre-smoke frames may raise an alarm** on validation. They are then reported on the test sequences.

The rules compared are:
- single-frame threshold, without tiling and with tiling
- EMA smoothing
- 2-of-3 and 3-of-5 persistence
- the GRU

**5.6 Detector.** Ultralytics YOLO11n was fine-tuned from COCO weights on D-Fire (same split; classes smoke and fire). The CPU budget run used 5,000 training images, image size 416 and 6 epochs. The GPU command in the README trains on the full set at 640 px.

**5.7 Classifier + detector fusion.** The detector's image-level score per class is its maximum box confidence. The fused score is (1−w)·classifier + w·detector, with w chosen on validation.

## 6. Results

### 6.1 Backbone comparison (D-Fire test, n = 4,306; frozen features + logistic regression)

| model           |   mAP |   fire AP |   smoke AP |   macro F1 |   4-way acc |   event acc |   false alarm |   miss |
|:----------------|------:|----------:|-----------:|-----------:|------------:|------------:|--------------:|-------:|
| **ConvNeXt-Tiny**   | **0.961** |     0.973 |      0.950 |      0.903 |       0.856 |       0.915 |         0.076 |  0.092 |
| DINOv2 ViT-S/14   | 0.960 |     0.964 |      0.956 |      0.899 |       0.853 |       0.916 |         0.096 |  0.074 |
| EfficientNet-B0 | 0.952 |     0.959 |      0.944 |      0.891 |       0.845 |       0.908 |         0.104 |  0.082 |
| ResNet-50        | 0.945 |     0.952 |      0.937 |      0.880 |       0.834 |       0.906 |         0.082 |  0.105 |

ConvNeXt is best at **fire**. DINOv2 is best at **smoke**. Their errors differ, which is why combining them helps.

### 6.2 Combining two models (selected on validation, reported on test)

| model | val mAP | test mAP | fire AP | smoke AP | macro F1 | 4-way acc | false alarm | miss |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| **concat(ConvNeXt + DINOv2)** (deployed) | **0.975** | **0.973** | 0.977 | 0.969 | 0.923 | 0.890 | 0.059 | 0.059 |
| avg(all 4 models) | 0.975 | 0.974 | 0.979 | 0.969 | 0.930 | 0.897 | 0.041 | 0.067 |
| avg(ConvNeXt + DINOv2) | 0.972 | 0.971 | 0.976 | 0.965 | 0.918 | 0.880 | 0.047 | 0.084 |
| avg(DINOv2 + ResNet-50) | 0.970 | 0.969 | 0.973 | 0.965 | 0.916 | 0.881 | 0.064 | 0.063 |
| avg(EffNet-B0 + DINOv2) | 0.969 | 0.969 | 0.972 | 0.966 | 0.921 | 0.884 | 0.077 | 0.053 |
| avg(ConvNeXt + ResNet-50) | 0.969 | 0.967 | 0.975 | 0.958 | 0.912 | 0.873 | 0.057 | 0.077 |
| avg(EffNet-B0 + ConvNeXt) | 0.966 | 0.968 | 0.976 | 0.961 | 0.919 | 0.879 | 0.072 | 0.063 |
| avg(EffNet-B0 + ResNet-50) | 0.964 | 0.964 | 0.971 | 0.958 | 0.905 | 0.869 | 0.055 | 0.089 |

- **Every** two-model ensemble beats every single model.
- The best one, concat(ConvNeXt + DINOv2), improves on the best single model by **+0.0117 test mAP** (95% CI +0.0094 to +0.0144; 0 of 1,000 bootstrap resamples ≤ 0).
- The 4-model average ties on validation and is only +0.001 on test, but it costs twice the compute. Following the brief ("don't integrate too many models"), we deploy the 2-model system.

![model comparison](figures/model_comparison.png)

### 6.3 Weather robustness (2,000 test images per condition; synthetic corruptions of real images)

Test mAP of the avg(ConvNeXt + DINOv2) classifier:

| condition | baseline training | weather-augmented training | change |
|:--|--:|--:|--:|
| clean | 0.972 | 0.970 | −0.002 |
| fog | 0.964 | 0.964 | 0.000 |
| **night** | 0.887 | **0.920** | **+0.033** |
| **rain** | 0.925 | **0.947** | **+0.022** |
| glare | 0.963 | 0.965 | +0.002 |
| haze | 0.970 | 0.969 | −0.001 |

| training | condition | miss rate | false-alarm rate |
|:--|:--|--:|--:|
| baseline | night | 0.320 | 0.100 |
| weather-augmented | night | **0.143** | 0.199 |
| baseline | rain | 0.181 | 0.127 |
| weather-augmented | rain | **0.100** | 0.138 |

**Reading:**
- Fog, haze and glare barely hurt these pretrained backbones.
- **Night and rain** are the real weaknesses.
- Weather-augmented training fixes most of the night/rain loss and halves missed fires at night. It also doubles night false alarms at the validation-tuned threshold, and costs 0.002 mAP on clean images.

So the deployed default is the clean-trained head. The weather-augmented head (`results/probe_*_weather.pkl`) is the recommended choice for night or rain-heavy deployments.
This is an honest trade-off, not a free gain. The corruptions are synthetic, which is a limitation shared with the reference paper. Real night and rain footage is in §8 future work.

![weather](figures/weather_robustness.png)

### 6.4 Video / temporal early smoke detection (52 real test sequences with smoke; 58 test sequences)

All thresholds were tuned on the validation sequences under the constraint *pre-smoke false alarms ≤ 10%*.

| method | frame AP | frame F1 | precision | recall | fires detected | pre-smoke false alarms | median delay (frames) |
|:--|--:|--:|--:|--:|:--|--:|--:|
| single frame, full frame only | 0.765 | 0.476 | 0.850 | 0.331 | 27/52 (52%) | 6.8% | 2 |
| single frame, full + 2×2 tiles | 0.817 | 0.519 | 0.904 | 0.364 | 35/52 (67%) | 5.0% | 3 |
| EMA smoothing | 0.817 | 0.490 | 0.919 | 0.334 | 30/52 | 4.2% | 4 |
| 2-of-3 persistence | 0.817 | 0.502 | 0.919 | 0.346 | 32/52 | 4.2% | 3.5 |
| 3-of-5 persistence | 0.817 | 0.512 | 0.921 | 0.354 | 30/52 | 4.2% | 4 |
| **GRU temporal model** | **0.847** | **0.705** | 0.866 | **0.595** | **46/52 (88%)** | **2.4%** | 3 |

**Reading:**
- **Tiling** helps distant, small smoke: frame AP goes from 0.765 to 0.817, and 8 more fires are caught.
- Hand-made smoothing rules (EMA, k-of-n) do *not* help at a fixed false-alarm budget.
- The **learned GRU** uses how scores *evolve* over time. It catches **19 more fires than the single-frame baseline** with *fewer* false alarms.

"Delay" is counted in sampled frames after the first labelled smoke frame. Sequences were subsampled to ≤40 frames, so the gap between frames varies by source (about 30 s to 1 min for HPWREN).

![video](figures/video_temporal.png)

### 6.5 YOLO detector and classifier + detector fusion

**Detector (YOLO11n, CPU budget run: 5,000 train images, 416 px, 6 epochs).** D-Fire test set, 4,306 images (4,302 with readable labels):

| class | box AP50 | box AP50-95 |
|:--|--:|--:|
| smoke | 0.552 | 0.289 |
| fire | 0.461 | 0.214 |
| **all** | **0.506** | **0.251** |

Precision is 0.559 and recall 0.488. Inference takes about 10 ms per image on this CPU at 416 px.
Validation mAP50 was still climbing every epoch (0.23, 0.32, 0.33, 0.41, 0.49), so the detector is **under-trained**, not saturated. The full-data GPU command in the README (YOLO11s, 640 px, 60 epochs) is the intended production setting.

**Does adding the detector to the classifier ensemble help?** (Image-level labels, D-Fire test.)

| model | mAP | fire AP | smoke AP | macro F1 | 4-way acc | false alarm | miss |
|:--|--:|--:|--:|--:|--:|--:|--:|
| best single (ConvNeXt-T) | 0.961 | 0.973 | 0.950 | 0.903 | 0.856 | 0.076 | 0.092 |
| **classifier ensemble (ConvNeXt + DINOv2)** | **0.973** | 0.977 | 0.969 | 0.923 | 0.890 | 0.059 | 0.059 |
| YOLO11n alone (max box confidence) | 0.915 | 0.944 | 0.885 | 0.856 | 0.766 | 0.231 | 0.113 |
| ensemble + YOLO (w_det = 0.3, chosen on val) | 0.973 | 0.980 | 0.967 | 0.927 | 0.896 | 0.040 | 0.070 |

Adding the detector does **not** change mAP: +0.0001, 95% CI −0.0019 to +0.0019, p = 0.45.
It trades misses for false alarms. False alarms fall from 5.9% to 4.0%, but misses rise from 5.9% to 7.0%.
For an early-warning system a missed fire is the costlier error, so **the deployed decision uses the classifier ensemble alone**. YOLO is used to *localise* (draw boxes) and as a visual explanation of where the fire or smoke is.
This is the honest answer to "do two integrated models give more accuracy?":
- **yes** for two complementary classifiers (+0.012, significant)
- **no** for adding this weakly trained detector

The detector question should be re-run after full GPU training.

![examples](figures/examples.png)

*Eight random test images (seed 11). Seven of the eight image-level verdicts are correct. The one in red is a night scene labelled "fire" only; the model reports both fire and smoke.*

## 7. FireVision Command: from detection to response (app/command_app.py)

Detection alone only answers "is there a fire?". A fire service also needs to know **where** it is, **how it will spread**, **what to send**, **what happens if the wind changes**, and **who to warn**. FireVision Command puts the CV models at the front of a complete incident pipeline:

```
 DETECT ①                      EXTRACT VARIABLES              INCIDENT ②                     RESPOND ③–⑥
 camera image ─ CV ensemble ─┐  flame / smoke area (%)        terrain: Copernicus DEM 30 m    spread forecast (24-member
 camera video ─ CV + GRU ────┼─ severity → initial size  ──► fuel: ESA WorldCover 10 m   ──► ensemble, 10–240 min)
 NASA FIRMS (live / replay) ─┘  smoke drift → wind dir        weather: Open-Meteo / manual    resources needed (fleet sweep)
                                growth rate (%/min)           64×64 grid, 100 m cells,        strategies L1–L4 compared
                                camera pose → fire lat/lon    10-min steps (Rothermel/Byram)  live command + disruptions
                                                                                              CAP-style alerts + briefing
```

### 7.1 Variables the computer-vision models extract (and what each one drives)

| Variable | How it is measured | Used for |
|---|---|---|
| P(fire), P(smoke) | ConvNeXt-T + DINOv2 ensemble, full frame + 2×2 tiles | detection verdict, alarm |
| fire/smoke boxes | YOLO11n | where in the frame; box count |
| flame pixel fraction, flame brightness | HSV flame mask (hue ≤ 35°, high saturation and value) | severity index |
| smoke pixel fraction | low-saturation bright pixels inside smoke boxes | severity index |
| severity index → class (none / incipient / developing / established) | weighted combination of the above | **initial fire radius in the simulation (1–3 cells)** |
| fire x-position in frame | centroid of flame mask or boxes | **fire bearing = heading + (x − 0.5)·HFOV → fire lat/lon** |
| burning area (ha) | flame fraction × ground footprint (top-down drone images only) | reported |
| smoke-drift direction | Farnebäck optical flow on smoke/flame pixels between frames | **wind-direction evidence (can override the forecast wind)** |
| growth rate (%/min) | log-linear fit of flame area over alert frames | reported; fast growth = high priority |
| first-alert time | causal GRU over per-frame crop probabilities | early warning time |

The geolocation and wind evidence are approximate: a single side-looking camera only sees the left-right component of smoke motion, and the distance to the fire is an operator estimate. Both are labelled as estimates in the app.

### 7.2 Satellite detection

* **LIVE:** NASA FIRMS VIIRS NRT hotspots inside a radius around a point (needs your MAP_KEY, typed into the sidebar or set as `FIRMS_MAP_KEY`; it is kept only in memory).
* **Replay (offline):** the bundled real VIIRS archive (2013–2026, 76–77 °E, 11–12 °N). The demo replays the real fire of **19 April 2026** in the Nilgiris (49 hotspots).
* Hotspots within 2 km are grouped into incidents (single linkage). Each hotspot marks the burning cells at the start of the simulation.

### 7.3 Incident model (simulated)

The incident area is a 6.4 × 6.4 km grid centred on the fire, built on demand from the Copernicus DEM and ESA WorldCover (about 2–9 s; cached). Offline, the bundled Nilgiris grid is used. Spread uses a Rothermel-structured cellular automaton (wind, slope and fuel moisture effects; Byram fireline intensity), with dead-fuel moisture from temperature and humidity (Simard EMC). The response agents are crews, engines and helicopters with intensity limits (350 / 1,700 / 4,000 kW/m), travel speeds and water. All physical parameters are in `config/default.yaml`, and every estimated value is marked ESTIMATED there. The simulation is **not calibrated** against observed 100 m spread in India; it is a decision-support model, and its outputs are labelled *simulated*.

### 7.4 Strategies and resources

* **L1 Baseline:** nearest feasible unit. **L2 Risk-aware:** Hungarian assignment of units to the highest-risk targets ahead of the fire. **L3 Dynamic:** re-plans every 10 min as the fire and the wind change. **L4 Resource-optimised:** L3 with the smallest fleet that reaches 90% of the best achievable protection; the rest stay in reserve.
* **Resources needed:** every combination of crews/engines/helicopters up to the available pool is simulated 3 h ahead from the current fire state. The app shows the cost-vs-protected-area Pareto chart and recommends the cheapest fleet reaching ≥ 90% of the best protection (relative unit costs 1 : 2 : 5).
* Earlier paired evaluation of the same engine on 30 simulated fires (Fireline project): L3 affected 26.8 ha less than L1 (p = 0.013). On a single incident any strategy can win, and the app shows the actual numbers for that incident.

### 7.5 Disruptions (wind shift and more)

Applied to the running incident without a restart: **wind reversal + 1.5× speed**, **failure of the most capable unit**, **secondary spot ignition ≥ 1.5 km away**, or all three together. After each one the app compares the *original plan* (frozen) with the *adapted re-plan* from the same moment, so the value of adapting is measured, not assumed.

### 7.6 Layout and controls (user guide)

**Sidebar.** Icon navigation grouped as Overview / Detect / Analyse / Respond / Evidence, then **Incident conditions**: wind speed, wind direction, temperature and relative humidity. Below the sliders, the derived fire-weather factors update as they move: dead-fuel moisture (Simard), the Fosberg fire weather index (0–100), the direction the fire heads, and mid-flame wind. An expander holds a scheduled wind shift (time, direction change, speed factor), the resources (crews, engines, helicopters), the duration and the dispatch strategy. **Apply now** changes the running incident from the current minute; **Restart** starts it again from t = 0 with these settings. **Load demo** replays the real FIRMS fire of 19 Apr 2026 with the real ERA5 weather of that day.

| Where | Control | What happens |
|---|---|---|
| Sidebar · Incident conditions | sliders + **Apply now** | The weather of the running incident changes from now on; forecast, plan and alerts update. |
| Sidebar · Incident conditions | **Restart** | Same incident from t = 0 with these conditions, resources, duration, strategy and optional scheduled wind shift. |
| Sidebar | **Load demo** | Real FIRMS hotspots + ERA5 weather of 19 Apr 2026 → incident → Live command. |
| Detect fire | **Analyse image / video**, **Fetch hotspots**, **Create incident** | CV or satellite detection, extracted variables, incident built at that location. |
| Live command · top bar | **Run · Pause · +10 min · +1 h · Reset · speed** | Real-time clock; map, units, KPIs, factors, recommendations and alerts refresh every tick. |
| Live command | **Change the weather now** | Wind, direction, temperature, humidity for the running incident. |
| Live command | **Inject a disruption** (configurable) or **Wind shift / Unit failure / Second fire** | Applied without restart; original vs adapted plan compared below the map. |
| Incident · Forecast · Resources | **What-if** | Tests a weather change on a copy of the incident; both futures side by side; live incident untouched. |
| Incident & conditions | **Resource file** → **Use these resources** | Real stations, helipads, water points and roads become simulation layers (§8, item 6). |
| Resources & strategy | **Estimate resources needed**, **Compare dispatch strategies** | Fleet sweep and L1–L4 comparison. |
| Alerts & briefing | **Send to operator**, **Generate briefing** | Alerts wait for confirmation; briefing and CAP downloads. |
| Live feeds & operator | **Start camera monitor**, **Start FIRMS polling**, **Confirm & send / Reject** | Continuous detection; nothing is sent without an operator; rejected frames become hard negatives. |

Live command shows two rows of factors: the fire situation (status, affected area, +120 min forecast, protected area, units, water/line/travel) and fire behaviour (wind, temperature and humidity, dead-fuel moisture, fire weather index, head rate of spread, peak Byram intensity with flame length 0.0775·I^0.46). Screenshots are in `docs/screens/`.

![Live command running in real time](screens/05_live_running.png)

![Live command after a disruption (wind reversal, unit failure, second fire)](screens/05_live_disruption.png)

### 7.7 Simple detector app

`app/app.py` is the original lightweight detector (image, video and FIRMS corroboration only). It is kept for quick tests.

**Demo files** (`demo/`): four real D-Fire test images (CC0), and two Pyronear camera videos (Apache-2.0). `pyronear_brison_smoke_onset.mp4` has smoke from frame 18; the GRU first alerts at frame 21. `pyronear_salaunes_no_smoke.mp4` raises no alert.

CPU latency on a 4-core machine: about 0.25 s per image for both backbones (×5 with tiling). Incident build: 2–9 s; forecast: ~1 s; fleet sweep: ~35 s; strategy comparison: ~5 s.

## 8. Development upgrades (second round)

Everything below is in the zip. Results marked *measured* were produced in the build environment. Items marked *ready to run* need your GPU, data or accounts; no numbers are claimed for them.

| # | Upgrade | Files | Status / result |
|---|---|---|---|
| 1 | End-to-end GPU fine-tuning of the deployed pair (ConvNeXt-T + DINOv2 fused), mixed precision, hard-negative weighting; full-data YOLO11s at 640 px | `scripts/gpu_train_all.sh`, `08_finetune.py`, `25_compare_finetuned.py`, `models.FusionClassifier` | *Ready to run.* Pipeline smoke-tested on CPU; the comparison script reproduces the deployed baseline (test mAP 0.973) and adds a paired bootstrap for each fine-tuned model. Use with `FIREVISION_DEPLOY=models/deploy_finetuned.json`. |
| 2 | RGB + thermal fusion (gated attention between an RGB and a 1-channel IR branch), ablation rgb / ir / fusion, flight-level split (no frame leakage) | `models.RGBThermalNet`, `scripts/21_rgb_thermal_fusion.py` | *Ready to run* on FLAME 2 (CC BY 4.0); all three modes tested end to end on dummy tensors. |
| 3 | Evaluation on your own footage (e.g. Nilgiris towers/drones): detection, delay, false alarms per hour; false-alerting frames saved as hard negatives | `scripts/22_eval_local_footage.py`, `data/local_footage/labels_example.csv` | *Measured on the 2 demo videos*: smoke detected 1.5 s after labelled onset, 0 false alerts. Your footage: ready to run. |
| 4 | Live feeds: RTSP/HTTP/webcam stream monitor with the GRU; automatic FIRMS polling (new hotspots only); live Open-Meteo weather; ERA5 weather for replayed fires | `command/live_feed.py`, app page *Live feeds & operator*, `weather_live.fetch_historical` | *Tested* with a video file standing in for a camera (alert raised) and with archive polling (48 hotspots → incidents). |
| 5 | Spread validation against later satellite detections | `scripts/27_validate_spread_firms.py`, `results/spread_validation_firms.*` | *Measured* (see 8.1). Sentinel-2 dNBR burn-scar comparison: `scripts/29_sentinel2_burn_scar.py`, *ready to run* (STAC host not reachable here). |
| 6 | Real resources: fire stations, depots, helipads, water points, roads | `command/resources.py`, `scripts/28_fetch_osm_resources.py`, engine changes in `fireline/agents.py` | *Tested* (unit test). Units start at your stations, engines refill at the nearest water point and drive at road speed on roads. OSM fetch is *ready to run*. |
| 7 | False-alarm reduction: hard look-alike negatives; human confirmation before any alert leaves the system | `scripts/24_hard_negatives.py`, operator queue (app + API) | *Measured* (see 8.2). Confirm/reject flow *tested*. |
| 8 | Edge deployment: ONNX export + INT8 dynamic quantisation, benchmark | `scripts/26_export_edge.py`, `results/edge_benchmark.*` | *Measured* (see 8.3). |
| 9 | Production service: REST API with logins and roles, SQLite store + audit log, SMS/WhatsApp (Twilio) and webhook hooks, Prometheus metrics, Docker compose | `src/firevision/service/`, `Dockerfile`, `docker-compose.yml`, `.env.example`, `tests/test_service.py` | *Tested* with FastAPI's test client (logins, roles, confirm-before-send, no double send, metrics). Without credentials, messages are logged as *dry run*. Docker image not built here (PyTorch download host blocked in the sandbox). |

### 8.1 Spread validation against later FIRMS detections (measured)

51 real fires from the bundled VIIRS archive (2013–2026) were seen at one overpass and again 10–14 h later; 287 hotspots at the second overpass were new (> 500 m from earlier ones). The simulator started from the first-overpass hotspots on a grid built for each place, with the real hourly ERA5 weather of that day and no suppression.

| Measure | Simulator | Same, wind turned 180° | No skill |
|---|---|---|---|
| Directional skill: P(new hotspot reached before the same offset rotated 90/180/270°) | **0.528** (gain over 0.5: +0.028, 95% CI −0.026 to +0.084) | 0.472 | 0.500 |
| Median angle between observed and simulated growth direction | **69°** | 95° | 90° |

The simulator points the right way more often than chance and more often than with the wind reversed, but the gain is small and **not statistically significant** on 51 fires. Reasons: the fuel and spread parameters are uncalibrated literature values, VIIRS sees only two overpasses a day and misses cool fire, and the ERA5 wind is a 9–25 km average. Calibration on these events is reported in §8.5.

### 8.2 Hard look-alike negatives (measured)

Pool: 4,000 D-Fire training images without fire or smoke that the CPU probes had not used. The deployed model scored them, and the 600 highest-scoring ones (sun, clouds, haze, lights) were added to the training set. Probes refit; C and the variant chosen on validation; test reported once.

| Variant | Test mAP | Test false-alarm rate | Test miss rate |
|---|---|---|---|
| (a) original 6,000 (deployed) | 0.9730 | 5.9% | 5.9% |
| (b) + 600 random negatives | 0.9730 | 4.4% | 7.2% |
| (c) + 600 hard negatives | 0.9729 | **4.0%** | **5.7%** |
| (d) + 600 hard negatives, weight 2 | 0.9722 | 3.2% | 6.4% |

Hard negatives cut false alarms by about a third with no extra misses, while mAP is unchanged (differences ≤ 0.001, not significant). Random negatives also cut false alarms but miss more fires. The pre-declared rule (best validation mAP) picks (b) by a margin of 0.0001, which is noise, so the deployed model was **not** changed on the basis of test results. The hard-negative list feeds the GPU fine-tune (`--hard_neg_weight`) and the operator's *Reject* button keeps adding real look-alikes.

### 8.3 Edge deployment (measured, this 4-core CPU, 1,000 D-Fire test images)

| Runtime | Model size | ms / image | ms / tiled frame (5 crops) | mAP | False alarms | Misses |
|---|---|---|---|---|---|---|
| PyTorch FP32 | – | 99 | 327 | 0.974 | 5.9% | 6.0% |
| ONNX Runtime FP32 | 198 MB | 164 | 471 | 0.974 | 5.9% | 6.0% |
| ONNX Runtime INT8 (dynamic) | **51 MB** | 251 | 904 | 0.962 | 8.0% | 6.9% |

ONNX FP32 reproduces PyTorch exactly (probability difference < 1e-5). Dynamic INT8 makes the models four times smaller but loses 0.012 mAP and is **slower** on this CPU (no fast INT8 kernels for these layers here). For a Jetson or other edge device, build a static INT8 TensorRT engine from the ONNX files with a calibration set and re-measure there; the script prints the commands.

### 8.4 Third round: what was added

| # | Upgrade | Files | Status / result |
|---|---|---|---|
| 10 | Spread-model calibration on real FIRMS fires, held-out by time | `command/spread_eval.py`, `scripts/30_calibrate_spread.py`, `config/calibrated_spread.json` | *Measured* (see 8.5). The app applies the calibrated parameters only if they beat the defaults on the held-out fires, and says which it is using on the Spread forecast page. |
| 11 | Fire / smoke segmentation (pixel masks → burning and smoke area, severity) | `segment.py`, `scripts/32_train_segmenter.py` | *Measured* (see 8.6). Used on the Detect page (image, video key frame, drone). |
| 12 | Explainability: Grad-CAM on the deployed classifier | `explain.py`, `scripts/31_gradcam_pointing.py` | *Measured* (see 8.7). "Why did the model decide this?" panel on the Detect page. |
| 13 | Smoke distance and plume height from camera geometry | `command/geometry.py` (`plume_from_camera`, `DEMSampler`) | *Tested* (unit test against the closed-form flat-ground answer; ray-cast checked on the Copernicus DEM around Doddabetta). Automatic on the Detect page. |
| 14 | Multi-camera triangulation with a 95% uncertainty ellipse | `geometry.triangulate`, Detect → *Multi-camera triangulation*, API `POST /locate/triangulate` | *Tested* (recovers a known point to < 50 m from three exact bearings; rejects parallel and same-site bearings). |
| 15 | Drone mode: GPS + gimbal telemetry → detections and burning area on the ground | `geometry.drone_pixel_to_ground`, `drone_mask_footprint`, `parse_srt`, `exif_telemetry`, Detect → *Drone* | *Tested* (nadir area equals the GSD formula within 2%; a 45° oblique centre lands 100 m out from 100 m height; DJI SRT formats parsed). No real drone footage with telemetry was available here, so no field accuracy is claimed. |
| 16 | Telegram field-alert bot | `service/telegram.py`, hooked into `notify.send_confirmed` | *Tested with a mocked Telegram API*: authorised chats only, `/status`, `/alerts`, `/confirm`, `/reject`, photo → detection → pending alert, confirmed alert sent as photo + location. Needs your bot token to go live (api.telegram.org is not reachable from the build machine). |

### 8.5 Spread calibration on real fires (measured)

Events: every pair of VIIRS overpasses 10–14 h apart in the bundled FIRMS archive where new hotspots appeared (199 pairs; 165 usable after grid and ignition checks). Split **by time**: 88 fires from 2013–2020 were used to choose the parameters, and 77 fires from 2021–2026 were held out and used once. Weather: hourly ERA5 (Open-Meteo archive) for 179 cached fire-days, NASA POWER for 8 where the archive quota ran out. No suppression simulated.

Searched: base spread rate of every fuel × {0.25, 0.5, 1, 2, 4} and wind coefficient × {0.5, 1, 2} (15 settings). Objective: mean over fires of the timing error |log(simulated arrival / observed interval)| at the new hotspots (arrival capped at 2× the interval and floored at 10 min, so spreading too slowly and too quickly are both penalised). Chosen on 2013–2020: **base rate × 0.5, wind × 1**.

| Held-out fires 2021–2026 (n = 77) | Default | Calibrated | Calibrated, wind turned 180° |
|---|---|---|---|
| Timing error (mean, lower is better) | 0.771 | **0.649** | 0.657 |
| New hotspots reached by the second overpass | 46% | 31% | 20% |
| Directional skill (0.5 = none) | 0.522 | 0.507 | 0.501 |
| Median simulated area at the second overpass | 473 ha | 232 ha | 275 ha |

The calibrated model's timing error is lower on every resample: change −0.12, 95% CI −0.20 to −0.05. The default parameters spread fires too fast; halving the base rate fixes most of that. The improvement is about **speed, not direction**. With the wind reversed, the timing error is almost the same (0.657), and directional skill stays at chance (gain over 0.5: 95% CI −0.04 to +0.05). It also reaches fewer of the new hotspots, because VIIRS hotspots jump in patches that a contiguous front cannot reproduce. The app uses the calibrated base rate, because the rule fixed in advance was to adopt it only if it beat the default on held-out fires. The Spread forecast page shows which setting is in use, and `FIREVISION_NO_CALIBRATION=1` switches back to the default. One visible effect: at its real ERA5 weather, the Nilgiris demo fire now reaches no settlement within the 4-hour alert window, so the Alerts page stays green. Raise the wind in the sidebar (or use the default setting) to see alerts and the operator flow. Getting direction right needs better wind (local stations, not 9–25 km grids) and more frequent observations (geostationary or Sentinel-2 burn scars); that remains future work.

### 8.6 Segmentation (measured; D-Fire test, 600 images)

D-Fire has boxes, not pixel masks, so the segmenter was trained from boxes: a per-patch linear classifier (background / fire / smoke) on frozen DINOv2 ViT-S/14 patch tokens (16 × 16 patches per image), trained on 2,500 training images. Fire patches had to be inside a fire box *and* contain flame-coloured pixels. Thresholds (0.9 / 0.9) were chosen on validation. Because there are no pixel labels, "pixel precision" means the share of mask pixels that fall inside a labelled box of that class, "box recall" the share of boxes that the mask touches, and "area correlation" the Spearman correlation between mask area and labelled box area.

| Model | Pixel precision | Box recall | Image accuracy | Area rank correlation |
|---|---|---|---|---|
| Fire: DINOv2 patch segmenter | **0.650** | 0.488 | **0.895** | **0.748** |
| Fire: HSV flame-colour rule (previous method) | 0.182 | 0.500 | 0.627 | 0.582 |
| Smoke: DINOv2 patch segmenter | 0.847 | 0.648 | 0.848 | 0.801 |

The learned mask is far more precise than the colour rule (0.65 vs 0.18: the colour rule also fires on sunsets, lamps and orange objects) and tracks fire size better, so it replaced the colour rule for the area variables and the severity index. Masks are coarse (one 14-pixel patch on a 224-pixel view), so small distant flames are often missed (box recall about one half). Pixel-labelled data would be needed to measure boundary accuracy.

### 8.7 Explainability: Grad-CAM pointing game (measured)

For the deployed ConvNeXt-T + DINOv2 classifier, the probe was rewritten as a differentiable linear layer, and the heat map is the mean of Grad-CAM on the last ConvNeXt stage and gradient × token on the DINOv2 patch tokens. Test: 300 D-Fire test images per class; a hit means the hottest point of the map lies inside a labelled box (3% tolerance). The baseline always points at the image centre.

| Class | Hits | Centre baseline |
|---|---|---|
| Fire | **62.3%** | 31.3% |
| Smoke | **66.7%** | 58.7% |

For fire the model looks at the flames twice as often as the baseline. For smoke the gain is smaller because smoke boxes are large (28% of the image on average) and often central. The other third of maps point elsewhere, usually at a second fire region, glare or the horizon; examples are in `docs/figures/gradcam_examples.jpg`.

### 8.8 Camera geometry, triangulation and drone mapping (how it works)

- **Distance from one camera.** Each pixel defines a viewing ray (pinhole model with the camera's heading, tilt and field of view, full 3-D rotation). The ray through the *bottom* of the smoke (from the segmentation mask, else the detector boxes) is marched outward in 30 m steps, with Earth curvature and standard refraction (k = 0.13), until it drops below the Copernicus 30 m terrain. That point is the fire. The plume top height is the height of the ray through the highest smoke pixel above that point. If the ray never meets the ground (for example smoke base above the horizon), the app falls back to the manual distance and says so.
- **Triangulation.** Each camera bearing is a line on a local flat plane. The fire is the weighted least-squares point closest to all lines (weights 1 / (bearing error × range)², iterated). The covariance gives a 95% ellipse. The app warns if the solution lies behind a camera.
- **Drone.** Pixel rays from the drone position and gimbal angles are intersected with flat ground at take-off level. The burning area is the sum of the ground areas of the projected mask cells, which is correct for oblique views where one GSD value is not.

Accuracy depends on the inputs: a 1° heading error moves the fire about 17 m sideways per km of range; a 0.5° tilt error at 15 m mast height changes the flat-ground distance a lot at small depression angles, which is why the terrain model and triangulation matter.

## 9. Limitations (threats to validity)

1. **Coarse localisation.** The main classifier outputs probabilities. Boxes come from YOLO, trained briefly on CPU (§6.5), and masks from a box-supervised patch segmenter (§8.6), so neither has pixel-accurate boundaries.
2. **Synthetic weather.** The corruptions are not real fog or rain physics. The robustness numbers measure sensitivity to these corruptions, not field performance.
3. **D-Fire split.** The official split may place frames from the same camera in both train and test (§3). This affects all models equally.
4. **CPU budget.** Heads were trained on 6,000 of 15,515 training images, with frozen backbones and no end-to-end fine-tuning. These numbers are a *lower bound*. `scripts/08_finetune.py` and the GPU YOLO command are the next step.
5. **Video set size.** The test set has 52 positive sequences, and the GRU was trained on 59 validation sequences. The comparison is clear (46 vs 27 fires detected), but the confidence intervals are wide.
6. **Simulated response.** Spread, suppression, disruptions and alerts are simulated with literature-based parameters (see `config/default.yaml`); only the spread speed has been calibrated on real fires (§8.5). They support planning and teaching; they are not validated predictions for a real fire.
7. **Spread direction skill is weak** against later FIRMS detections (§8.1), and calibration improved speed but not direction (§8.5).
8. **Camera geolocation and smoke-drift wind are estimates.** Single-camera distance depends on accurate heading, tilt and mast height (§8.8); triangulation needs a second camera; drone mapping assumes flat ground at take-off level. No field test with surveyed fire positions was possible here.
9. **No thermal channel.** The RGB + thermal data that was the obvious candidate (FLAME 2) is hosted where this build machine could not reach. IGNITE's labels are derived from its own thermal image, which makes a fusion test circular.

## 10. Future work

- **RGB + thermal fusion** (code ready, §8) on FLAME 2 (paired RGB/IR drone video, CC BY 4.0): two-branch attention fusion compared against RGB-only and IR-only.
- **End-to-end fine-tuning** of the ConvNeXt + DINOv2 pair on GPU with weather augmentation, plus a full-data YOLO11s at 640 px.
- **Edge deployment**: ONNX/INT8 export with latency and power measured on a Jetson Orin Nano.
- **Real adverse-weather test set**: night and rain sequences from HPWREN and ALERTWildfire.
- **Improve spread direction**: local weather stations, geostationary fire detections and Sentinel-2 burn scars (speed is already calibrated, §8.5).
- **Run the ready-made upgrades** that need your GPU, data or accounts: GPU fine-tune, FLAME 2 RGB+thermal, your Nilgiris footage, OSM resources, Twilio hooks.
- **Field test of camera ranging, triangulation and drone mapping** against surveyed fire positions (code ready, §8.8).
- **Pixel-labelled fire/smoke masks** to train and measure a full segmentation network.
- **Telegram bot live** with your token, and SMS/WhatsApp with Twilio credentials.

## 11. Viva questions (short answers)

- *Why frozen features and not fine-tuning?* It gives a fair, cheap comparison of 4 backbones and 8 ensembles under one protocol, and it is reproducible on a CPU. Fine-tuning is provided as the next step.
- *Why is the ensemble better?* ConvNeXt is stronger on flames and DINOv2 on smoke, so their errors are partly independent. The bootstrap CI excludes zero.
- *Why not 4 models?* On validation, 4 models tie with 2 (0.975 vs 0.975) at twice the cost.
- *Why a GRU and not an LSTM or Transformer?* Only 59 training sequences are available. A 32-unit GRU over a 20-value input has about 5k parameters, which suits that size. Bigger temporal models would overfit.
- *How do you avoid false alarms?* Through threshold tuning under a validation false-alarm budget, the temporal GRU, FIRMS corroboration, hard look-alike negatives (false alarms 5.9% → 4.0%, §8.2), and an operator who must confirm every alert before it is sent.
- *Is the spread forecast validated?* Partly. Against 51 real fires seen twice by VIIRS, with the real ERA5 wind, it points the right way slightly more often than chance (69° median error vs 90°), but the gain is not significant (§8.1). Calibrating the spread speed on 88 older fires cut the timing error on 77 newer held-out fires from 0.77 to 0.65 (significant), but not the direction error (§8.5). It is a planning tool, labelled as simulated.
- *How do you know the model looks at the fire?* Grad-CAM pointing game: the hottest point is inside the fire box 62% of the time vs 31% for a centre guess (§8.7).
- *How do you get distance from one camera?* Ray through the smoke base intersected with the 30 m terrain model; with two cameras, triangulation with an error ellipse (§8.8).
- *Why not INT8 on the laptop?* Measured: INT8 is 4× smaller but slower and 0.012 mAP worse on this CPU (§8.3); INT8 pays off on hardware with INT8 kernels (TensorRT on Jetson).

## 12. Reproducibility

`run_all_cpu.sh` reproduces every number in this report, and `results/log_*.txt` are the raw logs. Seeds are fixed: the train subset uses seed 0, the test-weather subset seed 3, and the weather augmentation seed 7.
Hardware: 4-core CPU, no GPU, 15 GB RAM. Software: Python 3.13, PyTorch 2.x, timm 1.0, Ultralytics 8.4, scikit-learn.

## References
See `DATASETS.md` (18 references: the reference paper, datasets, backbones, YOLO11, NASA FIRMS/VIIRS, Copernicus DEM, ESA WorldCover, Open-Meteo, Rothermel, Byram and Farnebäck).
