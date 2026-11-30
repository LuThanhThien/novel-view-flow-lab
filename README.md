# Novel View Flow Lab

Can a laptop GPU generate a new camera view using a published camera-conditioned MeanFlow model? The experiments below generated new RGB video using public pretrained weights and inference only.

## Local GPU results

| Input and requested view | FlashRender checkpoint | Output | End-to-end run | Peak PyTorch allocation |
| --- | --- | --- | ---: | ---: |
| Coffee photograph, 18° orbit and 12° rise | Stage 2 MeanFlow, 4 calls per clip | 17 frames, 384 × 256 | 81.24 s | 1,688 MiB |
| PandaSet sequence 001, front camera to elevated camera | Final Stage 3, 4 calls per clip | 17 frames, 448 × 256 | 83.26 s | 1,745 MiB |
| [Cat portrait orbit](results/cat-orbit/preview.gif), −22° yaw and 5° rise | Final Stage 3, 4 calls per clip | 25 frames, 448 × 288 | 122.03 s | 2,004 MiB |

Times include reading model weights, encoding inputs, sampling and decoding on one RTX 3050 Laptop GPU (4 GiB). File downloads and MP4/GIF encoding are outside the timer. The photo clips play at 8 FPS and the driving clip at 10 FPS. The numbers above are observations from one run per preset.

**Coffee orbit.** The left image stays fixed. The generated view moves around the cup, showing a different crop of the saucer and tabletop. [Run record](results/coffee-orbit/run.json)

![Coffee orbit, fixed photograph on the left and generated view on the right](results/coffee-orbit/preview.gif)

**PandaSet elevated view.** On the left is the recorded front-camera video. On the right, the virtual camera rises and looks down into the intersection. The lead sedan remains visible, though details smear as the view changes. The output is a monocular forward scene with generated disocclusions. The requested height is relative to the recorded front camera. [Run record](results/pandaset-elevated/run.json) · [Dataset attribution](examples/README.md)

![PandaSet front camera and generated elevated view, side by side](results/pandaset-elevated/preview.gif)

## Candidate models

The target machine has an NVIDIA GeForce RTX 3050 Laptop GPU with 4 GiB of VRAM. Its WSL environment has roughly 3.7 GiB of host memory and 1 GiB of swap. The decision column distinguishes local runs from research candidates.

| Candidate | Evidence and input | Decision for this GPU |
| --- | --- | --- |
| FlashRender | Camera-controlled video MeanFlow. The authors publish the source, three checkpoints, a bear clip and a four-call sampler. The Stage 2 checkpoint is a 1.58 GB update to a 3.23 GB base. [Code](https://github.com/byeongjun-park/FlashRender) · [Weights](https://huggingface.co/byeongjun-park/FlashRender) | Ran on this laptop with known poses, supplied captions, stage-by-stage CUDA inference and memory-mapped weights. |
| FlowR | ICCV 2025 highlight. Flow matching refines sparse Gaussian-splat renders with camera rays. [Paper and authors’ code](https://github.com/tobiasfshr/flowr) | Consider the generation stage on prepared renders. Reconstructing a new scene with the standard full pipeline also involves scene fitting. |
| GeodesicNVS | CVPR 2026. Pose-conditioned data-to-data flow for novel views. [Paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_GeodesicNVS_Probability_Density_Geodesic_Flow_Matching_for_Novel_View_Synthesis_CVPR_2026_paper.pdf) · [Authors’ project](https://xuqinwang.github.io/geodesicNVS.github.io/) | Good paper match. A usable official pretrained checkpoint was not verified in the linked release. |
| Zero-1-to-3 | ICCV 2023. A single object image plus relative camera elevation, azimuth and distance condition a latent diffusion model. [Authors’ project](https://zero123.cs.columbia.edu/) | Plausible fallback at 256 pixels with components loaded separately. A different generative method from MeanFlow. |
| Generative Camera Dolly | ECCV 2024 oral. A video and relative camera transform condition Stable Video Diffusion. [Authors’ project](https://gcd.cs.columbia.edu/) | Strong video reference, lower priority than an actual flow-based run on this machine. |
| ViewCrafter | Video diffusion with camera control. The authors list 18.3 GB for a 16-frame preset. [Authors’ memory table](https://github.com/Drexubery/ViewCrafter) | The published preset exceeds this laptop’s VRAM. |

## Driving-specific candidates

| Model | What it generates | Experiment decision |
| --- | --- | --- |
| StreetNVS | A photorealistic video along a new camera trajectory from surround-view cameras, calibrated poses and sparse LiDAR. The paper describes its flow-matching objective. The public Waymo example supports a bird’s-eye path. [Paper](https://arxiv.org/html/2606.01590v2) · [Authors’ inference commands](https://github.com/StreetNVS/StreetNVS#2-extreme-novel-view-synthesis) · [Weights](https://huggingface.co/zfkuang/StreetNVS) | Closest driving-specific reference. The authors recommend at least 64 GB VRAM for their 81-frame example and require separately obtained Waymo data. |
| FlashRender on PandaSet | Apply camera-controlled MeanFlow to real front-camera frames, their measured camera poses and a specified virtual camera path. [Model](https://github.com/byeongjun-park/FlashRender) · [PandaSet devkit](https://github.com/scaleapi/pandaset-devkit) | Completed on this laptop using the final Stage 3 checkpoint. The measured results above refer to this transfer experiment. |
| OpenLongTail | Flow-based synthesis of five additional rig cameras from a forward-facing driving clip. [Authors’ project](https://openlongtail.github.io/) · [Release](https://github.com/phai-lab/OpenLongTail) | Relevant for surround views. Its released target cameras are mounted on the vehicle. |

## Reproduce the laptop experiment

Use Linux or WSL2, a CUDA-capable NVIDIA driver, Python 3.11, Git and uv. Keep about 35 GiB of free disk for the environment and weights. Downloads are public. The pinned checkout and weights default to `~/.cache/novel-view-flow-lab/`.

```bash
git clone https://github.com/LuThanhThien/novel-view-flow-lab.git
cd novel-view-flow-lab
uv venv --python 3.11.15 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
uv pip install --python .venv/bin/python -r requirements-linux-cu128.lock
.venv/bin/python scripts/prepare.py
.venv/bin/python scripts/infer.py --experiment examples/coffee-orbit.json --output work/coffee-orbit
```

The input is a photograph repeated across the source frames. The source camera is fixed. The requested target camera orbits a chosen pivot while rising above the initial view. The JSON preset specifies the caption, assumed intrinsics, orbit, seed, frame count and sampling steps. The caption replaces BLIP2 captioning, and known source poses replace ViPE pose estimation. The learned text encoder, image encoder, Wan VAE and four calls to the Stage 2 FlashRender model remain part of inference. The code transfers blocks as needed to fit the laptop.

Each completed run writes a generated MP4, a labeled input/output preview GIF, a final frame and a JSON run record with per-frame target camera matrices. Videos stay in the ignored `work/` directory. Only short preview GIFs and run settings are intended for publication. Different GPU models and CUDA kernels can yield different pixels for the same seed.

## Reproduce the driving experiment

Using the same environment, fetch the authors’ final Stage 3 FlashRender checkpoint and the 17 front-camera frames of PandaSet sequence 001. The dataset downloader requests the selected archive members over HTTP and verifies their ZIP checksums. Its source journal records their SHA-256 hashes.

```bash
.venv/bin/python scripts/prepare.py --with-final
.venv/bin/python scripts/prepare_pandaset.py
.venv/bin/python scripts/infer.py --experiment examples/pandaset-elevated.json --output work/pandaset-elevated
```

The source camera follows the measured PandaSet poses. The virtual camera starts at the recorded camera and ends 3 m above and 2 m behind it, pitched downward by 20°. Each video frame uses its own source pose, target pose and relative transform. These are requested camera coordinates. The generated video has no matching overhead ground truth. [PandaSet dataset](https://github.com/scaleapi/pandaset-devkit) · [Input attribution](examples/README.md)

The longer photo preset uses the same final checkpoint. [Cat run record](results/cat-orbit/run.json)

```bash
.venv/bin/python scripts/infer.py --experiment examples/cat-orbit.json --output work/cat-orbit
```
