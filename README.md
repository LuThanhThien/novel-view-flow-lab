# Novel View Flow Lab

Can a laptop GPU generate a new camera view using a published camera-conditioned MeanFlow model? The experiments below generated new RGB video using public pretrained weights and inference only.

## Four-camera driving result

For the busier city street, see the [left-offset chase experiment](#city-street-with-a-left-offset-chase-camera), including playback timestamps and reproduction commands.

**For a presentation, play `work/kitti360-chase-dense/comparison.mp4`.** It shows the four measured cameras beside a 416 × 256 neural chase view. The clean output is `work/kitti360-chase-dense/generated.mp4`. Both videos contain 321 verified frames at 9.59 FPS. They cover 33.37 seconds of recorded time and 273.3 m of driving in Karlsruhe. The MP4 lasts 33.48 seconds including the final frame’s display time.

![Four measured KITTI-360 cameras beside the generated elevated chase view](results/kitti360-chase-dense/preview.gif)

The two front cameras, two side fisheyes and a Velodyne scanner supply observations at **65 synchronized timestamps**. KITTI-360 supplies **321 measured vehicle poses** to place the requested camera. It starts at the front camera, rises 4.5 m, moves back 6.5 m and pitches down 24°. StreetNVS uses flow matching to synthesize the output. It receives four camera images directly at each window start, plus RGB, visibility and depth projected into every target viewpoint.

| Local experiment on the 4 GiB RTX 3050 Laptop | Generated frames | Flow-network forwards | Inference including model loads | Peak PyTorch GPU allocation |
| --- | --- | ---: | ---: | ---: |
| [Full-cadence, denser geometry](results/kitti360-chase-dense/) | 321 at 416 × 256, 9.59 FPS | 80, two guidance predictions per forward | 38 min 31 s | 2,751 MiB |
| [Denser geometry, wider time spacing](results/kitti360-chase-detail/) | 81 at 416 × 256, 2.40 FPS | 20, two predictions per forward | 6 min 19 s | 2,751 MiB |
| [First run, nearest LiDAR sweep](results/kitti360-chase/) | 321 at 320 × 192, 9.59 FPS | 40, one prediction per forward | 50 min 34 s | 2,406 MiB |

The full-cadence dense result keeps curbs and turns legible where the first run often smears the roadside. Compare the same camera pose about 16.7 seconds in. The generated road can look too narrow, image edges warp, and the capture vehicle’s body is absent. Each clip is an inferred viewpoint with no recorded overhead ground truth.

The dense run fills missing pixels from up to four neighboring measured sweeps, increasing mean input coverage from 43.9% to 75.4% at 416 × 256. Moving objects can occupy different positions across these sweeps. The runs also differ in resolution, sampling, guidance and weight paging. Timings are individual laptop observations. During the last dense window, read-only checkpoint file-cache pages were released under host memory pressure. Data retrieval, preparation and final MP4/GIF encoding are outside the reported inference times.

The four-window runs reuse the preceding generated endpoint to continue the chase. The 81-frame comparison covers the same drive in one window at a lower sampling cadence. The input-only comparison is `work/kitti360-inputs.mp4`. A fresh Git checkout verified the published input fingerprints against the cached dataset. [Data preparation](#multiview-driving-experiment) · [Dense inference commands](#additional-inference-presets) · [Tested runner revision](https://github.com/LuThanhThien/novel-view-flow-lab/tree/d7d2734) · [KITTI-360 attribution and license](https://huggingface.co/datasets/danny042/KITTI-360-fisheye)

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

## Stage 1 model families

This stage has three public models from independent author teams. A different checkpoint, input scene or camera path is another experiment within the same family.

| Model | Generative method and output | Laptop status |
| --- | --- | --- |
| FlashRender, Byeongjun Park and colleagues | Camera-controlled video MeanFlow. Takes source frames and a target camera trajectory. [Paper and authors’ project](https://byeongjun-park.github.io/FlashRender/) · [Weights](https://huggingface.co/byeongjun-park/FlashRender) | Completed two non-driving scenes. The coffee run was repeated from a clean Git clone on the same laptop. The MP4, GIF and final PNG hashes all matched. |
| ReCamMaster, Jianhong Bai and colleagues at KwaiVGI and partner institutions | Rectified-flow video retake with a pretrained camera-conditioned Wan model. ICCV 2025 oral and best paper finalist. The authors describe their open checkpoint as a reference implementation of the paper. [Authors’ paper and code](https://github.com/KwaiVGI/ReCamMaster) · [Checkpoint](https://huggingface.co/KwaiVGI/ReCamMaster-Wan2.1) | Completed the 832 × 480 nine-frame transfer, 50 steps / 100 denoiser calls, 28 min 15 s, 1,541 MiB peak PyTorch allocation. The cup outline is recognizable, but strong speckling obscures the scene throughout this short, static-input experiment. [GIF and run record](results/recam-coffee/) |
| Zero123++ v1.1, SUDO-AI | Image-conditioned multi-view diffusion. One isolated object photo produces six fixed-angle images in one grid. [Authors’ code](https://github.com/SUDO-AI-3D/zero123plus) · [Checkpoint](https://huggingface.co/sudo-ai/zero123plus-v1.1) | Completed 6 × 256 × 256 viewpoints in 52.01 s, 2,128 MiB peak PyTorch allocation. The cup and saucer are recognizable at some angles. Two views are fragmented, and the spoon changes shape. [GIF and run record](results/zero-coffee/) |

![ReCamMaster result, source photograph on the left and textured generated view on the right](results/recam-coffee/preview.gif)

![Zero123++ six-view sequence from an isolated coffee cup and saucer](results/zero-coffee/preview.gif)

The separate driving stage uses real synchronized vehicle sensors. The FlashRender PandaSet clip above was an initial monocular transfer experiment.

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

## Reproduce the other two general models

ReCamMaster uses the authors’ Wan2.1 camera-conditioned checkpoint, their arc-left camera matrices and a nine-frame static source video made from the same coffee photograph. Zero123++ uses an isolated object cut from that image. Its six outputs are fixed viewpoints displayed in a slideshow. Each experiment uses a separate Python environment.

```bash
uv venv --python 3.11.15 .venv-street
uv pip install --python .venv-street/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
uv pip install --python .venv-street/bin/python -r requirements-street-linux-cu128.lock
.venv-street/bin/python scripts/general/prepare_models.py recam
.venv-street/bin/python scripts/general/recam.py --output work/recam-coffee

uv venv --python 3.11.15 .venv-zero
uv pip install --python .venv-zero/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
uv pip install --python .venv-zero/bin/python -r requirements-zero-linux-cu128.lock
.venv-zero/bin/python scripts/general/prepare_models.py zero
.venv-zero/bin/python scripts/general/zero123.py --output work/zero-coffee
```

## City street with a left-offset chase camera

**Play `work/kitti360-city-left/comparison.mp4`** to see four measured camera views beside the synthesized view. The clean output is `work/kitti360-city-left/generated.mp4`. Both MP4s decoded to all 321 frames at 9.60 FPS. The original drive spans 33.34 seconds and 302.3 m. [GPU run record](results/kitti360-city-left/run.json)

![Four recorded views beside the synthesized elevated view on a Karlsruhe street with tram tracks](results/kitti360-city-left/preview.gif)

| Where to pause | Recorded cameras | Synthesized view |
| --- | --- | --- |
| 0–3 s | A white lead car passes a transit shelter with people on the right. | The view lifts above the rails. The lead car is recognizable early, while individual people at the stop are hard to resolve. |
| 13.5 s | The white lead car remains visible ahead. | The tram tracks continue, but the lead car is difficult to identify. |
| 18.8 s | People stand on the right-hand sidewalk behind parked vehicles. | A broad blurred patch covers that area. The clip cannot establish pedestrian positions from the elevated viewpoint. |

The original KITTI-360 3D labels give a way to check the choice of scene. At each of 65 sensor times, we projected annotated box centers within 35 m into the full front-left image, using the recorded pose, exact timestamp for moving boxes and labeled frame interval for static boxes. At least one pedestrian met this condition at **37/65** city times versus **4/65** on residential drive `0000`. The equivalent car counts were **63/65** and **41/65**. These counts describe the source recording and can include occluded objects. [KITTI-360 annotations](https://www.cvlibs.net/datasets/kitti-360/download.php)

The RTX 3050 Laptop GPU generated 321 frames at 416 × 256 across four overlapping windows. The 20 flow steps per window made **80 network calls** in total, with both guidance predictions batched in each call. The windows took **23 min 44 s** including model loads, with **2,751 MiB** peak PyTorch GPU allocation. Source acquisition and geometry preparation are outside that timing.

KITTI-360 drive `0010`, frames 3001–3321, follows a Karlsruhe street with tram rails, shops, sidewalks, pedestrians and parked and moving cars. The target camera moves 1.5 m left, 4.5 m up and 6.5 m back relative to the front camera, with a 24° downward pitch. Source images and scans come from the official dataset archives. The two front views are the published rectified images. The side views use the fisheye calibration. [KITTI-360 sensor descriptions](https://www.cvlibs.net/datasets/kitti-360/documentation.php)

To reproduce on the same laptop, create the StreetNVS environment above and run these commands from the checkout. The first command verifies the model weights. Sensor acquisition reads just the selected members of five version-pinned ZIP archives. The offset step projects real LiDAR into the new target poses before sampling.

```bash
preset=examples/streetnvs-kitti360-city.json
.venv-street/bin/python scripts/street/prepare_weights.py
.venv-street/bin/python scripts/street/kitti_data.py --experiment "$preset"
.venv-street/bin/python scripts/street/kitti_offset.py --experiment "$preset" --radius 2
.venv-street/bin/python scripts/street/kitti_render.py --buffered --batch-guidance --resident-blocks 2 --sweep-radius 2 --experiment "$preset" --output work/kitti360-city-left
.venv-street/bin/python scripts/check_outputs.py work/kitti360-city-left
```

StreetNVS uses a Wan 2.2 video diffusion transformer. It encodes reference images together with color, depth and visibility from LiDAR projected into the target view. Each transformer block has a parallel camera-attention branch that uses the relative directions of camera rays to associate a target patch with reference image patches. The network predicts a velocity update for the target video latent. In this preset, 20 updates per window precede the VAE’s decode to RGB. The four-window extension and reduced-memory inference settings are specific to this experiment. [Paper, Figure 3](https://arxiv.org/html/2606.01590v2#S3.F3) · [Authors’ implementation](https://github.com/StreetNVS/StreetNVS)

## Multiview driving experiment

The StreetNVS preset follows one moving vehicle through a continuous KITTI-360 drive in Karlsruhe. The virtual camera rises 4.5 m above the front camera and moves 6.5 m behind it during the first four seconds. It holds that offset and a 24° downward pitch as the vehicle continues. The full-cadence outputs contain 321 frames at the measured capture cadence. The pretrained model samples four 81-frame windows with one shared frame at each join. Each new window takes the previous generated endpoint as its initial target image.

| Input to inference | How it is used |
| --- | --- |
| Front-left and front-right perspective cameras, left and right fisheyes | Four calibrated RGB reference images at the start of each window. Observations from all 65 measured times also supply colors for the LiDAR geometry. |
| Velodyne LiDAR and camera calibration | Reproject the nearest measured sweep into each target camera. The model receives a sparse RGB image, visibility mask and depth at each output time. |
| Ego poses and timestamps | Attach the virtual camera to the actual moving vehicle, and set the video playback rate from the elapsed capture time. |
| Generated target image at each window boundary | Carry the elevated view into the next window. Only the first window begins with a recorded front image. |

Use the StreetNVS environment from above. The model-specific download includes a 14.5 GB StreetNVS checkpoint, a 2.8 GB VAE and an 11.4 GB text encoder. The text encoder is shared with the other Wan experiments when the hashes match. Intermediate images, weights, MP4s and resumable windows are kept locally.

```bash
.venv-street/bin/python scripts/street/prepare_weights.py
.venv-street/bin/python scripts/street/kitti_data.py
.venv-street/bin/python scripts/street/kitti_scene.py
.venv-street/bin/python scripts/street/kitti_video.py --output work/kitti360-inputs.mp4
.venv-street/bin/python scripts/street/kitti_render.py --steps 10 --output work/kitti360-chase
```

The input inspection video shows four camera feeds beside the sparse RGB geometry presented to the network. All 321 poses in this interval were measured. The front camera travels 273.3 m, and the largest timestamp offset among the measured sensor frames is 2.03 ms. For the camera-attention input, the adapter uses each camera’s calibrated intrinsics, including changes in the target field of view during the initial rise. The released ray encoder is applied separately to each reference or target pose. Its output matches the authors’ batched path when the intrinsics are held constant. The four-camera KITTI-360 subset samples one in five timestamps. Native-rate camera poses supply the intermediate requested views. Moving objects are observed only at the sensor subset rate. The model was released with a Waymo example at 832 × 480. This transfer uses 320 × 192 and GPU weight paging for the 4 GiB laptop. The laptop command uses ten flow steps per window with guidance 1. The authors’ example uses twenty steps with guidance 5.

**Data credit.** Yiyi Liao, Jun Xie and Andreas Geiger, *KITTI-360*. Generated KITTI-360 previews and comparisons use the source dataset’s CC BY-NC-SA 3.0 license. [Dataset documentation](https://www.cvlibs.net/datasets/kitti-360/documentation.php) · [Four-camera subset](https://huggingface.co/datasets/danny042/KITTI-360-fisheye) · [License](https://creativecommons.org/licenses/by-nc-sa/3.0/) · [StreetNVS authors](https://github.com/StreetNVS/StreetNVS)

## Additional inference presets

The completed six-view object preset below uses the authors’ 640 × 960 grid (six 320 × 320 tiles). It took 62.72 s and 2,158 MiB peak PyTorch allocation. The side views keep a recognizable cup and saucer, while the underside views invent a pedestal-like base. [Native preview and run record](results/zero-coffee-native/) The higher-detail driving command covers the same 33.37-second KITTI-360 interval with 81 poses spaced four camera timestamps apart, about 2.4 FPS. It raises the output to 416 × 256 and uses the authors’ 20-step, guidance-5 sampling settings. It keeps all 65 measured sensor times in the geometry stream. The nearest colored LiDAR sweep supplies each target image first. Up to two earlier and two later sweeps fill only previously empty pixels. This is offline preprocessing and moving objects can leave traces from different timestamps. Conditional and unconditional predictions run together in the same batch. We verified every stored BF16 value in two real transformer blocks against the reference reader when implementing the reusable weight buffer. Its caption asks for a view over the capture car’s roof. The cameras supply no overhead photograph of that roof.

```bash
.venv-zero/bin/python scripts/general/zero123.py --experiment examples/zero-coffee-native.json --output work/zero-coffee-native
.venv-street/bin/python scripts/street/kitti_scene.py --experiment examples/streetnvs-kitti360-chase-detail.json
.venv-street/bin/python scripts/street/fuse_kitti_sweeps.py --experiment examples/streetnvs-kitti360-chase-detail.json
.venv-street/bin/python scripts/street/kitti_render.py --buffered --batch-guidance --frame-stride 4 --resident-blocks 2 --sweep-radius 2 --experiment examples/streetnvs-kitti360-chase-detail.json --output work/kitti360-chase-detail
.venv-street/bin/python scripts/street/kitti_render.py --buffered --batch-guidance --resident-blocks 2 --sweep-radius 2 --experiment examples/streetnvs-kitti360-chase-detail.json --output work/kitti360-chase-dense
```

To verify a local output, pass its directory to the checker. It checks the saved artifact hashes, decodes every MP4 frame and verifies the generated dimensions and frame count.

```bash
.venv/bin/python scripts/check_outputs.py work/coffee-orbit work/kitti360-chase
```
