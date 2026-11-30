"""Generate a continuous multi-camera KITTI-360 chase video with pretrained StreetNVS."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
import time

import imageio.v2 as imageio
import numpy as np
import torch

from kitti_data import CAMERAS, DEFAULT_CACHE, PRESET
from render import (
    ROOT,
    DTYPE,
    StreetNVSPipeline,
    condition,
    sample_window,
    text_context,
    view_calibration,
)
from kitti_video import comparison, load_image
from scene import json_file


def run(args):
    cfg = json_file(args.experiment)
    if args.buffered:
        cfg["weight_paging"] = "buffered"
    if args.steps is not None:
        if args.steps < 1:
            raise ValueError("Sampling steps must be positive")
        cfg["steps"] = args.steps
    data = args.cache / "data/street-conditions" / args.experiment.stem
    if args.sweep_radius:
        data = data.with_name(f"{data.name}-sweeps{args.sweep_radius}")
    camera = json_file(data / "camera.json")
    n, window, w, h = cfg["frames"], cfg["window"], cfg["width"], cfg["height"]
    if (
        window not in (49, 81)
        or (n - 1) % (window - 1)
        or len(camera["source_frames"]) != n
    ):
        raise ValueError("Invalid window or source sequence length")
    stride = args.frame_stride
    if stride < 1 or (n - 1) % stride:
        raise ValueError("Frame stride must exactly span the full measured drive")
    indices = list(range(0, n, stride))
    n = len(indices)
    if (n - 1) % (window - 1):
        raise ValueError("Subsampled frames must fit whole overlapping windows")
    cfg["target_frame_stride"] = stride
    cfg["batch_guidance"] = args.batch_guidance
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    work = args.output.with_name(args.output.name + ".windows")
    work.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(
        (
            camera["fingerprint"]
            + torch.__version__
            + torch.cuda.get_device_name()
            + str(args.resident_blocks)
            + str(cfg["steps"])
            + str(cfg.get("weight_paging", "tensor"))
            + str(stride)
            + str(args.batch_guidance)
        ).encode()
        + args.experiment.read_bytes()
        + Path(__file__).read_bytes()
        + (Path(__file__).parent / "render.py").read_bytes()
    ).hexdigest()
    weights = args.cache / "weights"
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    ctx = None
    starts = list(range(0, n - 1, window - 1))
    records = []
    for j, begin in enumerate(starts):
        folder = work / f"window-{j}"
        if folder.exists():
            run_info = json_file(folder / "run.json")
            if (
                run_info["fingerprint"] != fingerprint
                or len(list(folder.glob("*.png"))) != window
            ):
                raise ValueError(f"Cannot resume different conditions in {folder}")
            records.append(run_info)
            continue
        tick = time.monotonic()
        print(
            f"Preparing window {j + 1}/{len(starts)}, target frames {begin} through {begin + window - 1}",
            flush=True,
        )
        if ctx is None:
            ctx = text_context(weights, cfg)
        pipe = StreetNVSPipeline(device="cuda", torch_dtype=DTYPE)
        sel = indices[begin : begin + window]
        ref = camera["source_frames"][sel[0]]
        images = [load_image(data / f"{cam}-{ref}.png") for cam in CAMERAS]
        first = (
            images[0]
            if j == 0
            else load_image(work / f"window-{j - 1}" / f"{window - 1:03d}.png")
        )
        poses = dict(
            target_c2w_m=[camera["target_c2w_m"][i] for i in sel],
            target_Ks=[camera["target_Ks"][i] for i in sel],
            reference_c2w_m=camera["reference_poses"][str(ref)],
            reference_K=camera["reference_K"],
        )
        conds = [
            [load_image(data / f"{kind}-{i}.png") for i in sel]
            for kind in ("rgb", "mask", "depth")
        ]
        sample_cfg = dict(cfg, frames=window, seed=cfg["seed"] + j)
        stage_inputs = condition(
            pipe, sample_cfg, images, conds, weights, target_anchor=first
        )
        del conds
        frames = sample_window(
            pipe,
            sample_cfg,
            view_calibration(poses, w, h),
            len(images),
            weights,
            ctx,
            args.resident_blocks,
            stage_inputs,
        )
        del pipe, stage_inputs
        run_info = dict(
            fingerprint=fingerprint,
            begin=begin,
            end=begin + window - 1,
            reference_frame=ref,
            seed=sample_cfg["seed"],
            first_target="recorded front"
            if j == 0
            else "previous generated final frame",
            seconds=round(time.monotonic() - tick, 2),
            peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        )
        with tempfile.TemporaryDirectory(dir=work) as temp:
            stage = Path(temp) / "frames"
            stage.mkdir()
            for k, im in enumerate(frames):
                im.save(stage / f"{k:03d}.png")
            (stage / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")
            stage.rename(folder)
        records.append(run_info)
        print(f"Saved window {j + 1}/{len(starts)}", flush=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        preview = []
        fps = (n - 1) / camera["elapsed_drive_seconds"]
        start_preview = min(n - 1, round((cfg["rise_frames"] + 10) / stride))
        preview_end = min(n, start_preview + round(4.5 * fps))
        gif_stride = 1 if fps < 5 else 2
        with ExitStack() as stack:
            writers = [
                stack.enter_context(
                    imageio.get_writer(
                        stage / f"{kind}.mp4",
                        fps=fps,
                        codec="libx264",
                        macro_block_size=1,
                        ffmpeg_params=["-crf", "14", "-pix_fmt", "yuv420p"],
                    )
                )
                for kind in ("generated", "comparison")
            ]
            for i in range(n):
                j = min(i // (window - 1), len(starts) - 1)
                # The first copy of each overlap is the previously generated anchor.
                if j > 0 and i == starts[j]:
                    j -= 1
                k = i - starts[j]
                frame = load_image(work / f"window-{j}" / f"{k:03d}.png")
                ref = camera["source_frames"][indices[i]]
                pair = comparison(
                    [load_image(data / f"{cam}-{ref}.png") for cam in CAMERAS], frame
                )
                writers[0].append_data(np.array(frame))
                writers[1].append_data(np.array(pair))
                if (
                    start_preview <= i < preview_end
                    and (i - start_preview) % gif_stride == 0
                ):
                    preview.append(pair)
        preview[0].save(
            stage / "preview.gif",
            save_all=True,
            append_images=preview[1:],
            loop=0,
            duration=round(1000 * gif_stride / fps),
        )
        record = dict(
            experiment=cfg,
            software=dict(
                torch=torch.__version__,
                cuda=torch.version.cuda,
                streetnvs="fd002eafa62589bd84d44f87e4fc8461fcec3354",
                diffsynth="273143136cd6486a3a747e067dbec96b8c8652da",
            ),
            gpu=torch.cuda.get_device_name(),
            resident_blocks=args.resident_blocks,
            decoded_frames=n,
            window_runs=records,
            flow_model_calls=cfg["steps"]
            * len(starts)
            * (1 if cfg["guidance"] == 1 or args.batch_guidance else 2),
            vector_predictions=cfg["steps"]
            * len(starts)
            * (1 if cfg["guidance"] == 1 else 2),
            target_frames_in_drive=[cfg["start"] + i for i in indices],
            seconds_including_model_loads=sum(r["seconds"] for r in records),
            peak_torch_allocated_mib=max(r["peak_mib"] for r in records),
            input_measurements=len({camera["source_frames"][i] for i in indices}),
            dataset_interval_seconds=camera["elapsed_drive_seconds"],
            start_timestamp=camera["start_timestamp"],
            end_timestamp=camera["end_timestamp"],
            playback_fps=fps,
            measurement_frame_ids=sorted({camera["source_frames"][i] for i in indices}),
            rgb_points_by_camera=camera["colored_points_by_camera"],
            geometry_inputs_sha256=camera["fingerprint"],
            pose_samples=camera["measured_ego_poses"],
            camera_path_m=camera["camera_path_m"],
            max_sensor_offset_ms=camera["max_sensor_offset_ms"],
            dataset_credit="KITTI-360, Liao, Xie and Geiger. CC BY-NC-SA 3.0. Novel viewpoint synthesis from four cameras and LiDAR.",
            preview_target_frames=[start_preview, preview_end - 1],
            sensor_policy=camera.get("geometry_fusion", {}).get(
                "source", "nearest measured sweep in capture time"
            ),
            geometry_fusion=camera.get("geometry_fusion"),
            weights_manifest_sha256=hashlib.sha256(
                (ROOT / "street-weights.lock.json").read_bytes()
            ).hexdigest(),
        )
        record["artifact_sha256"] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in stage.iterdir()
        }
        (stage / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        stage.rename(args.output)
    print(
        f"Wrote {n} generated frames and four-camera comparison to {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--experiment", type=Path, default=PRESET)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--sweep-radius",
        type=int,
        default=0,
        help="Use the matching adjacent-sweep geometry from fuse_kitti_sweeps.py",
    )
    p.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Sample every Nth target pose at its true playback cadence",
    )
    p.add_argument(
        "--batch-guidance",
        action="store_true",
        help="Evaluate conditional and unconditional predictions together per flow step",
    )
    p.add_argument(
        "--buffered",
        action="store_true",
        help="Reuse one contiguous host/device buffer for paged transformer blocks",
    )
    p.add_argument(
        "--steps", type=int, help="Sampling steps per window, overriding the preset"
    )
    p.add_argument("--resident-blocks", type=int, choices=range(31), default=3)
    with torch.inference_mode():
        run(p.parse_args())
