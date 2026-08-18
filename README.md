# UmeTrack: Unified multi-view end-to-end hand tracking for VR

## Introduction
This is the project page for the paper [UmeTrack: Unified multi-view end-to-end hand tracking for VR](https://research.facebook.com/publications/umetrack-unified-multi-view-end-to-end-hand-tracking-for-vr/). The *pre-trained inference model*, **sample code for running the inference model** and **the dataset** are all included in this project.

## Environment setup

This fork uses [uv](https://docs.astral.sh/uv/) and a checked-in lockfile. Python is
fixed to 3.10; Linux x86_64 installs the CUDA 12.1 build of PyTorch 2.5.1 from the
official PyTorch index.

```bash
uv sync --frozen
uv run --frozen pytest -q
```

PyTorch3D is no longer required. Its only use in the original project, the SO(3)
exponential map, is implemented with PyTorch directly.

## Orbbec stereo inference

`run_orbbec_inference.py` supports the supplied Orbbec session layout:

- independent 1600x1300 left/right H.264 videos;
- an integer `timestamp_us` CSV beside each video;
- Orbbec KB4 intrinsics and reference-to-camera extrinsics in
  `*_calibration_camera.yaml`.

The runner pairs the two timestamp streams monotonically (5 ms threshold by
default), decodes only the selected frames, constructs the calibrated fisheye
cameras, and runs one UmeTrack model instance on the selected device. Its default
workflow is self-contained and needs no pose labels or output from another pipeline:

1. MediaPipe Hand Landmarker finds up to two hands and 21 image landmarks in each
   original RGB view.
2. The Orbbec KB fisheye distortion is numerically inverted. Candidate hands are
   associated in world-ray geometry and corresponding landmarks are triangulated.
3. The reconstructed hand envelope creates the 96x96 perspective crop cameras
   required by the released UmeTrack checkpoint. A one-view detection remains a
   valid one-view crop rather than fabricating the missing view.
4. UmeTrack runs on the H20, fuses the available views, uses its recurrent temporal
   state, and regresses the final wrist pose and articulated hand pose. Its previous
   pose drives crops between periodic detector refreshes.

This distinction matters: UmeTrack itself is much more than a temporal regressor,
but the released model begins at an already-localized hand crop rather than detecting
a hand in a full 1600x1300 frame. This fork supplies that missing acquisition stage
so the project now exposes a complete fisheye-video-to-21-points workflow.

H20 smoke run (30 synchronized pairs):

```bash
cd /mnt/workspace/zyf/fisheye/UmeTrack-fisheye
uv sync --frozen
uv run --frozen python run_orbbec_inference.py \
  --session Orbbec_Ego_AZEL764000H_19700102_224902 \
  --data-root /mnt/workspace/zyf/fisheye/data \
  --device cuda:0 \
  --start-pair 512 \
  --max-frames 30 \
  --output-dir outputs/h20-standalone-smoke-224902
```

Remove `--max-frames 30` for the full session. The output folder contains:

- `predictions.jsonl`: per-pair UmeTrack joint angles, wrist transforms, and 21
  world-space landmarks;
- `run_summary.json`: input provenance, checkpoint SHA-256, device, counts, and
  timing;
- `overlay.mp4`: left/right source views with reprojected UmeTrack landmarks.

The detector runs every five frames by default; intervening crops come from the last
UmeTrack pose. `--detector-interval`, `--max-pose-age-frames`, detector confidence
thresholds, crop margin, and the epipolar gate are configurable. Raw Orbbec images
in this dataset use the detector's direct anatomical handedness convention; use
`--swap-detector-handedness` only for mirrored input video.

For reproducibility with older experiments, finalized FHP21 crops remain available
as an optional compatibility path:

```bash
uv run --frozen python run_orbbec_inference.py \
  --session Orbbec_Ego_AZEL764000H_19700102_224902 \
  --data-root /mnt/workspace/zyf/fisheye/data \
  --crop-source fhp21 \
  --fhp-runs-root /mnt/workspace/zyf/fisheye/fisheye-handpose/runs \
  --device cuda:0 \
  --output-dir outputs/h20-fhp21-compat-224902
```

The bundled MediaPipe acquisition model and its exact hash/source are documented in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Data does not need to be copied into Git or renamed. When `--data-root` is omitted,
the runner checks `./data`, `../data`, then `../fisheye_data`, which covers the H20
and local layouts described above.

## UmeTrack_data
The data is stored in the submodule *UmeTrack_data*.
* `raw_data` contains the raw images from the 4 fisheye sensors placed on a headset. Each recording consists of a mp4 file and a json file.
* `torch_data` is used when we train the models. The data are generated from `raw_data` but are packed to be more friendly for batching during training.
  * `mono.torch.bin` contains the image data that have been resampled using pinhole cameras.
  * `labels.torch.bin` contains the hand pose labels
  * `mono.torch.idx` and `labels.torch.idx` are indices into the above 2 files to allow random access to the data without reading data into memory.

## Running the code
Run evaluations using **known** skeletons on `raw_data`
```
uv run --frozen python run_eval_known_skeleton.py
```

Run evaluations using **unknown** skeletons on `raw_data`
```
uv run --frozen python run_eval_unknown_skeleton.py
```

Gather evaluation results for `raw_data`
```
uv run --frozen python load_eval.py
```

Run evaluations using on `torch_data`
```
uv run --frozen python run_inference_torch_data.py
```



## Results
Ours results are compared to [[Han et al. 2020]](https://research.facebook.com/publications/megatrack-monochrome-egocentric-articulated-hand-tracking-for-virtual-reality/). There are some minor differentces between the metrics here and Table 3 in the main paper.
* The formula we used internally was slightly different from **MPJPA** metric and we made a mistake in putting those numbers in the main paper. The table below is updated using **eq. 10** introduced the main paper.
* The skeleton calibration has been improved compared to when we published the paper. As a result, we are showing superior results in the **Unknown hand skeleton** category.

<table class="center">
<thead>
  <tr>
    <th class="tg-0lax">Method</th>
    <th class="tg-0lax" colspan="4"> Known hand skeleton</th>
    <th class="tg-0lax" colspan="4">Unknown hand skeleton</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td class="tg-0lax"></td>
    <th class="tg-0lax" colspan="2">separate-hand</th>
    <th class="tg-0lax" colspan="2">hand-hand</th>
    <th class="tg-0lax" colspan="2">separate-hand</th>
    <th class="tg-0lax" colspan="2">hand-hand</th>
  </tr>
  <tr>
    <td class="tg-0lax"></td>
    <td class="tg-0lax">MPJPE</td>
    <td class="tg-0lax">MPJPA</td>
    <td class="tg-0lax">MPJPE</td>
    <td class="tg-0lax">MPJPA</td>
    <td class="tg-0lax">MPJPE</td>
    <td class="tg-0lax">MPJPA</td>
    <td class="tg-0lax">MPJPE</td>
    <td class="tg-0lax">MPJPA</td>
  </tr>
  <tr>
    <td class="tg-0lax">[Han et al. 2020]</td>
    <td class="tg-0lax">9.9</td>
    <td class="tg-0lax">4.63</td>
    <td class="tg-0lax">10.8</td>
    <td class="tg-0lax">4.09</td>
    <td class="tg-0lax">12.9</td>
    <td class="tg-0lax">4.67</td>
    <td class="tg-0lax">13.6</td>
    <td class="tg-0lax">4.17</td>
  </tr>
  <tr>
    <td class="tg-0lax">Ours</td>
    <td class="tg-0lax">9.4</td>
    <td class="tg-0lax">3.92</td>
    <td class="tg-0lax">10.6</td>
    <td class="tg-0lax">3.47</td>
    <td class="tg-0lax">10.0</td>
    <td class="tg-0lax">3.86</td>
    <td class="tg-0lax">10.9</td>
    <td class="tg-0lax">3.44</td>
  </tr>
</tbody>
</table>

## Reference
```
@inproceedings{han2022umetrack,
  title = {UmeTrack: Unified multi-view end-to-end hand tracking for {VR}},
  author = {Shangchen Han and Po{-}Chen Wu and Yubo Zhang and Beibei Liu and Linguang Zhang and Zheng Wang and Weiguang Si and Peizhao Zhang and Yujun Cai and Tomas Hodan and Randi Cabezas and Luan Tran and Muzaffer Akbay and Tsz{-}Ho Yu and Cem Keskin and Robert Wang},
  booktitle = {{SIGGRAPH} Asia 2022 Conference Papers, {SA} 2022, Daegu, Republic of Korea, December 6-9, 2022},
  year = {2022}
}
```

## License
UmeTrack is licensed under the Creative Commons Attribution-NonCommerial 4.0 International License, as found in the LICENSE file.
