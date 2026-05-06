![XDL Logo](doc/logo/logo_color_horizontal.png)

# NGS UNet C++ Inference Demo

`ngs_unet` is a self-contained C++ RppRT demo for the simulated NGS sequencing workflow. It loads four fluorescence channel images for each cycle, uses `unet_cluster.onnx` to find where DNA clusters are located, then uses `base_cnn.onnx` to decide which base (`A/C/G/T`) each detected cluster represents. The demo writes mask, overlay, and text results.

The main outputs are:

- `final_demo_result/cycle_XXX_mask.png`
- `final_demo_result/cycle_XXX_overlay.png`
- `final_demo_result/clusters_result.txt`
- `final_demo_result/basecall_result.txt`
- `final_demo_result/performance_result.txt`

## Model Roles

The two models answer different questions in the NGS pipeline:

| Model | Input | Output | Role |
| --- | --- | --- | --- |
| `unet_cluster.onnx` | Full 4-channel cycle image, shaped like `[4,128,128]` | A probability mask, shaped like `[1,128,128]` | Finds cluster positions. It answers: "where are the DNA clusters?" |
| `base_cnn.onnx` | One 24x24 patch cropped around a detected cluster, shaped like `[4,24,24]` | Four scores for `A/C/G/T` | Classifies the base at that cluster. It answers: "which base is this cluster?" |

So the UNet model does not call bases by itself. It only creates the cluster mask and cluster centers. The CNN model runs after that, one cluster patch at a time, and turns each detected cluster into an `A`, `C`, `G`, or `T` label.

Terminology used in this README and in `performance_result.txt`:

| Name | Means |
| --- | --- |
| Cluster model | `unet_cluster.onnx`, the UNet segmentation model. |
| CNN model | `base_cnn.onnx`, the base-calling classifier. |
| `cluster_inference_ms` | UNet inference time for cluster detection. |
| `cnn_inference_ms` | CNN inference time for A/C/G/T base calling. |

## Runtime Context

This demo uses RPP as the inference runtime. In this codebase, RPP is a proprietary compute card / accelerator runtime. The host C++ process runs on the CPU, builds an RPP engine from ONNX, copies input tensors to the card, executes inference, and copies output tensors back for OpenCV postprocessing.

Runtime concepts used by this demo:

| Term | Meaning in this demo |
| --- | --- |
| Host | CPU memory owned by the C++ process. |
| Device | RPP card memory managed by `RppBufferManager`. |
| Engine | Compiled RPP model created by `buildEngineWithConfig`. |
| Context | Reusable execution state created by `createExecutionContext`. |

Important APIs used in the wrapper:

| API | Purpose |
| --- | --- |
| `createInferBuilder` | Create the RPP builder. |
| `createNetwork` | Allocate the network definition. |
| `createBuilderConfig` | Configure precision and workspace. |
| `createParser` / `onnx_parser` | Parse ONNX into the RPP network. |
| `buildEngineWithConfig` | Compile the model into an executable engine. |
| `RppBufferManager` | Allocate host/device buffers for model bindings. |
| `copyInputToDevice` | Copy preprocessed host tensor data to device memory. |
| `execute` | Run inference on the RPP card. |
| `copyOutputToHost` | Copy device output back to host memory. |

## Project Structure

```text
ngs_unet/
|-- 3rd_party/argparse/
|-- common/
|-- doc/logo/
|-- models/
|   |-- base_cnn.onnx
|   |-- base_cnn.onnx.data
|   |-- unet_cluster.onnx
|   `-- unet_cluster.onnx.data
|-- ngs_unet/
|   |-- main.cpp
|   |-- unet.cpp
|   `-- unet.h
|-- sequencing_pipeline/
|   |-- img_000_chA.png
|   |-- img_000_chC.png
|   |-- img_000_chG.png
|   |-- img_000_chT.png
|   `-- ...
|-- CMakeLists.txt
`-- README.md
```

## Workflow

High-level phases:

1. Parse CLI options and resolve the bundled model/data paths.
2. Build one RPP engine for UNet segmentation and one RPP engine for CNN base calling.
3. For each sequencing cycle, load four grayscale channel images in A/C/G/T order.
4. Normalize channels to float and pack `[4,H,W]` NCHW input for UNet.
5. Run UNet inference, threshold the probability plane, and find connected components.
6. Crop a 24x24 four-channel patch around each valid cluster center.
7. Run CNN inference on each patch and map argmax logits to `A/C/G/T`.
8. Save the binary mask, colored overlay, cluster metadata, and final base-call sequence.
9. Save model-only inference timing for the cluster model, CNN model, and combined model time.

Diagram workflow:

```text
+--------------------+
| ngs_unet_demo CLI  |
+----------+---------+
           |
           v
+-------------------------+
| Resolve models and data |
+----------+--------------+
           |
           v
+-------------------------------+
| Build RPP engines             |
| UNet: unet_cluster.onnx       |
| CNN : base_cnn.onnx           |
+----------+--------------------+
           |
           v
+-------------------------------+
| Load cycle channel images     |
| chA, chC, chG, chT            |
+----------+--------------------+
           |
           v
+-------------------------------+
| UNet inference                |
| copyInputToDevice -> execute  |
| copyOutputToHost              |
+----------+--------------------+
           |
           v
+-------------------------------+
| Threshold mask and find       |
| connected component centers   |
+----------+--------------------+
           |
           v
+-------------------------------+
| CNN patch inference per       |
| cluster center                |
+----------+--------------------+
           |
           v
+-------------------------------+
| Save mask, overlay, clusters, |
| basecall, and performance     |
+-------------------------------+
```

## Function Summary

| Phase | Function | Purpose |
| --- | --- | --- |
| Path setup | `resolve_existing_path` | Find model/data paths from build or source directories. |
| Cycle loading | `load_4_channels` | Load A/C/G/T images, resize, normalize, and pack UNet input. |
| UNet postprocess | `threshold_unet_output` | Convert UNet probability output into a binary mask. |
| Cluster detection | `get_cluster_centers` | Convert mask components into DNA cluster centers. |
| CNN input | `build_patch_tensor` | Crop and pack a four-channel patch around one cluster. |
| Base calling | `predict_base` / `call_cluster_bases` | Run CNN and convert logits into A/C/G/T calls. |
| Performance | `make_inference_timing` | Combine UNet cluster and CNN inference-only times. |
| Visualization | `save_inference_images` | Save mask PNG and colored A/C/G/T overlay PNG. |
| Runtime wrapper | `Unet::init_engine` | Build an RPP engine and allocate buffers. |
| Runtime wrapper | `Unet::infer` | Copy input, execute model, and copy output back. |

## Build

Required:

- CMake 3.10+
- C++17 compiler
- OpenCV with `core`, `imgproc`, and `imgcodecs`
- RppRT installed under `/usr/local/rpp`

Build commands:

```bash
cd ngs_unet
mkdir -p build
cd build
cmake ..
make -j$(nproc)
```

The executable is:

```bash
./ngs_unet_demo
```

## Run

Default run from `ngs_unet/build` uses the bundled models and bundled `sequencing_pipeline` data:

```bash
./ngs_unet_demo --cycles 100
```

Equivalent explicit command:

```bash
./ngs_unet_demo \
  --onnx models/unet_cluster.onnx \
  --cnn models/base_cnn.onnx \
  --image-dir ../sequencing_pipeline \
  --output final_demo_result \
  --cycles 100
```

Useful options:

| Option | Description |
| --- | --- |
| `-o`, `--onnx` | Path to `unet_cluster.onnx`. |
| `--cnn` | Path to `base_cnn.onnx`. |
| `-d`, `--image-dir` | Directory with `img_XXX_chA.png`, `img_XXX_chC.png`, `img_XXX_chG.png`, `img_XXX_chT.png`. |
| `--output` | Output directory. |
| `--start` | First cycle index. |
| `--cycles` | Number of cycles to process. |
| `--threshold` | UNet mask threshold, default `0.5`. |
| `--min-area` | Minimum connected-component area, default `3`. |
| `--loop` | Timed UNet inference loop count per cycle. |
| `-v`, `--verbose` | Enable verbose RPP logging. |

## Output

For each cycle, the demo writes:

- `cycle_XXX_mask.png`: binary UNet mask.
- `cycle_XXX_overlay.png`: grayscale channel average plus red mask and colored base labels.
- `clusters_result.txt`: cluster count, called bases, coordinates, and CNN scores.
- `basecall_result.txt`: compact per-cycle sequence output.
- `performance_result.txt`: inference-only timing for the cluster model, CNN model, and both together.

`performance_result.txt` reports only model inference time:

```text
Cycle 000 | cluster_inference_ms=0.371 | cnn_inference_ms=8.125 | total_inference_ms=8.496
```

Timing fields:

| Field | Meaning |
| --- | --- |
| `cluster_inference_ms` | UNet cluster model inference time only. |
| `cnn_inference_ms` | Sum of CNN inference time for all called cluster patches in that cycle. |
| `total_inference_ms` | `cluster_inference_ms + cnn_inference_ms`. |

These numbers exclude image loading, channel normalization, thresholding, connected components, patch cropping, overlay drawing, text formatting, and file writing.

Overlay base colors:

| Base | Color |
| --- | --- |
| `A` | Green |
| `C` | Cyan |
| `G` | Yellow |
| `T` | Magenta |

Example one-cycle smoke test:

```bash
cd ngs_unet/build
./ngs_unet_demo --cycles 1 --output smoke_basecall_result
cat smoke_basecall_result/basecall_result.txt
```
