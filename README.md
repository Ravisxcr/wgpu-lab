# wgpu-lab

A progressive, self-contained Rust workspace for learning modern **wgpu** (`wgpu 31` + `winit 0.30`) — from opening a GPU window and rendering 3D scenes to writing **GPU compute kernels, a mini-PyTorch/ONNX stack, and game-engine rendering pipelines** from scratch.

Because `wgpu` targets Vulkan, Metal, DirectX 12, OpenGL, and browser WebGPU from a single Rust codebase, learners on AMD, Intel, Apple Silicon, or NVIDIA GPUs can follow along without installing CUDA or vendor SDKs.

## Where `wgpu` Fits for ML (Trade-offs)

* **Great for:** Learning how GPU compute actually works (workgroups, shared memory, tiling, register blocking, memory coalescing), running cross-platform inference on consumer GPUs, and building browser-based ML demos via WebGPU.
* **Not a replacement for CUDA at scale:** CUDA still leads for large-scale NVIDIA model training because of mature libraries like cuDNN and CUTLASS, direct Tensor Core access, and its profiling stack.

---

## Track 1: Graphics Foundations (`00`–`06`)

| # | Lesson | Key Concepts | Run Command | Screenshot |
|---|--------|--------------|-------------|------------|
| 00 | [00-gpu-info](00-gpu-info) | Headless `Instance`, `enumerate_adapters`, `request_adapter`, `AdapterInfo`, `Limits`, `Features` | `cargo run --bin 00-gpu-info` | *(console output)* |
| 01 | [01-window](01-window) | `winit` `ApplicationHandler`, `Surface`, `Adapter`, `Device`, `Queue`, resize & clear pass | `cargo run --bin 01-window` | ![01-window](screenshots/01-window.png) |
| 02 | [02-triangle](02-triangle) | `RenderPipeline`, `shader.wgsl`, `@builtin(vertex_index)`, vertex/fragment interpolation | `cargo run --bin 02-triangle` | ![02-triangle](screenshots/02-triangle.png) |
| 03 | [03-buffers](03-buffers) | `bytemuck` `Pod`/`Zeroable`, vertex & `u16` index buffers, indexed hexagon | `cargo run --bin 03-buffers` | ![03-buffers](screenshots/03-buffers.png) |
| 04 | [04-textures](04-textures) | `Texture`, `TextureView`, `Sampler`, `BindGroupLayout`, `BindGroup`, `queue.write_texture` | `cargo run --bin 04-textures` | ![04-textures](screenshots/04-textures.png) |
| 05 | [05-uniforms](05-uniforms) | `glam` MVP matrix, `UNIFORM` buffer, `queue.write_buffer`, keyboard controls | `cargo run --bin 05-uniforms` | ![05-uniforms](screenshots/05-uniforms.png) |
| 06 | [06-depth](06-depth) | `Depth32Float` attachment, `DepthStencilState`, back-face culling, rotating 3D cube | `cargo run --bin 06-depth` | ![06-depth](screenshots/06-depth.png) |

## Track 2: Compute Foundations & ML Kernels (`07`–`13`)

Every compute & ML lesson compares **GPU execution against a CPU reference** for both **accuracy** (`max_abs_err`) and **timing**.

| # | Lesson | Key Concepts | Run Command |
|---|--------|--------------|-------------|
| 07 | [07-compute-hello](07-compute-hello) | `ComputePipeline`, storage buffers, vector add (`c = a + b`), `MAP_READ` staging readback | `cargo run --bin 07-compute-hello` |
| 08 | [08-matmul-naive](08-matmul-naive) | 2D compute dispatch (`16x16`), global memory `C = A * B`, GFLOP/s & CPU check | `cargo run --bin 08-matmul-naive` |
| 09 | [09-matmul-tiled](09-matmul-tiled) | Workgroup shared memory (`var<workgroup>`), `workgroupBarrier()`, Naive vs. Tiled benchmark | `cargo run --bin 09-matmul-tiled` |
| 10 | [10-reductions-activations](10-reductions-activations) | Tree sum reduction, ReLU, GELU, and numerically stable row-wise Softmax | `cargo run --bin 10-reductions-activations` |
| 11 | [11-mini-mlp-inference](11-mini-mlp-inference) | Chained compute passes (`Linear+ReLU -> Linear -> Softmax`) on batched 5×7 digits | `cargo run --bin 11-mini-mlp-inference` |
| 12 | [12-gpu-timestamps](12-gpu-timestamps) | `TIMESTAMP_QUERY`, `QuerySet`, `resolve_query_set`, hardware GPU ns timing & bandwidth | `cargo run --bin 12-gpu-timestamps` |
| 13 | [13-matmul-vectorized](13-matmul-vectorized) | 2D register blocking (`4x4` per thread) + `vec4<f32>` shared loads vs. Naive & Tiled | `cargo run --bin 13-matmul-vectorized` |

## Track 3: Mini-PyTorch / ONNX Primitives (`14`–`16`)

| # | Lesson | Key Concepts | Run Command |
|---|--------|--------------|-------------|
| 14 | [14-tensor-strided](14-tensor-strided) | Strided `TensorDesc` (`shape`, `strides`, `offset`), zero-copy transpose, slice & broadcast | `cargo run --bin 14-tensor-strided` |
| 15 | [15-conv2d-layernorm](15-conv2d-layernorm) | 3D-dispatched padded `Conv2D` and parallel-reduction `LayerNorm` with `gamma`/`beta` | `cargo run --bin 15-conv2d-layernorm` |
| 16 | [16-autograd-train](16-autograd-train) | End-to-end GPU training: forward, cross-entropy loss, backward passes & SGD step on GPU | `cargo run --bin 16-autograd-train` |

## Track 4: Game Engine Techniques (`17`–`19`)

| # | Lesson | Key Concepts | Run Command | Screenshot |
|---|--------|--------------|-------------|------------|
| 17 | [17-instancing-lighting](17-instancing-lighting) | 100 instanced cubes (`@builtin(instance_index)`), vertex normals, Blinn-Phong lighting | `cargo run --bin 17-instancing-lighting` | ![17-instancing-lighting](screenshots/17-instancing-lighting.png) |
| 18 | [18-offscreen-shadows](18-offscreen-shadows) | Multi-pass rendering: depth-only `1024x1024` shadow map + 3×3 PCF `textureSampleCompare` | `cargo run --bin 18-offscreen-shadows` | ![18-offscreen-shadows](screenshots/18-offscreen-shadows.png) |
| 19 | [19-compute-particles-indirect](19-compute-particles-indirect) | Compute-driven particle simulation + atomic compaction + `render_pass.draw_indirect` | `cargo run --bin 19-compute-particles-indirect` | ![19-compute-particles-indirect](screenshots/19-compute-particles-indirect.png) |

---

## Workspace Layout

```text
wgpu-lab/
├── Cargo.toml                        # Workspace root (shared dependency & package metadata)
├── README.md                         # Lesson index, trade-offs, and screenshot links
├── screenshots/                      # Rendered screenshots for graphics lessons
├── 00-gpu-info/                      # Track 1: Graphics Foundations
├── 01-window/
├── 02-triangle/
├── 03-buffers/
├── 04-textures/
├── 05-uniforms/
├── 06-depth/
├── 07-compute-hello/                 # Track 2: Compute Foundations & ML Kernels
├── 08-matmul-naive/
├── 09-matmul-tiled/
├── 10-reductions-activations/
├── 11-mini-mlp-inference/
├── 12-gpu-timestamps/
├── 13-matmul-vectorized/
├── 14-tensor-strided/                # Track 3: Mini-PyTorch / ONNX Primitives
├── 15-conv2d-layernorm/
├── 16-autograd-train/
├── 17-instancing-lighting/           # Track 4: Game Engine Techniques
├── 18-offscreen-shadows/
└── 19-compute-particles-indirect/
```

> **Note on Cargo package names:** Cargo forbids package names that begin with a digit, so each crate uses `lesson-XX-name` as its `[package] name` and defines `[[bin]] name = "XX-name"`. You can run any lesson with either `cargo run --bin 19-compute-particles-indirect` or `cargo run -p lesson-19-compute-particles-indirect`.

## Running & Controls

- **Check all lessons:** `cargo check --workspace`
- **Run a lesson:** `cargo run --bin 13-matmul-vectorized --release` (use `--release` for accurate CPU vs. GPU timing comparisons!)
- **Logs:** Set `RUST_LOG=info` (or `RUST_LOG=wgpu_core=warn,info`) to inspect adapter/device selection.
- **Window controls (`01`–`06`, `17`–`19`):**
  - `Esc` closes the window.
  - `Space` pauses/resumes animation in `05`, `06`, `17`, `18`, and `19`.
  - Arrow keys adjust rotation in `05-uniforms` and `06-depth`.

## Capturing Screenshots

Graphics lessons link to `screenshots/<lesson>.png` (for example `screenshots/18-offscreen-shadows.png`). To populate them:

1. Run a lesson (e.g. `cargo run --bin 18-offscreen-shadows`).
2. Capture the window (`Win + Shift + S` on Windows, or `Alt + PrtScn` for the active window).
3. Save the PNG into `screenshots/` matching the lesson folder name.
