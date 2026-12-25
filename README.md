# wgpu-lab

A progressive, self-contained Rust workspace for learning modern **wgpu** (`wgpu 31` + `winit 0.30`) step by step.

## Lessons

| # | Lesson | Key Concepts | Run Command | Screenshot |
|---|--------|--------------|-------------|------------|
| 00 | [00-gpu-info](00-gpu-info) | Headless `Instance`, `enumerate_adapters`, `request_adapter`, `AdapterInfo`, `Limits`, `Features` | `cargo run -p lesson-00-gpu-info` | *(console output)* |
| 01 | [01-window](01-window) | `winit` `ApplicationHandler`, `Instance`, `Surface`, `Adapter`, `Device`, `Queue`, resize & clear pass | `cargo run -p lesson-01-window` | ![01-window](screenshots/01-window.png) |
| 02 | [02-triangle](02-triangle) | `RenderPipeline`, `shader.wgsl`, `@builtin(vertex_index)`, vertex/fragment color interpolation | `cargo run -p lesson-02-triangle` | ![02-triangle](screenshots/02-triangle.png) |
| 03 | [03-buffers](03-buffers) | `bytemuck` `Pod`/`Zeroable`, vertex & `u16` index buffers, indexed hexagon | `cargo run -p lesson-03-buffers` | ![03-buffers](screenshots/03-buffers.png) |
| 04 | [04-textures](04-textures) | `Texture`, `TextureView`, `Sampler`, `BindGroupLayout`, `BindGroup`, `queue.write_texture` | `cargo run -p lesson-04-textures` | ![04-textures](screenshots/04-textures.png) |
| 05 | [05-uniforms](05-uniforms) | `glam` MVP matrix, `UNIFORM` buffer, `queue.write_buffer`, keyboard controls (`Space`, `Left`/`Right`) | `cargo run -p lesson-05-uniforms` | ![05-uniforms](screenshots/05-uniforms.png) |
| 06 | [06-depth](06-depth) | `Depth32Float` attachment, `DepthStencilState`, back-face culling, rotating 3D cube | `cargo run -p lesson-06-depth` | ![06-depth](screenshots/06-depth.png) |

## Workspace Layout

```text
wgpu-lab/
├── Cargo.toml                # Workspace root (shared dependency & package metadata)
├── README.md                 # Lesson index and screenshot links
├── screenshots/              # Rendered screenshots for each lesson (01-window.png, ...)
├── 00-gpu-info/
├── 01-window/
├── 02-triangle/
├── 03-buffers/
├── 04-textures/
├── 05-uniforms/
└── 06-depth/
```

> **Note on Cargo package names:** Cargo forbids package names that begin with a digit, so each crate uses `lesson-XX-name` as its `[package] name` and defines `[[bin]] name = "XX-name"`. You can run any lesson with either `cargo run -p lesson-02-triangle` or `cargo run --bin 02-triangle`.

## Running & Controls

- **Check all lessons:** `cargo check --workspace`
- **Run a lesson:** `cargo run --bin 02-triangle` (or `cargo run -p lesson-02-triangle`)
- **Logs:** Set `RUST_LOG=info` (or `RUST_LOG=wgpu_core=warn,info`) to inspect adapter/device selection.
- **Controls:**
  - `Esc` closes the window in all lessons.
  - `Space` pauses/resumes rotation and `Left` / `Right` arrows adjust rotation in `05-uniforms` and `06-depth`.

## Capturing Screenshots

Each row in the table above links to `screenshots/<lesson>.png` (for example `screenshots/01-window.png`). To populate them:

1. Run a lesson (e.g. `cargo run --bin 06-depth`).
2. Capture the window (`Win + Shift + S` on Windows, or `Alt + PrtScn` for the active window).
3. Save the PNG into `screenshots/` matching the lesson folder name (e.g. `screenshots/06-depth.png`).
