use std::time::Instant;

use wgpu::util::DeviceExt;

const BATCH: usize = 4;
const C_IN: usize = 8;
const H: usize = 32;
const W: usize = 32;
const C_OUT: usize = 16;
const K: usize = 3;
const PAD: usize = 1;

const NORM_ROWS: usize = 512;
const NORM_COLS: usize = 256;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ConvParams {
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    c_out: u32,
    k: u32,
    pad: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct NormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
}

fn cpu_conv2d(input: &[f32], weights: &[f32], bias: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; BATCH * C_OUT * H * W];
    for b in 0..BATCH {
        for oc in 0..C_OUT {
            for oy in 0..H {
                for ox in 0..W {
                    let mut acc = bias[oc];
                    for ic in 0..C_IN {
                        for ky in 0..K {
                            let iy = oy as isize + ky as isize - PAD as isize;
                            if iy < 0 || iy >= H as isize {
                                continue;
                            }
                            for kx in 0..K {
                                let ix = ox as isize + kx as isize - PAD as isize;
                                if ix < 0 || ix >= W as isize {
                                    continue;
                                }
                                let in_idx = ((b * C_IN + ic) * H + iy as usize) * W + ix as usize;
                                let w_idx = ((oc * C_IN + ic) * K + ky) * K + kx;
                                acc += input[in_idx] * weights[w_idx];
                            }
                        }
                    }
                    out[((b * C_OUT + oc) * H + oy) * W + ox] = acc;
                }
            }
        }
    }
    out
}

fn cpu_layernorm(input: &[f32], gamma: &[f32], beta: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; NORM_ROWS * NORM_COLS];
    for r in 0..NORM_ROWS {
        let src = &input[r * NORM_COLS..(r + 1) * NORM_COLS];
        let dst = &mut out[r * NORM_COLS..(r + 1) * NORM_COLS];
        let mean: f32 = src.iter().sum::<f32>() / NORM_COLS as f32;
        let var: f32 = src.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / NORM_COLS as f32;
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..NORM_COLS {
            dst[c] = (src[c] - mean) * inv_std * gamma[c] + beta[c];
        }
    }
    out
}

fn readback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    staging: &wgpu::Buffer,
) -> Vec<f32> {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(src, 0, staging, 0, src.size());
    queue.submit(std::iter::once(encoder.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| tx.send(res).unwrap());
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    rx.recv().unwrap().unwrap();
    let view = slice.get_mapped_range().unwrap();
    let out = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
    drop(view);
    staging.unmap();
    out
}

async fn run() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })
        .await
        .expect("Failed to find a suitable GPU adapter");
    println!("Adapter: {}", adapter.get_info().name);

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("Lesson 15 Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await
        .expect("Failed to create logical device");

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));

    let make_layout = |label: &str| {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    };

    let layout = make_layout("5-Binding Kernel Layout");
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Pipe Layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });

    // --- 1. Conv2D ---
    let conv_in_data: Vec<f32> = (0..BATCH * C_IN * H * W)
        .map(|i| ((i % 41) as f32 - 20.0) * 0.05)
        .collect();
    let conv_w_data: Vec<f32> = (0..C_OUT * C_IN * K * K)
        .map(|i| ((i % 31) as f32 - 15.0) * 0.03)
        .collect();
    let conv_b_data: Vec<f32> = (0..C_OUT).map(|i| (i as f32) * 0.05).collect();

    let t0 = Instant::now();
    let cpu_conv = cpu_conv2d(&conv_in_data, &conv_w_data, &conv_b_data);
    let cpu_conv_time = t0.elapsed();

    let conv_p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ConvParams"),
        contents: bytemuck::bytes_of(&ConvParams {
            n: BATCH as u32,
            c_in: C_IN as u32,
            h: H as u32,
            w: W as u32,
            c_out: C_OUT as u32,
            k: K as u32,
            pad: PAD as u32,
            _pad: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let conv_in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ConvIn"),
        contents: bytemuck::cast_slice(&conv_in_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let conv_w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ConvW"),
        contents: bytemuck::cast_slice(&conv_w_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let conv_b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ConvB"),
        contents: bytemuck::cast_slice(&conv_b_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let conv_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ConvOut"),
        size: (BATCH * C_OUT * H * W * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let conv_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ConvStage"),
        size: conv_out_buf.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let conv_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ConvBG"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: conv_p_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: conv_in_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: conv_w_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: conv_b_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: conv_out_buf.as_entire_binding() },
        ],
    });
    let conv_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Conv2D"),
        layout: Some(&pipe_layout),
        module: &shader,
        entry_point: Some("conv2d"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let t0 = Instant::now();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&conv_pipe);
        pass.set_bind_group(0, &conv_bg, &[]);
        pass.dispatch_workgroups(
            (W as u32).div_ceil(8),
            (H as u32).div_ceil(8),
            (BATCH * C_OUT) as u32,
        );
    }
    queue.submit(std::iter::once(enc.finish()));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    let gpu_conv_time = t0.elapsed();
    let gpu_conv = readback(&device, &queue, &conv_out_buf, &conv_stage);
    let conv_err = gpu_conv
        .iter()
        .zip(cpu_conv.iter())
        .map(|(&g, &c)| (g - c).abs())
        .fold(0.0_f32, f32::max);
    println!(
        "[1] Conv2D ([{BATCH},{C_IN},{H},{W}] -> [{BATCH},{C_OUT},{H},{W}], {K}x{K}): CPU={:.3}ms, GPU={:.3}ms | max err={conv_err:.6e}",
        cpu_conv_time.as_secs_f64() * 1e3,
        gpu_conv_time.as_secs_f64() * 1e3
    );

    // --- 2. LayerNorm ---
    let norm_in_data: Vec<f32> = (0..NORM_ROWS * NORM_COLS)
        .map(|i| ((i % 131) as f32 - 65.0) * 0.08)
        .collect();
    let gamma_data: Vec<f32> = (0..NORM_COLS).map(|i| 0.8 + (i as f32) * 0.002).collect();
    let beta_data: Vec<f32> = (0..NORM_COLS).map(|i| -0.2 + (i as f32) * 0.001).collect();
    let eps = 1e-5_f32;

    let t0 = Instant::now();
    let cpu_norm = cpu_layernorm(&norm_in_data, &gamma_data, &beta_data, eps);
    let cpu_norm_time = t0.elapsed();

    let norm_p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("NormParams"),
        contents: bytemuck::bytes_of(&NormParams {
            rows: NORM_ROWS as u32,
            cols: NORM_COLS as u32,
            eps,
            _pad: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let norm_in_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("NormIn"),
        contents: bytemuck::cast_slice(&norm_in_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let gamma_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Gamma"),
        contents: bytemuck::cast_slice(&gamma_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let beta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Beta"),
        contents: bytemuck::cast_slice(&beta_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let norm_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("NormOut"),
        size: (NORM_ROWS * NORM_COLS * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let norm_stage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("NormStage"),
        size: norm_out_buf.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let norm_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("NormBG"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: norm_p_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: norm_in_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: gamma_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: beta_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: norm_out_buf.as_entire_binding() },
        ],
    });
    let norm_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("LayerNorm"),
        layout: Some(&pipe_layout),
        module: &shader,
        entry_point: Some("layer_norm"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let t0 = Instant::now();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&norm_pipe);
        pass.set_bind_group(0, &norm_bg, &[]);
        pass.dispatch_workgroups(NORM_ROWS as u32, 1, 1);
    }
    queue.submit(std::iter::once(enc.finish()));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    let gpu_norm_time = t0.elapsed();
    let gpu_norm = readback(&device, &queue, &norm_out_buf, &norm_stage);
    let norm_err = gpu_norm
        .iter()
        .zip(cpu_norm.iter())
        .map(|(&g, &c)| (g - c).abs())
        .fold(0.0_f32, f32::max);
    println!(
        "[2] LayerNorm ({NORM_ROWS}x{NORM_COLS}): CPU={:.3}ms, GPU={:.3}ms | max err={norm_err:.6e}",
        cpu_norm_time.as_secs_f64() * 1e3,
        gpu_norm_time.as_secs_f64() * 1e3
    );
}

fn main() {
    env_logger::init();
    pollster::block_on(run());
}
