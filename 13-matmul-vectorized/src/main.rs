use std::time::{Duration, Instant};

use wgpu::util::DeviceExt;

const M: usize = 1024;
const K: usize = 1024;
const N: usize = 1024;
const ITERS: usize = 5;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Dims {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

fn cpu_matmul(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0_f32; m * n];
    for row in 0..m {
        for i in 0..k {
            let a_val = a[row * k + i];
            let b_row = &b[i * n..(i + 1) * n];
            let c_row = &mut c[row * n..(row + 1) * n];
            for col in 0..n {
                c_row[col] += a_val * b_row[col];
            }
        }
    }
    c
}

fn measure_kernel(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    dx: u32,
    dy: u32,
    query: Option<(&wgpu::QuerySet, &wgpu::Buffer, &wgpu::Buffer, f64)>,
) -> Duration {
    // Warm-up
    {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(dx, dy, 1);
        drop(pass);
        queue.submit(std::iter::once(encoder.finish()));
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
    }

    if let Some((qs, resolve_buf, staging_buf, period_ns)) = query {
        let mut total_ns = 0.0_f64;
        for _ in 0..ITERS {
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Timed MatMul"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(dx, dy, 1);
            }
            encoder.resolve_query_set(qs, 0..2, resolve_buf, 0);
            encoder.copy_buffer_to_buffer(resolve_buf, 0, staging_buf, 0, resolve_buf.size());
            queue.submit(std::iter::once(encoder.finish()));

            let slice = staging_buf.slice(..);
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
            let ticks: &[u64] = bytemuck::cast_slice(&view);
            total_ns += ticks[1].saturating_sub(ticks[0]) as f64 * period_ns;
            drop(view);
            staging_buf.unmap();
        }
        Duration::from_secs_f64((total_ns / ITERS as f64) * 1e-9)
    } else {
        let start = Instant::now();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for _ in 0..ITERS {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(dx, dy, 1);
        }
        queue.submit(std::iter::once(encoder.finish()));
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        start.elapsed() / ITERS as u32
    }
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

    let has_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let required_features = if has_ts {
        wgpu::Features::TIMESTAMP_QUERY
    } else {
        wgpu::Features::empty()
    };
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("Lesson 13 Device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await
        .expect("Failed to create logical device");

    let a_data: Vec<f32> = (0..M * K).map(|i| ((i % 73) as f32 - 36.0) * 0.01).collect();
    let b_data: Vec<f32> = (0..K * N).map(|i| ((i % 67) as f32 - 33.0) * 0.01).collect();

    let cpu_start = Instant::now();
    let cpu_out = cpu_matmul(&a_data, &b_data, M, N, K);
    let cpu_time = cpu_start.elapsed();

    let dims = Dims {
        m: M as u32,
        n: N as u32,
        k: K as u32,
        _pad: 0,
    };
    let dims_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Dims"),
        contents: bytemuck::bytes_of(&dims),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let a_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Matrix A"),
        contents: bytemuck::cast_slice(&a_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Matrix B"),
        contents: bytemuck::cast_slice(&b_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let c_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Matrix C"),
        size: (M * N * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Staging"),
        size: c_buf.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("MatMul Layout"),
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
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("MatMul BindGroup"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: c_buf.as_entire_binding() },
        ],
    });

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("MatMul Pipeline Layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let make_pipe = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipe_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    };

    let naive_pipe = make_pipe("matmul_naive");
    let tiled_pipe = make_pipe("matmul_tiled");
    let vec4_pipe = make_pipe("matmul_register_vec4");

    let query_resources = if has_ts {
        let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("TS"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TS Resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TS Stage"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Some((qs, resolve, stage, queue.get_timestamp_period() as f64))
    } else {
        None
    };

    let q_ref = query_resources
        .as_ref()
        .map(|(qs, r, s, p)| (qs, r, s, *p));

    let t_naive = measure_kernel(
        &device,
        &queue,
        &naive_pipe,
        &bind_group,
        (N as u32).div_ceil(16),
        (M as u32).div_ceil(16),
        q_ref,
    );
    let t_tiled = measure_kernel(
        &device,
        &queue,
        &tiled_pipe,
        &bind_group,
        (N as u32).div_ceil(16),
        (M as u32).div_ceil(16),
        q_ref,
    );
    let t_vec4 = measure_kernel(
        &device,
        &queue,
        &vec4_pipe,
        &bind_group,
        (N as u32).div_ceil(64),
        (M as u32).div_ceil(64),
        q_ref,
    );

    // Read back last kernel output (matmul_register_vec4) and verify against CPU
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(&c_buf, 0, &staging_buf, 0, c_buf.size());
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging_buf.slice(..);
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
    let gpu_out: &[f32] = bytemuck::cast_slice(&view);

    let max_err = gpu_out
        .iter()
        .zip(cpu_out.iter())
        .map(|(&g, &c)| (g - c).abs())
        .fold(0.0_f32, f32::max);

    let flops = 2.0 * (M as f64) * (N as f64) * (K as f64);
    let gflops = |d: Duration| flops / d.as_secs_f64() / 1e9;

    println!(
        "\nMatMul {M}x{K} * {K}x{N} ({} timing):",
        if has_ts { "GPU hardware timestamps" } else { "CPU poll" }
    );
    println!("  CPU reference           : {:8.3} ms", cpu_time.as_secs_f64() * 1e3);
    println!(
        "  GPU Naive (16x16)       : {:8.3} ms  ({:6.1} GFLOP/s)",
        t_naive.as_secs_f64() * 1e3,
        gflops(t_naive)
    );
    println!(
        "  GPU Tiled (16x16)       : {:8.3} ms  ({:6.1} GFLOP/s, {:.2}x vs Naive)",
        t_tiled.as_secs_f64() * 1e3,
        gflops(t_tiled),
        t_naive.as_secs_f64() / t_tiled.as_secs_f64()
    );
    println!(
        "  GPU Reg+Vec4 (64x64)    : {:8.3} ms  ({:6.1} GFLOP/s, {:.2}x vs Naive)",
        t_vec4.as_secs_f64() * 1e3,
        gflops(t_vec4),
        t_naive.as_secs_f64() / t_vec4.as_secs_f64()
    );
    println!("  Max abs error (Reg+Vec4): {max_err:.6e}");

    drop(view);
    staging_buf.unmap();
}

fn main() {
    env_logger::init();
    pollster::block_on(run());
}
