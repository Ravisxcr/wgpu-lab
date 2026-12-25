use std::time::{Duration, Instant};

use wgpu::util::DeviceExt;

const M: usize = 512;
const K: usize = 512;
const N: usize = 512;
const ITERS: usize = 10;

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

fn benchmark_pipeline(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    dispatch_x: u32,
    dispatch_y: u32,
) -> Duration {
    // Warm-up
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
    }
    queue.submit(std::iter::once(encoder.finish()));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();

    let start = Instant::now();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    for _ in 0..ITERS {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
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
            label: Some("Lesson 09 Tiled MatMul Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await
        .expect("Failed to create logical device");

    let a_data: Vec<f32> = (0..M * K).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let b_data: Vec<f32> = (0..K * N).map(|i| ((i % 89) as f32 - 44.0) * 0.01).collect();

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
        label: Some("Dims Uniform"),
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
        label: Some("Staging Buffer"),
        size: c_buf.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        label: Some("MatMul Bind Group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: dims_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: a_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: b_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: c_buf.as_entire_binding(),
            },
        ],
    });

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("MatMul Pipeline Layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let naive_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Naive MatMul Pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("matmul_naive"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let tiled_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Tiled MatMul Pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("matmul_tiled"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let dispatch_x = (N as u32).div_ceil(16);
    let dispatch_y = (M as u32).div_ceil(16);

    let naive_time = benchmark_pipeline(
        &device,
        &queue,
        &naive_pipeline,
        &bind_group,
        dispatch_x,
        dispatch_y,
    );
    let tiled_time = benchmark_pipeline(
        &device,
        &queue,
        &tiled_pipeline,
        &bind_group,
        dispatch_x,
        dispatch_y,
    );

    // Read back tiled output and verify accuracy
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

    let data = slice
        .get_mapped_range()
        .expect("Failed to get mapped buffer range");
    let gpu_out: &[f32] = bytemuck::cast_slice(&data);
    let max_err = gpu_out
        .iter()
        .zip(cpu_out.iter())
        .map(|(&g, &c)| (g - c).abs())
        .fold(0.0_f32, f32::max);

    let flops = 2.0 * (M as f64) * (N as f64) * (K as f64);
    let naive_gflops = flops / naive_time.as_secs_f64() / 1e9;
    let tiled_gflops = flops / tiled_time.as_secs_f64() / 1e9;

    println!("MatMul ({M}x{K} * {K}x{N}, avg over {ITERS} dispatches):");
    println!("  CPU time          : {:.3} ms", cpu_time.as_secs_f64() * 1e3);
    println!(
        "  GPU Naive         : {:.3} ms ({naive_gflops:.1} GFLOP/s)",
        naive_time.as_secs_f64() * 1e3
    );
    println!(
        "  GPU Tiled (16x16) : {:.3} ms ({tiled_gflops:.1} GFLOP/s, {:.2}x vs Naive)",
        tiled_time.as_secs_f64() * 1e3,
        naive_time.as_secs_f64() / tiled_time.as_secs_f64()
    );
    println!("  Max abs error     : {max_err:.6e}");

    drop(data);
    staging_buf.unmap();
}

fn main() {
    env_logger::init();
    pollster::block_on(run());
}
