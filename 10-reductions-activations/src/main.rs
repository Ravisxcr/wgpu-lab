use std::time::Instant;

use wgpu::util::DeviceExt;

const ROWS: usize = 512;
const COLS: usize = 256;
const N: usize = ROWS * COLS; // 131,072 elements

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    len: u32,
    rows: u32,
    cols: u32,
    _pad: u32,
}

fn readback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    staging: &wgpu::Buffer,
    bytes: u64,
) -> Vec<f32> {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(src, 0, staging, 0, bytes);
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(0..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| tx.send(res).unwrap());
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    rx.recv().unwrap().unwrap();

    let view = slice
        .get_mapped_range()
        .expect("Failed to get mapped buffer range");
    let result = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
    drop(view);
    staging.unmap();
    result
}

fn run_kernel(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: u32,
) -> std::time::Duration {
    let start = Instant::now();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    queue.submit(std::iter::once(encoder.finish()));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    start.elapsed()
}

fn cpu_gelu(x: f32) -> f32 {
    let inner = (0.79788456 * (x + 0.044715 * x * x * x)).clamp(-15.0, 15.0);
    0.5 * x * (1.0 + inner.tanh())
}

fn cpu_softmax_rows(input: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let src = &input[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        let max_val = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        for (i, &x) in src.iter().enumerate() {
            let e = (x - max_val).exp();
            dst[i] = e;
            sum += e;
        }
        for y in dst.iter_mut() {
            *y /= sum;
        }
    }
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
            label: Some("Lesson 10 Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await
        .expect("Failed to create logical device");

    let input_data: Vec<f32> = (0..N)
        .map(|i| ((i % 200) as f32 - 100.0) * 0.04)
        .collect();

    let params = Params {
        len: N as u32,
        rows: ROWS as u32,
        cols: COLS as u32,
        _pad: 0,
    };

    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let input_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Input Buffer"),
        contents: bytemuck::cast_slice(&input_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Output Buffer"),
        size: (N * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Staging Buffer"),
        size: output_buf.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Kernels Layout"),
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
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Kernels Bind Group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output_buf.as_entire_binding(),
            },
        ],
    });

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Kernels Pipeline Layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let make_pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    };

    let reduce_pipe = make_pipeline("reduce_sum");
    let relu_pipe = make_pipeline("relu");
    let gelu_pipe = make_pipeline("gelu");
    let softmax_pipe = make_pipeline("softmax_rows");

    let workgroups_1d = (N as u32).div_ceil(256);

    // 1. Parallel Sum Reduction
    let cpu_t0 = Instant::now();
    let cpu_sum: f64 = input_data.iter().map(|&x| x as f64).sum();
    let cpu_sum_time = cpu_t0.elapsed();

    let gpu_sum_time = run_kernel(&device, &queue, &reduce_pipe, &bind_group, workgroups_1d);
    let partial_sums = readback(
        &device,
        &queue,
        &output_buf,
        &staging_buf,
        (workgroups_1d as usize * std::mem::size_of::<f32>()) as u64,
    );
    let gpu_sum: f64 = partial_sums.iter().map(|&x| x as f64).sum();
    println!(
        "[1] Parallel Sum (N={N}): CPU={:.3}ms, GPU={:.3}ms | sum diff={:.6e}",
        cpu_sum_time.as_secs_f64() * 1e3,
        gpu_sum_time.as_secs_f64() * 1e3,
        (gpu_sum - cpu_sum).abs()
    );

    // 2. ReLU
    let cpu_t0 = Instant::now();
    let cpu_relu: Vec<f32> = input_data.iter().map(|&x| x.max(0.0)).collect();
    let cpu_relu_time = cpu_t0.elapsed();

    let gpu_relu_time = run_kernel(&device, &queue, &relu_pipe, &bind_group, workgroups_1d);
    let gpu_relu = readback(&device, &queue, &output_buf, &staging_buf, output_buf.size());
    let relu_err = gpu_relu
        .iter()
        .zip(cpu_relu.iter())
        .map(|(&g, &c)| (g - c).abs())
        .fold(0.0_f32, f32::max);
    println!(
        "[2] ReLU         (N={N}): CPU={:.3}ms, GPU={:.3}ms | max err={relu_err:.6e}",
        cpu_relu_time.as_secs_f64() * 1e3,
        gpu_relu_time.as_secs_f64() * 1e3
    );

    // 3. GELU
    let cpu_t0 = Instant::now();
    let cpu_gelu_out: Vec<f32> = input_data.iter().map(|&x| cpu_gelu(x)).collect();
    let cpu_gelu_time = cpu_t0.elapsed();

    let gpu_gelu_time = run_kernel(&device, &queue, &gelu_pipe, &bind_group, workgroups_1d);
    let gpu_gelu = readback(&device, &queue, &output_buf, &staging_buf, output_buf.size());
    let gelu_err = gpu_gelu
        .iter()
        .zip(cpu_gelu_out.iter())
        .map(|(&g, &c)| (g - c).abs())
        .fold(0.0_f32, f32::max);
    println!(
        "[3] GELU         (N={N}): CPU={:.3}ms, GPU={:.3}ms | max err={gelu_err:.6e}",
        cpu_gelu_time.as_secs_f64() * 1e3,
        gpu_gelu_time.as_secs_f64() * 1e3
    );

    // 4. Row-wise Softmax
    let cpu_t0 = Instant::now();
    let cpu_sm = cpu_softmax_rows(&input_data, ROWS, COLS);
    let cpu_sm_time = cpu_t0.elapsed();

    let gpu_sm_time = run_kernel(&device, &queue, &softmax_pipe, &bind_group, ROWS as u32);
    let gpu_sm = readback(&device, &queue, &output_buf, &staging_buf, output_buf.size());
    let sm_err = gpu_sm
        .iter()
        .zip(cpu_sm.iter())
        .map(|(&g, &c)| (g - c).abs())
        .fold(0.0_f32, f32::max);
    let row0_sum: f32 = gpu_sm[..COLS].iter().sum();
    println!(
        "[4] Softmax ({ROWS}x{COLS}): CPU={:.3}ms, GPU={:.3}ms | max err={sm_err:.6e}, row0 sum={row0_sum:.6}",
        cpu_sm_time.as_secs_f64() * 1e3,
        gpu_sm_time.as_secs_f64() * 1e3
    );
}

fn main() {
    env_logger::init();
    pollster::block_on(run());
}
