use std::time::Instant;

use wgpu::util::DeviceExt;

const N: usize = 2_097_152; // 2M floats (8 MiB)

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

    let supports_timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    if !supports_timestamps {
        println!("TIMESTAMP_QUERY is not supported on this adapter.");
        return;
    }

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("Lesson 12 Timestamp Device"),
            required_features: wgpu::Features::TIMESTAMP_QUERY,
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await
        .expect("Failed to create logical device");

    let timestamp_period_ns = queue.get_timestamp_period() as f64;
    println!("Hardware timestamp period: {timestamp_period_ns:.3} ns/tick");

    let init_data: Vec<f32> = (0..N).map(|i| (i % 1024) as f32 * 0.001).collect();
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Data Buffer"),
        contents: bytemuck::cast_slice(&init_data),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    // 6 timestamp slots = start/end for 3 compute passes
    let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("Compute Timestamp QuerySet"),
        ty: wgpu::QueryType::Timestamp,
        count: 6,
    });
    let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Query Resolve Buffer"),
        size: (6 * std::mem::size_of::<u64>()) as u64,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Query Staging Buffer"),
        size: resolve_buffer.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Storage Layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Storage Bind Group"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Pipeline Layout"),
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

    let passes = [
        ("pass_scale (1 FMA)", make_pipe("pass_scale")),
        ("pass_trig_chain (8x sin/cos)", make_pipe("pass_trig_chain")),
        ("pass_heavy_fma (64x FMA)", make_pipe("pass_heavy_fma")),
    ];

    let workgroups = (N as u32).div_ceil(256);

    // Warm-up submission so shader JIT / power state doesn't skew pass 0
    {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&passes[0].1);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
        drop(pass);
        queue.submit(std::iter::once(encoder.finish()));
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
    }

    let wall_start = Instant::now();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Timestamped Encoder"),
    });

    for (i, (name, pipeline)) in passes.iter().enumerate() {
        let idx_start = (i * 2) as u32;
        let idx_end = idx_start + 1;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(name),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &query_set,
                beginning_of_pass_write_index: Some(idx_start),
                end_of_pass_write_index: Some(idx_end),
            }),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    encoder.resolve_query_set(&query_set, 0..6, &resolve_buffer, 0);
    encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &staging_buffer, 0, resolve_buffer.size());
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging_buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| tx.send(res).unwrap());
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    rx.recv().unwrap().unwrap();
    let wall_time = wall_start.elapsed();

    let view = slice.get_mapped_range().expect("Failed to map query buffer");
    let ticks: &[u64] = bytemuck::cast_slice(&view);

    println!("\nHardware GPU Timestamps (N = {N} floats, 8 MiB):");
    let mut total_gpu_us = 0.0_f64;
    for (i, (name, _)) in passes.iter().enumerate() {
        let delta_ticks = ticks[i * 2 + 1].saturating_sub(ticks[i * 2]);
        let ns = delta_ticks as f64 * timestamp_period_ns;
        let us = ns / 1_000.0;
        total_gpu_us += us;
        // 1 read + 1 write = 16 MiB transferred
        let bw_gbs = (16.0 * 1024.0 * 1024.0) / ns;
        println!("  {name:<30} : {us:8.2} us  ({bw_gbs:6.2} GB/s effective)");
    }
    println!(
        "  Sum of GPU pass durations      : {:.3} ms",
        total_gpu_us / 1_000.0
    );
    println!(
        "  CPU wall-clock (submit + sync) : {:.3} ms",
        wall_time.as_secs_f64() * 1e3
    );

    drop(view);
    staging_buffer.unmap();
}

fn main() {
    env_logger::init();
    pollster::block_on(run());
}
