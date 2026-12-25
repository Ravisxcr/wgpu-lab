use std::time::Instant;

use wgpu::util::DeviceExt;

const INPUT_DIM: usize = 35;
const HIDDEN_DIM: usize = 32;
const OUTPUT_DIM: usize = 10;
const TRAIN_BATCH: usize = 200;
const STEPS: usize = 200;

const TOTAL_PARAMS: usize =
    INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM;
const OFF_LOGITS: usize = TRAIN_BATCH * HIDDEN_DIM;
const OFF_LOSSES: usize =
    TRAIN_BATCH * (HIDDEN_DIM + OUTPUT_DIM + OUTPUT_DIM + HIDDEN_DIM);
const TOTAL_ACTS: usize = OFF_LOSSES + TRAIN_BATCH;

#[rustfmt::skip]
const DIGIT_TEMPLATES: [[&str; 7]; 10] = [
    [" ### ", "#   #", "#  ##", "# # #", "##  #", "#   #", " ### "],
    ["  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "],
    [" ### ", "#   #", "    #", "  ## ", " #   ", "#    ", "#####"],
    ["#### ", "    #", "    #", " ### ", "    #", "    #", "#### "],
    ["#   #", "#   #", "#   #", "#####", "    #", "    #", "    #"],
    ["#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "],
    [" ### ", "#    ", "#### ", "#   #", "#   #", "#   #", " ### "],
    ["#####", "    #", "   # ", "  #  ", " #   ", " #   ", " #   "],
    [" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "],
    [" ### ", "#   #", "#   #", " ####", "    #", "    #", " ### "],
];

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct TrainDims {
    batch: u32,
    in_dim: u32,
    hidden_dim: u32,
    out_dim: u32,
    lr: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct Rng(u32);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32) / (u32::MAX as f32)
    }
}

fn sample_noisy_digit(digit: usize, rng: &mut Rng, flip_prob: f32) -> [f32; INPUT_DIM] {
    let mut out = [0.0_f32; INPUT_DIM];
    for (r, row) in DIGIT_TEMPLATES[digit].iter().enumerate() {
        for (c, ch) in row.chars().enumerate() {
            let mut px = if ch == '#' { 1.0 } else { 0.0 };
            if rng.next_f32() < flip_prob {
                px = 1.0 - px;
            }
            px += (rng.next_f32() - 0.5) * 0.15;
            out[r * 5 + c] = px;
        }
    }
    out
}

fn readback_slice_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    offset_elems: usize,
    len_elems: usize,
    staging: &wgpu::Buffer,
) -> Vec<f32> {
    let byte_off = (offset_elems * std::mem::size_of::<f32>()) as u64;
    let byte_len = (len_elems * std::mem::size_of::<f32>()) as u64;

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(src, byte_off, staging, 0, byte_len);
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(0..byte_len);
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
            label: Some("Lesson 16 GPU Autograd Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await
        .expect("Failed to create logical device");

    let mut rng = Rng(0xACE1_2026);
    let mut train_x = Vec::with_capacity(TRAIN_BATCH * INPUT_DIM);
    let mut train_y = Vec::with_capacity(TRAIN_BATCH);
    for i in 0..TRAIN_BATCH {
        let lbl = i % OUTPUT_DIM;
        train_y.push(lbl as u32);
        train_x.extend_from_slice(&sample_noisy_digit(lbl, &mut rng, 0.06));
    }

    // Pack [w1 | b1 | w2 | b2] into a single parameter arena buffer
    let mut params_init = vec![0.0_f32; TOTAL_PARAMS];
    for p in &mut params_init[..INPUT_DIM * HIDDEN_DIM] {
        *p = (rng.next_f32() - 0.5) * 0.3;
    }
    let w2_start = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM;
    for p in &mut params_init[w2_start..w2_start + HIDDEN_DIM * OUTPUT_DIM] {
        *p = (rng.next_f32() - 0.5) * 0.3;
    }

    let dims_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("TrainDims"),
        contents: bytemuck::bytes_of(&TrainDims {
            batch: TRAIN_BATCH as u32,
            in_dim: INPUT_DIM as u32,
            hidden_dim: HIDDEN_DIM as u32,
            out_dim: OUTPUT_DIM as u32,
            lr: 0.6,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("x_in"),
        contents: bytemuck::cast_slice(&train_x),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let y_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("labels"),
        contents: bytemuck::cast_slice(&train_y),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::cast_slice(&params_init),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let grads_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("grads"),
        size: (TOTAL_PARAMS * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let acts_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("acts"),
        size: (TOTAL_ACTS * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Staging"),
        size: (TRAIN_BATCH * OUTPUT_DIM * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Train Layout (5 storage buffers)"),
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
            wgpu::BindGroupLayoutEntry {
                binding: 5,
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
        label: Some("Train BG"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: y_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: grads_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: acts_buf.as_entire_binding() },
        ],
    });

    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let info = shader.get_compilation_info().await;
    for msg in &info.messages {
        eprintln!("WGSL {:?}: {}", msg.message_type, msg.message);
    }
    if let Some(err) = guard.pop().await {
        panic!("Shader validation error: {err}");
    }
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Train Pipe Layout"),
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

    let p_fwd1 = make_pipe("forward_l1");
    let p_fwd2 = make_pipe("forward_l2");
    let p_ce = make_pipe("softmax_ce_grad");
    let p_dw2 = make_pipe("backward_dw2");
    let p_db2 = make_pipe("backward_db2");
    let p_dh = make_pipe("backward_dh");
    let p_dw1 = make_pipe("backward_dw1");
    let p_db1 = make_pipe("backward_db1");
    let p_sgd = make_pipe("sgd_step");

    println!("Training 35 -> 32 (ReLU) -> 10 MLP on GPU ({STEPS} steps, batch={TRAIN_BATCH}):");
    let train_start = Instant::now();

    for step in 0..STEPS {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_bind_group(0, &bind_group, &[]);

            pass.set_pipeline(&p_fwd1);
            pass.dispatch_workgroups((HIDDEN_DIM as u32).div_ceil(16), (TRAIN_BATCH as u32).div_ceil(16), 1);

            pass.set_pipeline(&p_fwd2);
            pass.dispatch_workgroups((OUTPUT_DIM as u32).div_ceil(16), (TRAIN_BATCH as u32).div_ceil(16), 1);

            pass.set_pipeline(&p_ce);
            pass.dispatch_workgroups((TRAIN_BATCH as u32).div_ceil(64), 1, 1);

            pass.set_pipeline(&p_dw2);
            pass.dispatch_workgroups((OUTPUT_DIM as u32).div_ceil(16), (HIDDEN_DIM as u32).div_ceil(16), 1);

            pass.set_pipeline(&p_db2);
            pass.dispatch_workgroups((OUTPUT_DIM as u32).div_ceil(32), 1, 1);

            pass.set_pipeline(&p_dh);
            pass.dispatch_workgroups((HIDDEN_DIM as u32).div_ceil(16), (TRAIN_BATCH as u32).div_ceil(16), 1);

            pass.set_pipeline(&p_dw1);
            pass.dispatch_workgroups((HIDDEN_DIM as u32).div_ceil(16), (INPUT_DIM as u32).div_ceil(16), 1);

            pass.set_pipeline(&p_db1);
            pass.dispatch_workgroups((HIDDEN_DIM as u32).div_ceil(32), 1, 1);

            pass.set_pipeline(&p_sgd);
            pass.dispatch_workgroups((TOTAL_PARAMS as u32).div_ceil(64), 1, 1);
        }
        queue.submit(std::iter::once(enc.finish()));

        if step == 0 || step == 49 || step == 99 || step == STEPS - 1 {
            let l = readback_slice_f32(&device, &queue, &acts_buf, OFF_LOSSES, TRAIN_BATCH, &staging_buf);
            let mean_loss = l.iter().sum::<f32>() / l.len() as f32;
            println!("  step {:>3} | mean cross-entropy loss = {mean_loss:.4}", step + 1);
        }
    }

    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
    let train_time = train_start.elapsed();
    println!("GPU training finished in {:.2} ms", train_time.as_secs_f64() * 1e3);

    // Evaluate on fresh held-out noisy digits on GPU
    let mut eval_x = Vec::with_capacity(TRAIN_BATCH * INPUT_DIM);
    let mut eval_y = Vec::with_capacity(TRAIN_BATCH);
    for i in 0..TRAIN_BATCH {
        let lbl = i % OUTPUT_DIM;
        eval_y.push(lbl);
        eval_x.extend_from_slice(&sample_noisy_digit(lbl, &mut rng, 0.05));
    }
    queue.write_buffer(&x_buf, 0, bytemuck::cast_slice(&eval_x));

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_bind_group(0, &bind_group, &[]);
        pass.set_pipeline(&p_fwd1);
        pass.dispatch_workgroups((HIDDEN_DIM as u32).div_ceil(16), (TRAIN_BATCH as u32).div_ceil(16), 1);
        pass.set_pipeline(&p_fwd2);
        pass.dispatch_workgroups((OUTPUT_DIM as u32).div_ceil(16), (TRAIN_BATCH as u32).div_ceil(16), 1);
    }
    queue.submit(std::iter::once(enc.finish()));
    let eval_logits = readback_slice_f32(
        &device,
        &queue,
        &acts_buf,
        OFF_LOGITS,
        TRAIN_BATCH * OUTPUT_DIM,
        &staging_buf,
    );

    let mut correct = 0usize;
    for b in 0..TRAIN_BATCH {
        let row = &eval_logits[b * OUTPUT_DIM..(b + 1) * OUTPUT_DIM];
        let pred = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        if pred == eval_y[b] {
            correct += 1;
        }
    }
    println!(
        "Held-out noisy digit accuracy (trained 100% on GPU): {correct}/{TRAIN_BATCH} ({:.1}%)",
        100.0 * correct as f64 / TRAIN_BATCH as f64
    );
}

fn main() {
    env_logger::init();
    pollster::block_on(run());
}
