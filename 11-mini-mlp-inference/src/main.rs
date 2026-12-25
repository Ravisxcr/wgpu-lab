use std::time::Instant;

use wgpu::util::DeviceExt;

const INPUT_DIM: usize = 35; // 5x7 bitmap digits
const HIDDEN_DIM: usize = 32;
const OUTPUT_DIM: usize = 10; // digits 0..9
const BATCH_SIZE: usize = 1024;

// 5x7 bitmap templates for digits 0..9
#[rustfmt::skip]
const DIGIT_TEMPLATES: [[&str; 7]; 10] = [
    [" ### ", "#   #", "#  ##", "# # #", "##  #", "#   #", " ### "], // 0
    ["  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "], // 1
    [" ### ", "#   #", "    #", "  ## ", " #   ", "#    ", "#####"], // 2
    ["#### ", "    #", "    #", " ### ", "    #", "    #", "#### "], // 3
    ["#   #", "#   #", "#   #", "#####", "    #", "    #", "    #"], // 4
    ["#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "], // 5
    [" ### ", "#    ", "#### ", "#   #", "#   #", "#   #", " ### "], // 6
    ["#####", "    #", "   # ", "  #  ", " #   ", " #   ", " #   "], // 7
    [" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "], // 8
    [" ### ", "#   #", "#   #", " ####", "    #", "    #", " ### "], // 9
];

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct LayerDims {
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    apply_relu: u32,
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

fn template_to_vec(digit: usize) -> [f32; INPUT_DIM] {
    let mut out = [0.0_f32; INPUT_DIM];
    for (r, row) in DIGIT_TEMPLATES[digit].iter().enumerate() {
        for (c, ch) in row.chars().enumerate() {
            out[r * 5 + c] = if ch == '#' { 1.0 } else { 0.0 };
        }
    }
    out
}

fn sample_noisy_digit(digit: usize, rng: &mut Rng, flip_prob: f32) -> [f32; INPUT_DIM] {
    let mut v = template_to_vec(digit);
    for px in &mut v {
        if rng.next_f32() < flip_prob {
            *px = 1.0 - *px;
        }
        *px += (rng.next_f32() - 0.5) * 0.15;
    }
    v
}

struct MlpWeights {
    w1: Vec<f32>, // [INPUT_DIM, HIDDEN_DIM]
    b1: Vec<f32>, // [HIDDEN_DIM]
    w2: Vec<f32>, // [HIDDEN_DIM, OUTPUT_DIM]
    b2: Vec<f32>, // [OUTPUT_DIM]
}

fn train_tiny_mlp() -> MlpWeights {
    let mut rng = Rng(0x1234_5678);
    let mut w1: Vec<f32> = (0..INPUT_DIM * HIDDEN_DIM)
        .map(|_| (rng.next_f32() - 0.5) * 0.3)
        .collect();
    let mut b1 = vec![0.0_f32; HIDDEN_DIM];
    let mut w2: Vec<f32> = (0..HIDDEN_DIM * OUTPUT_DIM)
        .map(|_| (rng.next_f32() - 0.5) * 0.3)
        .collect();
    let mut b2 = vec![0.0_f32; OUTPUT_DIM];

    let lr = 0.08_f32;
    let epochs = 250;
    let samples_per_epoch = 40;

    let mut final_loss = 0.0_f32;
    for _epoch in 0..epochs {
        let mut loss_sum = 0.0_f32;
        for s in 0..samples_per_epoch {
            let label = s % OUTPUT_DIM;
            let x = sample_noisy_digit(label, &mut rng, 0.06);

            // Forward
            let mut h = [0.0_f32; HIDDEN_DIM];
            for o in 0..HIDDEN_DIM {
                let mut acc = b1[o];
                for i in 0..INPUT_DIM {
                    acc += x[i] * w1[i * HIDDEN_DIM + o];
                }
                h[o] = acc.max(0.0);
            }

            let mut logits = [0.0_f32; OUTPUT_DIM];
            for c in 0..OUTPUT_DIM {
                let mut acc = b2[c];
                for o in 0..HIDDEN_DIM {
                    acc += h[o] * w2[o * OUTPUT_DIM + c];
                }
                logits[c] = acc;
            }

            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs = [0.0_f32; OUTPUT_DIM];
            let mut sum_e = 0.0_f32;
            for c in 0..OUTPUT_DIM {
                probs[c] = (logits[c] - max_l).exp();
                sum_e += probs[c];
            }
            for p in &mut probs {
                *p /= sum_e;
            }
            loss_sum -= probs[label].max(1e-7).ln();

            // Backward
            let mut d_logits = probs;
            d_logits[label] -= 1.0;

            let mut d_h = [0.0_f32; HIDDEN_DIM];
            for o in 0..HIDDEN_DIM {
                let mut grad = 0.0_f32;
                for c in 0..OUTPUT_DIM {
                    grad += d_logits[c] * w2[o * OUTPUT_DIM + c];
                    w2[o * OUTPUT_DIM + c] -= lr * h[o] * d_logits[c];
                }
                d_h[o] = if h[o] > 0.0 { grad } else { 0.0 };
            }
            for c in 0..OUTPUT_DIM {
                b2[c] -= lr * d_logits[c];
            }
            for i in 0..INPUT_DIM {
                for o in 0..HIDDEN_DIM {
                    w1[i * HIDDEN_DIM + o] -= lr * x[i] * d_h[o];
                }
            }
            for o in 0..HIDDEN_DIM {
                b1[o] -= lr * d_h[o];
            }
        }
        final_loss = loss_sum / samples_per_epoch as f32;
    }

    println!("Trained 35 -> 32 (ReLU) -> 10 MLP on noisy 5x7 digits (final loss: {final_loss:.4})");
    MlpWeights { w1, b1, w2, b2 }
}

fn cpu_infer_batch(inputs: &[f32], weights: &MlpWeights, batch: usize) -> Vec<f32> {
    let mut probs_out = vec![0.0_f32; batch * OUTPUT_DIM];
    for b in 0..batch {
        let x = &inputs[b * INPUT_DIM..(b + 1) * INPUT_DIM];
        let mut h = [0.0_f32; HIDDEN_DIM];
        for o in 0..HIDDEN_DIM {
            let mut acc = weights.b1[o];
            for i in 0..INPUT_DIM {
                acc += x[i] * weights.w1[i * HIDDEN_DIM + o];
            }
            h[o] = acc.max(0.0);
        }

        let mut logits = [0.0_f32; OUTPUT_DIM];
        for c in 0..OUTPUT_DIM {
            let mut acc = weights.b2[c];
            for o in 0..HIDDEN_DIM {
                acc += h[o] * weights.w2[o * OUTPUT_DIM + c];
            }
            logits[c] = acc;
        }

        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0_f32;
        let dst = &mut probs_out[b * OUTPUT_DIM..(b + 1) * OUTPUT_DIM];
        for c in 0..OUTPUT_DIM {
            dst[c] = (logits[c] - max_l).exp();
            sum_e += dst[c];
        }
        for p in dst.iter_mut() {
            *p /= sum_e;
        }
    }
    probs_out
}

fn argmax(slice: &[f32]) -> (usize, f32) {
    slice
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, &p)| (i, p))
        .unwrap()
}

async fn run() {
    let weights = train_tiny_mlp();

    let mut test_rng = Rng(0xDEAD_BEEF);
    let mut test_inputs = Vec::with_capacity(BATCH_SIZE * INPUT_DIM);
    let mut test_labels = Vec::with_capacity(BATCH_SIZE);
    for i in 0..BATCH_SIZE {
        let label = i % OUTPUT_DIM;
        test_labels.push(label);
        test_inputs.extend_from_slice(&sample_noisy_digit(label, &mut test_rng, 0.05));
    }

    let cpu_start = Instant::now();
    let cpu_probs = cpu_infer_batch(&test_inputs, &weights, BATCH_SIZE);
    let cpu_time = cpu_start.elapsed();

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
            label: Some("Lesson 11 MLP Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await
        .expect("Failed to create logical device");

    let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Input Batch"),
        contents: bytemuck::cast_slice(&test_inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let w1_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("W1"),
        contents: bytemuck::cast_slice(&weights.w1),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let b1_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("b1"),
        contents: bytemuck::cast_slice(&weights.b1),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let h_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Hidden Activations"),
        size: (BATCH_SIZE * HIDDEN_DIM * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let w2_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("W2"),
        contents: bytemuck::cast_slice(&weights.w2),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let b2_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("b2"),
        contents: bytemuck::cast_slice(&weights.b2),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let logits_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Logits"),
        size: (BATCH_SIZE * OUTPUT_DIM * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let probs_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Probs"),
        size: (BATCH_SIZE * OUTPUT_DIM * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Staging Probs"),
        size: probs_buf.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let dims1_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Layer 1 Dims"),
        contents: bytemuck::bytes_of(&LayerDims {
            batch: BATCH_SIZE as u32,
            in_dim: INPUT_DIM as u32,
            out_dim: HIDDEN_DIM as u32,
            apply_relu: 1,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let dims2_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Layer 2 Dims"),
        contents: bytemuck::bytes_of(&LayerDims {
            batch: BATCH_SIZE as u32,
            in_dim: HIDDEN_DIM as u32,
            out_dim: OUTPUT_DIM as u32,
            apply_relu: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));

    let linear_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Linear Layout"),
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
    });

    let softmax_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Softmax Layout"),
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

    let linear_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Linear Pipeline Layout"),
        bind_group_layouts: &[Some(&linear_layout)],
        immediate_size: 0,
    });
    let linear_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Linear Pipeline"),
        layout: Some(&linear_pipe_layout),
        module: &shader,
        entry_point: Some("linear_forward"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let softmax_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Softmax Pipeline Layout"),
        bind_group_layouts: &[Some(&softmax_layout)],
        immediate_size: 0,
    });
    let softmax_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Softmax Pipeline"),
        layout: Some(&softmax_pipe_layout),
        module: &shader,
        entry_point: Some("softmax_forward"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let bg_layer1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Layer 1 BG"),
        layout: &linear_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: dims1_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: w1_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b1_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: h_buf.as_entire_binding() },
        ],
    });
    let bg_layer2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Layer 2 BG"),
        layout: &linear_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: dims2_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: h_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: w2_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b2_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: logits_buf.as_entire_binding() },
        ],
    });
    let bg_softmax = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Softmax BG"),
        layout: &softmax_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: dims2_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: logits_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: probs_buf.as_entire_binding() },
        ],
    });

    // Chain all 3 inference passes inside one command encoder
    let gpu_start = Instant::now();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("MLP Inference Encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Layer 1: Linear + ReLU"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&linear_pipeline);
        pass.set_bind_group(0, &bg_layer1, &[]);
        pass.dispatch_workgroups(
            (HIDDEN_DIM as u32).div_ceil(16),
            (BATCH_SIZE as u32).div_ceil(16),
            1,
        );
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Layer 2: Linear"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&linear_pipeline);
        pass.set_bind_group(0, &bg_layer2, &[]);
        pass.dispatch_workgroups(
            (OUTPUT_DIM as u32).div_ceil(16),
            (BATCH_SIZE as u32).div_ceil(16),
            1,
        );
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Layer 3: Softmax"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&softmax_pipeline);
        pass.set_bind_group(0, &bg_softmax, &[]);
        pass.dispatch_workgroups((BATCH_SIZE as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&probs_buf, 0, &staging_buf, 0, probs_buf.size());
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
    let gpu_time = gpu_start.elapsed();

    let data = slice
        .get_mapped_range()
        .expect("Failed to get mapped buffer range");
    let gpu_probs: &[f32] = bytemuck::cast_slice(&data);

    let max_err = gpu_probs
        .iter()
        .zip(cpu_probs.iter())
        .map(|(&g, &c)| (g - c).abs())
        .fold(0.0_f32, f32::max);

    let mut correct = 0usize;
    for b in 0..BATCH_SIZE {
        let (pred, _) = argmax(&gpu_probs[b * OUTPUT_DIM..(b + 1) * OUTPUT_DIM]);
        if pred == test_labels[b] {
            correct += 1;
        }
    }
    let accuracy = 100.0 * (correct as f64) / (BATCH_SIZE as f64);

    println!("\nBatched MLP Inference ({BATCH_SIZE} noisy 5x7 digits):");
    println!("  CPU time              : {:.3} ms", cpu_time.as_secs_f64() * 1e3);
    println!("  GPU 3-pass + readback : {:.3} ms", gpu_time.as_secs_f64() * 1e3);
    println!("  Max prob error        : {max_err:.6e}");
    println!("  Batch accuracy        : {correct}/{BATCH_SIZE} ({accuracy:.1}%)");

    println!("\nSample predictions:");
    for b in 0..3 {
        let (pred, conf) = argmax(&gpu_probs[b * OUTPUT_DIM..(b + 1) * OUTPUT_DIM]);
        let true_lbl = test_labels[b];
        println!("  Sample #{b}: true={true_lbl}, predicted={pred} (confidence {:.1}%)", conf * 100.0);
        for r in 0..7 {
            let mut line = String::from("    ");
            for c in 0..5 {
                let px = test_inputs[b * INPUT_DIM + r * 5 + c];
                line.push(if px > 0.5 { '#' } else { '.' });
            }
            println!("{line}");
        }
    }

    drop(data);
    staging_buf.unmap();
}

fn main() {
    env_logger::init();
    pollster::block_on(run());
}
