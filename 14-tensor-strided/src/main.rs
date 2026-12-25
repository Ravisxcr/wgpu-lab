use std::time::Instant;

use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct TensorDesc {
    shape: [u32; 4],
    strides: [u32; 4],
    offset: u32,
    ndim: u32,
    total_elems: u32,
    _pad: u32,
}

impl TensorDesc {
    fn contiguous(shape: &[u32]) -> Self {
        let ndim = shape.len();
        assert!(ndim >= 1 && ndim <= 4);
        let mut s = [1u32; 4];
        let mut st = [0u32; 4];
        let mut running = 1u32;
        for i in (0..ndim).rev() {
            s[i] = shape[i];
            st[i] = running;
            running *= shape[i];
        }
        Self {
            shape: s,
            strides: st,
            offset: 0,
            ndim: ndim as u32,
            total_elems: running,
            _pad: 0,
        }
    }

    fn transpose_2d(&self) -> Self {
        assert_eq!(self.ndim, 2);
        let mut out = *self;
        out.shape.swap(0, 1);
        out.strides.swap(0, 1);
        out
    }

    fn slice_dim0(&self, start: u32, len: u32) -> Self {
        assert!(start + len <= self.shape[0]);
        let mut out = *self;
        out.offset += start * self.strides[0];
        out.shape[0] = len;
        out.total_elems = (0..out.ndim as usize).map(|i| out.shape[i]).product();
        out
    }

    fn broadcast_to(&self, target_shape: &[u32]) -> Self {
        assert_eq!(self.ndim as usize, target_shape.len());
        let mut out = *self;
        for i in 0..target_shape.len() {
            if self.shape[i] == target_shape[i] {
                continue;
            }
            assert_eq!(self.shape[i], 1, "Can only broadcast dims of size 1");
            out.shape[i] = target_shape[i];
            out.strides[i] = 0; // Stride 0 = zero-copy broadcast!
        }
        out.total_elems = target_shape.iter().product();
        out
    }

    fn physical_index(&self, mut linear: usize) -> usize {
        let ndim = self.ndim as usize;
        let mut coords = [0usize; 4];
        for d in (0..ndim).rev() {
            let dim = self.shape[d] as usize;
            coords[d] = linear % dim;
            linear /= dim;
        }
        let mut phys = self.offset as usize;
        for d in 0..ndim {
            phys += coords[d] * (self.strides[d] as usize);
        }
        phys
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BinaryParams {
    a: TensorDesc,
    b: TensorDesc,
    out: TensorDesc,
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
            label: Some("Lesson 14 Strided Tensor Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await
        .expect("Failed to create logical device");

    // Underlying buffer A has shape [128, 64]
    let a_raw: Vec<f32> = (0..128 * 64).map(|i| (i as f32) * 0.01).collect();
    // Transpose -> [64, 128], then slice rows [16..48] -> [32, 128] (ZERO copies!)
    let a_base = TensorDesc::contiguous(&[128, 64]);
    let a_view = a_base.transpose_2d().slice_dim0(16, 32);

    // Underlying bias B has shape [1, 128], broadcasted to [32, 128] (stride [0, 1])
    let b_raw: Vec<f32> = (0..128).map(|i| (i as f32) * 0.5).collect();
    let b_view = TensorDesc::contiguous(&[1, 128]).broadcast_to(&[32, 128]);

    let out_desc = TensorDesc::contiguous(&[32, 128]);
    let out_elems = out_desc.total_elems as usize;

    // CPU strided reference
    let cpu_start = Instant::now();
    let mut cpu_out = vec![0.0_f32; out_elems];
    for idx in 0..out_elems {
        cpu_out[out_desc.physical_index(idx)] =
            a_raw[a_view.physical_index(idx)] + b_raw[b_view.physical_index(idx)];
    }
    let cpu_time = cpu_start.elapsed();

    let params = BinaryParams {
        a: a_view,
        b: b_view,
        out: out_desc,
    };

    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let a_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("A"),
        contents: bytemuck::cast_slice(&a_raw),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("B"),
        contents: bytemuck::cast_slice(&b_raw),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Out"),
        size: (out_elems * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Staging"),
        size: out_buf.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Strided Layout"),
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
        label: Some("Strided BG"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
        ],
    });

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Pipe Layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Strided Add"),
        layout: Some(&pipe_layout),
        module: &shader,
        entry_point: Some("strided_add"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let gpu_start = Instant::now();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((out_elems as u32).div_ceil(256), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_buf.size());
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

    let view = slice.get_mapped_range().unwrap();
    let gpu_out: &[f32] = bytemuck::cast_slice(&view);
    let max_err = gpu_out
        .iter()
        .zip(cpu_out.iter())
        .map(|(&g, &c)| (g - c).abs())
        .fold(0.0_f32, f32::max);

    println!("Zero-copy Strided Tensor Ops (A^T[16..48, :] + broadcast(B)):");
    println!("  A view  : shape={:?}, strides={:?}, offset={}", &a_view.shape[..2], &a_view.strides[..2], a_view.offset);
    println!("  B view  : shape={:?}, strides={:?}, offset={}", &b_view.shape[..2], &b_view.strides[..2], b_view.offset);
    println!("  CPU time: {:.3} ms", cpu_time.as_secs_f64() * 1e3);
    println!("  GPU time: {:.3} ms", gpu_time.as_secs_f64() * 1e3);
    println!("  Max err : {max_err:.6e}");

    drop(view);
    staging_buf.unmap();
}

fn main() {
    env_logger::init();
    pollster::block_on(run());
}
