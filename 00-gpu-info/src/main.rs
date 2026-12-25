async fn run() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    println!("=== Enumerating All Available GPU Adapters ===");
    let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;

    if adapters.is_empty() {
        println!("No GPU adapters found!");
        return;
    }

    for (index, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();
        let limits = adapter.limits();
        let features = adapter.features();

        println!("\n[Adapter #{index}]");
        println!("  Name        : {}", info.name);
        println!("  Backend     : {:?}", info.backend);
        println!("  Device Type : {:?}", info.device_type);
        println!("  Vendor ID   : 0x{:04x}", info.vendor);
        println!("  Device ID   : 0x{:04x}", info.device);
        println!("  Driver      : {} ({})", info.driver, info.driver_info);
        println!("  Max 2D Tex  : {}x{}", limits.max_texture_dimension_2d, limits.max_texture_dimension_2d);
        println!("  Max Uniform : {} bytes", limits.max_uniform_buffer_binding_size);
        println!("  Max Compute : {:?} invocations/workgroup", limits.max_compute_invocations_per_workgroup);
        println!("  Features    : {:?}", features);
    }

    println!("\n=== Default High-Performance Adapter & Device ===");
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })
        .await
        .expect("Failed to find a suitable GPU adapter");

    let selected = adapter.get_info();
    println!("Selected: {} ({:?}, {:?})", selected.name, selected.backend, selected.device_type);

    let (device, _queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("Lesson 00 Device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await
        .expect("Failed to create logical device");

    println!("Logical device created successfully: {:?}", device.limits().max_bind_groups);
}

fn main() {
    env_logger::init();
    pollster::block_on(run());
}
