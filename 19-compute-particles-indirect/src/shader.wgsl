struct SimUniform {
    dt: f32,
    time: f32,
    aspect: f32,
    paused: u32,
}

struct Particle {
    pos: vec4<f32>,   // xy = NDC position, z = radius, w = speed/energy
    vel: vec4<f32>,   // xy = velocity, z = phase, w = active (1.0 or 0.0)
    color: vec4<f32>, // rgba
}

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> sim: SimUniform;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> active_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> indirect: DrawIndirectArgs;

@compute @workgroup_size(1)
fn reset_indirect() {
    indirect.vertex_count = 6u;
    atomicStore(&indirect.instance_count, 0u);
    indirect.first_vertex = 0u;
    indirect.first_instance = 0u;
}

@compute @workgroup_size(256)
fn step_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= arrayLength(&particles) {
        return;
    }

    var p = particles[idx];

    if sim.paused == 0u {
        // Two orbiting attractors creating a swirling galaxy / boids field
        let a1 = vec2<f32>(0.42 * cos(sim.time * 0.7), 0.35 * sin(sim.time * 1.1));
        let a2 = -a1;

        let d1 = a1 - p.pos.xy;
        let d2 = a2 - p.pos.xy;
        let r1 = max(dot(d1, d1), 0.02);
        let r2 = max(dot(d2, d2), 0.02);

        // Tangential swirl + gentle central attraction
        let tang = vec2<f32>(-p.pos.y, p.pos.x) * 0.65;
        let force = normalize(d1) * (0.28 / r1) * 0.04 + normalize(d2) * (0.28 / r2) * 0.04 + tang * 0.45 - p.pos.xy * 0.35;

        p.vel = vec4<f32>((p.vel.xy + force * sim.dt) * 0.992, p.vel.z, p.vel.w);
        var next_pos = p.pos.xy + p.vel.xy * sim.dt;

        if abs(next_pos.x) > 0.98 {
            next_pos.x = clamp(next_pos.x, -0.98, 0.98);
            p.vel.x = -p.vel.x * 0.8;
        }
        if abs(next_pos.y) > 0.98 {
            next_pos.y = clamp(next_pos.y, -0.98, 0.98);
            p.vel.y = -p.vel.y * 0.8;
        }

        let speed = clamp(length(p.vel.xy) * 0.8, 0.0, 1.0);
        p.pos = vec4<f32>(next_pos, p.pos.z, speed);
        p.color = mix(
            vec4<f32>(0.15, 0.55, 1.0, 0.85),
            vec4<f32>(1.0, 0.40, 0.65, 0.95),
            speed,
        );
        particles[idx] = p;
    }

    // GPU-side compaction into indirect draw list
    if p.vel.w > 0.5 {
        let slot = atomicAdd(&indirect.instance_count, 1u);
        active_indices[slot] = idx;
    }
}

// --- Render Stage (reads compacted active_indices via draw_indirect) ---

@group(0) @binding(0) var<uniform> r_sim: SimUniform;
@group(0) @binding(1) var<storage, read> r_particles: array<Particle>;
@group(0) @binding(2) var<storage, read> r_active_indices: array<u32>;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) color: vec4<f32>,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VertexOutput {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
    );

    let particle_idx = r_active_indices[iid];
    let p = r_particles[particle_idx];
    let corner = quad[vid];
    let size = p.pos.z;
    let offset = vec2<f32>(corner.x / r_sim.aspect, corner.y) * size;

    var out: VertexOutput;
    out.clip_position = vec4<f32>(p.pos.xy + offset, 0.0, 1.0);
    out.local_uv = corner;
    out.color = p.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let dist = length(in.local_uv);
    if dist > 1.0 {
        discard;
    }
    let alpha = smoothstep(1.0, 0.15, dist) * in.color.a;
    return vec4<f32>(in.color.rgb, alpha);
}
