struct SceneUniform {
    camera_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
}

struct ObjectData {
    model: mat4x4<f32>,
    color: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> scene: SceneUniform;

@group(0) @binding(1)
var<storage, read> objects: array<ObjectData>;

@group(1) @binding(0)
var shadow_map: texture_depth_2d;

@group(1) @binding(1)
var shadow_sampler: sampler_comparison;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
}

// --- Pass 1: Depth-only shadow map pass ---

@vertex
fn vs_shadow(
    model: VertexInput,
    @builtin(instance_index) instance_idx: u32,
) -> @builtin(position) vec4<f32> {
    let obj = objects[instance_idx];
    return scene.light_view_proj * obj.model * vec4<f32>(model.position, 1.0);
}

// --- Pass 2: Main lit scene pass ---

struct SceneOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) shadow_pos: vec4<f32>,
    @location(2) color: vec3<f32>,
}

@vertex
fn vs_scene(
    model: VertexInput,
    @builtin(instance_index) instance_idx: u32,
) -> SceneOutput {
    let obj = objects[instance_idx];
    let world_pos = obj.model * vec4<f32>(model.position, 1.0);
    let normal_mat = mat3x3<f32>(obj.model[0].xyz, obj.model[1].xyz, obj.model[2].xyz);

    var out: SceneOutput;
    out.clip_position = scene.camera_view_proj * world_pos;
    out.world_normal = normalize(normal_mat * model.normal);
    out.shadow_pos = scene.light_view_proj * world_pos;
    out.color = obj.color.rgb;
    return out;
}

@fragment
fn fs_scene(in: SceneOutput) -> @location(0) vec4<f32> {
    let proj = in.shadow_pos.xyz / in.shadow_pos.w;
    // Flip Y from NDC [-1, 1] to texture UV [0, 1]
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;

    let in_bounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && depth <= 1.0;

    // 3x3 PCF soft shadow sampling (called in uniform control flow!)
    let texel = 1.0 / 1024.0;
    var pcf = 0.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let sample_uv = clamp(uv + vec2<f32>(f32(x), f32(y)) * texel, vec2<f32>(0.0), vec2<f32>(1.0));
            pcf = pcf + textureSampleCompare(shadow_map, shadow_sampler, sample_uv, depth);
        }
    }
    let shadow = select(1.0, pcf / 9.0, in_bounds);

    let n = normalize(in.world_normal);
    let l = normalize(-scene.light_dir.xyz);
    let diff = max(dot(n, l), 0.0);

    let lit = in.color * (0.20 + shadow * diff * 0.85);
    return vec4<f32>(lit, 1.0);
}
