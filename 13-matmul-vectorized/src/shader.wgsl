struct Dims {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

@group(0) @binding(0)
var<uniform> dims: Dims;

@group(0) @binding(1)
var<storage, read> a: array<f32>;

@group(0) @binding(2)
var<storage, read> b: array<f32>;

@group(0) @binding(3)
var<storage, read_write> c: array<f32>;

const TILE: u32 = 16u;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn matmul_naive(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let row = global_id.y;
    let col = global_id.x;
    if row >= dims.m || col >= dims.n {
        return;
    }

    var acc = 0.0;
    for (var i = 0u; i < dims.k; i = i + 1u) {
        acc = acc + a[row * dims.k + i] * b[i * dims.n + col];
    }
    c[row * dims.n + col] = acc;
}

@compute @workgroup_size(16, 16, 1)
fn matmul_tiled(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let row = global_id.y;
    let col = global_id.x;
    let lr = local_id.y;
    let lc = local_id.x;
    let local_idx = lr * TILE + lc;

    var acc = 0.0;
    let num_tiles = (dims.k + TILE - 1u) / TILE;

    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * TILE + lc;
        tile_a[local_idx] = select(0.0, a[row * dims.k + a_col], row < dims.m && a_col < dims.k);

        let b_row = t * TILE + lr;
        tile_b[local_idx] = select(0.0, b[b_row * dims.n + col], b_row < dims.k && col < dims.n);

        workgroupBarrier();

        for (var i = 0u; i < TILE; i = i + 1u) {
            acc = acc + tile_a[lr * TILE + i] * tile_b[i * TILE + lc];
        }

        workgroupBarrier();
    }

    if row < dims.m && col < dims.n {
        c[row * dims.n + col] = acc;
    }
}

// 2D Register-Blocked + vec4 MatMul:
// Workgroup (16, 16, 1) = 256 threads compute a 64x64 output tile (4x4 sub-tile per thread).
var<workgroup> smem_a: array<f32, 1024>;       // 64 rows x 16 cols
var<workgroup> smem_b: array<vec4<f32>, 256>;  // 16 rows x 16 vec4 cols (= 64 floats wide)

@compute @workgroup_size(16, 16, 1)
fn matmul_register_vec4(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let tile_row = group_id.y * 64u;
    let tile_col = group_id.x * 64u;
    let tid = local_id.y * 16u + local_id.x;

    let sub_r = local_id.y * 4u;
    let sub_c = local_id.x * 4u;

    var acc: array<vec4<f32>, 4>;
    acc[0] = vec4<f32>(0.0);
    acc[1] = vec4<f32>(0.0);
    acc[2] = vec4<f32>(0.0);
    acc[3] = vec4<f32>(0.0);

    let num_tiles = (dims.k + 15u) / 16u;

    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * 16u;

        // 256 threads load 64x16 = 1024 elements of A (4 loads per thread)
        for (var l = 0u; l < 4u; l = l + 1u) {
            let idx = tid + l * 256u;
            let ar = idx / 16u;
            let ac = idx % 16u;
            let gr = tile_row + ar;
            let gc = k_base + ac;
            smem_a[idx] = select(0.0, a[gr * dims.k + gc], gr < dims.m && gc < dims.k);
        }

        // 256 threads load 16x64 = 256 vec4s of B (1 vec4 per thread)
        let br = tid / 16u;
        let bc4 = tid % 16u;
        let gr_b = k_base + br;
        let gc_b = tile_col + bc4 * 4u;
        if gr_b < dims.k && gc_b + 3u < dims.n {
            let base = gr_b * dims.n + gc_b;
            smem_b[tid] = vec4<f32>(b[base], b[base + 1u], b[base + 2u], b[base + 3u]);
        } else if gr_b < dims.k {
            smem_b[tid] = vec4<f32>(
                select(0.0, b[gr_b * dims.n + gc_b], gc_b < dims.n),
                select(0.0, b[gr_b * dims.n + gc_b + 1u], gc_b + 1u < dims.n),
                select(0.0, b[gr_b * dims.n + gc_b + 2u], gc_b + 2u < dims.n),
                select(0.0, b[gr_b * dims.n + gc_b + 3u], gc_b + 3u < dims.n),
            );
        } else {
            smem_b[tid] = vec4<f32>(0.0);
        }

        workgroupBarrier();

        for (var k = 0u; k < 16u; k = k + 1u) {
            let b_vec = smem_b[k * 16u + local_id.x];
            let a0 = smem_a[(sub_r + 0u) * 16u + k];
            let a1 = smem_a[(sub_r + 1u) * 16u + k];
            let a2 = smem_a[(sub_r + 2u) * 16u + k];
            let a3 = smem_a[(sub_r + 3u) * 16u + k];
            acc[0] = acc[0] + vec4<f32>(a0) * b_vec;
            acc[1] = acc[1] + vec4<f32>(a1) * b_vec;
            acc[2] = acc[2] + vec4<f32>(a2) * b_vec;
            acc[3] = acc[3] + vec4<f32>(a3) * b_vec;
        }

        workgroupBarrier();
    }

    for (var r = 0u; r < 4u; r = r + 1u) {
        let out_r = tile_row + sub_r + r;
        let out_c = tile_col + sub_c;
        if out_r < dims.m {
            if out_c + 3u < dims.n {
                let base = out_r * dims.n + out_c;
                c[base] = acc[r].x;
                c[base + 1u] = acc[r].y;
                c[base + 2u] = acc[r].z;
                c[base + 3u] = acc[r].w;
            } else {
                if out_c < dims.n { c[out_r * dims.n + out_c] = acc[r].x; }
                if out_c + 1u < dims.n { c[out_r * dims.n + out_c + 1u] = acc[r].y; }
                if out_c + 2u < dims.n { c[out_r * dims.n + out_c + 2u] = acc[r].z; }
            }
        }
    }
}
