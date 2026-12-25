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

var<workgroup> tile_a: array<f32, 256>; // 16 * 16
var<workgroup> tile_b: array<f32, 256>; // 16 * 16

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
        if row < dims.m && a_col < dims.k {
            tile_a[local_idx] = a[row * dims.k + a_col];
        } else {
            tile_a[local_idx] = 0.0;
        }

        let b_row = t * TILE + lr;
        if b_row < dims.k && col < dims.n {
            tile_b[local_idx] = b[b_row * dims.n + col];
        } else {
            tile_b[local_idx] = 0.0;
        }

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
