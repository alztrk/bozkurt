//! Minimal hand-written FFI for the Bozkurt CUDA engine.
//!
//! The C ABI lives in `../../include/bozkurt_cuda.h`. This crate does not use
//! cudarc or bindgen: it only declares the functions and offers thin safe
//! wrappers for the workspace handle.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void, CStr};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BkDtype {
    Fp32 = 0,
    Fp16 = 1,
    Bf16 = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BkStatus {
    Ok = 0,
    InvalidArg = 1,
    UnsupportedDtype = 2,
    UnsupportedArch = 3,
    CudaError = 4,
    NoMemory = 5,
    NotInitialized = 6,
}

impl BkStatus {
    pub fn is_ok(self) -> bool {
        self == BkStatus::Ok
    }

    pub fn message(self) -> &'static str {
        unsafe {
            let ptr = bozkurt_status_string(self);
            if ptr.is_null() {
                "unknown status"
            } else {
                CStr::from_ptr(ptr).to_str().unwrap_or("invalid status string")
            }
        }
    }
}

/// Matches `bozkurt_ctx`. `stream` is a `cudaStream_t` (opaque pointer).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BkCtx {
    pub stream: *mut c_void,
    pub workspace: *mut c_void,
    pub workspace_size: usize,
}

impl Default for BkCtx {
    fn default() -> Self {
        Self {
            stream: std::ptr::null_mut(),
            workspace: std::ptr::null_mut(),
            workspace_size: 0,
        }
    }
}

/// Matches `bozkurt_workspace`. Prefer the `BkWorkspace` methods.
#[repr(C)]
#[derive(Debug)]
pub struct BkWorkspace {
    pub ptr: *mut c_void,
    pub capacity: usize,
    pub stream: *mut c_void,
    pub device: c_int,
    pub reserved: c_int,
}

impl BkWorkspace {
    /// Creates a workspace handle for `device`, associated with `stream`.
    pub fn new(device: i32, stream: *mut c_void) -> Result<Self, BkStatus> {
        let mut ws = Self {
            ptr: std::ptr::null_mut(),
            capacity: 0,
            stream,
            device,
            reserved: 0,
        };
        let status = unsafe { bozkurt_workspace_init(&mut ws, device, stream) };
        if status.is_ok() {
            Ok(ws)
        } else {
            Err(status)
        }
    }

    /// Switches the stream without reallocating.
    pub fn set_stream(&mut self, stream: *mut c_void) -> Result<(), BkStatus> {
        let status = unsafe { bozkurt_workspace_set_stream(self, stream) };
        if status.is_ok() {
            Ok(())
        } else {
            Err(status)
        }
    }

    /// Returns a buffer of at least `bytes` (grows the single allocation only
    /// when needed).
    pub fn reserve(&mut self, bytes: usize) -> Result<*mut c_void, BkStatus> {
        let mut ptr = std::ptr::null_mut();
        let status = unsafe { bozkurt_workspace_reserve(self, bytes, &mut ptr) };
        if status.is_ok() {
            Ok(ptr)
        } else {
            Err(status)
        }
    }
}

impl Drop for BkWorkspace {
    fn drop(&mut self) {
        unsafe { bozkurt_workspace_free(self) }
    }
}

/// Result of `bozkurt_check_device`.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub status: BkStatus,
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub driver_version: i32,
    pub runtime_version: i32,
}

extern "C" {
    pub fn bozkurt_status_string(status: BkStatus) -> *const c_char;
    pub fn bozkurt_dtype_name(dtype: BkDtype) -> *const c_char;
    pub fn bozkurt_dtype_size(dtype: BkDtype) -> usize;
    pub fn bozkurt_compiled_archs() -> *const c_char;
    pub fn bozkurt_last_cuda_error(buf: *mut c_char, buf_size: usize) -> BkStatus;

    pub fn bozkurt_check_device(
        device_index: c_int,
        out_major: *mut c_int,
        out_minor: *mut c_int,
        out_name: *mut c_char,
        name_buf_size: usize,
        out_driver_version: *mut c_int,
        out_runtime_version: *mut c_int,
    ) -> BkStatus;

    pub fn bozkurt_workspace_init(
        ws: *mut BkWorkspace,
        device: c_int,
        stream: *mut c_void,
    ) -> BkStatus;
    pub fn bozkurt_workspace_set_stream(
        ws: *mut BkWorkspace,
        stream: *mut c_void,
    ) -> BkStatus;
    pub fn bozkurt_workspace_reserve(
        ws: *mut BkWorkspace,
        bytes: usize,
        out_ptr: *mut *mut c_void,
    ) -> BkStatus;
    pub fn bozkurt_workspace_reset(ws: *mut BkWorkspace);
    pub fn bozkurt_workspace_free(ws: *mut BkWorkspace);

    #[link_name = "bozkurt_swiglu_forward"]
    fn swiglu_forward_raw(
        ctx: *const BkCtx,
        gate: *const c_void,
        up: *const c_void,
        out: *mut c_void,
        rows: i64,
        n: i64,
        dtype: BkDtype,
    ) -> BkStatus;

    #[link_name = "bozkurt_swiglu_backward"]
    fn swiglu_backward_raw(
        ctx: *const BkCtx,
        dout: *const c_void,
        gate: *const c_void,
        up: *const c_void,
        dgate: *mut c_void,
        dup: *mut c_void,
        rows: i64,
        n: i64,
        dtype: BkDtype,
    ) -> BkStatus;

    pub fn bozkurt_wkv7_state_bytes(batch: i64, heads: i64, head_size: i64) -> usize;
    pub fn bozkurt_wkv7_checkpoint_bytes(
        batch: i64,
        seq_len: i64,
        heads: i64,
        head_size: i64,
        chunk_len: i64,
    ) -> usize;
    pub fn bozkurt_wkv7_workspace_bytes(
        batch: i64,
        seq_len: i64,
        heads: i64,
        head_size: i64,
        chunk_len: i64,
    ) -> usize;
    pub fn bozkurt_wkv7_check_dims(
        batch: i64,
        seq_len: i64,
        heads: i64,
        head_size: i64,
        chunk_len: i64,
        dtype: BkDtype,
    ) -> BkStatus;

    #[link_name = "bozkurt_wkv7_forward"]
    #[allow(clippy::too_many_arguments)]
    fn wkv7_forward_raw(
        ctx: *const BkCtx,
        r: *const c_void,
        w: *const c_void,
        k: *const c_void,
        v: *const c_void,
        a: *const c_void,
        b: *const c_void,
        y: *mut c_void,
        sa: *mut c_void,
        s_ckpt: *mut c_void,
        batch: i64,
        seq_len: i64,
        heads: i64,
        head_size: i64,
        chunk_len: i64,
        dtype: BkDtype,
    ) -> BkStatus;

    #[link_name = "bozkurt_wkv7_backward"]
    #[allow(clippy::too_many_arguments)]
    fn wkv7_backward_raw(
        ctx: *const BkCtx,
        r: *const c_void,
        w: *const c_void,
        k: *const c_void,
        v: *const c_void,
        a: *const c_void,
        b: *const c_void,
        dy: *const c_void,
        sa: *const c_void,
        s_ckpt: *const c_void,
        dr: *mut c_void,
        dw: *mut c_void,
        dk: *mut c_void,
        dv: *mut c_void,
        da: *mut c_void,
        db: *mut c_void,
        batch: i64,
        seq_len: i64,
        heads: i64,
        head_size: i64,
        chunk_len: i64,
        dtype: BkDtype,
    ) -> BkStatus;

    #[link_name = "bozkurt_wkv7_forward_state"]
    #[allow(clippy::too_many_arguments)]
    fn wkv7_forward_state_raw(
        ctx: *const BkCtx,
        r: *const c_void,
        w: *const c_void,
        k: *const c_void,
        v: *const c_void,
        a: *const c_void,
        b: *const c_void,
        y: *mut c_void,
        s_in: *const f32,
        s_out: *mut f32,
        sa: *mut c_void,
        s_ckpt: *mut c_void,
        batch: i64,
        seq_len: i64,
        heads: i64,
        head_size: i64,
        chunk_len: i64,
        dtype: BkDtype,
    ) -> BkStatus;

    #[link_name = "bozkurt_wkv7_backward_state"]
    #[allow(clippy::too_many_arguments)]
    fn wkv7_backward_state_raw(
        ctx: *const BkCtx,
        r: *const c_void,
        w: *const c_void,
        k: *const c_void,
        v: *const c_void,
        a: *const c_void,
        b: *const c_void,
        dy: *const c_void,
        sa: *const c_void,
        s_ckpt: *const c_void,
        ds_out: *const f32,
        ds_in: *mut f32,
        dr: *mut c_void,
        dw: *mut c_void,
        dk: *mut c_void,
        dv: *mut c_void,
        da: *mut c_void,
        db: *mut c_void,
        batch: i64,
        seq_len: i64,
        heads: i64,
        head_size: i64,
        chunk_len: i64,
        dtype: BkDtype,
    ) -> BkStatus;
}

/// Raw-pointer forward launch (the caller owns the buffers).
pub unsafe fn swiglu_forward(
    ctx: &BkCtx,
    gate: *const c_void,
    up: *const c_void,
    out: *mut c_void,
    rows: i64,
    n: i64,
    dtype: BkDtype,
) -> BkStatus {
    swiglu_forward_raw(ctx, gate, up, out, rows, n, dtype)
}

/// Raw-pointer backward launch (the caller owns the buffers).
pub unsafe fn swiglu_backward(
    ctx: &BkCtx,
    dout: *const c_void,
    gate: *const c_void,
    up: *const c_void,
    dgate: *mut c_void,
    dup: *mut c_void,
    rows: i64,
    n: i64,
    dtype: BkDtype,
) -> BkStatus {
    swiglu_backward_raw(ctx, dout, gate, up, dgate, dup, rows, n, dtype)
}

/// Convenience fp32 wrapper: `out = silu(gate) * up` over a `[rows, n]` view.
pub fn swiglu_forward_f32(
    ctx: &BkCtx,
    gate: &[f32],
    up: &[f32],
    out: &mut [f32],
    rows: i64,
    n: i64,
) -> BkStatus {
    if gate.len() != up.len() || gate.len() != out.len() {
        return BkStatus::InvalidArg;
    }
    unsafe {
        swiglu_forward(
            ctx,
            gate.as_ptr().cast(),
            up.as_ptr().cast(),
            out.as_mut_ptr().cast(),
            rows,
            n,
            BkDtype::Fp32,
        )
    }
}

// ---------------------------------------------------------------------------
// WKV-7 (RWKV-7 time-mix)
// ---------------------------------------------------------------------------
// Buffer layouts follow bozkurt_cuda.h: r..b, y, dy and the gradients are
// contiguous [B,T,H,N]; sa is [B,T,H,N] fp32; s_ckpt is [B,H,T/chunk,N,N]
// fp32; state buffers are [B,H,N,N] fp32, row-major S.

/// fp32 bytes of one `[B,H,N,N]` state (0 when the shape is invalid).
pub fn wkv7_state_bytes(batch: i64, heads: i64, head_size: i64) -> usize {
    unsafe { bozkurt_wkv7_state_bytes(batch, heads, head_size) }
}

/// fp32 bytes of `s_ckpt` `[B,H,T/chunk,N,N]` (0 when `T % chunk != 0`).
pub fn wkv7_checkpoint_bytes(
    batch: i64,
    seq_len: i64,
    heads: i64,
    head_size: i64,
    chunk_len: i64,
) -> usize {
    unsafe { bozkurt_wkv7_checkpoint_bytes(batch, seq_len, heads, head_size, chunk_len) }
}

/// Scratch bytes the kernels need beyond the caller's activations (0 in v1).
pub fn wkv7_workspace_bytes(
    batch: i64,
    seq_len: i64,
    heads: i64,
    head_size: i64,
    chunk_len: i64,
) -> usize {
    unsafe { bozkurt_wkv7_workspace_bytes(batch, seq_len, heads, head_size, chunk_len) }
}

/// Host-only shape/dtype validation; never touches the GPU.
pub fn wkv7_check_dims(
    batch: i64,
    seq_len: i64,
    heads: i64,
    head_size: i64,
    chunk_len: i64,
    dtype: BkDtype,
) -> BkStatus {
    unsafe {
        bozkurt_wkv7_check_dims(batch, seq_len, heads, head_size, chunk_len, dtype)
    }
}

/// Raw-pointer WKV-7 forward launch (the caller owns every buffer).
#[allow(clippy::too_many_arguments)]
pub unsafe fn wkv7_forward(
    ctx: &BkCtx,
    r: *const c_void,
    w: *const c_void,
    k: *const c_void,
    v: *const c_void,
    a: *const c_void,
    b: *const c_void,
    y: *mut c_void,
    sa: *mut c_void,
    s_ckpt: *mut c_void,
    batch: i64,
    seq_len: i64,
    heads: i64,
    head_size: i64,
    chunk_len: i64,
    dtype: BkDtype,
) -> BkStatus {
    wkv7_forward_raw(
        ctx, r, w, k, v, a, b, y, sa, s_ckpt, batch, seq_len, heads, head_size,
        chunk_len, dtype,
    )
}

/// Raw-pointer WKV-7 backward launch.
#[allow(clippy::too_many_arguments)]
pub unsafe fn wkv7_backward(
    ctx: &BkCtx,
    r: *const c_void,
    w: *const c_void,
    k: *const c_void,
    v: *const c_void,
    a: *const c_void,
    b: *const c_void,
    dy: *const c_void,
    sa: *const c_void,
    s_ckpt: *const c_void,
    dr: *mut c_void,
    dw: *mut c_void,
    dk: *mut c_void,
    dv: *mut c_void,
    da: *mut c_void,
    db: *mut c_void,
    batch: i64,
    seq_len: i64,
    heads: i64,
    head_size: i64,
    chunk_len: i64,
    dtype: BkDtype,
) -> BkStatus {
    wkv7_backward_raw(
        ctx, r, w, k, v, a, b, dy, sa, s_ckpt, dr, dw, dk, dv, da, db, batch,
        seq_len, heads, head_size, chunk_len, dtype,
    )
}

/// Raw-pointer WKV-7 forward with state carry (`s_in`/`s_out` may be null).
#[allow(clippy::too_many_arguments)]
pub unsafe fn wkv7_forward_state(
    ctx: &BkCtx,
    r: *const c_void,
    w: *const c_void,
    k: *const c_void,
    v: *const c_void,
    a: *const c_void,
    b: *const c_void,
    y: *mut c_void,
    s_in: *const f32,
    s_out: *mut f32,
    sa: *mut c_void,
    s_ckpt: *mut c_void,
    batch: i64,
    seq_len: i64,
    heads: i64,
    head_size: i64,
    chunk_len: i64,
    dtype: BkDtype,
) -> BkStatus {
    wkv7_forward_state_raw(
        ctx, r, w, k, v, a, b, y, s_in, s_out, sa, s_ckpt, batch, seq_len,
        heads, head_size, chunk_len, dtype,
    )
}

/// Raw-pointer WKV-7 backward with state gradients (`ds_out`/`ds_in` may be null).
#[allow(clippy::too_many_arguments)]
pub unsafe fn wkv7_backward_state(
    ctx: &BkCtx,
    r: *const c_void,
    w: *const c_void,
    k: *const c_void,
    v: *const c_void,
    a: *const c_void,
    b: *const c_void,
    dy: *const c_void,
    sa: *const c_void,
    s_ckpt: *const c_void,
    ds_out: *const f32,
    ds_in: *mut f32,
    dr: *mut c_void,
    dw: *mut c_void,
    dk: *mut c_void,
    dv: *mut c_void,
    da: *mut c_void,
    db: *mut c_void,
    batch: i64,
    seq_len: i64,
    heads: i64,
    head_size: i64,
    chunk_len: i64,
    dtype: BkDtype,
) -> BkStatus {
    wkv7_backward_state_raw(
        ctx, r, w, k, v, a, b, dy, sa, s_ckpt, ds_out, ds_in, dr, dw, dk, dv,
        da, db, batch, seq_len, heads, head_size, chunk_len, dtype,
    )
}

/// Queries the SM version of `device_index` (0 based).
pub fn check_device(device_index: i32) -> DeviceInfo {
    let mut major = -1;
    let mut minor = -1;
    let mut driver = -1;
    let mut runtime = -1;
    let mut name = [0 as c_char; 256];

    let status = unsafe {
        bozkurt_check_device(
            device_index,
            &mut major,
            &mut minor,
            name.as_mut_ptr(),
            name.len(),
            &mut driver,
            &mut runtime,
        )
    };

    DeviceInfo {
        status,
        name: unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned(),
        sm_major: major,
        sm_minor: minor,
        driver_version: driver,
        runtime_version: runtime,
    }
}

/// SM versions embedded in the CUDA build, e.g. `"80,86,89,90 (+PTX 90)"`.
pub fn compiled_archs() -> &'static str {
    unsafe {
        let ptr = bozkurt_compiled_archs();
        if ptr.is_null() {
            ""
        } else {
            CStr::from_ptr(ptr).to_str().unwrap_or("")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Compiles and links the C ABI; these calls are safe without a GPU.
    #[test]
    fn ffi_links_and_returns_static_strings() {
        assert_eq!(BkStatus::Ok.message(), "ok");
        assert_eq!(BkStatus::UnsupportedArch.message(), "unsupported SM architecture (need SM80+)");
        assert!(compiled_archs().starts_with("80,86,89,90"));
    }

    // Host-only WKV-7 helpers: no GPU context is created.
    #[test]
    fn wkv7_size_helpers_and_validation() {
        assert_eq!(wkv7_state_bytes(2, 3, 64), 2 * 3 * 64 * 64 * 4);
        assert_eq!(wkv7_state_bytes(0, 3, 64), 0);
        assert_eq!(wkv7_checkpoint_bytes(2, 32, 3, 64, 16), 2 * 3 * 2 * 64 * 64 * 4);
        assert_eq!(wkv7_checkpoint_bytes(2, 33, 3, 64, 16), 0);
        assert_eq!(wkv7_workspace_bytes(2, 32, 3, 64, 16), 0);
        assert_eq!(wkv7_check_dims(2, 32, 3, 64, 16, BkDtype::Fp32), BkStatus::Ok);
        assert_eq!(wkv7_check_dims(2, 32, 3, 32, 16, BkDtype::Fp32), BkStatus::InvalidArg);
    }
}
