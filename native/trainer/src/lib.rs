//! Bozkurt native egitim motoru temeli.
//!
//! Bu crate GPU calistirmaz: mevcut ortak CUDA Engine ve Rust FFI altyapisi
//! uzerine kurulacak native egitim dongusunun CPU'da dogrulanabilir
//! parcaciklarini toplar.
//!
//! - [`batcher`]: V7 BTID shard'larindan deterministik sequence packing
//!   (segment sinirlari ve kayip maskesi dahil, resume edilebilir imlec).
//! - [`plan`]: statik yurutme plani (katman listesi, tensor sekilleri, bellek
//!   muhasebesi) - saf veri yapisi.
//! - [`workspace`]: omur tabanli, 256B hizali yeniden kullanilabilir
//!   aktivasyon workspace allocator'u.
//! - [`checkpoint`]: safetensors yaz/oku + metadata (adim, seed, scheduler,
//!   veri konumu) - deterministik resume icin.
//! - [`optimizer`]: CPU dilimleri uzerinde fused AdamW (PyTorch ile ayni
//!   formul); GPU'da ayni algoritma kosacak.
//!
//! Ayrinti ve bu turda GPU gerektiren isler: `docs/native-trainer.md`.

pub mod batcher;
pub mod checkpoint;
pub mod optimizer;
pub mod plan;
pub mod workspace;

#[cfg(test)]
mod test_support;

pub use checkpoint::{Checkpoint, DType, Tensor, TensorData};
pub use optimizer::{adamw_step, AdamWConfig, AdamWState};
pub use workspace::{align_up, Request, Workspace, WorkspaceLayout, DEFAULT_ALIGNMENT};
