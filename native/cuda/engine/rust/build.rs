// Links the Rust crate against the Bozkurt CUDA static library produced by
// ../build.ps1 (or a directory supplied via BOZKURT_CUDA_LIB_DIR).
//
// No cudarc / bindgen: the ABI is declared by hand in src/lib.rs.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=BOZKURT_CUDA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let lib_dir = env::var("BOZKURT_CUDA_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest.join("..").join("build"));

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=bozkurt_cuda");

    // cudart is needed by any binary that finally links this crate.
    if let Ok(cuda) = env::var("CUDA_PATH").or_else(|_| env::var("CUDA_HOME")) {
        let cuda = PathBuf::from(cuda);
        let lib = if cfg!(windows) {
            cuda.join("lib").join("x64")
        } else {
            cuda.join("lib64")
        };
        println!("cargo:rustc-link-search=native={}", lib.display());
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
}
