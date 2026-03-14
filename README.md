# tensorrt-infer

Safe Rust wrappers for NVIDIA TensorRT inference.

This crate provides RAII types for loading serialized TensorRT engines and running GPU inference. All GPU resources (engine, context, device buffers, streams) are automatically freed on drop in the correct order.

Built on top of [tensorrt-infer-sys](https://crates.io/crates/tensorrt-infer-sys), which handles TensorRT version differences at compile time (TRT 6-8 and 10+).

## Usage

Add to your `Cargo.toml`:

```toml
[dependencies]
tensorrt-infer = "0.1"
```

Build an engine file from ONNX (outside of Rust):

```bash
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
```

Load and run inference:

```rust,no_run
use tensorrt_infer::{TrtEngine, CudaBuffer, CudaStream};

// Load engine
let engine = TrtEngine::from_file("model.engine").unwrap();
let bindings = engine.bindings();

// Allocate GPU buffers
let gpu_bufs: Vec<CudaBuffer> = bindings.iter()
    .map(|b| CudaBuffer::new(b.byte_size).unwrap())
    .collect();

// Create context and stream
let context = engine.create_context().unwrap();
let stream = CudaStream::new().unwrap();

// Upload input, run inference, download output
let input = vec![0u8; bindings[0].byte_size];
gpu_bufs[0].copy_from_host(&input, &stream).unwrap();

let mut ptrs: Vec<*mut std::os::raw::c_void> =
    gpu_bufs.iter().map(|b| b.as_ptr()).collect();
context.enqueue(&mut ptrs, &stream).unwrap();

let mut output = vec![0u8; bindings[1].byte_size];
gpu_bufs[1].copy_to_host(&mut output, &stream).unwrap();
stream.synchronize().unwrap();
```

## Drop order

When storing these types in a struct, declare fields so that dependent resources are dropped first. Rust drops fields in declaration order:

```rust,ignore
struct Model {
    // dropped first
    gpu_buffers: Vec<CudaBuffer>,
    // dropped second
    context: TrtContext,
    // dropped third
    stream: CudaStream,
    // dropped last
    engine: TrtEngine,
}
```

## System requirements

- NVIDIA TensorRT (6.x, 8.x, or 10.x) with `libnvinfer`
- CUDA toolkit with `libcudart`
- Engine files are not portable between GPU architectures or TensorRT versions

## Real projects using this crate
I have one which have `tensorrt-backend` feature for object detection:
https://github.com/LdDl/object-detection-opencv-rust

## License

MIT
