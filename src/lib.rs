//! Safe Rust wrappers for NVIDIA TensorRT inference.
//!
//! This crate provides RAII types for TensorRT engine loading and GPU inference.
//! All GPU resources are automatically freed on drop in the correct order.
//!
//! The underlying C++ wrapper (provided by `tensorrt-infer-sys`) uses
//! compile-time version detection to support TensorRT 6-8 and 10+.
//!
//! # Workflow
//!
//! 1. Build an engine file from ONNX using `trtexec` (outside of Rust):
//!    ```text
//!    trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
//!    ```
//! 2. Load the engine, query bindings, allocate GPU buffers, and run inference.
//!
//! # Examples
//!
//! ```no_run
//! use tensorrt_infer::{TrtEngine, CudaBuffer, CudaStream};
//!
//! // Load a serialized engine
//! let engine = TrtEngine::from_file("model.engine").unwrap();
//!
//! // Inspect bindings
//! let bindings = engine.bindings();
//! for b in &bindings {
//!     println!("{}: {:?} {:?}", b.name, b.dims, b.data_type);
//! }
//!
//! // Allocate GPU buffers
//! let mut gpu_bufs: Vec<CudaBuffer> = bindings.iter()
//!     .map(|b| CudaBuffer::new(b.byte_size).unwrap())
//!     .collect();
//!
//! // Create context and stream
//! let context = engine.create_context().unwrap();
//! let stream = CudaStream::new().unwrap();
//!
//! // Prepare input data (e.g. f32 NCHW tensor as bytes)
//! let input_data: Vec<u8> = vec![0u8; bindings[0].byte_size];
//! gpu_bufs[0].copy_from_host(&input_data, &stream).unwrap();
//!
//! // Run inference
//! let mut ptrs: Vec<*mut std::os::raw::c_void> =
//!     gpu_bufs.iter().map(|b| b.as_ptr()).collect();
//! context.enqueue(&mut ptrs, &stream).unwrap();
//!
//! // Read output
//! let mut output = vec![0u8; bindings[1].byte_size];
//! gpu_bufs[1].copy_to_host(&mut output, &stream).unwrap();
//! stream.synchronize().unwrap();
//! ```
//!
//! # Drop order
//!
//! When using these types together, ensure that dependent resources are
//! dropped before their parents. In a struct, Rust drops fields in
//! declaration order, so declare them as:
//!
//! ```text
//! gpu_buffers  (dropped first)
//! context      (dropped second)
//! stream       (dropped third)
//! engine       (dropped last)
//! ```
//!
//! # System requirements
//!
//! - NVIDIA TensorRT (6.x, 8.x, or 10.x) with `libnvinfer`
//! - CUDA toolkit with `libcudart`
//! - Engine files must be built on the same GPU architecture and TensorRT
//!   version as the target machine

use std::ffi::CStr;
use std::os::raw::c_void;
use std::ptr;

use tensorrt_infer_sys as ffi;

/// Error type for TensorRT and CUDA operations.
///
/// # Examples
///
/// ```no_run
/// use tensorrt_infer::{TrtEngine, TrtError};
///
/// match TrtEngine::from_file("missing.engine") {
///     Ok(_) => println!("loaded"),
///     Err(TrtError::Io(e)) => println!("file error: {e}"),
///     Err(TrtError::Runtime(msg)) => println!("TRT error: {msg}"),
/// }
/// ```
#[derive(Debug)]
pub enum TrtError {
    /// Error from TensorRT or CUDA runtime.
    Runtime(String),
    /// File I/O error.
    Io(std::io::Error),
}

impl std::fmt::Display for TrtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrtError::Runtime(e) => write!(f, "TensorRT error: {}", e),
            TrtError::Io(e) => write!(f, "IO error: {}", e),
        }
    }
}

impl std::error::Error for TrtError {}

impl From<std::io::Error> for TrtError {
    fn from(e: std::io::Error) -> Self {
        TrtError::Io(e)
    }
}

/// TensorRT data type corresponding to `nvinfer1::DataType`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrtDataType {
    /// 32-bit floating point.
    Float,
    /// 16-bit floating point.
    Half,
    /// 8-bit integer.
    Int8,
    /// 32-bit integer.
    Int32,
}

impl TrtDataType {
    fn from_raw(raw: i32) -> Self {
        match raw {
            0 => TrtDataType::Float,
            1 => TrtDataType::Half,
            2 => TrtDataType::Int8,
            3 => TrtDataType::Int32,
            _ => TrtDataType::Float,
        }
    }

    /// Returns the size in bytes for one element of this data type.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensorrt_infer::TrtDataType;
    ///
    /// assert_eq!(TrtDataType::Float.byte_size(), 4);
    /// assert_eq!(TrtDataType::Half.byte_size(), 2);
    /// assert_eq!(TrtDataType::Int8.byte_size(), 1);
    /// ```
    pub fn byte_size(&self) -> usize {
        match self {
            TrtDataType::Float => 4,
            TrtDataType::Half => 2,
            TrtDataType::Int8 => 1,
            TrtDataType::Int32 => 4,
        }
    }
}

/// Metadata about a single engine binding (input or output tensor).
///
/// Returned by [`TrtEngine::bindings`]. Contains the tensor name,
/// direction, shape, data type, and total byte size.
#[derive(Debug, Clone)]
pub struct BindingInfo {
    /// Tensor name as defined in the model.
    pub name: String,
    /// `true` for input tensors, `false` for output tensors.
    pub is_input: bool,
    /// Tensor dimensions (e.g. `[1, 3, 640, 640]` for NCHW input).
    pub dims: Vec<i32>,
    /// Element data type.
    pub data_type: TrtDataType,
    /// Total size in bytes (`product(dims) * data_type.byte_size()`).
    pub byte_size: usize,
}

/// RAII wrapper for a deserialized TensorRT engine.
///
/// Owns the underlying engine, runtime, and logger. On drop, destroys
/// them in reverse creation order (engine, runtime, logger).
///
/// # Examples
///
/// ```no_run
/// use tensorrt_infer::TrtEngine;
///
/// let engine = TrtEngine::from_file("model.engine").unwrap();
/// let bindings = engine.bindings();
/// assert!(!bindings.is_empty());
///
/// let context = engine.create_context().unwrap();
/// ```
pub struct TrtEngine {
    engine_ptr: *mut c_void,
    runtime_ptr: *mut c_void,
    logger_ptr: *mut c_void,
}

impl TrtEngine {
    /// Loads a serialized TensorRT engine from a file.
    ///
    /// Reads the entire file into memory, creates a TensorRT logger
    /// and runtime, then deserializes the engine.
    ///
    /// # Errors
    ///
    /// Returns [`TrtError::Io`] if the file cannot be read.
    /// Returns [`TrtError::Runtime`] if TensorRT fails to deserialize
    /// (e.g. version mismatch or corrupted file).
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use tensorrt_infer::TrtEngine;
    ///
    /// let engine = TrtEngine::from_file("model.engine").unwrap();
    /// ```
    pub fn from_file(path: &str) -> Result<Self, TrtError> {
        let data = std::fs::read(path)?;

        let logger_ptr = unsafe { ffi::trt_create_logger(2) }; // WARNING level
        if logger_ptr.is_null() {
            return Err(TrtError::Runtime("Failed to create TensorRT logger".into()));
        }

        let runtime_ptr = unsafe { ffi::trt_create_runtime(logger_ptr) };
        if runtime_ptr.is_null() {
            unsafe { ffi::trt_destroy_logger(logger_ptr) };
            return Err(TrtError::Runtime(
                "Failed to create TensorRT runtime".into(),
            ));
        }

        let engine_ptr = unsafe {
            ffi::trt_deserialize_engine(
                runtime_ptr,
                data.as_ptr() as *const c_void,
                data.len(),
            )
        };
        if engine_ptr.is_null() {
            unsafe {
                ffi::trt_destroy_runtime(runtime_ptr);
                ffi::trt_destroy_logger(logger_ptr);
            }
            return Err(TrtError::Runtime("Failed to deserialize engine".into()));
        }

        Ok(Self {
            engine_ptr,
            runtime_ptr,
            logger_ptr,
        })
    }

    /// Returns metadata for all bindings (inputs and outputs).
    ///
    /// The returned vector is ordered by binding index. Use
    /// [`BindingInfo::is_input`] to distinguish inputs from outputs.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use tensorrt_infer::TrtEngine;
    ///
    /// let engine = TrtEngine::from_file("model.engine").unwrap();
    /// for (i, b) in engine.bindings().iter().enumerate() {
    ///     let dir = if b.is_input { "input" } else { "output" };
    ///     println!("[{}] {} ({}): {:?}, {} bytes", i, b.name, dir, b.dims, b.byte_size);
    /// }
    /// ```
    pub fn bindings(&self) -> Vec<BindingInfo> {
        let nb = unsafe { ffi::trt_get_nb_bindings(self.engine_ptr) };
        let mut result = Vec::with_capacity(nb as usize);

        for i in 0..nb {
            let name_ptr = unsafe { ffi::trt_get_binding_name(self.engine_ptr, i) };
            let name = if name_ptr.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(name_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };

            let is_input = unsafe { ffi::trt_binding_is_input(self.engine_ptr, i) } != 0;

            let mut nb_dims: i32 = 0;
            let mut dims = [0i32; 8];
            unsafe {
                ffi::trt_get_binding_dims(
                    self.engine_ptr,
                    i,
                    &mut nb_dims,
                    dims.as_mut_ptr(),
                );
            }
            let dims = dims[..nb_dims as usize].to_vec();

            let data_type = TrtDataType::from_raw(unsafe {
                ffi::trt_get_binding_data_type(self.engine_ptr, i)
            });

            let num_elements: usize = dims.iter().map(|&d| d as usize).product();
            let byte_size = num_elements * data_type.byte_size();

            result.push(BindingInfo {
                name,
                is_input,
                dims,
                data_type,
                byte_size,
            });
        }
        result
    }

    /// Creates an execution context from this engine.
    ///
    /// The context must be dropped before this engine.
    ///
    /// # Errors
    ///
    /// Returns [`TrtError::Runtime`] if TensorRT fails to allocate
    /// the context.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use tensorrt_infer::TrtEngine;
    ///
    /// let engine = TrtEngine::from_file("model.engine").unwrap();
    /// let context = engine.create_context().unwrap();
    /// ```
    pub fn create_context(&self) -> Result<TrtContext, TrtError> {
        let ctx_ptr = unsafe { ffi::trt_create_execution_context(self.engine_ptr) };
        if ctx_ptr.is_null() {
            return Err(TrtError::Runtime(
                "Failed to create execution context".into(),
            ));
        }
        Ok(TrtContext { ptr: ctx_ptr })
    }
}

impl Drop for TrtEngine {
    fn drop(&mut self) {
        unsafe {
            ffi::trt_destroy_engine(self.engine_ptr);
            ffi::trt_destroy_runtime(self.runtime_ptr);
            ffi::trt_destroy_logger(self.logger_ptr);
        }
    }
}

/// RAII wrapper for a TensorRT execution context.
///
/// Created by [`TrtEngine::create_context`]. Must be dropped before
/// the parent engine.
pub struct TrtContext {
    ptr: *mut c_void,
}

impl TrtContext {
    /// Returns the raw pointer to the underlying `IExecutionContext`.
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Enqueues asynchronous inference on a CUDA stream.
    ///
    /// `bindings` must contain one GPU pointer per engine binding,
    /// in the same order as returned by [`TrtEngine::bindings`].
    ///
    /// The operation is asynchronous. Call [`CudaStream::synchronize`]
    /// after copying results back to the host.
    ///
    /// # Errors
    ///
    /// Returns [`TrtError::Runtime`] if the enqueue operation fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use tensorrt_infer::{TrtEngine, CudaBuffer, CudaStream};
    ///
    /// let engine = TrtEngine::from_file("model.engine").unwrap();
    /// let bindings = engine.bindings();
    /// let context = engine.create_context().unwrap();
    /// let stream = CudaStream::new().unwrap();
    ///
    /// let gpu_bufs: Vec<CudaBuffer> = bindings.iter()
    ///     .map(|b| CudaBuffer::new(b.byte_size).unwrap())
    ///     .collect();
    /// let mut ptrs: Vec<*mut std::os::raw::c_void> =
    ///     gpu_bufs.iter().map(|b| b.as_ptr()).collect();
    ///
    /// context.enqueue(&mut ptrs, &stream).unwrap();
    /// stream.synchronize().unwrap();
    /// ```
    pub fn enqueue(
        &self,
        bindings: &mut [*mut c_void],
        stream: &CudaStream,
    ) -> Result<(), TrtError> {
        let ret = unsafe {
            ffi::trt_enqueue_v2(self.ptr, bindings.as_mut_ptr(), stream.ptr)
        };
        if ret != 0 {
            return Err(TrtError::Runtime("enqueue failed".into()));
        }
        Ok(())
    }
}

impl Drop for TrtContext {
    fn drop(&mut self) {
        unsafe {
            ffi::trt_destroy_context(self.ptr);
        }
    }
}

/// RAII wrapper for GPU memory allocated with `cudaMalloc`.
///
/// Automatically calls `cudaFree` on drop.
///
/// # Examples
///
/// ```no_run
/// use tensorrt_infer::{CudaBuffer, CudaStream};
///
/// let stream = CudaStream::new().unwrap();
/// let buf = CudaBuffer::new(1024).unwrap();
///
/// // Upload data
/// let host_data = vec![0u8; 1024];
/// buf.copy_from_host(&host_data, &stream).unwrap();
///
/// // Download data
/// let mut result = vec![0u8; 1024];
/// buf.copy_to_host(&mut result, &stream).unwrap();
/// stream.synchronize().unwrap();
/// ```
pub struct CudaBuffer {
    ptr: *mut c_void,
    size: usize,
}

impl CudaBuffer {
    /// Allocates `size` bytes of GPU memory.
    ///
    /// # Errors
    ///
    /// Returns [`TrtError::Runtime`] with the CUDA error code on failure.
    pub fn new(size: usize) -> Result<Self, TrtError> {
        let mut ptr: *mut c_void = ptr::null_mut();
        let ret = unsafe { ffi::trt_cuda_malloc(&mut ptr, size) };
        if ret != 0 {
            return Err(TrtError::Runtime(format!(
                "cudaMalloc failed with error {}",
                ret
            )));
        }
        Ok(Self { ptr, size })
    }

    /// Copies data from host memory to this device buffer.
    ///
    /// The copy is asynchronous on the given stream. If `data` is larger
    /// than the buffer, only `size` bytes are copied.
    ///
    /// # Errors
    ///
    /// Returns [`TrtError::Runtime`] with the CUDA error code on failure.
    pub fn copy_from_host(&self, data: &[u8], stream: &CudaStream) -> Result<(), TrtError> {
        let copy_size = data.len().min(self.size);
        let ret = unsafe {
            ffi::trt_cuda_memcpy_h2d(
                self.ptr,
                data.as_ptr() as *const c_void,
                copy_size,
                stream.ptr,
            )
        };
        if ret != 0 {
            return Err(TrtError::Runtime(format!(
                "cudaMemcpy H2D failed with error {}",
                ret
            )));
        }
        Ok(())
    }

    /// Copies data from this device buffer to host memory.
    ///
    /// The copy is asynchronous on the given stream. Call
    /// [`CudaStream::synchronize`] before reading the output.
    /// If `data` is larger than the buffer, only `size` bytes are copied.
    ///
    /// # Errors
    ///
    /// Returns [`TrtError::Runtime`] with the CUDA error code on failure.
    pub fn copy_to_host(&self, data: &mut [u8], stream: &CudaStream) -> Result<(), TrtError> {
        let copy_size = data.len().min(self.size);
        let ret = unsafe {
            ffi::trt_cuda_memcpy_d2h(
                data.as_mut_ptr() as *mut c_void,
                self.ptr,
                copy_size,
                stream.ptr,
            )
        };
        if ret != 0 {
            return Err(TrtError::Runtime(format!(
                "cudaMemcpy D2H failed with error {}",
                ret
            )));
        }
        Ok(())
    }

    /// Returns the raw device pointer.
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        unsafe {
            ffi::trt_cuda_free(self.ptr);
        }
    }
}

/// RAII wrapper for a CUDA stream.
///
/// Automatically calls `cudaStreamDestroy` on drop.
///
/// # Examples
///
/// ```no_run
/// use tensorrt_infer::CudaStream;
///
/// let stream = CudaStream::new().unwrap();
/// // ... enqueue operations on the stream ...
/// stream.synchronize().unwrap();
/// ```
pub struct CudaStream {
    ptr: *mut c_void,
}

impl CudaStream {
    /// Creates a new CUDA stream.
    ///
    /// # Errors
    ///
    /// Returns [`TrtError::Runtime`] with the CUDA error code on failure.
    pub fn new() -> Result<Self, TrtError> {
        let mut ptr: *mut c_void = ptr::null_mut();
        let ret = unsafe { ffi::trt_cuda_stream_create(&mut ptr) };
        if ret != 0 {
            return Err(TrtError::Runtime(format!(
                "cudaStreamCreate failed with error {}",
                ret
            )));
        }
        Ok(Self { ptr })
    }

    /// Blocks the calling thread until all operations on this stream complete.
    ///
    /// # Errors
    ///
    /// Returns [`TrtError::Runtime`] with the CUDA error code on failure.
    pub fn synchronize(&self) -> Result<(), TrtError> {
        let ret = unsafe { ffi::trt_cuda_stream_synchronize(self.ptr) };
        if ret != 0 {
            return Err(TrtError::Runtime(format!(
                "cudaStreamSynchronize failed with error {}",
                ret
            )));
        }
        Ok(())
    }

    /// Returns the raw `cudaStream_t` pointer.
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        unsafe {
            ffi::trt_cuda_stream_destroy(self.ptr);
        }
    }
}
