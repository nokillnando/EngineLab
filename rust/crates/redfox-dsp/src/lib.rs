//! Red Fox Engine Lab — Pure Rust DSP, RPM Tracking, Seamless Resynthesis,
//! Circular EQ/Filters, Heavy-Duty Car Physics, and WAV/OGG Export library.

pub mod analysis;
pub mod audio;
pub mod export;
pub mod loops;
pub mod project;
pub mod simulator;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum DspError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Audio decode error: {0}")]
    Decode(String),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid argument: {0}")]
    InvalidArg(String),
}

pub type Result<T> = std::result::Result<T, DspError>;
