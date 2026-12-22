//! Multi-format audio decoding (WAV, MP3, FLAC, OGG) via Symphonia.

use std::fs::File;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::{DspError, Result};

pub const SUPPORTED_EXTENSIONS: &[&str] = &["wav", "mp3", "ogg", "flac"];

#[derive(Debug, Clone)]
pub struct AudioStats {
    pub peak_linear: f64,
    pub rms_linear: f64,
    pub dc_offset: f64,
    pub has_clipping: bool,
    pub has_dc_offset: bool,
}

#[derive(Debug, Clone)]
pub struct AudioBuffer {
    /// Interleaved float32 samples of length `num_frames * channels`.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

impl AudioBuffer {
    pub fn from_mono(mono: Vec<f32>, sample_rate: u32) -> Self {
        Self {
            samples: mono,
            sample_rate,
            channels: 1,
        }
    }

    pub fn num_frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }

    pub fn duration_seconds(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.num_frames() as f64 / self.sample_rate as f64
        }
    }

    pub fn to_mono(&self, mode: &str) -> Vec<f32> {
        let ch = self.channels.max(1) as usize;
        let frames = self.num_frames();
        if ch == 1 {
            return self.samples.clone();
        }
        let mut out = Vec::with_capacity(frames);
        match mode {
            "left" => {
                for f in 0..frames {
                    out.push(self.samples[f * ch]);
                }
            }
            "right" => {
                let r_idx = 1.min(ch - 1);
                for f in 0..frames {
                    out.push(self.samples[f * ch + r_idx]);
                }
            }
            _ => {
                let inv = 1.0 / ch as f32;
                for f in 0..frames {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        sum += self.samples[f * ch + c];
                    }
                    out.push(sum * inv);
                }
            }
        }
        out
    }

    pub fn stats(&self) -> AudioStats {
        if self.samples.is_empty() {
            return AudioStats {
                peak_linear: 0.0,
                rms_linear: 0.0,
                dc_offset: 0.0,
                has_clipping: false,
                has_dc_offset: false,
            };
        }
        let mut peak = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut sum = 0.0f64;
        for &s in &self.samples {
            let v = s as f64;
            peak = peak.max(v.abs());
            sum_sq += v * v;
            sum += v;
        }
        let n = self.samples.len() as f64;
        let rms = (sum_sq / n).sqrt();
        let dc = sum / n;
        AudioStats {
            peak_linear: peak,
            rms_linear: rms,
            dc_offset: dc,
            has_clipping: peak >= 0.995,
            has_dc_offset: dc.abs() > 0.01,
        }
    }
}

pub fn load_audio(path: &Path) -> Result<AudioBuffer> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| DspError::Decode(format!("Probe failed: {e}")))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| DspError::Decode("No audio track found".to_string()))?;
    let track_id = track.id;
    let codec_params = track.codec_params.clone();

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| DspError::Decode(format!("Codec init failed: {e}")))?;

    let mut sample_rate = codec_params.sample_rate.unwrap_or(44100);
    let mut channels = codec_params
        .channels
        .map(|c| c.count() as u16)
        .unwrap_or(1);
    let mut samples: Vec<f32> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                sample_rate = spec.rate;
                channels = spec.channels.count().max(1) as u16;
                let cap = decoded.capacity() as u64;
                if sample_buf
                    .as_ref()
                    .map(|b| b.capacity() < decoded.frames() * channels as usize)
                    .unwrap_or(true)
                {
                    sample_buf = Some(SampleBuffer::<f32>::new(cap, spec));
                }
                if let Some(ref mut sb) = sample_buf {
                    sb.copy_interleaved_ref(decoded);
                    samples.extend_from_slice(sb.samples());
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }

    if samples.is_empty() {
        return Err(DspError::Decode("Decoded 0 audio samples".to_string()));
    }

    Ok(AudioBuffer {
        samples,
        sample_rate,
        channels,
    })
}
