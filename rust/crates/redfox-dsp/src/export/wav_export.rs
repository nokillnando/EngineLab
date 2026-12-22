//! Native RIFF WAV writer (16-bit PCM, 24-bit PCM, 32-bit IEEE float) with
//! Source Engine / GMod / Wwise / FMOD `cue ` + `smpl` loop markers and manifest export.

use std::fs::File;
use std::io::Write;
use std::num::{NonZeroU32, NonZeroU8};
use std::path::Path;

use crate::audio::resampler::resample_interleaved;
use crate::{DspError, Result};

pub fn write_wav_with_loop_cues(
    path: &Path,
    samples: &[f32],
    channels: u16,
    sample_rate: u32,
    target_sample_rate: u32,
    audio_format: &str, // "wav_16" | "wav_24" | "wav_float"
    embed_loop_cues: bool,
    volume_linear: f32,
) -> Result<()> {
    let ch = channels.max(1);
    let out_sr = if target_sample_rate > 0 { target_sample_rate } else { sample_rate };
    let resampled = if out_sr != sample_rate {
        resample_interleaved(samples, ch, sample_rate, out_sr)
    } else {
        samples.to_vec()
    };

    let vol = volume_linear.clamp(0.0, 2.0);
    let n_frames = resampled.len() / ch as usize;

    let (format_tag, bits_per_sample): (u16, u16) = match audio_format {
        "wav_24" => (1, 24),
        "wav_float" => (3, 32),
        _ => (1, 16),
    };
    let bytes_per_sample = (bits_per_sample / 8) as usize;
    let block_align = ch * (bits_per_sample / 8);
    let byte_rate = out_sr * block_align as u32;

    let mut data_bytes = Vec::with_capacity(resampled.len() * bytes_per_sample);
    for &s_raw in &resampled {
        let s = (s_raw * vol).clamp(-1.0, 1.0);
        match format_tag {
            3 => data_bytes.extend_from_slice(&s.to_le_bytes()),
            _ if bits_per_sample == 24 => {
                let v = (s as f64 * 8388607.0).round().clamp(-8388608.0, 8388607.0) as i32;
                let b = v.to_le_bytes();
                data_bytes.extend_from_slice(&b[0..3]);
            }
            _ => {
                let v = (s as f64 * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
                data_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    if data_bytes.len() % 2 == 1 {
        data_bytes.push(0);
    }

    // Build optional `cue `, `LIST/adtl/ltxt`, and `smpl` chunks:
    // - `cue ` + `LIST/adtl/ltxt` makes the WAV loop natively in Source Engine / Garry's Mod
    //   (ACF, StarfallEx, Wiremod, CreateSound) without Wavosaur or Audacity!
    // - `smpl` makes the WAV loop natively in Wwise, FMOD, Unreal, Unity, and DAWs.
    let mut extra_chunks = Vec::new();
    if embed_loop_cues && n_frames > 2 {
        let l_start = 0u32;
        let l_end = (n_frames - 1) as u32;
        let l_len = n_frames as u32;

        // 1. `cue ` chunk (1 cue point at loop start = 0)
        let mut cue = Vec::with_capacity(4 + 24);
        cue.extend_from_slice(&1u32.to_le_bytes()); // dwCuePoints
        cue.extend_from_slice(&1u32.to_le_bytes()); // dwName (cue ID = 1)
        cue.extend_from_slice(&l_start.to_le_bytes()); // dwPosition
        cue.extend_from_slice(b"data"); // fccChunk
        cue.extend_from_slice(&0u32.to_le_bytes()); // dwChunkStart
        cue.extend_from_slice(&0u32.to_le_bytes()); // dwBlockStart
        cue.extend_from_slice(&l_start.to_le_bytes()); // dwSampleOffset
        extra_chunks.extend_from_slice(b"cue ");
        extra_chunks.extend_from_slice(&(cue.len() as u32).to_le_bytes());
        extra_chunks.extend_from_slice(&cue);

        // 2. `LIST` (`adtl` + `ltxt` defining loop region length for Source Engine / GMod)
        let mut ltxt = Vec::with_capacity(20);
        ltxt.extend_from_slice(&1u32.to_le_bytes()); // dwName (matches cue ID = 1)
        ltxt.extend_from_slice(&l_len.to_le_bytes()); // dwSampleLength
        ltxt.extend_from_slice(b"rgn "); // dwPurposeID
        ltxt.extend_from_slice(&0u16.to_le_bytes()); // country
        ltxt.extend_from_slice(&0u16.to_le_bytes()); // language
        ltxt.extend_from_slice(&0u16.to_le_bytes()); // dialect
        ltxt.extend_from_slice(&0u16.to_le_bytes()); // codepage

        let mut adtl = Vec::with_capacity(4 + 8 + ltxt.len());
        adtl.extend_from_slice(b"adtl");
        adtl.extend_from_slice(b"ltxt");
        adtl.extend_from_slice(&(ltxt.len() as u32).to_le_bytes());
        adtl.extend_from_slice(&ltxt);

        extra_chunks.extend_from_slice(b"LIST");
        extra_chunks.extend_from_slice(&(adtl.len() as u32).to_le_bytes());
        extra_chunks.extend_from_slice(&adtl);

        // 3. `smpl` chunk (1 forward infinite loop: 0..l_end)
        let sample_period_ns = (1_000_000_000.0 / out_sr.max(1) as f64).round() as u32;
        let mut smpl = Vec::with_capacity(36 + 24);
        smpl.extend_from_slice(&0u32.to_le_bytes()); // manufacturer
        smpl.extend_from_slice(&0u32.to_le_bytes()); // product
        smpl.extend_from_slice(&sample_period_ns.to_le_bytes());
        smpl.extend_from_slice(&60u32.to_le_bytes()); // MIDI unity note
        smpl.extend_from_slice(&0u32.to_le_bytes()); // pitch fraction
        smpl.extend_from_slice(&0u32.to_le_bytes()); // SMPTE format
        smpl.extend_from_slice(&0u32.to_le_bytes()); // SMPTE offset
        smpl.extend_from_slice(&1u32.to_le_bytes()); // num sample loops
        smpl.extend_from_slice(&0u32.to_le_bytes()); // sampler data
        // Loop struct
        smpl.extend_from_slice(&0u32.to_le_bytes()); // cue point ID
        smpl.extend_from_slice(&0u32.to_le_bytes()); // type = forward
        smpl.extend_from_slice(&l_start.to_le_bytes()); // start
        smpl.extend_from_slice(&l_end.to_le_bytes()); // end
        smpl.extend_from_slice(&0u32.to_le_bytes()); // fraction
        smpl.extend_from_slice(&0u32.to_le_bytes()); // play count (infinite)
        extra_chunks.extend_from_slice(b"smpl");
        extra_chunks.extend_from_slice(&(smpl.len() as u32).to_le_bytes());
        extra_chunks.extend_from_slice(&smpl);
    }

    let riff_size = (4 + (8 + 16) + (8 + data_bytes.len()) + extra_chunks.len()) as u32;
    let mut f = File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&riff_size.to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&format_tag.to_le_bytes())?;
    f.write_all(&ch.to_le_bytes())?;
    f.write_all(&out_sr.to_le_bytes())?;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&block_align.to_le_bytes())?;
    f.write_all(&bits_per_sample.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&(data_bytes.len() as u32).to_le_bytes())?;
    f.write_all(&data_bytes)?;
    f.write_all(&extra_chunks)?;
    Ok(())
}

/// Pure-Rust OGG Vorbis encoder (aoTuV) with optional `LOOPSTART` / `LOOPLENGTH` / `LOOPEND`
/// Vorbis comment tags for seamless looping in game engines (Godot, RPG Maker, FMOD, Wwise, etc.).
pub fn write_ogg_with_loop_tags(
    path: &Path,
    samples: &[f32],
    channels: u16,
    sample_rate: u32,
    target_sample_rate: u32,
    quality: f32,
    embed_loop_tags: bool,
    volume_linear: f32,
) -> Result<()> {
    let ch = channels.clamp(1, 2);
    let out_sr = if target_sample_rate > 0 { target_sample_rate } else { sample_rate }.max(8000);
    let resampled = if out_sr != sample_rate {
        resample_interleaved(samples, ch, sample_rate, out_sr)
    } else {
        samples.to_vec()
    };

    let vol = volume_linear.clamp(0.0, 2.0);
    let n_frames = resampled.len() / ch as usize;
    if n_frames == 0 {
        return Err(DspError::InvalidArg("Cannot export empty OGG audio".into()));
    }

    let rate_nz = NonZeroU32::new(out_sr).ok_or_else(|| DspError::InvalidArg("Invalid sample rate".into()))?;
    let ch_nz = NonZeroU8::new(ch as u8).ok_or_else(|| DspError::InvalidArg("Invalid channel count".into()))?;

    let q = quality.clamp(0.0, 1.0);
    let mut builder = vorbis_enc::EncoderBuilder::new(rate_nz, ch_nz, Vec::new())
        .bitrate_management_strategy(vorbis_enc::BitrateManagementStrategy::QualityVbr { target_quality: q });

    let len_str = n_frames.to_string();
    if embed_loop_tags && n_frames > 2 {
        builder = builder
            .comment_tag("LOOPSTART", "0")
            .comment_tag("LOOPLENGTH", &len_str)
            .comment_tag("LOOPEND", &len_str);
    }

    let mut enc = builder
        .build()
        .map_err(|e| DspError::Decode(format!("OGG encoder init failed: {e}")))?;

    let mut planar: Vec<Vec<f32>> = vec![Vec::with_capacity(n_frames); ch as usize];
    for frame in resampled.chunks_exact(ch as usize) {
        for c in 0..ch as usize {
            planar[c].push((frame[c] * vol).clamp(-1.0, 1.0));
        }
    }

    let block_size = 4096usize;
    let mut offset = 0usize;
    while offset < n_frames {
        let end = (offset + block_size).min(n_frames);
        let slices: Vec<&[f32]> = planar.iter().map(|chan| &chan[offset..end]).collect();
        enc.encode_audio_block(&slices)
            .map_err(|e| DspError::Decode(format!("OGG encode failed: {e}")))?;
        offset = end;
    }

    let ogg_bytes = enc
        .finish()
        .map_err(|e| DspError::Decode(format!("OGG finish failed: {e}")))?;
    std::fs::write(path, ogg_bytes)?;
    Ok(())
}

/// Unified loop exporter supporting `"wav_16"`, `"wav_24"`, `"wav_float"`, and `"ogg"`.
pub fn write_audio_loop(
    path: &Path,
    samples: &[f32],
    channels: u16,
    sample_rate: u32,
    target_sample_rate: u32,
    audio_format: &str,
    embed_loop_markers: bool,
    volume_linear: f32,
) -> Result<()> {
    if audio_format == "ogg" {
        write_ogg_with_loop_tags(
            path,
            samples,
            channels,
            sample_rate,
            target_sample_rate,
            0.7,
            embed_loop_markers,
            volume_linear,
        )
    } else {
        write_wav_with_loop_cues(
            path,
            samples,
            channels,
            sample_rate,
            target_sample_rate,
            audio_format,
            embed_loop_markers,
            volume_linear,
        )
    }
}

pub fn format_export_filename(template: &str, engine: &str, rpm: f64, category: &str, ext: &str) -> String {
    let clean_eng: String = engine
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    let cat_slug = category.to_lowercase().replace([' ', '-'], "_");
    let mut name = template
        .replace("{engine}", &clean_eng)
        .replace("{rpm}", &format!("{}", rpm.round() as i64))
        .replace("{type}", &cat_slug);
    if !name.to_lowercase().ends_with(&format!(".{ext}")) {
        if let Some((stem, _)) = name.rsplit_once('.') {
            name = format!("{stem}.{ext}");
        } else {
            name = format!("{name}.{ext}");
        }
    }
    name
}
