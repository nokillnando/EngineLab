//! Native RIFF WAV writer (16-bit PCM, 24-bit PCM, 32-bit IEEE float) with
//! Source Engine / GMod / Wwise / FMOD `cue ` + `smpl` loop markers and manifest export.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::audio::resampler::resample_interleaved;
use crate::Result;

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

    // Build optional `cue ` and `smpl` chunks (Source Engine / GMod native loop points)
    let mut extra_chunks = Vec::new();
    if embed_loop_cues && n_frames > 2 {
        let end_frame = (n_frames - 1) as u32;

        // `cue ` chunk (2 cue points: start=0, end=n_frames-1)
        let mut cue = Vec::with_capacity(4 + 2 * 24);
        cue.extend_from_slice(&2u32.to_le_bytes());
        for (cid, pos) in [(1u32, 0u32), (2u32, end_frame)] {
            cue.extend_from_slice(&cid.to_le_bytes());
            cue.extend_from_slice(&pos.to_le_bytes());
            cue.extend_from_slice(b"data");
            cue.extend_from_slice(&0u32.to_le_bytes());
            cue.extend_from_slice(&0u32.to_le_bytes());
            cue.extend_from_slice(&pos.to_le_bytes());
        }
        extra_chunks.extend_from_slice(b"cue ");
        extra_chunks.extend_from_slice(&(cue.len() as u32).to_le_bytes());
        extra_chunks.extend_from_slice(&cue);

        // `smpl` chunk (1 forward loop: 0..end_frame)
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
        smpl.extend_from_slice(&0u32.to_le_bytes()); // start
        smpl.extend_from_slice(&end_frame.to_le_bytes()); // end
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
