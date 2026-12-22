//! Lock-free real-time `cpal` stereo audio engine supporting both
//! Transport playback (sweeps & loops) and the live Car Simulator synthesizer.

use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossbeam_channel::{unbounded, Receiver, Sender};
use redfox_dsp::simulator::car_physics::{CarSpec, CarTelemetry};
use redfox_dsp::simulator::engine_audio::{EngineSimSynth, SimSampleSlot};

#[derive(Debug, Clone)]
pub struct AudioSnapshot {
    pub is_playing: bool,
    pub position_seconds: f64,
    pub duration_seconds: f64,
    pub peak_l: f32,
    pub peak_r: f32,
    pub sim_active: bool,
    pub telemetry: CarTelemetry,
    pub device_sample_rate: u32,
}

impl Default for AudioSnapshot {
    fn default() -> Self {
        Self {
            is_playing: false,
            position_seconds: 0.0,
            duration_seconds: 0.0,
            peak_l: 0.0,
            peak_r: 0.0,
            sim_active: false,
            telemetry: CarTelemetry::default(),
            device_sample_rate: 44100,
        }
    }
}

pub enum AudioCommand {
    // Transport commands
    LoadTransport {
        samples: Vec<f32>,
        channels: u16,
        sample_rate: u32,
        looping: bool,
        autoplay: bool,
    },
    Play,
    Pause,
    Stop,
    SeekSeconds(f64),
    SetLooping(bool),
    SetSpeed(f64),
    SetMasterVolume(f32),

    // Car Simulator commands
    SimStart,
    SimStop,
    SimLoadSlots {
        slots: Vec<SimSampleSlot>,
        sample_rate: u32,
        idle_rpm: Option<f64>,
        redline_rpm: Option<f64>,
    },
    SimSetCarSpec {
        spec: CarSpec,
        keep_rpm_range: bool,
    },
    SimSetInputs {
        throttle: f64,
        brake: f64,
        clutch: bool,
    },
    SimShiftUp,
    SimShiftDown,
    SimSetNeutral,
    SimReset(usize),
    SimSetAutoShift(bool),
    SimSetRevLimiter(bool),
    SimSetModeCar(bool),
    SimSetManualRpm(f64),
    SimStartRamp {
        start_rpm: f64,
        end_rpm: f64,
        dur_s: f64,
    },
    SimStopRamp,
    SimSetSynthParams {
        pitch_enabled: bool,
        crossfade_enabled: bool,
        blend_curve: String,
        idle_gain_db: f64,
        redline_gain_db: f64,
        load_dynamics: f64,
        exhaust_pops: f64,
    },
    SimSetSlotFlags {
        index: usize,
        muted: bool,
        solo: bool,
    },
}

struct AudioEngineState {
    device_sr: u32,
    // Transport
    buf: Vec<f32>,
    channels: u16,
    buf_sr: u32,
    pos_frames: f64,
    playing: bool,
    looping: bool,
    speed: f64,
    master_vol: f32,

    // Simulator
    sim_active: bool,
    synth: EngineSimSynth,
    sim_scratch: Vec<f32>,
}

impl AudioEngineState {
    fn new(device_sr: u32) -> Self {
        Self {
            device_sr,
            buf: Vec::new(),
            channels: 1,
            buf_sr: device_sr,
            pos_frames: 0.0,
            playing: false,
            looping: true,
            speed: 1.0,
            master_vol: 0.85,
            sim_active: false,
            synth: EngineSimSynth::new(device_sr),
            sim_scratch: Vec::new(),
        }
    }

    fn num_frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.buf.len() / self.channels as usize
        }
    }

    fn process_commands(&mut self, rx: &Receiver<AudioCommand>) {
        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                AudioCommand::LoadTransport {
                    samples,
                    channels,
                    sample_rate,
                    looping,
                    autoplay,
                } => {
                    self.buf = samples;
                    self.channels = channels.max(1);
                    self.buf_sr = sample_rate.max(8000);
                    self.pos_frames = 0.0;
                    self.looping = looping;
                    self.playing = autoplay && !self.buf.is_empty();
                    if self.playing {
                        self.sim_active = false;
                    }
                }
                AudioCommand::Play => {
                    if !self.buf.is_empty() {
                        if self.pos_frames >= self.num_frames().saturating_sub(1) as f64 {
                            self.pos_frames = 0.0;
                        }
                        self.sim_active = false;
                        self.playing = true;
                    }
                }
                AudioCommand::Pause => {
                    self.playing = false;
                }
                AudioCommand::Stop => {
                    self.playing = false;
                    self.pos_frames = 0.0;
                    self.sim_active = false;
                }
                AudioCommand::SeekSeconds(sec) => {
                    let nf = self.num_frames() as f64;
                    if nf > 0.0 {
                        self.pos_frames = (sec * self.buf_sr as f64).clamp(0.0, (nf - 1.0).max(0.0));
                    }
                }
                AudioCommand::SetLooping(lp) => self.looping = lp,
                AudioCommand::SetSpeed(sp) => self.speed = sp.clamp(0.25, 2.0),
                AudioCommand::SetMasterVolume(v) => {
                    self.master_vol = v.clamp(0.0, 2.0);
                    self.synth.master_gain = self.master_vol;
                }
                AudioCommand::SimStart => {
                    self.playing = false;
                    self.sim_active = true;
                }
                AudioCommand::SimStop => {
                    self.sim_active = false;
                }
                AudioCommand::SimLoadSlots {
                    slots,
                    sample_rate,
                    idle_rpm,
                    redline_rpm,
                } => {
                    self.synth.load_slots(slots, sample_rate, idle_rpm, redline_rpm);
                    self.synth.sample_rate = self.device_sr;
                }
                AudioCommand::SimSetCarSpec {
                    spec,
                    keep_rpm_range,
                } => {
                    self.synth.set_car_spec(spec, keep_rpm_range);
                }
                AudioCommand::SimSetInputs {
                    throttle,
                    brake,
                    clutch,
                } => {
                    self.synth.car.set_inputs(throttle, brake, clutch);
                }
                AudioCommand::SimShiftUp => {
                    self.synth.car.shift_up();
                }
                AudioCommand::SimShiftDown => {
                    self.synth.car.shift_down();
                }
                AudioCommand::SimSetNeutral => {
                    self.synth.car.set_gear(0);
                }
                AudioCommand::SimReset(g) => {
                    self.synth.car.reset(g);
                }
                AudioCommand::SimSetAutoShift(en) => {
                    self.synth.car.auto_transmission = en;
                }
                AudioCommand::SimSetRevLimiter(en) => {
                    self.synth.car.rev_limiter_enabled = en;
                }
                AudioCommand::SimSetModeCar(m) => {
                    self.synth.mode_car = m;
                    if m {
                        self.synth.ramp_active = false;
                    }
                }
                AudioCommand::SimSetManualRpm(r) => {
                    self.synth.current_rpm = r.clamp(300.0, 20000.0);
                    self.synth.ramp_active = false;
                }
                AudioCommand::SimStartRamp {
                    start_rpm,
                    end_rpm,
                    dur_s,
                } => {
                    self.synth.start_ramp(start_rpm, end_rpm, dur_s);
                }
                AudioCommand::SimStopRamp => {
                    self.synth.ramp_active = false;
                }
                AudioCommand::SimSetSynthParams {
                    pitch_enabled,
                    crossfade_enabled,
                    blend_curve,
                    idle_gain_db,
                    redline_gain_db,
                    load_dynamics,
                    exhaust_pops,
                } => {
                    self.synth.pitch_enabled = pitch_enabled;
                    self.synth.crossfade_enabled = crossfade_enabled;
                    self.synth.blend_curve = blend_curve;
                    self.synth.idle_gain_db = idle_gain_db;
                    self.synth.redline_gain_db = redline_gain_db;
                    self.synth.load_dynamics = load_dynamics;
                    self.synth.exhaust_pops = exhaust_pops;
                }
                AudioCommand::SimSetSlotFlags { index, muted, solo } => {
                    if let Some(s) = self.synth.slots.get_mut(index) {
                        s.muted = muted;
                        s.solo = solo;
                    }
                }
            }
        }
    }

    fn render(&mut self, out: &mut [f32], out_channels: usize) -> (f32, f32) {
        let frames = out.len() / out_channels.max(1);
        out.fill(0.0);
        if frames == 0 {
            return (0.0, 0.0);
        }

        let mut peak_l = 0.0f32;
        let mut peak_r = 0.0f32;

        if self.sim_active {
            let need = frames * 2;
            if self.sim_scratch.len() < need {
                self.sim_scratch.resize(need, 0.0);
            }
            self.synth.sample_rate = self.device_sr;
            self.synth.master_gain = self.master_vol;
            self.synth.render_stereo(&mut self.sim_scratch[..need]);
            for f in 0..frames {
                let l = self.sim_scratch[f * 2];
                let r = self.sim_scratch[f * 2 + 1];
                peak_l = peak_l.max(l.abs());
                peak_r = peak_r.max(r.abs());
                if out_channels >= 2 {
                    out[f * out_channels] = l;
                    out[f * out_channels + 1] = r;
                } else {
                    out[f] = 0.5 * (l + r);
                }
            }
            return (peak_l, peak_r);
        }

        let nf = self.num_frames();
        if !self.playing || nf < 2 {
            return (0.0, 0.0);
        }

        let step = (self.buf_sr as f64 / self.device_sr.max(1) as f64) * self.speed;
        let ch = self.channels as usize;
        let vol = self.master_vol;

        for f in 0..frames {
            if self.pos_frames >= nf as f64 {
                if self.looping {
                    self.pos_frames %= nf as f64;
                } else {
                    self.playing = false;
                    self.pos_frames = 0.0;
                    break;
                }
            }
            let i0 = self.pos_frames.floor() as usize;
            let frac = (self.pos_frames - i0 as f64) as f32;
            let i1 = if i0 + 1 < nf {
                i0 + 1
            } else if self.looping {
                0
            } else {
                i0
            };

            let (l, r) = if ch == 1 {
                let s = self.buf[i0] * (1.0 - frac) + self.buf[i1] * frac;
                (s * vol, s * vol)
            } else {
                let l0 = self.buf[i0 * ch];
                let r0 = self.buf[i0 * ch + 1];
                let l1 = self.buf[i1 * ch];
                let r1 = self.buf[i1 * ch + 1];
                (
                    (l0 * (1.0 - frac) + l1 * frac) * vol,
                    (r0 * (1.0 - frac) + r1 * frac) * vol,
                )
            };

            let lc = l.clamp(-1.0, 1.0);
            let rc = r.clamp(-1.0, 1.0);
            peak_l = peak_l.max(lc.abs());
            peak_r = peak_r.max(rc.abs());

            if out_channels >= 2 {
                out[f * out_channels] = lc;
                out[f * out_channels + 1] = rc;
            } else {
                out[f] = 0.5 * (lc + rc);
            }
            self.pos_frames += step;
        }
        (peak_l, peak_r)
    }
}

pub struct AudioEngine {
    tx: Sender<AudioCommand>,
    snapshot: Arc<Mutex<AudioSnapshot>>,
    _stream: Option<cpal::Stream>,
    pub device_sample_rate: u32,
}

impl AudioEngine {
    pub fn new(headless: bool) -> Self {
        let (tx, rx) = unbounded::<AudioCommand>();
        let snapshot = Arc::new(Mutex::new(AudioSnapshot::default()));
        if headless {
            return Self {
                tx,
                snapshot,
                _stream: None,
                device_sample_rate: 44100,
            };
        }

        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            return Self {
                tx,
                snapshot,
                _stream: None,
                device_sample_rate: 44100,
            };
        };
        let Ok(default_cfg) = device.default_output_config() else {
            return Self {
                tx,
                snapshot,
                _stream: None,
                device_sample_rate: 44100,
            };
        };

        let device_sr = default_cfg.sample_rate().0;
        let out_channels = default_cfg.channels() as usize;
        let sample_format = default_cfg.sample_format();
        let config: cpal::StreamConfig = default_cfg.into();

        if let Ok(mut s) = snapshot.lock() {
            s.device_sample_rate = device_sr;
        }

        let snap_cb = Arc::clone(&snapshot);
        let mut state = AudioEngineState::new(device_sr);

        let stream = match sample_format {
            cpal::SampleFormat::F32 => device
                .build_output_stream(
                    &config,
                    move |data: &mut [f32], _| {
                        state.process_commands(&rx);
                        let (pl, pr) = state.render(data, out_channels);
                        if let Ok(mut snap) = snap_cb.try_lock() {
                            snap.is_playing = state.playing;
                            snap.position_seconds = state.pos_frames / state.buf_sr.max(1) as f64;
                            snap.duration_seconds = state.num_frames() as f64 / state.buf_sr.max(1) as f64;
                            snap.peak_l = pl;
                            snap.peak_r = pr;
                            snap.sim_active = state.sim_active;
                            snap.telemetry = state.synth.telemetry.clone();
                        }
                    },
                    |_err| {},
                    None,
                )
                .ok(),
            cpal::SampleFormat::I16 => {
                let mut fbuf = Vec::new();
                device
                    .build_output_stream(
                        &config,
                        move |data: &mut [i16], _| {
                            state.process_commands(&rx);
                            if fbuf.len() < data.len() {
                                fbuf.resize(data.len(), 0.0);
                            }
                            let (pl, pr) = state.render(&mut fbuf[..data.len()], out_channels);
                            for (dst, &src) in data.iter_mut().zip(fbuf.iter()) {
                                *dst = (src.clamp(-1.0, 1.0) * 32767.0) as i16;
                            }
                            if let Ok(mut snap) = snap_cb.try_lock() {
                                snap.is_playing = state.playing;
                                snap.position_seconds = state.pos_frames / state.buf_sr.max(1) as f64;
                                snap.duration_seconds = state.num_frames() as f64 / state.buf_sr.max(1) as f64;
                                snap.peak_l = pl;
                                snap.peak_r = pr;
                                snap.sim_active = state.sim_active;
                                snap.telemetry = state.synth.telemetry.clone();
                            }
                        },
                        |_err| {},
                        None,
                    )
                    .ok()
            }
            _ => None,
        };

        if let Some(ref s) = stream {
            let _ = s.play();
        }

        Self {
            tx,
            snapshot,
            _stream: stream,
            device_sample_rate: device_sr,
        }
    }

    pub fn send(&self, cmd: AudioCommand) {
        let _ = self.tx.send(cmd);
    }

    pub fn snapshot(&self) -> AudioSnapshot {
        self.snapshot.lock().map(|g| g.clone()).unwrap_or_default()
    }
}
