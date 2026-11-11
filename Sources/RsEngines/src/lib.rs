// SPDX-License-Identifier: Apache-2.0
//
// NAMBench's variant for NeuralAmpModeler-rs, behind the same C API every other
// engine in this project exports (Sources/Shim/nam_bench_shim.h).
//
// This is deliberately a *shim*, not a second benchmark driver. The protocol —
// warm-up, timing window, tightest-70% selection, spread test, parity — stays
// in Tools/nb_protocol.h and runs in the C++ driver, so the Rust engine is
// measured in the same process, against the same buffers, through the same
// arithmetic as every other variant. What is here is only the four things the
// driver needs: select a submodel, build it, reset it, run a pass and time it.
//
// Two boundary decisions are worth stating because they are visible in the
// number:
//
//   * The driver's buffers are f64, because NeuralAmpModelerCore is f64. The
//     Rust engine is f32, so a conversion has to happen somewhere. It happens
//     *outside* the timed region: the whole input is converted once before the
//     clock starts, and the output is converted back after it stops. Charging
//     the engine for the harness's choice of sample type would understate it by
//     an amount that has nothing to do with the engine. On the committed DI the
//     conversion is exact anyway — int16/32768 is dyadic — so this is about the
//     type, not about rounding.
//
//   * The engine is asked for a mono model (`dual_mono = false`). The crate's
//     default feature makes L and R into two independent inference instances,
//     which is right for a stereo host and would make this a measurement of two
//     instances against one. The comparison NAMBench publishes is one model, one
//     pass, and this is that.
//
// Parity is checked by the driver, not here: it compares this engine's output
// against a2_fast's over the whole input, in dB below signal, exactly as it does
// for the other variants.

use std::ffi::{c_char, c_void};
use std::ptr;
use std::slice;
use std::time::Instant;

use neural_amp_modeler_rs::common::diagnostics::SystemSnapshot;
use neural_amp_modeler_rs::loader::{LoadOptions, load_and_build_model_from_bytes_named};
use neural_amp_modeler_rs::models::{NamModel, StaticModel};

use serde_json::Value;

/// Matches NbEngineRs in Sources/Shim/nam_bench_shim.h.
const NB_ENGINE_RS: i32 = 9;

/// Matches NbSubmodel in Sources/Shim/nam_bench_shim.h.
const NB_SUBMODEL_NARROWEST: i32 = 1;
const NB_SUBMODEL_INDEX: i32 = 2;

/// What the driver knows about a model after probing it.
///
/// Field order and types are the C struct's; `#[repr(C)]` is what makes it the
/// same struct rather than merely a similar one.
#[repr(C)]
pub struct NbProbe {
    engine: i32,
    channels: i32,
    sample_rate: f64,
    submodel_index: i32,
    submodel_count: i32,
    submodel_max_value: f64,
}

struct Handle {
    pair: neural_amp_modeler_rs::loader::LoadedModelPair,
    channels: i32,
    sample_rate: f64,
    block: usize,
    /// Whole-file scratch, reused across passes. Grown outside the timed region
    /// on the first call, never during it.
    in_f32: Vec<f32>,
    out_f32: Vec<f32>,
}

fn set_error(err: *mut c_char, err_len: usize, message: &str) {
    if err.is_null() || err_len == 0 {
        return;
    }
    let bytes = message.as_bytes();
    let n = bytes.len().min(err_len - 1);
    // SAFETY: err is non-null and err_len > 0, so the caller supplied at least
    // n + 1 writable bytes. The bytes come from a &str, which is readable for n.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), err as *mut u8, n);
        *err.add(n) = 0;
    }
}

/// Pick one submodel out of a .nam, the way the C++ shim does: by max_value for
/// widest/narrowest, by position only when the caller asked for an index.
///
/// Returns the selected model's JSON, which is a complete top-level .nam except
/// that its layers carry no `slimmable` object — so handing it to the loader is
/// the same thing the C++ side hands to get_dsp.
fn select_model(root: &Value, mode: i32, index: i32) -> Result<(Vec<u8>, i32, i32, f64), String> {
    if let Some(submodels) = root
        .get("config")
        .and_then(|c| c.get("submodels"))
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        let count = submodels.len() as i32;
        let mut chosen: Option<(usize, f64)> = None;

        if mode == NB_SUBMODEL_INDEX {
            if index < 0 || index >= count {
                return Err(format!(
                    "submodel index {index} is out of range (container has {count})"
                ));
            }
            let entry = &submodels[index as usize];
            if entry.get("model").is_none() {
                return Err(format!("submodel {index} has no \"model\" object"));
            }
            chosen = Some((
                index as usize,
                entry.get("max_value").and_then(Value::as_f64).unwrap_or(0.0),
            ));
        } else {
            let widest = mode != NB_SUBMODEL_NARROWEST;
            let mut best = if widest {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            for (i, entry) in submodels.iter().enumerate() {
                if entry.get("model").is_none() {
                    continue;
                }
                let value = entry
                    .get("max_value")
                    .and_then(Value::as_f64)
                    .unwrap_or(if widest { f64::NEG_INFINITY } else { f64::INFINITY });
                if (widest && value > best) || (!widest && value < best) {
                    best = value;
                    chosen = Some((i, value));
                }
            }
            if chosen.is_none() {
                return Err(
                    "container has a submodels array but no entry with a \"model\" object"
                        .to_string(),
                );
            }
        }

        let (chosen_index, max_value) = chosen.expect("checked non-empty above");
        let model = submodels[chosen_index]
            .get("model")
            .expect("selected entries have a model");
        let bytes =
            serde_json::to_vec(model).map_err(|e| format!("could not re-serialise submodel: {e}"))?;
        return Ok((bytes, chosen_index as i32, count, max_value));
    }

    if mode == NB_SUBMODEL_INDEX && index > 0 {
        return Err(format!(
            "this .nam is not a container, so submodel index {index} does not exist"
        ));
    }
    let bytes = serde_json::to_vec(root).map_err(|e| format!("could not re-serialise model: {e}"))?;
    Ok((bytes, -1, 0, 0.0))
}

fn build(model_bytes: &[u8], block: usize) -> Result<Handle, String> {
    let sys = SystemSnapshot::capture();
    // Skip the loader's own prewarm: the benchmark's warm-up loop runs the whole
    // file repeatedly, which settles more than prewarm() does. This mirrors the
    // C++ shim's DspLoadOptions{prewarm = false}.
    let options = LoadOptions::new().with_prewarm(Some(false));
    let mut pair =
        load_and_build_model_from_bytes_named(model_bytes, "<nambench>", &sys, false, options)
            .map_err(|e| format!("load failed: {e}"))?;

    // NAMBench's A2 line-up is the static A2 kernels. A dynamic fallback here
    // would be a different kernel, and reporting it as the one under test is
    // exactly the silent-fallthrough mistake the driver refuses for a2_planar.
    let channels = match pair.model_l.as_deref() {
        Some(StaticModel::WavenetA2Full(_)) => 8,
        Some(StaticModel::WavenetA2Lite(_)) => 3,
        Some(other) => {
            return Err(format!(
                "NeuralAmpModeler-rs routed this shape to {}, not to its static A2 path \
                 (8 channels: WavenetA2Full, 3 channels: WavenetA2Lite). Refusing to \
                 measure a kernel other than the one named.",
                other_topology(other)
            ));
        }
        None => return Err("loader returned no left-channel model".to_string()),
    };

    let model = pair.model_l.as_mut().expect("checked above");
    model.set_prewarm_on_reset(false);
    model
        .set_max_buffer_size(block)
        .map_err(|e| format!("set_max_buffer_size failed: {e}"))?;
    let sample_rate = if pair.sample_rate > 0 {
        pair.sample_rate as f64
    } else {
        48_000.0
    };
    model
        .reset(sample_rate as u32, block)
        .map_err(|e| format!("reset failed: {e}"))?;

    Ok(Handle {
        pair,
        channels,
        sample_rate,
        block,
        in_f32: vec![0.0; block],
        out_f32: vec![0.0; block],
    })
}

fn other_topology(model: &StaticModel) -> &'static str {
    match model {
        StaticModel::WavenetStandard(_) => "WaveNet Standard",
        StaticModel::WavenetLite(_) => "WaveNet Lite",
        StaticModel::WavenetFeather(_) => "WaveNet Feather",
        StaticModel::WavenetNano(_) => "WaveNet Nano",
        StaticModel::WavenetA2Dyn(_) => "the dynamic A2 fallback",
        StaticModel::WavenetA2Cascade(_) => "A2 Cascade",
        StaticModel::WavenetDyn(_) => "the dynamic WaveNet fallback",
        StaticModel::Container(_) => "a SlimmableContainer",
        _ => "a non-WaveNet model",
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_variant_name() -> *const c_char {
    c"a2_rs".as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_has_fused() -> i32 {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_probe(
    nam: *const u8,
    len: usize,
    mode: i32,
    index: i32,
    out: *mut NbProbe,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    if nam.is_null() || len == 0 || out.is_null() {
        set_error(err, err_len, "probe: null or empty input");
        return 1;
    }
    // SAFETY: the driver passes the bytes it read from the .nam, len bytes.
    let bytes = unsafe { slice::from_raw_parts(nam, len) };
    let root: Value = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(e) => {
            set_error(err, err_len, &format!("probe failed: {e}"));
            return 1;
        }
    };
    let (model_bytes, idx, count, max_value) = match select_model(&root, mode, index) {
        Ok(v) => v,
        Err(e) => {
            set_error(err, err_len, &e);
            return 1;
        }
    };
    // Build rather than infer the channel count: the engine's own dispatcher is
    // the authority on which kernel it will run, which is the principle every
    // other variant here follows.
    let handle = match build(&model_bytes, 64) {
        Ok(h) => h,
        Err(e) => {
            set_error(err, err_len, &e);
            return 1;
        }
    };
    let probe = NbProbe {
        engine: NB_ENGINE_RS,
        channels: handle.channels,
        sample_rate: handle.sample_rate,
        submodel_index: idx,
        submodel_count: count,
        submodel_max_value: max_value,
    };
    // SAFETY: out is non-null, so it points at a full NbProbe the driver owns.
    unsafe { ptr::write(out, probe) };
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_create(
    nam: *const u8,
    len: usize,
    mode: i32,
    index: i32,
    block_size: i32,
    err: *mut c_char,
    err_len: usize,
) -> *mut c_void {
    if nam.is_null() || len == 0 {
        set_error(err, err_len, "create: null or empty input");
        return ptr::null_mut();
    }
    if block_size <= 0 {
        set_error(err, err_len, "create: blockSize must be positive");
        return ptr::null_mut();
    }
    // SAFETY: the driver passes len readable bytes.
    let bytes = unsafe { slice::from_raw_parts(nam, len) };
    let root: Value = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(e) => {
            set_error(err, err_len, &format!("create failed: {e}"));
            return ptr::null_mut();
        }
    };
    let (model_bytes, _, _, _) = match select_model(&root, mode, index) {
        Ok(v) => v,
        Err(e) => {
            set_error(err, err_len, &e);
            return ptr::null_mut();
        }
    };
    match build(&model_bytes, block_size as usize) {
        Ok(handle) => Box::into_raw(Box::new(handle)) as *mut c_void,
        Err(e) => {
            set_error(err, err_len, &e);
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_destroy(model: *mut c_void) {
    if model.is_null() {
        return;
    }
    // SAFETY: model came from Box::into_raw in nb_rs_create and is destroyed once.
    drop(unsafe { Box::from_raw(model as *mut Handle) });
}

#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_engine(model: *const c_void) -> i32 {
    if model.is_null() {
        return 0;
    }
    NB_ENGINE_RS
}

#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_channels(model: *const c_void) -> i32 {
    if model.is_null() {
        return 0;
    }
    // SAFETY: model is a live Handle, as everywhere above.
    unsafe { (*(model as *const Handle)).channels }
}

#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_sample_rate(model: *const c_void) -> f64 {
    if model.is_null() {
        return 0.0;
    }
    // SAFETY: model is a live Handle.
    unsafe { (*(model as *const Handle)).sample_rate }
}

#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_reset(model: *mut c_void, sample_rate: f64, block_size: i32) {
    if model.is_null() || block_size <= 0 {
        return;
    }
    // SAFETY: model is a live Handle.
    let handle = unsafe { &mut *(model as *mut Handle) };
    handle.block = block_size as usize;
    handle.in_f32.resize(handle.block, 0.0);
    handle.out_f32.resize(handle.block, 0.0);
    let rate = if sample_rate > 0.0 {
        sample_rate as u32
    } else {
        handle.sample_rate as u32
    };
    if let Some(m) = handle.pair.model_l.as_mut() {
        // Never prewarms: the driver's reset is "put the subject back to a known
        // state", and prewarm would make it a measurement of its own.
        m.set_prewarm_on_reset(false);
        let _ = m.set_max_buffer_size(handle.block);
        let _ = m.reset(rate, handle.block);
    }
}

/// Run `frames` samples through the model in fixed-size blocks and return the
/// elapsed nanoseconds *of the block loop only*.
///
/// Input conversion and output conversion are outside the clock. See the module
/// comment for why.
#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_process(
    model: *mut c_void,
    input: *const f64,
    frames: usize,
    out: *mut f64,
    out_checksum: *mut f64,
) -> u64 {
    if model.is_null() || input.is_null() || frames == 0 {
        return 0;
    }
    // SAFETY: model is a live Handle and input covers frames samples.
    let handle = unsafe { &mut *(model as *mut Handle) };
    let Handle {
        pair,
        block,
        in_f32,
        out_f32,
        ..
    } = handle;
    let Some(m) = pair.model_l.as_mut() else {
        return 0;
    };

    // SAFETY: input covers frames elements.
    let src = unsafe { slice::from_raw_parts(input, frames) };
    in_f32.clear();
    in_f32.resize(frames, 0.0);
    for (dst, s) in in_f32.iter_mut().zip(src) {
        *dst = *s as f32;
    }
    out_f32.clear();
    out_f32.resize(frames, 0.0);

    // Denormals: the engine assumes FTZ/DAZ, exactly as the C++ shim's
    // denormals_disable() asserts the same policy for NeuralAmpModelerCore.
    // SAFETY: this only changes the calling thread's FP control register.
    unsafe { neural_amp_modeler_rs::math::common::set_daz_ftz() };

    let block = *block;
    let start = Instant::now();
    let mut offset = 0usize;
    while offset < frames {
        let n = block.min(frames - offset);
        m.process(&in_f32[offset..offset + n], &mut out_f32[offset..offset + n]);
        offset += n;
    }
    let elapsed = start.elapsed().as_nanos() as u64;

    if !out.is_null() {
        // SAFETY: out covers frames elements, as the driver guarantees.
        let dst = unsafe { slice::from_raw_parts_mut(out, frames) };
        for (d, s) in dst.iter_mut().zip(out_f32.iter()) {
            *d = *s as f64;
        }
    }
    if !out_checksum.is_null() {
        let mut sum = 0.0f64;
        for &s in out_f32.iter() {
            sum += s as f64;
        }
        // SAFETY: out_checksum is non-null and points at one f64.
        unsafe { *out_checksum = sum };
    }
    elapsed
}

/// One untimed f32 block, the way a plugin's render callback calls it. The pass
/// above is what the benchmark reports; this exists because the API every other
/// variant exports has it.
#[unsafe(no_mangle)]
pub extern "C" fn nb_rs_process_block(
    model: *mut c_void,
    input: *const f32,
    out: *mut f32,
    frames: i32,
) -> i32 {
    if model.is_null() || input.is_null() || out.is_null() || frames <= 0 {
        return 1;
    }
    // SAFETY: model is a live Handle; both buffers cover frames elements.
    let handle = unsafe { &mut *(model as *mut Handle) };
    let Some(m) = handle.pair.model_l.as_mut() else {
        return 1;
    };
    let frames = frames as usize;
    let src = unsafe { slice::from_raw_parts(input, frames) };
    let dst = unsafe { slice::from_raw_parts_mut(out, frames) };
    // SAFETY: as in process; this only changes this thread's FP control register.
    unsafe { neural_amp_modeler_rs::math::common::set_daz_ftz() };
    m.process(src, dst);
    0
}
