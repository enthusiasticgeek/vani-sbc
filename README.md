# vani-sbc

Bluetooth **SBC** (the A2DP low-complexity subband codec) encoder and
decoder, plus **mSBC** (HFP wideband speech), for the
[vāṇी compiler](https://github.com/enthusiasticgeek/vani-compiler).
Pure vani, heap-free, integer-only fixed point: no floating point, no
allocator, no `extern "C"`. Written for Dhruva OS's A2DP source (playing to
Bluetooth speakers/headsets) and HFP wideband voice.

## Add to your project

```toml
[deps]
sbc = { registry = "kosh", version = "^0.1" }
```

## Use

```vani
let st: [i32; 2048] = [0 as i32; 2048];          // one codec instance
sbc_init(mut ref st, SBC_ROLE_ENC(), SBC_FREQ_44100(), 16, 8,
         SBC_MODE_JOINT(), SBC_ALLOC_LOUDNESS(), 53);
// pcm: sbc_pcm_bytes(st) bytes of interleaved little-endian int16
let n: i64 = sbc_encode(mut ref st, ref pcm, mut ref frame);   // frame bytes

let dec: [i32; 2048] = [0 as i32; 2048];
sbc_init(mut ref dec, SBC_ROLE_DEC(), SBC_FREQ_44100(), 16, 8, SBC_MODE_JOINT(), 0, 53);
let p: i64 = sbc_decode(mut ref dec, ref frame, n, mut ref pcm); // PCM bytes or < 0
```

`sbc_init_msbc(st, role)` sets up mSBC (16 kHz mono, 15 blocks, 8
subbands, bitpool 26, 57-byte frames, sync 0xAD).

## What's included

| Function | |
|---|---|
| `sbc_init`, `sbc_init_msbc` | validate the configuration against the spec, load tables, clear history |
| `sbc_encode` | one frame: analysis filterbank, scale factors, joint-stereo decision, spec bit allocation, quantisation, CRC-8 |
| `sbc_decode` | one frame: header + bitpool-limit + length + CRC validation, dequantisation, joint stereo, synthesis filterbank |
| `sbc_frame_len`, `sbc_pcm_bytes`, `sbc_frame_length_for` | sizes |
| `SBC_FREQ_*`, `SBC_MODE_*`, `SBC_ALLOC_*`, `SBC_ROLE_*`, `SBC_ERR_*` | constants |

All configurations: 16/32/44.1/48 kHz, 4/8/12/16 blocks, 4/8 subbands,
mono / dual channel / stereo / joint stereo, loudness / SNR allocation,
bitpool 2 up to the spec limit (16 x subbands for mono/dual, 32 x subbands
for stereo/joint, at most 250).

## Design / scope decisions

- **Integer fixed point.** Prototype window Q20, cosine matrices Q15,
  subband samples Q8 (relative to one PCM LSB), i64 accumulators. The
  encoder's output quality equals a floating-point spec encoder's to 0.1 dB
  in every tested configuration; the decoder is within 3-5 LSB of BlueZ
  libsbc's.
- **Caller-owned state.** One `[i32; 2048]` (8 KB) per instance holds the
  tables, configuration, filter history (doubled ring buffers, no shifting)
  and per-frame scratch. Buffers are fixed: PCM `[u8; 512]` (largest SBC
  frame's samples), frames `[u8; 1024]` (largest frame is 524 bytes).
- **Bounded cost.** Every loop is bounded by the validated configuration;
  the bit-allocation slice loop also carries a hard 64-round cap. All
  functions carry `#[bounded_stack]` / `#[wcet]` attributes
  (`vanic audit-safety`: full coverage). Worst stack: `sbc_decode` ~1.2 KB.
- **Untrusted input.** Decoder input comes from a radio peer: sync word,
  each header field, the spec bitpool limits, frame length vs bytes
  supplied, and CRC-8 are checked before any sample is produced. Fuzzed
  with 600 corrupted frames and 400 random frames with valid headers and
  CRCs (including all-ones extremes).
- **Not included:** SBC-XQ / non-standard bitpools above the spec limits,
  packet-loss concealment for mSBC (a caller concern), A2DP/RTP media
  packet framing (belongs to the A2DP transport, not the codec), and
  any floating-point path.

## Verifying this package

```sh
vanic run test/host_test.vani            # self-contained: round trip SNR, golden digest, rejection
vanic build test/codec_driver.vani -o /tmp/sbc_driver
python3 test/interop_test.py /tmp/sbc_driver   # needs BlueZ libsbc (libsbc.so.1)
```

`test/interop_test.py` checks, for 8 configurations plus mSBC: vani frames
have the spec length and libsbc accepts every one; decoded SNR within 1 dB
of the floating-point spec encoder (`tools/sbc_ref.py`); vani decoding of
libsbc's frames within 8 LSB of libsbc's decoder; rejection and fuzzing.

`tools/sbc_ref.py` is a floating-point SBC written straight from the
specification (checked against libsbc in both directions);
`tools/gen_tables.py` regenerates `src/tables.vani`.

## License

Apache-2.0. See NOTICE for the origin of the specification tables.
