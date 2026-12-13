#!/usr/bin/env python3
"""vani-sbc interop test against an independent implementation (BlueZ
libsbc, via ctypes) and the floating-point spec reference (tools/sbc_ref.py).

For each configuration:
  encoder: vani frames have the spec length, libsbc accepts every one
           (sync, header, CRC, bit allocation), and the decoded audio's SNR
           is within 1 dB of the floating-point spec encoder's.
  decoder: vani decoding of libsbc's frames matches libsbc's own decoder to
           within MAX_DIFF LSB per sample.
  robustness: bad sync, bad CRC, truncated frame, out-of-spec bitpool and
           random garbage are rejected (never crash, never output samples).

Usage: python3 test/interop_test.py <path to built test/codec_driver.vani>
"""
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import sbc_ref as R  # noqa: E402

MAX_DIFF = 8   # LSB, vani decoder vs libsbc decoder (both fixed point)
DRIVER = sys.argv[1]
fails = 0


def check(cond, label):
    global fails
    print(("[PASS] " if cond else "[FAIL] ") + label, flush=True)
    if not cond:
        fails += 1


def run(head, lines):
    inp = head + "\n" + "".join(l.hex() + "\n" for l in lines) + "end\n"
    out = subprocess.run([DRIVER], input=inp.encode(), capture_output=True, timeout=600).stdout.decode()
    toks = out.split("\n")
    assert toks[0].startswith("INIT"), out[:200]
    init = int(toks[0].split()[1])
    res = []
    i = 1
    while i < len(toks) and toks[i]:
        t = toks[i].split()
        if t[0] == "ERR":
            res.append(int(t[1]))
            i += 1
            continue
        n = int(t[1])
        words = [int(x) for x in toks[i + 1:i + 1 + (n + 5) // 6]]
        b = b"".join(w.to_bytes(6, "big") for w in words)[:n]
        res.append(b)
        i += 1 + (n + 5) // 6
    return init, res


def frames_of(data, msbc=False):
    out = []
    pos = 0
    while pos < len(data):
        if msbc:
            n = 57
        else:
            h1 = data[pos + 1]
            nblk = (((h1 >> 6) & 0) + ((h1 >> 4) & 3) + 1) * 4
            mode = (h1 >> 2) & 3
            nsb = 8 if h1 & 1 else 4
            nch = 1 if mode == R.MONO else 2
            n = R.frame_length(nch, nsb, nblk, mode, data[pos + 2])
        out.append(data[pos:pos + n])
        pos += n
    return out


CASES = [  # fidx, blocks, subbands, mode, alloc, bitpool
    (2, 16, 8, R.JOINT, R.LOUDNESS, 53),   # A2DP "high quality" 44.1k
    (2, 16, 8, R.JOINT, R.LOUDNESS, 35),   # A2DP "middle quality"
    (3, 16, 8, R.STEREO, R.SNR, 51),
    (1, 8, 4, R.MONO, R.LOUDNESS, 24),
    (0, 4, 4, R.DUAL, R.SNR, 12),
    (3, 12, 8, R.MONO, R.SNR, 128),        # mono at the bitpool limit
    (2, 16, 8, R.JOINT, R.SNR, 250),       # joint at the absolute limit
    (2, 16, 4, R.JOINT, R.LOUDNESS, 2),    # minimum bitpool
]

for fidx, nblk, nsb, mode, alloc, bp in CASES:
    nch = 1 if mode == R.MONO else 2
    fs = R.FREQS[fidx]
    per = nblk * nsb * nch
    sig = R.test_signal(per * 60 // nch, nch, fs, seed=fidx * 7 + bp)
    pcm = R.s16le(sig)
    label = "fs %d blk %d sb %d mode %d alloc %d bp %d" % (fs, nblk, nsb, mode, alloc, bp)
    chunks = [pcm[i:i + per * 2] for i in range(0, len(pcm) - per * 2 + 1, per * 2)]
    init, frames = run("enc %d %d %d %d %d %d" % (fidx, nblk, nsb, mode, alloc, bp), chunks)
    check(init == 0 and all(isinstance(f, bytes) for f in frames), label + ": encoder init + all frames")
    flen = R.frame_length(nch, nsb, nblk, mode, bp)
    check(all(len(f) == flen for f in frames), label + ": frame length %d" % flen)
    stream = b"".join(frames)
    try:
        dec = R.from_s16le(R.libsbc_decode(stream))
        ok = True
    except ValueError as e:
        ok = False
        print("   ", e)
    check(ok, label + ": libsbc accepts every vani frame")
    if ok:
        ref_frames = R.float_encode(R.from_s16le(pcm), nch, fidx, nblk, nsb, mode, alloc, bp)
        ref_dec = R.from_s16le(R.libsbc_decode(ref_frames))
        d = R.best_delay(sig, ref_dec, nch)
        snr_v = R.snr_db(sig, dec, d, nch, 300)
        snr_f = R.snr_db(sig, ref_dec, d, nch, 300)
        check(snr_v > snr_f - 1.0, label + ": SNR vani %.1f dB vs float spec encoder %.1f dB" % (snr_v, snr_f))
    # decoder
    theirs = R.libsbc_encode(pcm, fidx, nblk, nsb, mode, alloc, bp)
    tframes = frames_of(theirs)
    ref = R.from_s16le(R.libsbc_decode(theirs))
    init, outs = run("dec", tframes)
    okd = init == 0 and all(isinstance(o, bytes) for o in outs)
    check(okd, label + ": vani decodes every libsbc frame")
    if okd:
        mine = R.from_s16le(b"".join(outs))
        diff = max(abs(a - b) for a, b in zip(ref, mine))
        check(len(mine) == len(ref) and diff <= MAX_DIFF,
              label + ": vani decoder vs libsbc max diff %d LSB (%d samples)" % (diff, len(mine)))

# mSBC both ways
sig = R.test_signal(120 * 40, 1, 16000, seed=99)
pcm = R.s16le(sig)
init, frames = run("encm", [pcm[i:i + 240] for i in range(0, len(pcm), 240)])
check(init == 0 and all(isinstance(f, bytes) and len(f) == 57 and f[0] == 0xAD for f in frames),
      "mSBC encoder: 57-byte frames, sync 0xAD")
dec = R.from_s16le(R.libsbc_decode(b"".join(frames), msbc=True))
d = R.best_delay(sig, dec, 1)
check(R.snr_db(sig, dec, d, 1, 300) > 25, "mSBC: libsbc decodes vani frames, SNR %.1f dB" % R.snr_db(sig, dec, d, 1, 300))
theirs = R.libsbc_encode(pcm, 0, 15, 8, R.MONO, R.LOUDNESS, 26, msbc=True)
ref = R.from_s16le(R.libsbc_decode(theirs, msbc=True))
init, outs = run("decm", frames_of(theirs, msbc=True))
mine = R.from_s16le(b"".join(o for o in outs if isinstance(o, bytes)))
diff = max(abs(a - b) for a, b in zip(ref, mine)) if mine else 99999
check(len(mine) == len(ref) and diff <= MAX_DIFF, "mSBC decoder vs libsbc max diff %d LSB" % diff)

# robustness
good = frames_of(R.libsbc_encode(pcm[:4096] * 4, 2, 16, 8, R.JOINT, R.LOUDNESS, 35))[0]
bad_sync = b"\x9d" + good[1:]
bad_crc = good[:3] + bytes([good[3] ^ 0x01]) + good[4:]
short = good[:len(good) - 1]
bp_mono = bytearray(good)
bp_mono[1] = (bp_mono[1] & ~0x0C) | (R.MONO << 2)   # mono, 8 subbands -> bitpool max 128
bp_mono[2] = 200
init, outs = run("dec", [bad_sync, bad_crc, short, bytes(bp_mono), b"\x9c"])
check(outs == [-2, -5, -4, -3, -4], "rejects bad sync/CRC/short/bitpool/1-byte: %s" % outs)
rnd = random.Random(5)
garbage = []
for _ in range(300):
    g = bytearray(good)
    for _ in range(rnd.randint(1, 12)):
        g[rnd.randrange(1, len(g))] = rnd.randrange(256)
    garbage.append(bytes(g[:rnd.randint(1, len(g))]))
garbage += [bytes([0x9C] + [rnd.randrange(256) for _ in range(rnd.randint(1, 600))]) for _ in range(300)]
init, outs = run("dec", garbage)
check(len(outs) == len(garbage), "600 corrupted/random frames: no crash (%d results, %d rejected)" % (
    len(outs), sum(1 for o in outs if isinstance(o, int))))

# Valid-looking frames (every header field in range, correct CRC) with
# random scale factors and payload: they reach dequantisation and
# synthesis, including scale factor 15 with 16-bit codes (largest values).
def random_valid_frame(rnd):
    fidx = rnd.randrange(4)
    nblk = rnd.choice([4, 8, 12, 16])
    nsb = rnd.choice([4, 8])
    mode = rnd.randrange(4)
    alloc = rnd.randrange(2)
    nch = 1 if mode == R.MONO else 2
    bp = rnd.randint(2, min(250, (16 if mode in (R.MONO, R.DUAL) else 32) * nsb))
    w = R.BitWriter()
    w.put(0x9C, 8)
    w.put(fidx, 2)
    w.put(nblk // 4 - 1, 2)
    w.put(mode, 2)
    w.put(alloc, 1)
    w.put(1 if nsb == 8 else 0, 1)
    w.put(bp, 8)
    w.put(0, 8)
    nb = (nsb if mode == R.JOINT else 0) + 4 * nsb * nch
    extreme = rnd.random() < 0.3
    for _ in range(nb):
        w.bits.append(1 if extreme else rnd.randrange(2))
    crc = R.crc8_bits(w.bits[8:24] + w.bits[32:])
    for i in range(8):
        w.bits[24 + i] = (crc >> (7 - i)) & 1
    n = R.frame_length(nch, nsb, nblk, mode, bp)
    body = w.bytes()
    return body + bytes((0xFF if extreme else rnd.randrange(256)) for _ in range(n - len(body)))


rnd = random.Random(11)
valid = [random_valid_frame(rnd) for _ in range(400)]
init, outs = run("dec", valid)
decoded = [o for o in outs if isinstance(o, bytes)]
check(len(outs) == len(valid) and len(decoded) == len(valid),
      "400 random valid-CRC frames (incl. all-ones extremes) all decode, no crash: %d/%d" % (len(decoded), len(valid)))
print("PASS" if fails == 0 else "FAIL (%d)" % fails)
sys.exit(1 if fails else 0)
