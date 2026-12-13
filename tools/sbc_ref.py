#!/usr/bin/env python3
"""Reference tooling for vani-sbc (host only, never shipped in the package).

1. A floating-point SBC encoder/decoder written straight from the A2DP
   specification (Appendix B), used to check the spec tables and the
   formulas before they are turned into fixed point.
2. A ctypes wrapper around the system libsbc (BlueZ, libsbc.so.1) -- an
   independent implementation used as the interop reference.

The prototype window tables are the A2DP spec's Section 12.8 values, read
from BlueZ's sbc_tables.h with BlueZ's documented sign changes undone
(tools/spec_tables.py holds the result).
"""
import ctypes
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec_tables import P4, P8  # noqa: E402

FREQS = [16000, 32000, 44100, 48000]
OFFSET4 = [[-1, 0, 0, 0], [-2, 0, 0, 1], [-2, 0, 0, 1], [-2, 0, 0, 1]]
OFFSET8 = [[-2, 0, 0, 0, 0, 0, 0, 1], [-3, 0, 0, 0, 0, 0, 1, 2],
           [-4, 0, 0, 0, 0, 0, 1, 2], [-4, 0, 0, 0, 0, 0, 1, 2]]
MONO, DUAL, STEREO, JOINT = 0, 1, 2, 3
LOUDNESS, SNR = 0, 1


# ---------------------------------------------------------------- CRC-8
def crc8_bits(bits):
    """CRC-8, polynomial x^8+x^4+x^3+x^2+1, initial 0x0F, over a bit list."""
    crc = 0x0F
    for b in bits:
        fb = ((crc >> 7) & 1) ^ b
        crc = (crc << 1) & 0xFF
        if fb:
            crc ^= 0x1D
    return crc


class BitWriter:
    def __init__(self):
        self.bits = []

    def put(self, v, n):
        for i in range(n - 1, -1, -1):
            self.bits.append((v >> i) & 1)

    def bytes(self):
        b = self.bits + [0] * ((-len(self.bits)) % 8)
        return bytes(int("".join(map(str, b[i:i + 8])), 2) for i in range(0, len(b), 8))


class BitReader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def get(self, n):
        v = 0
        for _ in range(n):
            byte = self.data[self.pos >> 3]
            v = (v << 1) | ((byte >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return v


# ------------------------------------------------------- bit allocation
def bit_allocation(sf, nch, nsb, mode, alloc, fidx, bitpool):
    """A2DP spec bit allocation. sf[ch][sb] -> bits[ch][sb]."""
    offs = OFFSET4[fidx] if nsb == 4 else OFFSET8[fidx]
    bits = [[0] * nsb for _ in range(2)]
    bitneed = [[0] * nsb for _ in range(2)]

    def need(ch):
        for sb in range(nsb):
            if alloc == SNR:
                bitneed[ch][sb] = sf[ch][sb]
            elif sf[ch][sb] == 0:
                bitneed[ch][sb] = -5
            else:
                loud = sf[ch][sb] - offs[sb]
                bitneed[ch][sb] = loud // 2 if loud > 0 else loud

    def alloc_over(chs):
        maxneed = max(bitneed[ch][sb] for ch in chs for sb in range(nsb))
        bitcount = 0
        slicecount = 0
        bitslice = maxneed + 1
        while True:
            bitslice -= 1
            bitcount += slicecount
            slicecount = 0
            for ch in chs:
                for sb in range(nsb):
                    n = bitneed[ch][sb]
                    if bitslice + 1 < n < bitslice + 16:
                        slicecount += 1
                    elif n == bitslice + 1:
                        slicecount += 2
            if bitcount + slicecount >= bitpool:
                break
        if bitcount + slicecount == bitpool:
            bitcount += slicecount
            bitslice -= 1
        for ch in chs:
            for sb in range(nsb):
                n = bitneed[ch][sb]
                bits[ch][sb] = 0 if n < bitslice + 2 else min(n - bitslice, 16)
        order = [(ch, sb) for sb in range(nsb) for ch in chs]
        i = 0
        while bitcount < bitpool and i < len(order):
            ch, sb = order[i]
            if 2 <= bits[ch][sb] < 16:
                bits[ch][sb] += 1
                bitcount += 1
            elif bitneed[ch][sb] == bitslice + 1 and bitpool > bitcount + 1:
                bits[ch][sb] = 2
                bitcount += 2
            i += 1
        i = 0
        while bitcount < bitpool and i < len(order):
            ch, sb = order[i]
            if bits[ch][sb] < 16:
                bits[ch][sb] += 1
                bitcount += 1
            i += 1

    for ch in range(nch):
        need(ch)
    if mode in (MONO, DUAL):
        for ch in range(nch):
            alloc_over([ch])
    else:
        alloc_over([0, 1])
    return bits


def frame_length(nch, nsb, nblk, mode, bitpool):
    n = 4 + (4 * nsb * nch) // 8
    if mode in (MONO, DUAL):
        n += (nblk * nch * bitpool + 7) // 8
    elif mode == STEREO:
        n += (nblk * bitpool + 7) // 8
    else:
        n += (nsb + nblk * bitpool + 7) // 8
    return n


# ------------------------------------------------- float analysis/synthesis
class FloatAnalysis:
    def __init__(self, nsb):
        self.M = nsb
        self.C = P4 if nsb == 4 else P8
        self.X = [0.0] * (10 * nsb)

    def block(self, samples):
        M = self.M
        self.X = [0.0] * M + self.X[:-M]
        for i in range(M):
            self.X[M - 1 - i] = samples[i]
        Z = [self.C[i] * self.X[i] for i in range(10 * M)]
        Y = [sum(Z[i + j * 2 * M] for j in range(5)) for i in range(2 * M)]
        return [sum(math.cos((k + 0.5) * (i - M / 2) * math.pi / M) * Y[i] for i in range(2 * M))
                for k in range(M)]


class FloatSynthesis:
    def __init__(self, nsb):
        self.M = nsb
        self.C = P4 if nsb == 4 else P8
        self.V = [0.0] * (20 * nsb)

    def block(self, S):
        M = self.M
        self.V = [0.0] * (2 * M) + self.V[:-2 * M]
        for k in range(2 * M):
            self.V[k] = sum(math.cos((i + 0.5) * (k + M / 2) * math.pi / M) * S[i] for i in range(M))
        U = [0.0] * (10 * M)
        for i in range(5):
            for j in range(M):
                U[i * 2 * M + j] = self.V[i * 4 * M + j]
                U[i * 2 * M + M + j] = self.V[i * 4 * M + 3 * M + j]
        W = [U[i] * self.C[i] * -M for i in range(10 * M)]
        return [sum(W[j + M * i] for i in range(10)) for j in range(M)]


# ------------------------------------------------------ float codec
def float_encode(pcm, nch, fidx, nblk, nsb, mode, alloc, bitpool, msbc=False):
    """pcm: list of frames' worth of interleaved int samples. Returns bytes."""
    an = [FloatAnalysis(nsb) for _ in range(nch)]
    per = nblk * nsb * nch
    out = b""
    for f0 in range(0, len(pcm) - per + 1, per):
        sb = [[[0.0] * nsb for _ in range(nblk)] for _ in range(nch)]
        for blk in range(nblk):
            for ch in range(nch):
                s = [pcm[f0 + (blk * nsb + i) * nch + ch] for i in range(nsb)]
                sb[ch][blk] = an[ch].block(s)
        out += pack_frame(sb, nch, fidx, nblk, nsb, mode, alloc, bitpool, msbc)
    return out


def scalefactor(vals):
    m = max(abs(v) for v in vals)
    s = 0
    while s < 15 and m >= 2.0 ** (s + 1):
        s += 1
    return s


def pack_frame(sb, nch, fidx, nblk, nsb, mode, alloc, bitpool, msbc):
    sf = [[0] * nsb for _ in range(2)]
    join = [0] * nsb
    for ch in range(nch):
        for k in range(nsb):
            sf[ch][k] = scalefactor([sb[ch][b][k] for b in range(nblk)])
    if mode == JOINT:
        for k in range(nsb - 1):
            m = [(sb[0][b][k] + sb[1][b][k]) / 2 for b in range(nblk)]
            s = [(sb[0][b][k] - sb[1][b][k]) / 2 for b in range(nblk)]
            sm, ss = scalefactor(m), scalefactor(s)
            if sm + ss < sf[0][k] + sf[1][k]:
                join[k] = 1
                sf[0][k], sf[1][k] = sm, ss
                for b in range(nblk):
                    sb[0][b][k], sb[1][b][k] = m[b], s[b]
    bits = bit_allocation(sf, nch, nsb, mode, alloc, fidx, bitpool)
    w = BitWriter()
    if msbc:
        w.put(0xAD, 8)
        w.put(0, 16)
    else:
        w.put(0x9C, 8)
        w.put(fidx, 2)
        w.put({4: 0, 8: 1, 12: 2, 16: 3}[nblk], 2)
        w.put(mode, 2)
        w.put(alloc, 1)
        w.put(1 if nsb == 8 else 0, 1)
        w.put(bitpool, 8)
    w.put(0, 8)  # CRC placeholder
    crc_from = len(w.bits)
    if mode == JOINT:
        for k in range(nsb):
            w.put(join[k], 1)
    for ch in range(nch):
        for k in range(nsb):
            w.put(sf[ch][k], 4)
    crc = crc8_bits(w.bits[8:24] + w.bits[crc_from:])
    for i in range(8):
        w.bits[24 + i] = (crc >> (7 - i)) & 1
    for b in range(nblk):
        for ch in range(nch):
            for k in range(nsb):
                n = bits[ch][k]
                if n:
                    levels = (1 << n) - 1
                    q = int((sb[ch][b][k] / 2.0 ** (sf[ch][k] + 1) + 1.0) * levels / 2.0)
                    w.put(min(max(q, 0), levels), n)
    return w.bytes()


def float_decode(data, msbc=False):
    """Returns (interleaved samples, nch)."""
    syn = None
    out = []
    pos = 0
    nch = 1
    while pos + 4 <= len(data):
        r = BitReader(data[pos:])
        sync = r.get(8)
        if msbc:
            assert sync == 0xAD
            r.get(16)
            fidx, nblk, mode, alloc, nsb, bitpool = 0, 15, MONO, LOUDNESS, 8, 26
        else:
            assert sync == 0x9C, hex(sync)
            fidx = r.get(2)
            nblk = [4, 8, 12, 16][r.get(2)]
            mode = r.get(2)
            alloc = r.get(1)
            nsb = 8 if r.get(1) else 4
            bitpool = r.get(8)
        crc = r.get(8)
        nch = 1 if mode == MONO else 2
        if syn is None:
            syn = [FloatSynthesis(nsb) for _ in range(nch)]
        crc_from = r.pos
        join = [0] * nsb
        if mode == JOINT:
            for k in range(nsb):
                join[k] = r.get(1)
        sf = [[0] * nsb for _ in range(2)]
        for ch in range(nch):
            for k in range(nsb):
                sf[ch][k] = r.get(4)
        allbits = [((data[pos + i // 8] >> (7 - i % 8)) & 1) for i in range(r.pos)]
        if crc8_bits(allbits[8:24] + allbits[crc_from:]) != crc:
            raise ValueError("CRC mismatch")
        bits = bit_allocation(sf, nch, nsb, mode, alloc, fidx, bitpool)
        sb = [[[0.0] * nsb for _ in range(nblk)] for _ in range(nch)]
        for b in range(nblk):
            for ch in range(nch):
                for k in range(nsb):
                    n = bits[ch][k]
                    if n:
                        q = r.get(n)
                        sb[ch][b][k] = 2.0 ** (sf[ch][k] + 1) * ((2 * q + 1) / ((1 << n) - 1) - 1)
        for b in range(nblk):
            if mode == JOINT:
                for k in range(nsb):
                    if join[k]:
                        a, d = sb[0][b][k], sb[1][b][k]
                        sb[0][b][k], sb[1][b][k] = a + d, a - d
            outs = [syn[ch].block(sb[ch][b]) for ch in range(nch)]
            for i in range(nsb):
                for ch in range(nch):
                    out.append(outs[ch][i])
        flen = 57 if msbc else frame_length(nch, nsb, nblk, mode, bitpool)
        pos += flen
    return out, nch


# ------------------------------------------------------ libsbc (BlueZ)
class SbcT(ctypes.Structure):
    _fields_ = [("flags", ctypes.c_ulong), ("frequency", ctypes.c_uint8),
                ("blocks", ctypes.c_uint8), ("subbands", ctypes.c_uint8),
                ("mode", ctypes.c_uint8), ("allocation", ctypes.c_uint8),
                ("bitpool", ctypes.c_uint8), ("endian", ctypes.c_uint8),
                ("priv", ctypes.c_void_p), ("priv_alloc_base", ctypes.c_void_p)]


_lib = ctypes.CDLL("libsbc.so.1")
_lib.sbc_encode.restype = ctypes.c_ssize_t
_lib.sbc_decode.restype = ctypes.c_ssize_t


def _new(fidx, nblk, nsb, mode, alloc, bitpool, msbc):
    s = SbcT()
    if msbc:
        _lib.sbc_init_msbc(ctypes.byref(s), 0)
    else:
        _lib.sbc_init(ctypes.byref(s), 0)
        s.frequency = fidx
        s.blocks = {4: 0, 8: 1, 12: 2, 16: 3}[nblk]
        s.subbands = 1 if nsb == 8 else 0
        s.mode = mode
        s.allocation = alloc
        s.bitpool = bitpool
    s.endian = 0  # little-endian PCM
    return s


def libsbc_encode(pcm_bytes, fidx, nblk, nsb, mode, alloc, bitpool, msbc=False):
    s = _new(fidx, nblk, nsb, mode, alloc, bitpool, msbc)
    out = b""
    pos = 0
    obuf = ctypes.create_string_buffer(1024)
    written = ctypes.c_ssize_t(0)
    while pos < len(pcm_bytes):
        chunk = pcm_bytes[pos:]
        n = _lib.sbc_encode(ctypes.byref(s), chunk, len(chunk), obuf, 1024, ctypes.byref(written))
        if n <= 0:
            break
        out += obuf.raw[:written.value]
        pos += n
    _lib.sbc_finish(ctypes.byref(s))
    return out


def libsbc_decode(frames, msbc=False):
    s = _new(2, 16, 8, JOINT, LOUDNESS, 32, msbc)
    out = b""
    pos = 0
    obuf = ctypes.create_string_buffer(8192)
    written = ctypes.c_size_t(0)
    while pos < len(frames):
        chunk = frames[pos:]
        n = _lib.sbc_decode(ctypes.byref(s), chunk, len(chunk), obuf, 8192, ctypes.byref(written))
        if n <= 0:
            raise ValueError("libsbc decode error %d at %d" % (n, pos))
        out += obuf.raw[:written.value]
        pos += n
    _lib.sbc_finish(ctypes.byref(s))
    return out


# ------------------------------------------------------ helpers
def s16le(samples):
    import struct
    return struct.pack("<%dh" % len(samples), *[max(-32768, min(32767, int(round(v)))) for v in samples])


def from_s16le(b):
    import struct
    return list(struct.unpack("<%dh" % (len(b) // 2), b))


def test_signal(n, nch, fs, seed=1):
    """Two tones + a chirp per channel, ~-6 dBFS, deterministic."""
    import random
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        t = i / fs
        for ch in range(nch):
            f1 = 440.0 * (ch + 1)
            v = 9000 * math.sin(2 * math.pi * f1 * t) + 6000 * math.sin(2 * math.pi * (300 + 3000 * t) * t * (ch + 1))
            v += rnd.uniform(-300, 300)
            out.append(v)
    return out


def snr_db(ref, test, delay, nch, skip=0):
    """SNR of test vs ref shifted by `delay` sample-frames."""
    sig = noise = 0.0
    for i in range(skip * nch, len(ref) - delay * nch):
        j = i + delay * nch
        if j >= len(test):
            break
        sig += ref[i] ** 2
        noise += (ref[i] - test[j]) ** 2
    return 10 * math.log10(sig / max(noise, 1e-9))


def best_delay(ref, test, nch, maxd=200, skip=300):
    return max(range(maxd), key=lambda d: snr_db(ref, test, d, nch, skip))


if __name__ == "__main__":
    # Self-check of the spec reference against libsbc, both directions.
    cases = [(2, 16, 8, JOINT, LOUDNESS, 35), (2, 16, 8, STEREO, SNR, 53), (0, 8, 4, MONO, LOUDNESS, 20),
             (3, 12, 4, DUAL, SNR, 30)]
    for fidx, nblk, nsb, mode, alloc, bp in cases:
        nch = 1 if mode == MONO else 2
        fs = FREQS[fidx]
        sig = test_signal(nblk * nsb * 40, nch, fs)
        ours = float_encode(sig, nch, fidx, nblk, nsb, mode, alloc, bp)
        dec = from_s16le(libsbc_decode(ours))
        d = best_delay(sig, dec, nch)
        theirs = libsbc_encode(s16le(sig), fidx, nblk, nsb, mode, alloc, bp)
        ref_dec = from_s16le(libsbc_decode(theirs))
        fdec, _ = float_decode(theirs)
        diff = max(abs(a - b) for a, b in zip(ref_dec, fdec))
        print("fs %d blk %d sb %d mode %d alloc %d bp %d: float-enc->libsbc-dec SNR %.1f dB (delay %d);"
              " libsbc-enc frames %s; float-dec vs libsbc-dec max diff %.2f" % (
                  fs, nblk, nsb, mode, alloc, bp, snr_db(sig, dec, d, nch, 300), d,
                  "same len" if len(theirs) == len(ours) else "len %d vs %d" % (len(theirs), len(ours)), diff))
    sig = test_signal(15 * 8 * 30, 1, 16000)
    m = libsbc_encode(s16le(sig), 0, 15, 8, MONO, LOUDNESS, 26, msbc=True)
    print("mSBC libsbc frame bytes", len(m), "first", m[:4].hex())
