#!/usr/bin/env python3
"""Generate src/kernels.vani: the SBC filterbank inner loops, fully unrolled
with literal coefficients (2026-12-13).

Why: on the Raspberry Pi 1 the generic loops in lib.vani cost ~200 cycles
per multiply-accumulate (checked 64-bit index and overflow arithmetic, a
bounds check per table read) -- encoding 44.1 kHz stereo took 66% of the
CPU. Here every coefficient is a literal, every sum uses wrapping
arithmetic whose range is proven below (asserts), and the cosine matrices
are folded by their symmetries:

  analysis  S[k] = sum_{i<2M} A[k][i] Y[i],  A[k][i] = cos((k+1/2)(i-M/2)pi/M)
            A is even about i = M/2 and odd about i = 3M/2 (column 3M/2 is
            zero), so 2M inputs fold into M terms: an M x M product.
  synthesis V[k] = sum_{i<M} N[k][i] S[i],   N[k][i] = cos((i+1/2)(k+M/2)pi/M)
            rows repeat or are negated (k+M/2 and 4M-(k+M/2) equal, and
            2M-(k+M/2) negated): only the distinct rows are computed.

Fixed point:
  analysis : X (PCM) x C (Q15) summed in i32 (|sum| < 2^31, asserted),
             -> Y (Q12, rounded), folded and multiplied by cos (Q15) in i64,
             -> S (Q8, rounded)
  synthesis: S (Q8) x cos (Q15) in i64 -> V (Q8, rounded);
             V (Q8) x C (Q15) x -M in i64 -> PCM (rounded, clamped)
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec_tables import P4, P8  # noqa: E402

out = []
emit = out.append


def lit32(v):
    return f"({v} as i32)" if v >= 0 else f"(0 - {-v}) as i32"


def lit64(v):
    return f"({v} as i64)" if v >= 0 else f"(0 - {-v})"


def wsum(terms, ty):
    """nested wrapping_add over a list of expressions"""
    if not terms:
        return f"(0 as {ty})"
    e = terms[0]
    for t in terms[1:]:
        e = f"wrapping_add({e}, {t})"
    return e


def gen_analysis(M):
    C = P4 if M == 4 else P8
    C15 = [round(c * 32768) for c in C]
    # i32 range: |sum_t C15[i+2Mt] * X| with |X| <= 32768
    for i in range(2 * M):
        bound = sum(abs(C15[i + 2 * M * t]) for t in range(5)) * 32768 + 4
        assert bound < 2 ** 31, (M, i, bound)
    terms = [[M // 2, None, 1]] + [[M // 2 - d, M // 2 + d, 1] for d in range(1, M // 2 + 1)] \
        + [[3 * M // 2 - e, 3 * M // 2 + e, -1] for e in range(1, M // 2)]
    A = [[math.cos((k + .5) * (i - M / 2) * math.pi / M) for i in range(2 * M)] for k in range(M)]
    cos15 = [[round(A[k][terms[j][0]] * 32768) for j in range(M)] for k in range(M)]
    # i64 range: |Y| < 2^28 (Q12 of < 2^16 PCM units), fold < 2^29, x 2^15 x M terms: far below 2^63
    emit(f"// analysis, {M} subbands: X at st[b .. b+{10 * M}) (newest first), S (Q8) -> st[so .. so+{M})")
    emit("#[bounded_stack(bytes = 512)]")
    emit(f"fn sbc_an{M}(st: mut ref [i32; 2048], b: i64, so: i64) {{")
    # The extreme indices first: their bounds checks trap on a bad caller as
    # before, and afterwards 0 <= b <= 2048-10M (and the same for so) is a
    # dominating fact, so an optimiser can prove every access below in range.
    emit(f"  let _blo: i32 = st[b];")
    emit(f"  let _bhi: i32 = st[b + {10 * M - 1}];")
    emit(f"  let _slo: i32 = st[so];")
    emit(f"  let _shi: i32 = st[so + {M - 1}];")
    for i in range(2 * M):
        if i == 3 * M // 2:
            continue                       # column 3M/2 of A is zero
        prods = []
        for t in range(5):
            idx = i + 2 * M * t
            if C15[idx] != 0:
                prods.append(f"wrapping_mul(st[b + {idx}], {lit32(C15[idx])})")
        emit(f"  let y{i}: i64 = ({wsum(prods + ['(4 as i32)'], 'i32')} >> (3 as i32)) as i64;")
    for j, (a, b2, sgn) in enumerate(terms):
        if b2 is None:
            emit(f"  let t{j}: i64 = y{a};")
        elif sgn > 0:
            emit(f"  let t{j}: i64 = wrapping_add(y{a}, y{b2});")
        else:
            emit(f"  let t{j}: i64 = wrapping_sub(y{a}, y{b2});")
    for k in range(M):
        prods = [f"wrapping_mul(t{j}, {lit64(cos15[k][j])})" for j in range(M) if cos15[k][j] != 0]
        emit(f"  st[so + {k}] = ({wsum(prods + ['(262144 as i64)'], 'i64')} >> (19 as i64)) as i32;")
    emit("}")
    emit("")


def gen_synthesis(M):
    C = P4 if M == 4 else P8
    C15 = [round(c * 32768) for c in C]
    N = [[math.cos((i + .5) * (k + M / 2) * math.pi / M) for i in range(M)] for k in range(2 * M)]
    Nq = [[round(v * 32768) for v in row] for row in N]
    # distinct rows (up to sign); zero rows
    reps = []          # representative row indices
    plan = []          # per k: (rep index, sign) or None for zero
    for k in range(2 * M):
        row = Nq[k]
        if all(v == 0 for v in row):
            plan.append(None)
            continue
        found = None
        for r, kk in enumerate(reps):
            if Nq[kk] == row:
                found = (r, 1)
            elif Nq[kk] == [-v for v in row]:
                found = (r, -1)
            if found:
                break
        if not found:
            reps.append(k)
            found = (len(reps) - 1, 1)
        plan.append(found)
    assert len(reps) <= M, reps
    emit(f"// synthesis, {M} subbands: S (Q8) at st[so ..], V ring of {20 * M} words")
    emit(f"// (doubled) at st[vb ..] with the new V written at offset p; PCM out.")
    emit(f"// {len(reps)} distinct matrix rows of {2 * M}.")
    emit("#[bounded_stack(bytes = 512)]")
    emit(f"fn sbc_syn{M}(st: mut ref [i32; 2048], so: i64, vb: i64, p: i64, pcm: mut ref [u8; 512], o0: i64, pstride: i64) {{")
    L = 20 * M
    emit("  let vp: i64 = vb + p;")
    emit(f"  let _vlo: i32 = st[vp];")
    emit(f"  let _vhi: i32 = st[vp + {L + 2 * M - 1}];")
    emit(f"  let _slo: i32 = st[so];")
    emit(f"  let _shi: i32 = st[so + {M - 1}];")
    for i in range(M):
        emit(f"  let s{i}: i64 = st[so + {i}] as i64;")
    for r, k in enumerate(reps):
        prods = [f"wrapping_mul(s{i}, {lit64(Nq[k][i])})" for i in range(M) if Nq[k][i] != 0]
        emit(f"  let r{r}: i64 = {wsum(prods + ['(16384 as i64)'], 'i64')} >> (15 as i64);")
    for k in range(2 * M):
        pk = plan[k]
        val = "(0 as i32)" if pk is None else (f"(r{pk[0]} as i32)" if pk[1] > 0 else f"((0 - r{pk[0]}) as i32)")
        emit(f"  st[vp + {k}] = {val};")
        emit(f"  st[vp + {k + L}] = {val};")
    for j in range(M):
        prods = []
        for i in range(10):
            vi = (i >> 1) * 4 * M + (3 * M if (i & 1) else 0) + j
            c = C15[j + M * i]
            if c != 0:
                prods.append(f"wrapping_mul(st[vp + {vi}] as i64, {lit64(-c * M)})")
        emit(f"  let a{j}: i64 = {wsum(prods + ['(4194304 as i64)'], 'i64')} >> (23 as i64);")
        emit(f"  let x{j}: i64 = if a{j} > 32767 {{ 32767 }} else {{ if a{j} < (0 - 32768) {{ 0 - 32768 }} else {{ a{j} }} }};")
        emit(f"  let u{j}: i64 = x{j} & 65535;")
        emit(f"  pcm[o0 + {j} * pstride] = (u{j} & 255) as u8;")
        emit(f"  pcm[o0 + {j} * pstride + 1] = (u{j} >> 8) as u8;")
    emit("}")
    emit("")


emit("// GENERATED by tools/gen_kernels.py -- do not edit. SBC filterbank inner")
emit("// loops, unrolled with literal coefficients; see the generator for the")
emit("// fixed-point formats, the symmetry folding and the range proofs.")
emit("")
gen_analysis(8)
gen_analysis(4)
gen_synthesis(8)
gen_synthesis(4)
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "kernels.vani")
open(path, "w").write("\n".join(out) + "\n")
print("wrote", path, len(out), "lines")
