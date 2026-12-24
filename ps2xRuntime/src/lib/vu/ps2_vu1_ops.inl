// The VU instructions that make up most of real programs, shared by the interpreter and by microprograms
// translated ahead of time (see ps2_vu1_compiled.h), which call them with constant instruction words.
#ifndef PS2_VU1_OPS_INL
#define PS2_VU1_OPS_INL

#include "runtime/ps2_vu1.h"
#include "ps2_vu1_detail.h"

#include <array>
#include <cstring>
#include <smmintrin.h>

namespace
{
    enum class FmacKind : uint8_t { None, Add, Sub, Madd, Msub, Mul };
    enum class FmacSource : uint8_t { Broadcast, Vector, Q, I };
    struct FmacOp
    {
        FmacKind kind = FmacKind::None;
        FmacSource source = FmacSource::Vector;
    };

    // ADD/SUB/MADD/MSUB/MUL share this numbering between the VF (op) and ACC (special) forms.
    constexpr std::array<FmacOp, 0x30> makeFmacTable()
    {
        std::array<FmacOp, 0x30> table{};
        constexpr FmacKind kGroups[4] = {FmacKind::Add, FmacKind::Sub, FmacKind::Madd, FmacKind::Msub};
        for (uint32_t op = 0; op < 0x10u; ++op)
            table[op] = {kGroups[op >> 2], FmacSource::Broadcast};
        for (uint32_t op = 0x18u; op < 0x1Cu; ++op)
            table[op] = {FmacKind::Mul, FmacSource::Broadcast};
        table[0x1C] = {FmacKind::Mul, FmacSource::Q};
        table[0x1E] = {FmacKind::Mul, FmacSource::I};
        table[0x20] = {FmacKind::Add, FmacSource::Q};
        table[0x21] = {FmacKind::Madd, FmacSource::Q};
        table[0x22] = {FmacKind::Add, FmacSource::I};
        table[0x23] = {FmacKind::Madd, FmacSource::I};
        table[0x24] = {FmacKind::Sub, FmacSource::Q};
        table[0x25] = {FmacKind::Msub, FmacSource::Q};
        table[0x26] = {FmacKind::Sub, FmacSource::I};
        table[0x27] = {FmacKind::Msub, FmacSource::I};
        table[0x28] = {FmacKind::Add, FmacSource::Vector};
        table[0x29] = {FmacKind::Madd, FmacSource::Vector};
        table[0x2A] = {FmacKind::Mul, FmacSource::Vector};
        table[0x2C] = {FmacKind::Sub, FmacSource::Vector};
        table[0x2D] = {FmacKind::Msub, FmacSource::Vector};
        return table;
    }
    constexpr std::array<FmacOp, 0x30> kFmacTable = makeFmacTable();

    // movemask (bit 0 = x) to dest order (bit 3 = x).
    constexpr uint8_t kMaskToDest[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};

    // normalizeOperand for four lanes.
    inline __m128 normalizeLanes(__m128 value)
    {
        const __m128i bits = _mm_castps_si128(value);
        const __m128i exponentMask = _mm_set1_epi32(0x7F800000);
        const __m128i exponent = _mm_and_si128(bits, exponentMask);
        const __m128i zero = _mm_cmpeq_epi32(exponent, _mm_setzero_si128());
        const __m128i huge = _mm_cmpeq_epi32(exponent, exponentMask);
        const __m128i sign = _mm_and_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u)));
        __m128i result = _mm_blendv_epi8(bits, sign, zero);
        result = _mm_blendv_epi8(result, _mm_or_si128(sign, _mm_set1_epi32(0x7F7FFFFF)), huge);
        return _mm_castsi128_ps(result);
    }

    // Lanes whose exponent is in 2..252: rounding cannot have hidden zero, underflow or overflow.
    inline __m128i midRange(__m128i exponent)
    {
        return _mm_and_si128(_mm_cmpgt_epi32(exponent, _mm_set1_epi32(1 << 23)), _mm_cmplt_epi32(exponent, _mm_set1_epi32(253 << 23)));
    }
}

// Vector path for the plain FMAC arithmetic. Falls back to execUpper when a lane needs the exact flag
// rules (underflow, overflow or a rounded product that could hide a cancellation).
template <int Kind, int Source, bool ToAcc>
PS2_VU_ALWAYS_INLINE void VU1Interpreter::upperFmac(VU1Interpreter &vu, uint32_t instr)
{
    constexpr FmacKind kind = static_cast<FmacKind>(Kind);
    constexpr FmacSource source = static_cast<FmacSource>(Source);
    VU1State &state = vu.m_state;

    const __m128 vs = normalizeLanes(_mm_loadu_ps(state.vf[FS(instr)]));
    __m128 right;
    if constexpr (source == FmacSource::Broadcast)
        right = normalizeLanes(_mm_set1_ps(state.vf[FT(instr)][instr & 3u]));
    else if constexpr (source == FmacSource::Vector)
        right = normalizeLanes(_mm_loadu_ps(state.vf[FT(instr)]));
    else
        right = normalizeLanes(_mm_set1_ps(source == FmacSource::Q ? state.q : state.i));

    const uint32_t dest = DEST(instr);
    const __m128i exponentMask = _mm_set1_epi32(0x7F800000);
    const __m128i lanes = _mm_load_si128(reinterpret_cast<const __m128i *>(kDestMask[dest]));
    const __m128 zero = _mm_setzero_ps();
    __m128 result;
    __m128i usable;
    uint32_t extraSticky = 0u;
    if constexpr (kind == FmacKind::Madd || kind == FmacKind::Msub)
    {
        const __m128 acc = normalizeLanes(_mm_loadu_ps(state.acc));
        const __m128 product = _mm_mul_ps(vs, right);
        result = kind == FmacKind::Madd ? _mm_add_ps(acc, product) : _mm_sub_ps(acc, product);
        const __m128i resultExponent = _mm_and_si128(_mm_castps_si128(result), exponentMask);
        const __m128i accExponent = _mm_and_si128(_mm_castps_si128(acc), exponentMask);
        // Not tiny next to ACC, or the rounded product could hide an exact cancellation.
        const __m128i noCancel = _mm_cmpgt_epi32(_mm_add_epi32(_mm_srli_epi32(resultExponent, 23), _mm_set1_epi32(17)), _mm_srli_epi32(accExponent, 23));
        const __m128i inexactOk = _mm_and_si128(_mm_and_si128(midRange(resultExponent), noCancel), midRange(_mm_and_si128(_mm_castps_si128(product), exponentMask)));
        // A zero operand makes the product exact, so the result is ACC itself (or a signed zero).
        const __m128 productZero = _mm_or_ps(_mm_cmpeq_ps(vs, zero), _mm_cmpeq_ps(right, zero));
        const __m128i exactOk = _mm_and_si128(_mm_castps_si128(productZero), _mm_or_si128(midRange(resultExponent), _mm_castps_si128(_mm_cmpeq_ps(result, zero))));
        usable = _mm_or_si128(inexactOk, exactOk);
        extraSticky = (_mm_movemask_ps(_mm_and_ps(product, _mm_castsi128_ps(lanes))) != 0 ? 0x2u : 0u) |
                      (_mm_movemask_ps(_mm_and_ps(productZero, _mm_castsi128_ps(lanes))) != 0 ? 0x1u : 0u);
    }
    else if constexpr (kind == FmacKind::Mul)
    {
        result = _mm_mul_ps(vs, right);
        const __m128 exactZero = _mm_or_ps(_mm_cmpeq_ps(vs, zero), _mm_cmpeq_ps(right, zero));
        usable = _mm_or_si128(midRange(_mm_and_si128(_mm_castps_si128(result), exponentMask)), _mm_castps_si128(exactZero));
    }
    else
    {
        // A sum of two normal floats is zero only when it is exactly zero.
        result = kind == FmacKind::Add ? _mm_add_ps(vs, right) : _mm_sub_ps(vs, right);
        usable = _mm_or_si128(midRange(_mm_and_si128(_mm_castps_si128(result), exponentMask)), _mm_castps_si128(_mm_cmpeq_ps(result, zero)));
    }

    FlagPipelineEntry *entry = nullptr;
    if (_mm_movemask_epi8(_mm_or_si128(usable, _mm_xor_si128(lanes, _mm_set1_epi32(-1)))) != 0xFFFF || !(entry = vu.pushFlagEntry(FlagWriteMac | FlagWriteStatus)))
    {
        vu.execUpper(instr);
        return;
    }
    const uint32_t negative = kMaskToDest[_mm_movemask_ps(_mm_and_ps(result, _mm_castsi128_ps(lanes)))];
    const uint32_t zeros = kMaskToDest[_mm_movemask_ps(_mm_and_ps(_mm_cmpeq_ps(result, zero), _mm_castsi128_ps(lanes)))];
    entry->mac = (negative << 4) | zeros;
    entry->status = (negative != 0u ? 0x2u : 0u) | (zeros != 0u ? 0x1u : 0u);
    entry->extraSticky = extraSticky;

    blendLanes(ToAcc ? state.acc : state.vf[FD(instr)], result, dest);
}

template <bool IsMax, int Source>
PS2_VU_ALWAYS_INLINE void VU1Interpreter::upperMinMax(VU1Interpreter &vu, uint32_t instr)
{
    constexpr FmacSource source = static_cast<FmacSource>(Source);
    VU1State &state = vu.m_state;
    const __m128 vs = normalizeLanes(_mm_loadu_ps(state.vf[FS(instr)]));
    const __m128 right = normalizeLanes(source == FmacSource::Broadcast ? _mm_set1_ps(state.vf[FT(instr)][instr & 3u])
                                        : source == FmacSource::Vector  ? _mm_loadu_ps(state.vf[FT(instr)])
                                                                        : _mm_set1_ps(state.i));
    blendLanes(state.vf[FD(instr)], IsMax ? _mm_max_ps(vs, right) : _mm_min_ps(vs, right), DEST(instr));
}

template <int FractionBits, bool ToFloat>
PS2_VU_ALWAYS_INLINE void VU1Interpreter::upperConvert(VU1Interpreter &vu, uint32_t instr)
{
    constexpr float scale = static_cast<float>(1 << FractionBits);
    VU1State &state = vu.m_state;
    const __m128 vs = _mm_loadu_ps(state.vf[FS(instr)]);
    __m128 result;
    if constexpr (ToFloat)
        result = _mm_mul_ps(_mm_cvtepi32_ps(_mm_castps_si128(vs)), _mm_set1_ps(1.0f / scale));
    else
    {
        const __m128 scaled = _mm_mul_ps(normalizeLanes(vs), _mm_set1_ps(scale));
        // cvttps gives 0x80000000 out of range; flip it to 0x7FFFFFFF on the positive side.
        const __m128i tooBig = _mm_castps_si128(_mm_cmpge_ps(scaled, _mm_set1_ps(2147483648.0f)));
        result = _mm_castsi128_ps(_mm_xor_si128(_mm_cvttps_epi32(scaled), tooBig));
    }
    blendLanes(state.vf[FT(instr)], result, DEST(instr));
}

namespace
{
    // The short instructions that make up most of real programs.
    enum SimpleLower : int { Lq, Lqi, Sq, Sqi, Isw, Iaddiu, Isubiu, Iaddi, Iadd, Iand, Ior, Fsand, Ibeq, Ibne, Move, Mtir, Mfir };
}

PS2_VU_ALWAYS_INLINE void VU1Interpreter::branchTo(uint32_t instr)
{
    m_state.branchPending = true;
    m_state.branchTarget = (m_state.pc + 8 + IMM11(instr) * 8) & microAddressMask();
    m_state.branchDelay = 1;
}

// Same behaviour as the cases of execLower.
template <int Op>
PS2_VU_ALWAYS_INLINE void VU1Interpreter::lowerSimple(VU1Interpreter &vu, uint32_t instr)
{
    VU1State &state = vu.m_state;
    const uint32_t t = VIT(instr);
    const uint32_t s = VIS(instr);
    const uint32_t d = VID(instr);
    const auto writeVi = [&](uint32_t reg, int32_t value)
    {
        if (reg != 0u)
            state.vi[reg] = value;
    };
    // Null when the quadword is outside VU memory.
    const auto quadAt = [&](uint32_t index) -> float *
    {
        const uint32_t address = (index * 16u) & (vu.m_activeVuDataSize - 1u);
        return address + 16u <= vu.m_activeVuDataSize ? reinterpret_cast<float *>(vu.m_activeVuData + address) : nullptr;
    };
    const auto store = [&](const float *target, const void *words)
    {
        if (target)
            vu.storeQuad(static_cast<uint32_t>(reinterpret_cast<const uint8_t *>(target) - vu.m_activeVuData), static_cast<const uint32_t *>(words), DEST(instr));
    };

    if constexpr (Op == Lq)
    {
        if (const float *source = quadAt(static_cast<uint32_t>(state.vi[s] + IMM11(instr))))
            blendLanes(state.vf[FT(instr)], _mm_loadu_ps(source), DEST(instr));
    }
    else if constexpr (Op == Lqi)
    {
        if (const float *source = quadAt(static_cast<uint16_t>(state.vi[s])))
            blendLanes(state.vf[FT(instr)], _mm_loadu_ps(source), DEST(instr));
        writeVi(s, static_cast<int16_t>(state.vi[s] + 1));
    }
    else if constexpr (Op == Sq)
        store(quadAt(static_cast<uint32_t>(state.vi[t] + IMM11(instr))), state.vf[FS(instr)]);
    else if constexpr (Op == Sqi)
    {
        store(quadAt(static_cast<uint16_t>(state.vi[t])), state.vf[FS(instr)]);
        writeVi(t, static_cast<int16_t>(state.vi[t] + 1));
    }
    else if constexpr (Op == Isw)
    {
        const uint32_t value = static_cast<uint16_t>(state.vi[t]);
        const uint32_t words[4] = {value, value, value, value};
        store(quadAt(static_cast<uint32_t>(state.vi[s] + IMM11(instr))), words);
    }
    else if constexpr (Op == Iaddiu || Op == Isubiu)
    {
        const int32_t immediate = static_cast<int32_t>((instr & 0x7FFu) | ((instr >> 10) & 0x7800u));
        writeVi(t, static_cast<int16_t>(Op == Iaddiu ? state.vi[s] + immediate : state.vi[s] - immediate));
    }
    else if constexpr (Op == Iaddi)
        writeVi(t, static_cast<int16_t>(state.vi[s] + (static_cast<int32_t>(instr << 21) >> 27)));
    else if constexpr (Op == Iadd)
        writeVi(d, static_cast<int16_t>(state.vi[s] + state.vi[t]));
    else if constexpr (Op == Iand)
        writeVi(d, state.vi[s] & state.vi[t]);
    else if constexpr (Op == Ior)
        writeVi(d, state.vi[s] | state.vi[t]);
    else if constexpr (Op == Fsand)
        writeVi(t, static_cast<int32_t>(state.status & (((instr >> 10) & 0x800u) | (instr & 0x7FFu))));
    else if constexpr (Op == Ibeq || Op == Ibne)
    {
        if ((static_cast<int16_t>(vu.readBranchVi(static_cast<uint8_t>(s))) == static_cast<int16_t>(vu.readBranchVi(static_cast<uint8_t>(t)))) == (Op == Ibeq))
            vu.branchTo(instr);
    }
    else if constexpr (Op == Move)
        blendLanes(state.vf[FT(instr)], _mm_loadu_ps(state.vf[FS(instr)]), DEST(instr));
    else if constexpr (Op == Mtir)
    {
        int32_t bits = 0;
        std::memcpy(&bits, &state.vf[FS(instr)][(instr >> 21) & 3u], sizeof(bits));
        writeVi(t, static_cast<int16_t>(bits));
    }
    else if constexpr (Op == Mfir)
        blendLanes(state.vf[FT(instr)], _mm_castsi128_ps(_mm_set1_epi32(static_cast<int16_t>(state.vi[s]))), DEST(instr));
}

#endif
