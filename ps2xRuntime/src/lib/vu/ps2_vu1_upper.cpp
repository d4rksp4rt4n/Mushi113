#include "runtime/ps2_vu1.h"
#include "ps2_vu1_detail.h"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <smmintrin.h>

namespace
{
    int32_t vuFloatToInt(float value, float scale)
    {
        const double scaled = static_cast<double>(value) * static_cast<double>(scale);
        if (scaled >= static_cast<double>(std::numeric_limits<int32_t>::max()))
            return std::numeric_limits<int32_t>::max();
        if (scaled <= static_cast<double>(std::numeric_limits<int32_t>::min()))
            return std::numeric_limits<int32_t>::min();
        return static_cast<int32_t>(scaled);
    }
}

// ============================================================================
// Upper instructions (FMAC pipeline)
// ============================================================================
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
void VU1Interpreter::upperFmac(VU1Interpreter &vu, uint32_t instr)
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

    storeLanes(ToAcc ? state.acc : state.vf[FD(instr)], result, dest);
}

void VU1Interpreter::storeLanes(float *target, __m128 value, uint32_t dest)
{
    _mm_storeu_ps(target, _mm_blendv_ps(_mm_loadu_ps(target), value, _mm_load_ps(reinterpret_cast<const float *>(kDestMask[dest]))));
}

template <bool IsMax, int Source>
void VU1Interpreter::upperMinMax(VU1Interpreter &vu, uint32_t instr)
{
    constexpr FmacSource source = static_cast<FmacSource>(Source);
    VU1State &state = vu.m_state;
    const __m128 vs = normalizeLanes(_mm_loadu_ps(state.vf[FS(instr)]));
    const __m128 right = normalizeLanes(source == FmacSource::Broadcast ? _mm_set1_ps(state.vf[FT(instr)][instr & 3u])
                                        : source == FmacSource::Vector  ? _mm_loadu_ps(state.vf[FT(instr)])
                                                                        : _mm_set1_ps(state.i));
    storeLanes(state.vf[FD(instr)], IsMax ? _mm_max_ps(vs, right) : _mm_min_ps(vs, right), DEST(instr));
}

template <int FractionBits, bool ToFloat>
void VU1Interpreter::upperConvert(VU1Interpreter &vu, uint32_t instr)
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
    storeLanes(state.vf[FT(instr)], result, DEST(instr));
}

void VU1Interpreter::upperGeneric(VU1Interpreter &vu, uint32_t instr)
{
    vu.execUpper(instr);
}

VU1Interpreter::UpperHandler VU1Interpreter::selectUpperHandler(uint32_t instr)
{
    const uint32_t op = instr & 0x3Fu;
    const bool toAcc = op >= 0x3Cu;
    const uint32_t index = toAcc ? ((instr & 3u) | ((instr >> 4) & 0x7Cu)) : op;
    if (toAcc && (index == 0x2Fu || index == 0x30u))
        return nullptr; // NOP
    if (toAcc)
    {
        switch (index)
        {
        case 0x10: return &upperConvert<0, true>;
        case 0x11: return &upperConvert<4, true>;
        case 0x12: return &upperConvert<12, true>;
        case 0x13: return &upperConvert<15, true>;
        case 0x14: return &upperConvert<0, false>;
        case 0x15: return &upperConvert<4, false>;
        case 0x16: return &upperConvert<12, false>;
        case 0x17: return &upperConvert<15, false>;
        default: break;
        }
    }
    else
    {
        if (index >= 0x10u && index <= 0x13u)
            return &upperMinMax<true, 0>;
        if (index >= 0x14u && index <= 0x17u)
            return &upperMinMax<false, 0>;
        switch (index)
        {
        case 0x1D: return &upperMinMax<true, 3>;
        case 0x1F: return &upperMinMax<false, 3>;
        case 0x2B: return &upperMinMax<true, 1>;
        case 0x2F: return &upperMinMax<false, 1>;
        default: break;
        }
    }
    if (index >= kFmacTable.size() || kFmacTable[index].kind == FmacKind::None || DEST(instr) == 0u)
        return &upperGeneric;

    // [kind - 1][source][to ACC]
#define PS2_VU_FMAC_SOURCE(kind, source) {&upperFmac<kind, source, false>, &upperFmac<kind, source, true>}
#define PS2_VU_FMAC_KIND(kind) {PS2_VU_FMAC_SOURCE(kind, 0), PS2_VU_FMAC_SOURCE(kind, 1), PS2_VU_FMAC_SOURCE(kind, 2), PS2_VU_FMAC_SOURCE(kind, 3)}
    static constexpr UpperHandler kHandlers[5][4][2] = {PS2_VU_FMAC_KIND(1), PS2_VU_FMAC_KIND(2), PS2_VU_FMAC_KIND(3), PS2_VU_FMAC_KIND(4), PS2_VU_FMAC_KIND(5)};
#undef PS2_VU_FMAC_KIND
#undef PS2_VU_FMAC_SOURCE
    const FmacOp fmac = kFmacTable[index];
    return kHandlers[static_cast<int>(fmac.kind) - 1][static_cast<int>(fmac.source)][toAcc ? 1 : 0];
}

void VU1Interpreter::execUpper(uint32_t instr)
{
    m_currentUpperInstruction = instr;
    uint8_t dest = DEST(instr);
    uint8_t ft = FT(instr);
    uint8_t fs = FS(instr);
    uint8_t fd = FD(instr);
    uint8_t op = instr & 0x3F;

    float *vd = m_state.vf[fd];
    float normalizedVs[4];
    float normalizedVt[4];
    float normalizedAcc[4];
    for (uint32_t component = 0; component < 4u; ++component)
    {
        normalizedVs[component] = normalizeOperand(m_state.vf[fs][component]);
        normalizedVt[component] = normalizeOperand(m_state.vf[ft][component]);
        normalizedAcc[component] = normalizeOperand(m_state.acc[component]);
    }
    const float *vs = normalizedVs;
    const float *vt = normalizedVt;
    const float *acc = normalizedAcc;
    const float q = normalizeOperand(m_state.q);
    const float i = normalizeOperand(m_state.i);
    float result[4];

    // Upper opcode decoding (bits 5:0 of upper word)
    switch (op)
    {
    case 0x00:
    case 0x01:
    case 0x02:
    case 0x03: // ADDbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] + bc;
        applyFmacDest(vd, result, dest);
        return;
    }
    case 0x04:
    case 0x05:
    case 0x06:
    case 0x07: // SUBbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] - bc;
        applyFmacDest(vd, result, dest);
        return;
    }
    case 0x08:
    case 0x09:
    case 0x0A:
    case 0x0B: // MADDbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = acc[c] + vs[c] * bc;
        applyFmacDest(vd, result, dest);
        return;
    }
    case 0x0C:
    case 0x0D:
    case 0x0E:
    case 0x0F: // MSUBbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = acc[c] - vs[c] * bc;
        applyFmacDest(vd, result, dest);
        return;
    }
    case 0x10:
    case 0x11:
    case 0x12:
    case 0x13: // MAXbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] > bc) ? vs[c] : bc;
        applyDest(vd, result, dest);
        return;
    }
    case 0x14:
    case 0x15:
    case 0x16:
    case 0x17: // MINIbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] < bc) ? vs[c] : bc;
        applyDest(vd, result, dest);
        return;
    }
    case 0x18:
    case 0x19:
    case 0x1A:
    case 0x1B: // MULbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] * bc;
        applyFmacDest(vd, result, dest);
        return;
    }
    case 0x1C: // MULq
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] * q;
        applyFmacDest(vd, result, dest);
        return;
    case 0x1D: // MAXi
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] > i) ? vs[c] : i;
        applyDest(vd, result, dest);
        return;
    case 0x1E: // MULi
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] * i;
        applyFmacDest(vd, result, dest);
        return;
    case 0x1F: // MINIi
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] < i) ? vs[c] : i;
        applyDest(vd, result, dest);
        return;
    case 0x20: // ADDq
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] + q;
        applyFmacDest(vd, result, dest);
        return;
    case 0x21: // MADDq
        for (int c = 0; c < 4; c++)
            result[c] = acc[c] + vs[c] * q;
        applyFmacDest(vd, result, dest);
        return;
    case 0x22: // ADDi
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] + i;
        applyFmacDest(vd, result, dest);
        return;
    case 0x23: // MADDi
        for (int c = 0; c < 4; c++)
            result[c] = acc[c] + vs[c] * i;
        applyFmacDest(vd, result, dest);
        return;
    case 0x24: // SUBq
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] - q;
        applyFmacDest(vd, result, dest);
        return;
    case 0x25: // MSUBq
        for (int c = 0; c < 4; c++)
            result[c] = acc[c] - vs[c] * q;
        applyFmacDest(vd, result, dest);
        return;
    case 0x26: // SUBi
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] - i;
        applyFmacDest(vd, result, dest);
        return;
    case 0x27: // MSUBi
        for (int c = 0; c < 4; c++)
            result[c] = acc[c] - vs[c] * i;
        applyFmacDest(vd, result, dest);
        return;
    case 0x28: // ADD
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] + vt[c];
        applyFmacDest(vd, result, dest);
        return;
    case 0x29: // MADD
        for (int c = 0; c < 4; c++)
            result[c] = acc[c] + vs[c] * vt[c];
        applyFmacDest(vd, result, dest);
        return;
    case 0x2A: // MUL
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] * vt[c];
        applyFmacDest(vd, result, dest);
        return;
    case 0x2B: // MAX
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] > vt[c]) ? vs[c] : vt[c];
        applyDest(vd, result, dest);
        return;
    case 0x2C: // SUB
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] - vt[c];
        applyFmacDest(vd, result, dest);
        return;
    case 0x2D: // MSUB
        for (int c = 0; c < 4; c++)
            result[c] = acc[c] - vs[c] * vt[c];
        applyFmacDest(vd, result, dest);
        return;
    case 0x2E: // OPMSUB
        result[0] = acc[0] - vs[1] * vt[2];
        result[1] = acc[1] - vs[2] * vt[0];
        result[2] = acc[2] - vs[0] * vt[1];
        result[3] = 0.0f;
        applyFmacDest(vd, result, dest);
        return;
    case 0x2F: // MINI
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] < vt[c]) ? vs[c] : vt[c];
        applyDest(vd, result, dest);
        return;

    // Upper special group (low op 0x3C..0x3F).
    // Like lower1 special, the real selector is not just bits 5:0.  Dobie decodes:
    //   op = (instr & 0x3) | ((instr >> 4) & 0x7C)
    // Several instructions in this group also use FT as the destination, not FD.
    case 0x3C:
    case 0x3D:
    case 0x3E:
    case 0x3F:
    {
        const uint8_t specialOp = static_cast<uint8_t>((instr & 0x3u) | ((instr >> 4) & 0x7Cu));
        float *vtDest = m_state.vf[ft];

        switch (specialOp)
        {
        case 0x00:
        case 0x01:
        case 0x02:
        case 0x03: // ADDAbc
        {
            float bc = broadcast(vt, specialOp & 3);
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] + bc;
            applyFmacDestAcc(result, dest);
            return;
        }
        case 0x04:
        case 0x05:
        case 0x06:
        case 0x07: // SUBAbc
        {
            float bc = broadcast(vt, specialOp & 3);
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] - bc;
            applyFmacDestAcc(result, dest);
            return;
        }
        case 0x08:
        case 0x09:
        case 0x0A:
        case 0x0B: // MADDAbc
        {
            float bc = broadcast(vt, specialOp & 3);
            for (int c = 0; c < 4; c++)
                result[c] = acc[c] + vs[c] * bc;
            applyFmacDestAcc(result, dest);
            return;
        }
        case 0x0C:
        case 0x0D:
        case 0x0E:
        case 0x0F: // MSUBAbc
        {
            float bc = broadcast(vt, specialOp & 3);
            for (int c = 0; c < 4; c++)
                result[c] = acc[c] - vs[c] * bc;
            applyFmacDestAcc(result, dest);
            return;
        }
        case 0x10: // ITOF0
            for (int c = 0; c < 4; c++)
            {
                int32_t iv;
                std::memcpy(&iv, &m_state.vf[fs][c], 4);
                result[c] = static_cast<float>(iv);
            }
            applyDest(vtDest, result, dest);
            return;
        case 0x11: // ITOF4
            for (int c = 0; c < 4; c++)
            {
                int32_t iv;
                std::memcpy(&iv, &m_state.vf[fs][c], 4);
                result[c] = static_cast<float>(iv) / 16.0f;
            }
            applyDest(vtDest, result, dest);
            return;
        case 0x12: // ITOF12
            for (int c = 0; c < 4; c++)
            {
                int32_t iv;
                std::memcpy(&iv, &m_state.vf[fs][c], 4);
                result[c] = static_cast<float>(iv) / 4096.0f;
            }
            applyDest(vtDest, result, dest);
            return;
        case 0x13: // ITOF15
            for (int c = 0; c < 4; c++)
            {
                int32_t iv;
                std::memcpy(&iv, &m_state.vf[fs][c], 4);
                result[c] = static_cast<float>(iv) / 32768.0f;
            }
            applyDest(vtDest, result, dest);
            return;
        case 0x14: // FTOI0
            for (int c = 0; c < 4; c++)
            {
                int32_t iv = vuFloatToInt(vs[c], 1.0f);
                std::memcpy(&result[c], &iv, 4);
            }
            applyDest(vtDest, result, dest);
            return;
        case 0x15: // FTOI4
            for (int c = 0; c < 4; c++)
            {
                int32_t iv = vuFloatToInt(vs[c], 16.0f);
                std::memcpy(&result[c], &iv, 4);
            }
            applyDest(vtDest, result, dest);
            return;
        case 0x16: // FTOI12
            for (int c = 0; c < 4; c++)
            {
                int32_t iv = vuFloatToInt(vs[c], 4096.0f);
                std::memcpy(&result[c], &iv, 4);
            }
            applyDest(vtDest, result, dest);
            return;
        case 0x17: // FTOI15
            for (int c = 0; c < 4; c++)
            {
                int32_t iv = vuFloatToInt(vs[c], 32768.0f);
                std::memcpy(&result[c], &iv, 4);
            }
            applyDest(vtDest, result, dest);
            return;
        case 0x18:
        case 0x19:
        case 0x1A:
        case 0x1B: // MULAbc
        {
            float bc = broadcast(vt, specialOp & 3);
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] * bc;
            applyFmacDestAcc(result, dest);
            return;
        }
        case 0x1C: // MULAq
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] * q;
            applyFmacDestAcc(result, dest);
            return;
        case 0x1D: // ABS
            for (int c = 0; c < 4; c++)
                result[c] = std::fabs(vs[c]);
            applyDest(vtDest, result, dest);
            return;
        case 0x1E: // MULAi
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] * i;
            applyFmacDestAcc(result, dest);
            return;
        case 0x1F: // CLIP
        {
            uint32_t wBits = 0u;
            std::memcpy(&wBits, &m_state.vf[ft][3], sizeof(wBits));
            const int32_t limit = (wBits & 0x7F800000u) != 0u ? static_cast<int32_t>(wBits & 0x7FFFFFFFu) : 0x007FFFFF;

            const auto exceedsClipPlane = [limit](float value, uint32_t signMask)
            {
                uint32_t bits = 0u;
                std::memcpy(&bits, &value, sizeof(bits));
                bits ^= signMask;
                int32_t orderedBits = 0;
                std::memcpy(&orderedBits, &bits, sizeof(orderedBits));
                return orderedBits > limit;
            };

            uint32_t flags = 0u;
            if (exceedsClipPlane(m_state.vf[fs][0], 0x00000000u))
                flags |= 0x01u;
            if (exceedsClipPlane(m_state.vf[fs][0], 0x80000000u))
                flags |= 0x02u;
            if (exceedsClipPlane(m_state.vf[fs][1], 0x00000000u))
                flags |= 0x04u;
            if (exceedsClipPlane(m_state.vf[fs][1], 0x80000000u))
                flags |= 0x08u;
            if (exceedsClipPlane(m_state.vf[fs][2], 0x00000000u))
                flags |= 0x10u;
            if (exceedsClipPlane(m_state.vf[fs][2], 0x80000000u))
                flags |= 0x20u;
            queueClip(flags);
            return;
        }
        case 0x20: // ADDAq
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] + q;
            applyFmacDestAcc(result, dest);
            return;
        case 0x21: // MADDAq
            for (int c = 0; c < 4; c++)
                result[c] = acc[c] + vs[c] * q;
            applyFmacDestAcc(result, dest);
            return;
        case 0x22: // ADDAi
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] + i;
            applyFmacDestAcc(result, dest);
            return;
        case 0x23: // MADDAi
            for (int c = 0; c < 4; c++)
                result[c] = acc[c] + vs[c] * i;
            applyFmacDestAcc(result, dest);
            return;
        case 0x24: // SUBAq
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] - q;
            applyFmacDestAcc(result, dest);
            return;
        case 0x25: // MSUBAq
            for (int c = 0; c < 4; c++)
                result[c] = acc[c] - vs[c] * q;
            applyFmacDestAcc(result, dest);
            return;
        case 0x26: // SUBAi
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] - i;
            applyFmacDestAcc(result, dest);
            return;
        case 0x27: // MSUBAi
            for (int c = 0; c < 4; c++)
                result[c] = acc[c] - vs[c] * i;
            applyFmacDestAcc(result, dest);
            return;
        case 0x28: // ADDA
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] + vt[c];
            applyFmacDestAcc(result, dest);
            return;
        case 0x29: // MADDA
            for (int c = 0; c < 4; c++)
                result[c] = acc[c] + vs[c] * vt[c];
            applyFmacDestAcc(result, dest);
            return;
        case 0x2A: // MULA
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] * vt[c];
            applyFmacDestAcc(result, dest);
            return;
        case 0x2C: // SUBA
            for (int c = 0; c < 4; c++)
                result[c] = vs[c] - vt[c];
            applyFmacDestAcc(result, dest);
            return;
        case 0x2D: // MSUBA
            for (int c = 0; c < 4; c++)
                result[c] = acc[c] - vs[c] * vt[c];
            applyFmacDestAcc(result, dest);
            return;
        case 0x2E: // OPMULA
            result[0] = vs[1] * vt[2];
            result[1] = vs[2] * vt[0];
            result[2] = vs[0] * vt[1];
            result[3] = 0.0f;
            applyFmacDestAcc(result, dest);
            return;
        case 0x2F:
        case 0x30: // NOP
            return;
        default:
            reportReservedInstruction(true, instr);
            return;
        }
    }

    case 0x30:
    case 0x31:
    case 0x32:
    case 0x33:
    default:
        reportReservedInstruction(true, instr);
        return;
    }
}
