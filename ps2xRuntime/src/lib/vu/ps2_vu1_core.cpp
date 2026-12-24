#include "runtime/ps2_vu1.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_memory.h"
#include "ps2_vu1_compiled.h"
#include "ps2_vu1_detail.h"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <ps2_log.h>
#include <smmintrin.h>
#include <vector>

namespace
{
    constexpr uint8_t laneForComponent(uint32_t component)
    {
        return static_cast<uint8_t>(1u << (3u - component));
    }

    std::vector<const VU1CompiledImage *> &compiledImages()
    {
        static std::vector<const VU1CompiledImage *> images; // filled during static initialisation
        return images;
    }
}

bool registerVU1CompiledImage(const VU1CompiledImage &image)
{
    compiledImages().push_back(&image);
    return true;
}

void VU1Interpreter::addVfRead(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (lanes == 0u)
        return;
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
        {
            usage.vfRead[index].lanes |= lanes;
            return;
        }
    }
    if (usage.vfReadCount < usage.vfRead.size())
        usage.vfRead[usage.vfReadCount++] = {reg, lanes};
}

void VU1Interpreter::addVfWrite(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (reg == 0u || lanes == 0u)
        return;
    if (usage.vfWrite.reg == 0u)
        usage.vfWrite = {reg, lanes};
    else if (usage.vfWrite.reg == reg)
        usage.vfWrite.lanes |= lanes;
}

uint8_t VU1Interpreter::vfReadLanes(const InstructionUsage &usage, uint8_t reg)
{
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
            return usage.vfRead[index].lanes;
    }
    return 0u;
}

VU1Interpreter::VU1Interpreter(Unit unit)
    : m_unit(unit)
{
    reset();
}

namespace
{
    // Rounds towards zero, as the VU does, for as long as it lives. Programs are often only a few hundred
    // instructions long, so where only SSE is in use the C library's calls are worth avoiding.
    class VuRounding
    {
    public:
        VuRounding(const VuRounding &) = delete;
        VuRounding &operator=(const VuRounding &) = delete;
#if defined(_MSC_VER)
        VuRounding() : m_previous(_mm_getcsr()) { _mm_setcsr(m_previous | _MM_ROUND_TOWARD_ZERO); }
        ~VuRounding() { _mm_setcsr((_mm_getcsr() & ~static_cast<unsigned int>(_MM_ROUND_MASK)) | (m_previous & _MM_ROUND_MASK)); }

    private:
        unsigned int m_previous;
#else
        VuRounding() : m_previous(std::fegetround()) { std::fesetround(FE_TOWARDZERO); }
        ~VuRounding()
        {
            if (m_previous != -1)
                std::fesetround(m_previous);
        }

    private:
        int m_previous;
#endif
    };
}

void VU1Interpreter::resetScheduler()
{
    m_flagHead = 0;
    m_flagCount = 0;
    m_fdiv = {};
    m_efu = {};
    m_xgkick = {};
    m_vfReady = {};
    m_viReady = {};
    m_readyBase = m_cycle;
    m_nextScalarCycle = UINT64_MAX;
    m_efuResourceReady = 0;
    m_workingClip = m_state.clip;
    m_viBranchBackupValue = 0;
    m_viBranchBackupReg = 0;
    m_viBranchBackupValid = false;
    m_stopRequested = false;
    m_pendingHaltD = false;
    m_pendingHaltT = false;
}

void VU1Interpreter::reset()
{
    std::memset(&m_state, 0, sizeof(m_state));
    m_state.vf[0][3] = 1.0f;
    m_state.q = 1.0f;
    m_state.r = 0x3F800000u;
    m_cycle = 0;
    resetScheduler();
}

float VU1Interpreter::broadcast(const float *vf, uint8_t bc)
{
    return normalizeOperand(vf[bc & 3u]);
}

float VU1Interpreter::normalizeResult(float value, uint32_t &laneFlags) const
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    const uint32_t exponent = (bits >> 23) & 0xFFu;

    laneFlags = sign != 0u ? 0x2u : 0u;
    if (magnitude == 0u)
    {
        laneFlags |= 0x1u;
    }
    else if (exponent == 0u)
    {
        laneFlags |= 0x5u;
        bits = sign;
    }
    else if (exponent == 0xFFu)
    {
        laneFlags |= 0x8u;
        bits = sign | 0x7F7FFFFFu;
    }

    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t VU1Interpreter::microAddressMask() const
{
    return m_unit == Unit::VU1 ? 0x3FFFu : 0x0FFFu;
}

int32_t VU1Interpreter::readBranchVi(uint8_t reg) const
{
    if (reg == 0u)
        return 0;
    if (m_viBranchBackupValid &&
        m_viBranchBackupReg == reg)
    {
        return m_viBranchBackupValue;
    }
    return m_state.vi[reg];
}

void VU1Interpreter::applyDest(float *dst, const float *result, uint8_t dest)
{
    // One 16-byte store: the next reader loads the whole register, and separate lane stores would not forward to it.
    blendLanes(dst, _mm_loadu_ps(result), dest);
}

void VU1Interpreter::applyDestAcc(const float *result, uint8_t dest)
{
    applyDest(m_state.acc, result, dest);
}

void VU1Interpreter::normalizeFmacResult(float *result, uint8_t dest,
                                         uint8_t laneFlags[4])
{
    for (uint32_t component = 0; component < 4u; ++component)
    {
        laneFlags[component] = 0u;
        if ((dest & laneForComponent(component)) == 0u)
            continue;

        // A mid-range result already determines the flags (only the sign can be set). For product sums the
        // rounded product could still hide a cancellation, so the result must not be tiny next to ACC.
        uint32_t resultBits = 0u;
        std::memcpy(&resultBits, &result[component], sizeof(resultBits));
        const uint32_t exponent = (resultBits >> 23) & 0xFFu;
        uint32_t accBits = 0u;
        std::memcpy(&accBits, &m_state.acc[component], sizeof(accBits));
        const uint32_t accExponent = (accBits >> 23) & 0xFFu;
        if (exponent - 2u <= 250u && exponent + 16u >= accExponent)
        {
            laneFlags[component] = (resultBits >> 31) != 0u ? 0x2u : 0u;
            continue;
        }

        long double exactResult = 0.0L;
        if (calculateFmacExactResult(component, exactResult))
        {
            laneFlags[component] = normalizeFmacExactResult(result[component], exactResult);
            continue;
        }

        uint32_t flags = 0u;
        result[component] = normalizeResult(result[component], flags);
        laneFlags[component] = static_cast<uint8_t>(flags);
    }
}

bool VU1Interpreter::calculateFmacExactResult(uint32_t component,
                                               long double &result) const
{
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t special = op >= 0x3Cu
                                ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu))
                                : 0xFFu;
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);

    const auto operand = [this](float value)
    {
        return static_cast<long double>(normalizeOperand(value));
    };
    const auto vs = [&](uint32_t lane)
    {
        return operand(m_state.vf[fs][lane]);
    };
    const auto vt = [&](uint32_t lane)
    {
        return operand(m_state.vf[ft][lane]);
    };
    const auto acc = [&](uint32_t lane)
    {
        return operand(m_state.acc[lane]);
    };

    const long double q = operand(m_state.q);
    const long double i = operand(m_state.i);

    if (op < 0x3Cu)
    {
        if (op <= 0x03u)
            result = vs(component) + vt(op & 3u);
        else if (op <= 0x07u)
            result = vs(component) - vt(op & 3u);
        else if (op <= 0x0Bu)
            result = acc(component) + vs(component) * vt(op & 3u);
        else if (op <= 0x0Fu)
            result = acc(component) - vs(component) * vt(op & 3u);
        else if (op >= 0x18u && op <= 0x1Bu)
            result = vs(component) * vt(op & 3u);
        else
        {
            switch (op)
            {
            case 0x1Cu:
                result = vs(component) * q;
                break;
            case 0x1Eu:
                result = vs(component) * i;
                break;
            case 0x20u:
                result = vs(component) + q;
                break;
            case 0x21u:
                result = acc(component) + vs(component) * q;
                break;
            case 0x22u:
                result = vs(component) + i;
                break;
            case 0x23u:
                result = acc(component) + vs(component) * i;
                break;
            case 0x24u:
                result = vs(component) - q;
                break;
            case 0x25u:
                result = acc(component) - vs(component) * q;
                break;
            case 0x26u:
                result = vs(component) - i;
                break;
            case 0x27u:
                result = acc(component) - vs(component) * i;
                break;
            case 0x28u:
                result = vs(component) + vt(component);
                break;
            case 0x29u:
                result = acc(component) + vs(component) * vt(component);
                break;
            case 0x2Au:
                result = vs(component) * vt(component);
                break;
            case 0x2Cu:
                result = vs(component) - vt(component);
                break;
            case 0x2Du:
                result = acc(component) - vs(component) * vt(component);
                break;
            case 0x2Eu:
            {
                static constexpr uint8_t left[4] = {1u, 2u, 0u, 3u};
                static constexpr uint8_t right[4] = {2u, 0u, 1u, 3u};
                result = component == 3u
                             ? 0.0L
                             : acc(component) - vs(left[component]) * vt(right[component]);
                break;
            }
            default:
                return false;
            }
        }
        return true;
    }

    if (special <= 0x03u)
        result = vs(component) + vt(special & 3u);
    else if (special <= 0x07u)
        result = vs(component) - vt(special & 3u);
    else if (special <= 0x0Bu)
        result = acc(component) + vs(component) * vt(special & 3u);
    else if (special <= 0x0Fu)
        result = acc(component) - vs(component) * vt(special & 3u);
    else if (special >= 0x18u && special <= 0x1Bu)
        result = vs(component) * vt(special & 3u);
    else
    {
        switch (special)
        {
        case 0x1Cu:
            result = vs(component) * q;
            break;
        case 0x1Eu:
            result = vs(component) * i;
            break;
        case 0x20u:
            result = vs(component) + q;
            break;
        case 0x21u:
            result = acc(component) + vs(component) * q;
            break;
        case 0x22u:
            result = vs(component) + i;
            break;
        case 0x23u:
            result = acc(component) + vs(component) * i;
            break;
        case 0x24u:
            result = vs(component) - q;
            break;
        case 0x25u:
            result = acc(component) - vs(component) * q;
            break;
        case 0x26u:
            result = vs(component) - i;
            break;
        case 0x27u:
            result = acc(component) - vs(component) * i;
            break;
        case 0x28u:
            result = vs(component) + vt(component);
            break;
        case 0x29u:
            result = acc(component) + vs(component) * vt(component);
            break;
        case 0x2Au:
            result = vs(component) * vt(component);
            break;
        case 0x2Cu:
            result = vs(component) - vt(component);
            break;
        case 0x2Du:
            result = acc(component) - vs(component) * vt(component);
            break;
        case 0x2Eu:
        {
            static constexpr uint8_t left[4] = {1u, 2u, 0u, 3u};
            static constexpr uint8_t right[4] = {2u, 0u, 1u, 3u};
            result = component == 3u
                         ? 0.0L
                         : vs(left[component]) * vt(right[component]);
            break;
        }
        default:
            return false;
        }
    }
    return true;
}

uint8_t VU1Interpreter::normalizeFmacExactResult(float &value,
                                                  long double exactResult) const
{
    const bool negative = std::signbit(exactResult);
    const long double magnitude = std::fabs(exactResult);
    const long double maximum = static_cast<long double>(std::numeric_limits<float>::max());
    const long double minimum = static_cast<long double>(std::numeric_limits<float>::min());
    uint8_t flags = negative ? 0x2u : 0u;

    uint32_t bits = negative ? 0x80000000u : 0u;
    if (magnitude == 0.0L)
    {
        flags |= 0x1u;
        std::memcpy(&value, &bits, sizeof(value));
    }
    else if (magnitude > maximum)
    {
        flags |= 0x8u;
        bits |= 0x7F7FFFFFu;
        std::memcpy(&value, &bits, sizeof(value));
    }
    else if (magnitude < minimum)
    {
        flags |= 0x5u;
        std::memcpy(&value, &bits, sizeof(value));
    }

    return flags;
}

uint32_t VU1Interpreter::calculateFmacProductSticky(uint8_t dest) const
{
    uint32_t extraSticky = 0u;
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t special = op >= 0x3Cu ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu)) : 0xFFu;
    const bool productSum =
        (op >= 0x08u && op <= 0x0Fu) ||
        op == 0x21u || op == 0x23u || op == 0x25u || op == 0x27u ||
        op == 0x29u || op == 0x2Du || op == 0x2Eu ||
        (special >= 0x08u && special <= 0x0Fu) ||
        special == 0x21u || special == 0x23u || special == 0x25u ||
        special == 0x27u || special == 0x29u || special == 0x2Du;
    if (!productSum)
        return 0u;

    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    for (uint32_t component = 0; component < 4u; ++component)
    {
        if ((dest & laneForComponent(component)) == 0u)
            continue;
        static constexpr uint8_t crossLeft[4] = {1u, 2u, 0u, 3u};
        static constexpr uint8_t crossRight[4] = {2u, 0u, 1u, 3u};
        const uint8_t leftComponent = op == 0x2Eu ? crossLeft[component] : static_cast<uint8_t>(component);
        const float left = normalizeOperand(m_state.vf[fs][leftComponent]);
        float right = 0.0f;
        if ((op >= 0x08u && op <= 0x0Fu) || (special >= 0x08u && special <= 0x0Fu))
        {
            right = normalizeOperand(m_state.vf[ft][(op >= 0x08u && op <= 0x0Fu ? op : special) & 3u]);
        }
        else if (op == 0x21u || op == 0x25u || special == 0x21u || special == 0x25u)
        {
            right = normalizeOperand(m_state.q);
        }
        else if (op == 0x23u || op == 0x27u || special == 0x23u || special == 0x27u)
        {
            right = normalizeOperand(m_state.i);
        }
        else if (op == 0x2Eu)
        {
            right = normalizeOperand(m_state.vf[ft][crossRight[component]]);
        }
        else
        {
            right = normalizeOperand(m_state.vf[ft][component]);
        }

        float product = left * right;
        uint32_t productBits = 0u;
        std::memcpy(&productBits, &product, sizeof(productBits));
        if (((productBits >> 23) & 0xFFu) - 2u <= 250u) // mid-range: only the sign flag is possible
        {
            extraSticky |= (productBits >> 31) != 0u ? 0x2u : 0u;
            continue;
        }
        const long double exactProduct = static_cast<long double>(left) * static_cast<long double>(right);
        const uint8_t productFlags = normalizeFmacExactResult(product, exactProduct);
        // Product-sum instructions report Z/S/U/O from the add/subtract result
        // as current flags, while every product condition accumulates into the
        // corresponding sticky flag.
        extraSticky |= productFlags & 0xFu;
    }
    return extraSticky;
}

void VU1Interpreter::updateFmacFlags(const uint8_t laneFlags[4], uint8_t dest,
                                     uint32_t extraSticky)
{
    if (dest == 0u)
        return;

    uint32_t mac = 0u;
    uint32_t status = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        const uint8_t lane = laneForComponent(component);
        if ((dest & lane) == 0u)
            continue;

        const uint32_t flags = laneFlags[component];
        if ((flags & 0x1u) != 0u)
            mac |= lane;
        if ((flags & 0x2u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 4;
        if ((flags & 0x4u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 8;
        if ((flags & 0x8u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 12;
        status |= flags;
    }

    FlagPipelineEntry *entry = pushFlagEntry(FlagWriteMac | FlagWriteStatus);
    if (!entry)
    {
        reportReservedInstruction(true, 0xFFFFFFFFu);
        return;
    }
    entry->mac = mac;
    entry->status = status;
    entry->extraSticky = extraSticky;
}

void VU1Interpreter::applyFmacDest(float *dst, float *result, uint8_t dest)
{
    uint8_t laneFlags[4]{};
    normalizeFmacResult(result, dest, laneFlags);
    updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    applyDest(dst, result, dest);
}

void VU1Interpreter::applyFmacDestAcc(float *result, uint8_t dest)
{
    uint8_t laneFlags[4]{};
    normalizeFmacResult(result, dest, laneFlags);
    updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    applyDestAcc(result, dest);
}

void VU1Interpreter::queueFsset(uint16_t immediate)
{
    for (uint32_t index = 0; index < m_flagCount; ++index)
    {
        FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + index) % kMaxFlagEntries];
        if (entry.issueCycle == m_cycle)
            entry.writes &= ~static_cast<uint32_t>(FlagWriteStatus);
    }

    if (FlagPipelineEntry *entry = pushFlagEntry(FlagWriteSticky))
    {
        entry->status = static_cast<uint32_t>(immediate) & 0xFC0u;
        return;
    }
    reportReservedInstruction(false, 0xFFFFFFFEu);
}

void VU1Interpreter::queueClip(uint32_t clip)
{
    m_workingClip = ((m_workingClip << 6) | (clip & 0x3Fu)) & 0xFFFFFFu;
    if (FlagPipelineEntry *entry = pushFlagEntry(FlagWriteClip))
    {
        entry->clip = m_workingClip;
        return;
    }
    reportReservedInstruction(true, 0xFFFFFFFDu);
}

void VU1Interpreter::queueFcset(uint32_t clip)
{
    m_workingClip = clip & 0xFFFFFFu;
    for (uint32_t index = 0; index < m_flagCount; ++index)
    {
        FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + index) % kMaxFlagEntries];
        if (entry.issueCycle == m_cycle)
            entry.writes &= ~static_cast<uint32_t>(FlagWriteClip);
    }
    if (FlagPipelineEntry *entry = pushFlagEntry(FlagWriteClip))
    {
        entry->clip = m_workingClip;
        return;
    }
    reportReservedInstruction(false, 0xFFFFFFFAu);
}

void VU1Interpreter::queueQ(float value, uint32_t latency, uint32_t statusDi)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    m_fdiv.valid = true;
    m_fdiv.readyCycle = m_cycle + latency;
    m_nextScalarCycle = std::min(m_nextScalarCycle, m_fdiv.readyCycle);
    m_fdiv.value = value;
    m_fdiv.statusDi = statusDi & 0x30u;
}

void VU1Interpreter::queueP(float value, uint32_t latency)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (!entry.valid)
        {
            entry.valid = true;
            entry.readyCycle = m_cycle + latency;
            m_nextScalarCycle = std::min(m_nextScalarCycle, entry.readyCycle);
            entry.value = value;
            // EFU throughput is one cycle shorter than result visibility.
            m_efuResourceReady = m_cycle + (latency > 0u ? latency - 1u : 0u);
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF9u);
}

// Stores land at the next cycle boundary, before PATH1's next qword and before any later load, so
// writing at issue is equivalent once PATH1 has consumed everything due up to this cycle.
void VU1Interpreter::storeQuad(uint32_t address, const uint32_t words[4], uint8_t laneMask)
{
    if (m_xgkick.active)
        advanceXgkick(m_cycle);
    if (!m_activeVuData || address + 16u > m_activeVuDataSize)
        return;
    __m128i *const target = reinterpret_cast<__m128i *>(m_activeVuData + address);
    const __m128i mask = _mm_load_si128(reinterpret_cast<const __m128i *>(kDestMask[laneMask & 0xFu]));
    _mm_storeu_si128(target, _mm_blendv_epi8(_mm_loadu_si128(target), _mm_loadu_si128(reinterpret_cast<const __m128i *>(words)), mask));
}

// Flag results are only observable through the flag-reading instructions and the final state, so they
// are retired when one of those needs them rather than every cycle.
void VU1Interpreter::retireFlags()
{
    while (m_flagCount != 0u)
    {
        const FlagPipelineEntry &entry = m_flagPipeline[m_flagHead];
        if (entry.issueCycle + kFmacLatency > m_cycle)
            break;
        if (entry.writes & FlagWriteMac)
            m_state.mac = entry.mac;
        if (entry.writes & FlagWriteStatus)
        {
            const uint32_t current = entry.status & 0xFu;
            m_state.status = (m_state.status & 0xFF0u) | current | ((current | entry.extraSticky) << 6);
        }
        if (entry.writes & FlagWriteSticky)
            m_state.status = (m_state.status & 0x03Fu) | (entry.status & 0xFC0u);
        if (entry.writes & FlagWriteClip)
            m_state.clip = entry.clip;
        m_flagHead = (m_flagHead + 1u) % kMaxFlagEntries;
        --m_flagCount;
    }
}

void VU1Interpreter::commitScalars()
{
    uint64_t next = UINT64_MAX;
    if (m_fdiv.valid && m_fdiv.readyCycle <= m_cycle)
    {
        // FSSET overwrites the sticky D/I bits, so every flag result due before this one goes first.
        const uint64_t now = m_cycle;
        m_cycle = m_fdiv.readyCycle;
        retireFlags();
        m_cycle = now;
        m_state.q = m_fdiv.value;
        const uint32_t currentDi = m_fdiv.statusDi & 0x30u;
        m_state.status = (m_state.status & 0xFCFu) | currentDi | (currentDi << 6);
        m_fdiv = {};
    }
    else if (m_fdiv.valid)
        next = m_fdiv.readyCycle;

    uint64_t newestP = 0;
    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (!entry.valid)
            continue;
        if (entry.readyCycle > m_cycle)
        {
            next = std::min(next, entry.readyCycle);
            continue;
        }
        if (entry.readyCycle >= newestP)
        {
            newestP = entry.readyCycle;
            m_state.p = entry.value;
        }
        entry = {};
    }
    m_nextScalarCycle = next;
}

// PATH1 moves one qword every two cycles. The transfer is replayed in bulk whenever something could
// observe it: a store to VU memory, another XGKICK, or the end of the program.
void VU1Interpreter::advanceXgkick(uint64_t targetCycle)
{
    if (!m_xgkick.active || targetCycle <= m_xgkick.syncedCycle)
        return;
    const uint64_t credit = m_xgkick.cycleCredit + (targetCycle - m_xgkick.syncedCycle);
    m_xgkick.syncedCycle = targetCycle;
    m_xgkick.cycleCredit = static_cast<uint32_t>(credit & 1u);
    uint64_t qwords = credit / 2u;
    while (m_xgkick.active && qwords != 0u)
    {
        const uint32_t offset = m_xgkick.copiedBytes;
        if (offset > XgkickPipeline::kBufferSize - 16u)
        {
            reportReservedInstruction(false, 0xFFFFFFFBu);
            m_xgkick.active = false;
            return;
        }

        const bool atTag = m_xgkick.currentTagEnd == 0u;
        uint32_t bytes = atTag ? 16u : static_cast<uint32_t>(std::min<uint64_t>(qwords * 16u, m_xgkick.currentTagEnd - offset));
        qwords -= (bytes + 15u) / 16u;
        for (uint32_t copied = 0; copied < bytes;)
        {
            const uint32_t source = (m_xgkick.sourceAddress + offset + copied) % m_activeVuDataSize;
            const uint32_t chunk = std::min(bytes - copied, m_activeVuDataSize - source);
            std::memcpy(m_xgkickPacket.data() + offset + copied, m_activeVuData + source, chunk);
            copied += chunk;
        }
        m_xgkick.copiedBytes += bytes;

        if (atTag)
        {
            uint64_t tagLo = 0;
            std::memcpy(&tagLo, m_xgkickPacket.data() + offset, sizeof(tagLo));
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint32_t format = static_cast<uint32_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            uint64_t tagBytes = 16u;
            if (format == 0u)
                tagBytes += static_cast<uint64_t>(nloop) * nreg * 16u;
            else if (format == 1u)
                tagBytes += ((static_cast<uint64_t>(nloop) * nreg + 1u) & ~1ull) * 8u;
            else // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
                tagBytes += static_cast<uint64_t>(nloop) * 16u;

            if (tagBytes > XgkickPipeline::kBufferSize - offset)
            {
                reportReservedInstruction(false, 0xFFFFFFFBu);
                m_xgkick.active = false;
                return;
            }
            m_xgkick.currentTagEnd = offset + static_cast<uint32_t>(tagBytes);
            m_xgkick.currentTagEop = ((tagLo >> 15) & 1u) != 0u;
            if (m_xgkick.currentTagEop)
                m_xgkick.totalBytes = m_xgkick.currentTagEnd;
        }

        if (m_xgkick.copiedBytes >= m_xgkick.currentTagEnd)
        {
            if (m_xgkick.currentTagEop)
                finishXgkick();
            else
            {
                // The next transferred qword is another GIFtag.
                m_xgkick.currentTagEnd = 0u;
                m_xgkick.currentTagEop = false;
            }
        }
    }
}

void VU1Interpreter::finishXgkick()
{
    if (!m_xgkick.active)
        return;

    if (m_activeMemory)
        m_activeMemory->submitGifPacket(GifPathId::Path1, m_xgkickPacket.data(), m_xgkick.totalBytes);
    else if (m_activeGs)
        m_activeGs->processGIFPacket(m_xgkickPacket.data(), m_xgkick.totalBytes);
    m_xgkick.active = false;
}

void VU1Interpreter::startXgkick(uint32_t qwordAddress)
{
    if (m_unit != Unit::VU1 || !m_activeVuData || m_activeVuDataSize < 16u)
        return;

    const uint32_t sourceAddress = (qwordAddress * 16u) % m_activeVuDataSize;
    m_xgkick = {};
    m_xgkick.active = true;
    m_xgkick.sourceAddress = sourceAddress;
    m_xgkick.cycleCredit = 1u; // XGKICK's issue cycle counts toward PATH1.
    m_xgkick.syncedCycle = m_cycle;
}

void VU1Interpreter::flushPipelines()
{
    while (m_xgkick.active)
        advanceXgkick(++m_cycle);
    if (m_flagCount != 0u)
        m_cycle = std::max(m_cycle, m_flagPipeline[(m_flagHead + m_flagCount - 1u) % kMaxFlagEntries].issueCycle + kFmacLatency);
    if (m_fdiv.valid)
        m_cycle = std::max(m_cycle, m_fdiv.readyCycle);
    for (const ScalarPipelineEntry &entry : m_efu)
        if (entry.valid)
            m_cycle = std::max(m_cycle, entry.readyCycle);
    commitScalars();
    retireFlags();
}

PS2_VU_ALWAYS_INLINE uint64_t VU1Interpreter::calculatePairReadyCycle(const DecodedInstructionPair &decoded) const
{
    uint64_t ready = m_cycle;
    const uint32_t now = static_cast<uint32_t>(m_cycle - m_readyBase);
    const auto readyAt = [&](const VfAccess &access)
    {
        return _mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i *>(m_vfReady[access.reg].data())),
                             _mm_load_si128(reinterpret_cast<const __m128i *>(kDestMask[access.lanes])));
    };
    __m128i latest = _mm_max_epu32(_mm_max_epu32(readyAt(decoded.interlockVf[0]), readyAt(decoded.interlockVf[1])),
                                   _mm_max_epu32(readyAt(decoded.interlockVf[2]), readyAt(decoded.interlockVf[3])));
    latest = _mm_max_epu32(latest, _mm_cvtsi32_si128(static_cast<int>(std::max(m_viReady[decoded.interlockVi[0]], m_viReady[decoded.interlockVi[1]]))));
    if (_mm_movemask_epi8(_mm_cmpgt_epi32(latest, _mm_set1_epi32(static_cast<int>(now)))) != 0)
    {
        latest = _mm_max_epu32(latest, _mm_shuffle_epi32(latest, _MM_SHUFFLE(1, 0, 3, 2)));
        latest = _mm_max_epu32(latest, _mm_shuffle_epi32(latest, _MM_SHUFFLE(2, 3, 0, 1)));
        ready = m_readyBase + static_cast<uint32_t>(_mm_cvtsi128_si32(latest));
    }

    if (!decoded.usesSlowUnit)
        return ready;
    if ((decoded.lowerUsage.pipeline == PipelineFdiv || decoded.lowerUsage.waitQ) && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.pipeline == PipelineEfu)
        ready = std::max(ready, m_efuResourceReady);
    if (decoded.lowerUsage.waitP)
    {
        for (const ScalarPipelineEntry &entry : m_efu)
            if (entry.valid)
                ready = std::max(ready, entry.readyCycle);
    }
    return ready;
}

PS2_VU_ALWAYS_INLINE void VU1Interpreter::markPairWrites(const DecodedInstructionPair &decoded)
{
    const uint32_t now = static_cast<uint32_t>(m_cycle - m_readyBase);
    for (uint32_t index = 0; index < 2u; ++index)
    {
        const VfAccess write = decoded.markVf[index];
        __m128i *const target = reinterpret_cast<__m128i *>(m_vfReady[write.reg].data());
        _mm_store_si128(target, _mm_blendv_epi8(_mm_load_si128(target), _mm_set1_epi32(static_cast<int>(now + decoded.markVfLatency[index])),
                                                _mm_load_si128(reinterpret_cast<const __m128i *>(kDestMask[write.lanes]))));
    }
    m_viReady[decoded.markVi] = now + decoded.markViLatency;
    m_viReady[0] = 0u;
}

VU1Interpreter::InstructionUsage VU1Interpreter::decodeUpperUsage(uint32_t upper) const
{
    InstructionUsage usage;
    usage.pipeline = PipelineFmac;
    usage.latency = kFmacLatency;

    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t dest = DEST(upper);
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    const uint8_t fd = FD(upper);

    if (op <= 0x2Fu)
    {
        addVfRead(usage, fs, dest);
        addVfWrite(usage, fd, dest);
        if (op <= 0x1Bu)
            addVfRead(usage, ft, laneForComponent(op & 3u));
        else if (op >= 0x28u)
            addVfRead(usage, ft, op == 0x2Eu ? 0xEu : dest);
        if (op == 0x08u || op == 0x09u || op == 0x0Au || op == 0x0Bu ||
            op == 0x0Cu || op == 0x0Du || op == 0x0Eu || op == 0x0Fu ||
            op == 0x21u || op == 0x23u || op == 0x25u || op == 0x27u ||
            op == 0x29u || op == 0x2Du || op == 0x2Eu)
        {
            usage.accRead = dest;
        }
        return usage;
    }

    if (op >= 0x3Cu)
    {
        const uint8_t special = static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu));
        const bool writesAcc =
            special <= 0x0Fu ||
            (special >= 0x18u && special <= 0x1Cu) ||
            special == 0x1Eu ||
            (special >= 0x20u && special <= 0x2Au) ||
            (special >= 0x2Cu && special <= 0x2Eu);
        if (writesAcc)
        {
            addVfRead(usage, fs, dest);
            if (special <= 0x1Bu)
                addVfRead(usage, ft, laneForComponent(special & 3u));
            else if ((special >= 0x28u && special <= 0x2Eu))
                addVfRead(usage, ft, special == 0x2Eu ? 0xEu : dest);
            usage.accWrite = dest;
            if ((special >= 0x08u && special <= 0x0Fu) ||
                special == 0x21u || special == 0x23u || special == 0x25u ||
                special == 0x27u || special == 0x29u || special == 0x2Du)
            {
                usage.accRead = dest;
            }
        }
        else if (special >= 0x10u && special <= 0x17u)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Du)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Fu)
        {
            addVfRead(usage, fs, 0xEu);
            addVfRead(usage, ft, 0x1u);
            usage.writesClip = true;
        }
        else if (special != 0x2Fu && special != 0x30u)
        {
            usage.reserved = true;
        }
        return usage;
    }

    usage.reserved = true;
    return usage;
}

VU1Interpreter::InstructionUsage VU1Interpreter::decodeLowerUsage(uint32_t lower) const
{
    InstructionUsage usage;
    if (lower == 0u || lower == 0x8000033Cu)
        return usage;

    const uint8_t opHi = static_cast<uint8_t>((lower >> 25) & 0x7Fu);
    const uint8_t vfT = FT(lower);
    const uint8_t vfS = FS(lower);
    const uint8_t viT = VIT(lower);
    const uint8_t viS = VIS(lower);
    const uint8_t viD = VID(lower);
    const uint8_t dest = DEST(lower);
    auto readVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viRead |= static_cast<uint16_t>(1u << reg);
    };
    auto writeVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viWrite |= static_cast<uint16_t>(1u << reg);
    };

    switch (opHi)
    {
    case 0x00:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        return usage;
    case 0x01:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viT);
        addVfRead(usage, vfS, dest);
        return usage;
    case 0x04:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x05:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x08:
    case 0x09:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x10:
    case 0x12:
    case 0x13:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(1u);
        return usage;
    case 0x11:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        usage.writesClip = true;
        return usage;
    case 0x14:
    case 0x16:
    case 0x17:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x15:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        return usage;
    case 0x18:
    case 0x1A:
    case 0x1B:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x1C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(viT);
        return usage;
    case 0x20:
        usage.pipeline = PipelineBranch;
        return usage;
    case 0x21:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x24:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x25:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x28:
    case 0x29:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x2C:
    case 0x2D:
    case 0x2E:
    case 0x2F:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x40:
        break;
    default:
        usage.reserved = true;
        return usage;
    }

    const uint8_t direct = static_cast<uint8_t>(lower & 0x3Fu);
    if (direct == 0x30u || direct == 0x31u || direct == 0x34u || direct == 0x35u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        readVi(viT);
        writeVi(viD);
        return usage;
    }
    if (direct == 0x32u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    }
    if (direct < 0x3Cu)
    {
        usage.reserved = true;
        return usage;
    }

    const uint8_t special = static_cast<uint8_t>((lower & 3u) | ((lower >> 4) & 0x7Cu));
    switch (special)
    {
    case 0x30:
    case 0x31:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfRead(usage, vfS, special == 0x31u ? 0xFu : dest);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x34:
    case 0x36:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        usage.viLatency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x35:
    case 0x37:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viT);
        writeVi(viT);
        addVfRead(usage, vfS, dest);
        break;
    case 0x38:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x39:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3A:
        usage.pipeline = PipelineFdiv;
        usage.latency = 13u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3B:
        usage.pipeline = PipelineFdiv;
        usage.waitQ = true;
        break;
    case 0x3C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        writeVi(viT);
        break;
    case 0x3D:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x3E:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        break;
    case 0x3F:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        break;
    case 0x40:
    case 0x41:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x42:
    case 0x43:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x64:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x68:
    case 0x69:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        break;
    case 0x6C:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineXgkick;
        usage.latency = 2u;
        readVi(viS);
        break;
    case 0x70:
    case 0x71:
    case 0x72:
    case 0x73:
    case 0x74:
    case 0x75:
    case 0x76:
    case 0x78:
    case 0x79:
    case 0x7A:
    case 0x7C:
    case 0x7D:
    case 0x7E:
        // EFU (PCSX2 LowerOP_T3_xx): ESADD 70, ERSADD 71, ELENG 72, ERLENG 73, EATANxy 74, EATANxz 75, ESUM 76, ESQRT 78,
        // ERSQRT 79, ERCPR 7A, ESIN 7C, EATAN 7D, EEXP 7E (77 is invalid)
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        switch (special)
        {
        case 0x70:
            usage.latency = 11u;
            break;
        case 0x71:
        case 0x72:
        case 0x79:
            usage.latency = 18u;
            break;
        case 0x73:
            usage.latency = 24u;
            break;
        case 0x74:
        case 0x75:
        case 0x7D:
            usage.latency = 54u;
            break;
        case 0x76:
        case 0x78:
        case 0x7A:
            usage.latency = 12u;
            break;
        case 0x7C:
            usage.latency = 29u;
            break;
        case 0x7E:
            usage.latency = 44u;
            break;
        default:
            break;
        }
        if (special >= 0x70u && special <= 0x73u)
            addVfRead(usage, vfS, 0xEu);
        else if (special == 0x74u)
            addVfRead(usage, vfS, 0xCu);
        else if (special == 0x75u)
            addVfRead(usage, vfS, 0xAu);
        else if (special == 0x76u)
            addVfRead(usage, vfS, 0xFu);
        else
            addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x7B:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        usage.waitP = true;
        break;
    default:
        usage.reserved = true;
        break;
    }
    return usage;
}

VU1Interpreter::DecodedInstructionPair VU1Interpreter::decodeInstructionPair(const uint8_t *vuCode, uint32_t pc) const
{
    DecodedInstructionPair decoded;
    std::memcpy(&decoded.lower, vuCode + pc, sizeof(decoded.lower));
    std::memcpy(&decoded.upper, vuCode + pc + sizeof(decoded.lower), sizeof(decoded.upper));
    decoded.iBit = (decoded.upper & 0x80000000u) != 0u;
    decoded.eBit = (decoded.upper & 0x40000000u) != 0u;
    decoded.mBit = (decoded.upper & 0x20000000u) != 0u;
    decoded.dBit = (decoded.upper & 0x10000000u) != 0u;
    decoded.tBit = (decoded.upper & 0x08000000u) != 0u;
    decoded.upperUsage = decodeUpperUsage(decoded.upper);
    if (!decoded.iBit)
        decoded.lowerUsage = decodeLowerUsage(decoded.lower);

    const uint8_t upperWriteReg = decoded.upperUsage.vfWrite.reg;
    if (upperWriteReg != 0u && (vfReadLanes(decoded.lowerUsage, upperWriteReg) != 0u || decoded.lowerUsage.vfWrite.reg == upperWriteReg))
    {
        decoded.upperVfShadowReg = upperWriteReg;
        if (decoded.lowerUsage.vfWrite.reg == upperWriteReg)
            decoded.suppressedLowerVf = upperWriteReg;
    }

    decoded.reserved = decoded.upperUsage.reserved || decoded.lowerUsage.reserved;
    decoded.upperHandler = selectUpperHandler(decoded.upper);
    decoded.hasLower = !decoded.iBit && decoded.lower != 0u && decoded.lower != 0x8000033Cu;
    decoded.hasControlBits = decoded.eBit || decoded.dBit || decoded.tBit;
    uint32_t interlocks = 0;
    for (const InstructionUsage *usage : {&decoded.upperUsage, &decoded.lowerUsage})
        for (uint32_t index = 0; index < usage->vfReadCount; ++index)
            if (usage->vfRead[index].reg != 0u)
                decoded.interlockVf[interlocks++] = usage->vfRead[index];
    const InstructionUsage &lowerUse = decoded.lowerUsage;
    // No instruction reads more than two VI registers or writes more than one.
    if (uint32_t reads = lowerUse.viRead & 0xFFFEu; reads != 0u)
    {
        decoded.interlockVi[0] = static_cast<uint8_t>(std::countr_zero(reads));
        reads &= reads - 1u;
        decoded.interlockVi[1] = reads != 0u ? static_cast<uint8_t>(std::countr_zero(reads)) : uint8_t{0};
    }
    if (const uint32_t writes = lowerUse.viWrite & 0xFFFEu; writes != 0u)
    {
        decoded.markVi = static_cast<uint8_t>(std::countr_zero(writes));
        decoded.markViLatency = lowerUse.viLatency != 0u ? lowerUse.viLatency : lowerUse.latency;
        if (lowerUse.delaysNextBranchRead)
            decoded.branchBackupVi = decoded.markVi;
    }
    if (lowerUse.vfWrite.reg != 0u && decoded.suppressedLowerVf != lowerUse.vfWrite.reg)
    {
        decoded.markVf[0] = lowerUse.vfWrite;
        decoded.markVfLatency[0] = lowerUse.vfLatency != 0u ? lowerUse.vfLatency : lowerUse.latency;
    }
    if (upperWriteReg != 0u)
    {
        decoded.markVf[1] = decoded.upperUsage.vfWrite;
        decoded.markVfLatency[1] = decoded.upperUsage.vfLatency != 0u ? decoded.upperUsage.vfLatency : decoded.upperUsage.latency;
    }
    if (decoded.hasLower)
    {
        decoded.lowerHandler = selectLowerHandler(decoded.lower);
        const uint32_t opHi = decoded.lower >> 25;
        decoded.readsFlags = opHi >= 0x10u && opHi <= 0x1Cu && opHi != 0x11u && opHi != 0x15u;
        decoded.usesSlowUnit = decoded.lowerUsage.pipeline == PipelineFdiv || decoded.lowerUsage.pipeline == PipelineEfu ||
                               decoded.lowerUsage.pipeline == PipelineXgkick || decoded.lowerUsage.waitQ || decoded.lowerUsage.waitP;
    }
    return decoded;
}

void VU1Interpreter::rebuildDecodedCodeCache(const uint8_t *vuCode, uint32_t codeSize,
                                             const PS2Memory *memory, uint64_t generation)
{
    const uint32_t pairCount = std::min<uint32_t>(codeSize / 8u, kMaxDecodedPairs);
    for (uint32_t i = 0; i < pairCount; ++i)
        m_decodedCodeCache[i] = decodeInstructionPair(vuCode, i * 8u);

    m_compiled = nullptr;
    if (m_unit == Unit::VU1)
        for (const VU1CompiledImage *image : compiledImages())
            if (image->codeSize == codeSize && std::memcmp(image->code, vuCode, codeSize) == 0)
                m_compiled = image;

    m_cachedVuCode = vuCode;
    m_cachedMemory = memory;
    m_cachedCodeSize = codeSize;
    m_cachedCodeGeneration = generation;
    m_decodedCodeCacheValid = true;
}

// The decoded copy of the unit's own micro memory, or null when the code lives elsewhere. Micro memory
// cannot change while a program runs, so one check per run is enough.
const VU1Interpreter::DecodedInstructionPair *VU1Interpreter::decodedCacheFor(const uint8_t *vuCode, uint32_t codeSize, PS2Memory *memory)
{
    const bool tracked = memory != nullptr &&
                         ((m_unit == Unit::VU1 && vuCode == memory->getVU1Code()) ||
                          (m_unit == Unit::VU0 && vuCode == memory->getVU0Code()));
    if (!tracked)
        return nullptr;

    const uint64_t generation = m_unit == Unit::VU1 ? memory->getVU1CodeGeneration() : memory->getVU0CodeGeneration();
    if (!m_decodedCodeCacheValid ||
        m_cachedVuCode != vuCode ||
        m_cachedMemory != memory ||
        m_cachedCodeSize != codeSize ||
        m_cachedCodeGeneration != generation)
    {
        rebuildDecodedCodeCache(vuCode, codeSize, memory, generation);
    }
    return m_decodedCodeCache.data();
}

void VU1Interpreter::reportReservedInstruction(bool upper, uint32_t instruction)
{
    RUNTIME_ERROR(
        "[VU" << (m_unit == Unit::VU1 ? "1" : "0")
              << " reserved " << (upper ? "upper" : "lower")
              << "] cycle=" << m_cycle
              << " pc=0x" << std::hex << m_state.pc
              << " instruction=0x" << instruction
              << std::dec << '\n');
    m_stopRequested = true;
}

void VU1Interpreter::execute(uint8_t *vuCode, uint32_t codeSize,
                             uint8_t *vuData, uint32_t dataSize,
                             GS &gs, PS2Memory *memory,
                             uint32_t startPC, uint32_t top, uint32_t itop,
                             uint32_t maxCycles)
{
    resetScheduler();
    m_state.pc = startPC & microAddressMask();
    m_state.ebit = false;
    m_state.haltAfterDelaySlot = false;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_state.top = top;
    m_state.itop = itop;
    m_state.branchPending = false;
    m_state.branchTarget = 0;
    m_state.branchDelay = 0;
    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

void VU1Interpreter::resume(uint8_t *vuCode, uint32_t codeSize,
                            uint8_t *vuData, uint32_t dataSize,
                            GS &gs, PS2Memory *memory,
                            uint32_t top, uint32_t itop, uint32_t maxCycles)
{
    m_state.top = top;
    m_state.itop = itop;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

void VU1Interpreter::run(uint8_t *vuCode, uint32_t codeSize,
                         uint8_t *vuData, uint32_t dataSize,
                         GS &gs, PS2Memory *memory, uint32_t maxCycles)
{
    m_activeVuData = vuData;
    m_activeVuDataSize = dataSize;
    m_activeGs = &gs;
    m_activeMemory = memory;

    const VuRounding rounding;
    const uint64_t budgetEnd = m_cycle + maxCycles;
    if (m_cycle - m_readyBase > 0x40000000u) // keep the 32-bit scoreboard far from wrapping
    {
        m_vfReady = {};
        m_viReady = {};
        m_readyBase = m_cycle;
    }
    const DecodedInstructionPair *const cache = decodedCacheFor(vuCode, codeSize, memory);
    bool programEnded = false;
    const auto issueUpper = [this](const DecodedInstructionPair &pair)
    {
        if (!pair.upperHandler)
            return;
        if (m_exactFmacOnly)
            execUpper(pair.upper);
        else
            pair.upperHandler(*this, pair.upper);
    };
    // A fresh start of a program that was translated ahead of time.
    if (cache && m_compiled && m_cycle == m_readyBase && !m_exactFmacOnly && !m_state.branchPending && !m_state.ebit &&
        !m_state.haltAfterDelaySlot && !m_xgkick.active && !m_fdiv.valid && m_flagCount == 0u)
        for (uint32_t i = 0; i < m_compiled->entryCount; ++i)
            if (m_compiled->entries[i].pc == m_state.pc)
            {
                programEnded = m_compiled->entries[i].run(*this, budgetEnd);
                break;
            }
    while (!programEnded && m_cycle < budgetEnd && !m_stopRequested)
    {
        if (m_cycle >= m_nextScalarCycle)
            commitScalars();
        if (m_state.pc + 8u > codeSize)
            break;

        const uint32_t pairIndex = m_state.pc / 8u;
        const DecodedInstructionPair &decoded = cache && (m_state.pc & 7u) == 0u && pairIndex < kMaxDecodedPairs
                                                    ? cache[pairIndex]
                                                    : (m_uncachedPair = decodeInstructionPair(vuCode, m_state.pc));
        if (decoded.reserved)
        {
            reportReservedInstruction(decoded.upperUsage.reserved, decoded.upperUsage.reserved ? decoded.upper : decoded.lower);
            break;
        }

        if (const uint64_t readyCycle = calculatePairReadyCycle(decoded); readyCycle > m_cycle)
        {
            m_cycle = std::min(readyCycle, budgetEnd);
            if (m_cycle >= m_nextScalarCycle)
                commitScalars();
            if (m_cycle >= budgetEnd)
                break;
        }
        if (m_xgkick.active && decoded.lowerUsage.pipeline == PipelineXgkick)
        {
            advanceXgkick(m_cycle);
            while (m_xgkick.active && m_cycle < budgetEnd)
                advanceXgkick(++m_cycle);
            if (m_cycle >= m_nextScalarCycle)
                commitScalars();
            if (m_cycle >= budgetEnd)
                break;
        }

        const int32_t oldVi = m_state.vi[decoded.branchBackupVi];

        if (decoded.readsFlags)
            retireFlags();

        // VF, VI and ACC results are written at issue. Every reader interlocks until the producer's
        // latency has elapsed (calculatePairReadyCycle), so no instruction can observe them early.
        if (decoded.iBit)
        {
            issueUpper(decoded);
            float immediate = 0.0f;
            std::memcpy(&immediate, &decoded.lower, sizeof(immediate));
            m_state.i = normalizeOperand(immediate);
        }
        else if (decoded.upperVfShadowReg != 0u)
        {
            // The lower instruction reads the register as it was before the upper one wrote it.
            float *const shadowed = m_state.vf[decoded.upperVfShadowReg];
            const __m128 before = _mm_loadu_ps(shadowed);
            issueUpper(decoded);
            const __m128 after = _mm_loadu_ps(shadowed);
            _mm_storeu_ps(shadowed, before);
            if (decoded.lowerHandler)
                decoded.lowerHandler(*this, decoded.lower);
            _mm_storeu_ps(shadowed, after);
        }
        else
        {
            issueUpper(decoded);
            if (decoded.lowerHandler)
                decoded.lowerHandler(*this, decoded.lower);
        }

        markPairWrites(decoded);
        m_viBranchBackupValue = oldVi;
        m_viBranchBackupReg = decoded.branchBackupVi;
        m_viBranchBackupValid = decoded.branchBackupVi != 0u;

        _mm_storeu_ps(m_state.vf[0], _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f));
        m_state.vi[0] = 0;

        uint32_t nextPc = m_state.pc + 8u;
        if (nextPc >= codeSize)
            nextPc = 0u;
        m_state.pc = nextPc;

        if (m_state.branchPending)
        {
            if (m_state.branchDelay == 0u)
            {
                m_state.pc = m_state.branchTarget & microAddressMask();
                m_state.branchPending = false;
            }
            else
            {
                --m_state.branchDelay;
            }
        }

        if (decoded.hasControlBits || m_state.ebit || m_state.haltAfterDelaySlot)
        {
            const bool dHalt = decoded.dBit && m_state.dBitEnabled;
            const bool tHalt = decoded.tBit && m_state.tBitEnabled;
            const bool haltBit = dHalt || tHalt;
            const bool haltBranch = haltBit && decoded.lowerUsage.pipeline == PipelineBranch;

            if (m_state.haltAfterDelaySlot)
            {
                m_state.stoppedByD = m_pendingHaltD;
                m_state.stoppedByT = m_pendingHaltT;
                programEnded = true;
            }
            else if (m_state.ebit)
                programEnded = true;
            else if (haltBit && !haltBranch)
            {
                m_state.stoppedByD = dHalt;
                m_state.stoppedByT = tHalt;
                programEnded = true;
            }
            else if (decoded.eBit)
                m_state.ebit = true;
            else if (haltBranch)
            {
                m_state.haltAfterDelaySlot = true;
                m_pendingHaltD = dHalt;
                m_pendingHaltT = tHalt;
            }
        }

        ++m_cycle;
        if (programEnded)
            break;
    }

    advanceXgkick(m_cycle);
    commitScalars();
    retireFlags();
    if (programEnded)
    {
        flushPipelines();
        m_state.ebit = false;
        m_state.haltAfterDelaySlot = false;
        m_pendingHaltD = false;
        m_pendingHaltT = false;
    }
    m_state.cycles = m_cycle;
}
