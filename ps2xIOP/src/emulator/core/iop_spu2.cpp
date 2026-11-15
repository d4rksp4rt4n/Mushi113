#include "iop_spu2.h"

#include <algorithm>
#include <cstring>

namespace ps2x::iop::detail
{
    namespace
    {
        constexpr uint32_t kRamMask = IopSpu2::kRamBytes - 1u;
        constexpr uint32_t kBlockBytes = 16u;
        constexpr uint64_t kBlockSamples = 28u * 4096u; // 28 samples per ADPCM block, 4.12 fixed point
        constexpr uint8_t kFlagEnd = 0x01u;
        constexpr uint8_t kFlagRepeat = 0x02u;
        constexpr uint8_t kFlagLoopStart = 0x04u;
        constexpr uint64_t kReleaseCycles = 20u * 36864u; // ~20 ms: long enough to be seen as "releasing"
        // Limitation: bounded catch-up per query; a voice idle-polled after minutes just resumes late.
        constexpr uint32_t kMaxBlocksPerAdvance = 1u << 16u;

        // Register offsets inside one core.
        constexpr uint32_t kVoiceParamEnd = 0x180u;  // 24 voices * 0x10
        constexpr uint32_t kRegKonLo = 0x1A0u, kRegKonHi = 0x1A2u;
        constexpr uint32_t kRegKoffLo = 0x1A4u, kRegKoffHi = 0x1A6u;
        constexpr uint32_t kRegTsaHi = 0x1A8u, kRegTsaLo = 0x1AAu, kRegFifo = 0x1ACu;
        constexpr uint32_t kVoiceAddrBase = 0x1C0u, kVoiceAddrEnd = 0x1C0u + 24u * 0xCu;
        constexpr uint32_t kRegEndxLo = 0x340u, kRegEndxHi = 0x342u;
    }

    IopSpu2::IopSpu2() : m_ram(kRamBytes, 0u) {}

    void IopSpu2::reset()
    {
        m_cores = {};
        std::fill(m_ram.begin(), m_ram.end(), uint8_t{0});
    }

    void IopSpu2::advance(Core &core, uint32_t voiceIndex, uint64_t cycle)
    {
        Voice &voice = core.voices[voiceIndex];
        if (!voice.on || cycle <= voice.lastCycle)
            return;

        if (voice.released && cycle - voice.releaseCycle >= kReleaseCycles)
        {
            voice.on = false;
            return;
        }

        const uint64_t samples = (cycle - voice.lastCycle) / kCyclesPerSample;
        if (samples == 0u)
            return;
        voice.lastCycle += samples * kCyclesPerSample;
        voice.fraction += samples * voice.pitch;

        uint32_t guard = 0u;
        while (voice.fraction >= kBlockSamples)
        {
            if (++guard > kMaxBlocksPerAdvance)
            {
                voice.fraction = 0u;
                break;
            }
            voice.fraction -= kBlockSamples;
            const uint8_t flags = m_ram[(voice.position + 1u) & kRamMask];
            if ((flags & kFlagLoopStart) != 0u)
                voice.loop = voice.position / 2u;
            if ((flags & kFlagEnd) == 0u)
            {
                voice.position = (voice.position + kBlockBytes) & kRamMask;
                continue;
            }
            core.endx |= 1u << voiceIndex;
            if ((flags & kFlagRepeat) == 0u)
            {
                voice.on = false; // one-shot sample finished: hardware mutes the voice
                voice.fraction = 0u;
                break;
            }
            voice.position = (voice.loop * 2u) & kRamMask;
        }
    }

    void IopSpu2::keyOn(Core &core, uint32_t mask, uint64_t cycle)
    {
        for (uint32_t i = 0; i < kVoices; ++i)
        {
            if ((mask & (1u << i)) == 0u)
                continue;
            Voice &voice = core.voices[i];
            voice.on = true;
            voice.released = false;
            voice.position = (voice.start * 2u) & kRamMask;
            voice.fraction = 0u;
            voice.lastCycle = cycle;
            core.endx &= ~(1u << i);
        }
    }

    void IopSpu2::keyOff(Core &core, uint32_t mask, uint64_t cycle)
    {
        for (uint32_t i = 0; i < kVoices; ++i)
        {
            Voice &voice = core.voices[i];
            if ((mask & (1u << i)) == 0u || !voice.on || voice.released)
                continue;
            advance(core, i, cycle);
            voice.released = true;
            voice.releaseCycle = cycle;
        }
    }

    bool IopSpu2::read16(uint32_t offset, uint64_t cycle, uint16_t &value)
    {
        if (offset >= kRegisterSpan)
            return false;
        Core &core = m_cores[offset >> 10u];
        const uint32_t reg = offset & 0x3FFu;

        if (reg < kVoiceParamEnd && (reg & 0xFu) == 0xAu) // ENVX
        {
            const uint32_t index = reg >> 4u;
            advance(core, index, cycle);
            const Voice &voice = core.voices[index];
            value = !voice.on ? 0u : (voice.released ? 0x1000u : 0x7FFFu);
            return true;
        }
        if (reg >= kVoiceAddrBase && reg < kVoiceAddrEnd && ((reg - kVoiceAddrBase) % 0xCu) >= 8u) // NAX
        {
            const uint32_t index = (reg - kVoiceAddrBase) / 0xCu;
            advance(core, index, cycle);
            const uint32_t words = core.voices[index].position / 2u;
            value = static_cast<uint16_t>(((reg - kVoiceAddrBase) % 0xCu) == 8u ? (words >> 16u) & 0xFu : words & 0xFFFFu);
            return true;
        }
        if (reg == kRegEndxLo || reg == kRegEndxHi)
        {
            for (uint32_t i = 0; i < kVoices; ++i)
                advance(core, i, cycle);
            value = static_cast<uint16_t>(reg == kRegEndxLo ? core.endx & 0xFFFFu : (core.endx >> 16u) & 0xFFu);
            return true;
        }
        return false;
    }

    void IopSpu2::write16(uint32_t offset, uint16_t value, uint64_t cycle)
    {
        if (offset >= kRegisterSpan)
            return;
        Core &core = m_cores[offset >> 10u];
        const uint32_t reg = offset & 0x3FFu;

        if (reg < kVoiceParamEnd)
        {
            if ((reg & 0xFu) == 0x4u) // PITCH
            {
                const uint32_t index = reg >> 4u;
                advance(core, index, cycle);
                core.voices[index].pitch = value & 0x3FFFu;
            }
            return;
        }
        if (reg >= kVoiceAddrBase && reg < kVoiceAddrEnd)
        {
            Voice &voice = core.voices[(reg - kVoiceAddrBase) / 0xCu];
            switch ((reg - kVoiceAddrBase) % 0xCu)
            {
            case 0u: voice.start = (voice.start & 0xFFFFu) | (static_cast<uint32_t>(value & 0xFu) << 16u); break;
            case 2u: voice.start = (voice.start & 0xF0000u) | value; break;
            case 4u: voice.loop = (voice.loop & 0xFFFFu) | (static_cast<uint32_t>(value & 0xFu) << 16u); break;
            case 6u: voice.loop = (voice.loop & 0xF0000u) | value; break;
            default: break;
            }
            return;
        }
        switch (reg)
        {
        case kRegKonLo: keyOn(core, value, cycle); break;
        case kRegKonHi: keyOn(core, static_cast<uint32_t>(value & 0xFFu) << 16u, cycle); break;
        case kRegKoffLo: keyOff(core, value, cycle); break;
        case kRegKoffHi: keyOff(core, static_cast<uint32_t>(value & 0xFFu) << 16u, cycle); break;
        case kRegTsaHi: core.transferAddress = (core.transferAddress & 0xFFFFu) | (static_cast<uint32_t>(value & 0xFu) << 16u); break;
        case kRegTsaLo: core.transferAddress = (core.transferAddress & 0xF0000u) | value; break;
        case kRegFifo:
        {
            const uint32_t at = (core.transferAddress * 2u) & kRamMask;
            m_ram[at] = static_cast<uint8_t>(value);
            m_ram[(at + 1u) & kRamMask] = static_cast<uint8_t>(value >> 8u);
            core.transferAddress = (core.transferAddress + 1u) & 0xFFFFFu;
            break;
        }
        case kRegEndxLo:
        case kRegEndxHi:
            core.endx = 0u; // any write clears ENDX
            break;
        default:
            break;
        }
    }

    void IopSpu2::dmaWrite(uint32_t coreIndex, const uint8_t *source, size_t bytes)
    {
        Core &core = m_cores[coreIndex & 1u];
        uint32_t at = (core.transferAddress * 2u) & kRamMask;
        for (size_t i = 0; i < bytes; ++i)
        {
            m_ram[at] = source[i];
            at = (at + 1u) & kRamMask;
        }
        core.transferAddress = (core.transferAddress + static_cast<uint32_t>(bytes / 2u)) & 0xFFFFFu;
    }
}
