#include "iop_spu2.h"

#include <algorithm>
#include <cstring>

namespace ps2x::iop::detail
{
    namespace
    {
        constexpr uint32_t kWordMask = IopSpu2::kRamBytes / 2u - 1u;
        constexpr uint32_t kBlockWords = 8u;
        constexpr uint32_t kBlockSamples = 28u;
        constexpr uint8_t kFlagEnd = 0x01u;
        constexpr uint8_t kFlagRepeat = 0x02u;
        constexpr uint8_t kFlagLoopStart = 0x04u;
        // A longer gap (a host stall, a debugger) is skipped instead of being played.
        constexpr uint64_t kMaxCatchUpSamples = 48000u;

        // Register offsets inside one core.
        constexpr uint32_t kVoiceParamEnd = 0x180u; // 24 voices * 0x10
        constexpr uint32_t kRegVmixl = 0x188u, kRegVmixEnd = 0x198u, kRegMmix = 0x198u, kRegAttr = 0x19Au;
        constexpr uint32_t kRegIrqaHi = 0x19Cu, kRegIrqaLo = 0x19Eu;
        constexpr uint32_t kRegKonLo = 0x1A0u, kRegKonHi = 0x1A2u;
        constexpr uint32_t kRegKoffLo = 0x1A4u, kRegKoffHi = 0x1A6u;
        constexpr uint32_t kRegTsaHi = 0x1A8u, kRegTsaLo = 0x1AAu, kRegFifo = 0x1ACu;
        constexpr uint32_t kVoiceAddrBase = 0x1C0u, kVoiceAddrEnd = 0x1C0u + 24u * 0xCu;
        constexpr uint32_t kReverbBase = 0x2E0u, kRegEeaHi = 0x33Cu;
        constexpr uint32_t kRegEndxLo = 0x340u, kRegEndxHi = 0x342u;
        // Absolute offsets: master and reverb volumes, 0x28 bytes per core.
        constexpr uint32_t kVolumeBase = 0x760u, kVolumeSpan = 0x28u;
        constexpr uint32_t kRegIrqInfo = 0x7C2u;

        constexpr uint16_t kAttrEnable = 0x8000u, kAttrUnmute = 0x4000u, kAttrEffects = 0x0080u;

        // Reverb registers, as indices of the hi/lo pairs from 0x2E0 on. Left and right follow each other.
        enum ReverbAddress : uint32_t
        {
            Esa,
            Apf1Size,
            Apf2Size,
            SameDest,
            Comb1 = SameDest + 2u,
            Comb2 = Comb1 + 2u,
            SameSource = Comb2 + 2u,
            DiffDest = SameSource + 2u,
            Comb3 = DiffDest + 2u,
            Comb4 = Comb3 + 2u,
            DiffSource = Comb4 + 2u,
            Apf1Dest = DiffSource + 2u,
            Apf2Dest = Apf1Dest + 2u,
        };
        enum ReverbVolume : uint32_t
        {
            VolIir,
            VolComb1,
            VolComb2,
            VolComb3,
            VolComb4,
            VolWall,
            VolApf1,
            VolApf2,
            VolIn,
        };

        int32_t clamp16(int32_t value)
        {
            return std::clamp(value, -0x8000, 0x7FFF);
        }

        int32_t scale(int32_t sample, int32_t volume)
        {
            return static_cast<int32_t>((static_cast<int64_t>(sample) * volume) >> 15);
        }

        void setHalf(uint32_t &target, bool high, uint16_t value, uint32_t highMask)
        {
            target = high ? (target & 0xFFFFu) | ((value & highMask) << 16u) : (target & (highMask << 16u)) | value;
        }

        // Fixed volumes hold bits 14..0 of a signed value with its sign in bit 14. A sweep keeps the old volume.
        void setVolume(int16_t &target, uint16_t value)
        {
            if ((value & 0x8000u) == 0u)
                target = static_cast<int16_t>(value << 1u);
        }
    }

    IopSpu2::IopSpu2() : m_ram(kRamBytes, 0u) {}

    void IopSpu2::reset()
    {
        m_cores = {};
        std::fill(m_ram.begin(), m_ram.end(), uint8_t{0});
        m_output.clear();
        m_cycle = 0u;
        m_sample = 0u;
        m_irqInfo = 0u;
        m_irqPending = false;
    }

    int16_t IopSpu2::ram16(uint32_t word) const
    {
        int16_t value;
        std::memcpy(&value, m_ram.data() + (word & kWordMask) * 2u, sizeof(value));
        return value;
    }

    void IopSpu2::setRam16(uint32_t word, int16_t value)
    {
        std::memcpy(m_ram.data() + (word & kWordMask) * 2u, &value, sizeof(value));
    }

    void IopSpu2::touch(uint32_t firstWord, uint32_t words)
    {
        for (uint32_t i = 0; i < 2u; ++i)
        {
            const uint16_t bit = static_cast<uint16_t>(4u << i);
            if (!m_cores[i].irqEnabled() || (m_irqInfo & bit) != 0u || ((m_cores[i].irqAddress - firstWord) & kWordMask) >= words)
                continue;
            m_irqInfo |= bit;
            m_irqPending = true;
        }
    }

    bool IopSpu2::takeInterrupt() noexcept
    {
        const bool pending = m_irqPending;
        m_irqPending = false;
        return pending;
    }

    void IopSpu2::loadBlock(Voice &voice)
    {
        static constexpr int32_t kFilter[8][2] = {{0, 0}, {60, 0}, {115, -52}, {98, -55}, {122, -60}, {0, 0}, {0, 0}, {0, 0}};

        touch(voice.position, kBlockWords);
        const uint8_t *block = m_ram.data() + (voice.position & kWordMask & ~(kBlockWords - 1u)) * 2u;
        voice.flags = block[1];
        if ((voice.flags & kFlagLoopStart) != 0u && !voice.loopWritten)
            voice.loop = voice.position;
        if (voice.phase == Phase::Off)
            return; // silent: only where it reads matters

        const uint32_t shift = std::min<uint32_t>(block[0] & 0xFu, 12u);
        const int32_t *filter = kFilter[(block[0] >> 4u) & 7u];
        std::copy(voice.samples.end() - 3, voice.samples.end(), voice.samples.begin());
        int32_t last = voice.samples[2], beforeLast = voice.samples[1];
        for (uint32_t i = 0; i < kBlockSamples; ++i)
        {
            const uint32_t nibble = (block[2u + i / 2u] >> ((i & 1u) * 4u)) & 0xFu;
            const int32_t raw = static_cast<int16_t>(nibble << 12u) >> shift;
            const int32_t sample = clamp16(raw + ((last * filter[0] + beforeLast * filter[1] + 32) >> 6));
            voice.samples[3u + i] = static_cast<int16_t>(sample);
            beforeLast = last;
            last = sample;
        }
    }

    void IopSpu2::stepEnvelope(Voice &voice)
    {
        bool exponential = true, falling = true;
        uint32_t shift = 0u;
        int32_t step = -8;
        switch (voice.phase)
        {
        case Phase::Attack:
            exponential = (voice.adsr1 & 0x8000u) != 0u;
            falling = false;
            shift = (voice.adsr1 >> 10u) & 0x1Fu;
            step = 7 - static_cast<int32_t>((voice.adsr1 >> 8u) & 3u);
            break;
        case Phase::Decay:
            shift = (voice.adsr1 >> 4u) & 0xFu;
            break;
        case Phase::Sustain:
        {
            exponential = (voice.adsr2 & 0x8000u) != 0u;
            falling = (voice.adsr2 & 0x4000u) != 0u;
            shift = (voice.adsr2 >> 8u) & 0x1Fu;
            const int32_t rate = static_cast<int32_t>((voice.adsr2 >> 6u) & 3u);
            if (shift == 0x1Fu && rate == 3)
                return; // holds forever
            step = falling ? rate - 8 : 7 - rate;
            break;
        }
        case Phase::Release:
            exponential = (voice.adsr2 & 0x20u) != 0u;
            shift = voice.adsr2 & 0x1Fu;
            if (shift == 0x1Fu)
                return;
            break;
        case Phase::Off:
            return;
        }

        uint32_t increment = 0x8000u >> (shift > 11u ? shift - 11u : 0u);
        int32_t change = shift < 11u ? step * (1 << (11u - shift)) : step;
        if (exponential && !falling && voice.envelope > 0x6000)
        {
            if (shift < 10u)
                change /= 4;
            else
                increment /= 4u;
        }
        else if (exponential && falling)
        {
            change = (change * voice.envelope) >> 15;
        }

        voice.envelopeCounter += std::max(increment, 1u);
        if (voice.envelopeCounter < 0x8000u)
            return;
        voice.envelopeCounter = 0u;
        voice.envelope = std::clamp(voice.envelope + change, 0, 0x7FFF);

        if (voice.phase == Phase::Attack && voice.envelope == 0x7FFF)
            voice.phase = Phase::Decay;
        else if (voice.phase == Phase::Decay && voice.envelope <= static_cast<int32_t>(((voice.adsr1 & 0xFu) + 1u) * 0x800u))
            voice.phase = Phase::Sustain;
        else if (voice.phase == Phase::Release && voice.envelope == 0)
            voice.phase = Phase::Off;
    }

    int32_t IopSpu2::stepVoice(Core &core, uint32_t index)
    {
        Voice &voice = core.voices[index];
        stepEnvelope(voice);

        // Limitation: cubic instead of the chip's 512-entry gaussian table; slightly brighter highs.
        const int16_t *s = voice.samples.data() + (voice.fraction >> 12u);
        const int32_t t = static_cast<int32_t>(voice.fraction & 0xFFFu);
        const int32_t a = 3 * (s[1] - s[2]) + s[3] - s[0];
        const int32_t b = 2 * s[0] - 5 * s[1] + 4 * s[2] - s[3];
        const int32_t c = s[2] - s[0];
        const int64_t curve = ((((static_cast<int64_t>(a) * t) >> 12) + b) * t >> 12) + c;
        const int32_t sample = clamp16(s[1] + static_cast<int32_t>((curve * t) >> 13));
        const int32_t result = scale(sample, voice.envelope);
        advance(core, index);
        return result;
    }

    void IopSpu2::advance(Core &core, uint32_t index)
    {
        Voice &voice = core.voices[index];
        voice.fraction += voice.pitch;
        if (voice.fraction < (kBlockSamples << 12u))
            return;
        voice.fraction -= kBlockSamples << 12u;
        if ((voice.flags & kFlagEnd) != 0u)
        {
            core.endx |= 1u << index;
            voice.position = voice.loop;
            if ((voice.flags & kFlagRepeat) == 0u)
            {
                voice.phase = Phase::Off; // one-shot sample finished: hardware mutes the voice
                voice.envelope = 0;
            }
        }
        else
        {
            voice.position = (voice.position + kBlockWords) & kWordMask;
        }
        loadBlock(voice);
    }

    // Runs at 24 kHz: one step per two output samples.
    void IopSpu2::stepReverb(Core &core)
    {
        Reverb &reverb = core.reverb;
        const auto address = [&](uint32_t index)
        { return ((reverb.address[index * 2u] & 0xFu) << 16u) | reverb.address[index * 2u + 1u]; };
        const uint32_t start = address(Esa);
        const uint32_t end = ((reverb.endHigh & 0xFu) << 16u) | 0xFFFFu;
        reverb.previous = reverb.current;
        if (end <= start)
        {
            reverb.current = {};
            return;
        }
        const uint32_t size = end - start + 1u;
        const auto at = [&](uint32_t offset)
        { return start + (reverb.cursor + offset) % size; };
        const auto read = [&](uint32_t offset) -> int32_t
        { return ram16(at(offset)); };
        const auto write = [&](uint32_t offset, int32_t value)
        { setRam16(at(offset), static_cast<int16_t>(clamp16(value))); };
        const auto &volume = reverb.volume;

        for (uint32_t side = 0; side < 2u; ++side)
        {
            const int32_t input = scale(clamp16(reverb.input[side] / 2), volume[VolIn + side]);
            const auto reflect = [&](uint32_t destination, uint32_t source)
            {
                const int32_t old = read(destination + size - 1u);
                write(destination, old + scale(clamp16(input + scale(read(source), volume[VolWall]) - old), volume[VolIir]));
            };
            reflect(address(SameDest + side), address(SameSource + side));
            reflect(address(DiffDest + side), address(DiffSource + (side ^ 1u)));
        }
        for (uint32_t side = 0; side < 2u; ++side)
        {
            int32_t out = clamp16(scale(read(address(Comb1 + side)), volume[VolComb1]) +
                                  scale(read(address(Comb2 + side)), volume[VolComb2]) +
                                  scale(read(address(Comb3 + side)), volume[VolComb3]) +
                                  scale(read(address(Comb4 + side)), volume[VolComb4]));
            const auto allPass = [&](uint32_t destination, uint32_t delay, int32_t gain)
            {
                const int32_t delayed = read(destination + size - delay % size);
                out = clamp16(out - scale(delayed, gain));
                write(destination, out);
                out = clamp16(delayed + scale(out, gain));
            };
            allPass(address(Apf1Dest + side), address(Apf1Size), volume[VolApf1]);
            allPass(address(Apf2Dest + side), address(Apf2Size), volume[VolApf2]);
            reverb.current[side] = out;
        }
        reverb.input = {};
        reverb.cursor = (reverb.cursor + 1u) % size;
    }

    IopSpu2::Stereo IopSpu2::mixCore(Core &core, const Stereo &external)
    {
        Stereo dry{}, wet{};
        for (uint32_t i = 0; i < kVoices; ++i)
        {
            Voice &voice = core.voices[i];
            if (voice.phase == Phase::Off)
            {
                // A silent voice still reads memory, and streaming drivers wait for the interrupt it raises.
                if (voice.started)
                    advance(core, i);
                continue;
            }
            const int32_t sample = stepVoice(core, i);
            for (uint32_t side = 0; side < 2u; ++side)
            {
                const int32_t value = scale(sample, voice.volume[side]);
                if ((core.dryMask[side] >> i) & 1u)
                    dry[side] += value;
                if ((core.wetMask[side] >> i) & 1u)
                    wet[side] += value;
            }
        }

        const bool effects = (core.attributes & kAttrEffects) != 0u;
        Stereo out{};
        for (uint32_t side = 0; side < 2u; ++side)
        {
            // MMIX: voices dry 11-10, voices wet 9-8, external dry 3-2, external wet 1-0, left first.
            const auto gate = [&](uint32_t leftBit, int32_t value)
            { return ((core.mix >> (leftBit - side)) & 1u) != 0u ? value : 0; };
            out[side] = gate(11u, clamp16(dry[side])) + gate(3u, external[side]);
            if (effects)
                core.reverb.input[side] += clamp16(gate(9u, clamp16(wet[side])) + gate(1u, external[side]));
        }
        if (effects)
        {
            if ((m_sample & 1u) != 0u)
                stepReverb(core);
            for (uint32_t side = 0; side < 2u; ++side)
            {
                const int32_t value = (m_sample & 1u) != 0u ? (core.reverb.previous[side] + core.reverb.current[side]) / 2
                                                            : core.reverb.current[side];
                out[side] += scale(value, core.effectVolume[side]);
            }
        }
        const bool audible = (core.attributes & (kAttrEnable | kAttrUnmute)) == (kAttrEnable | kAttrUnmute);
        for (uint32_t side = 0; side < 2u; ++side)
            out[side] = audible ? scale(clamp16(out[side]), core.masterVolume[side]) : 0;
        return out;
    }

    void IopSpu2::run(uint64_t cycle)
    {
        if (cycle < m_cycle)
            m_cycle = cycle;
        uint64_t samples = (cycle - m_cycle) / kCyclesPerSample;
        m_cycle += samples * kCyclesPerSample;
        samples = std::min(samples, kMaxCatchUpSamples);
        for (; samples != 0u; --samples)
        {
            // Core 0's output is core 1's external input.
            Stereo mixed = mixCore(m_cores[0], {});
            for (uint32_t side = 0; side < 2u; ++side)
                mixed[side] = scale(mixed[side], m_cores[1].externalVolume[side]);
            mixed = mixCore(m_cores[1], mixed);
            m_output.push_back(static_cast<int16_t>(clamp16(mixed[0])));
            m_output.push_back(static_cast<int16_t>(clamp16(mixed[1])));
            ++m_sample;
        }
    }

    bool IopSpu2::read16(uint32_t offset, uint64_t cycle, uint16_t &value)
    {
        if (offset >= kRegisterSpan)
            return false;
        if (offset == kRegIrqInfo)
        {
            run(cycle);
            value = m_irqInfo;
            return true;
        }
        const Core &core = m_cores[offset >> 10u];
        const uint32_t reg = offset & 0x3FFu;

        if (reg < kVoiceParamEnd && (reg & 0xFu) >= 0xAu)
        {
            run(cycle);
            const Voice &voice = core.voices[reg >> 4u];
            const uint32_t field = reg & 0xEu; // ENVX, VOLXL, VOLXR
            value = static_cast<uint16_t>(field == 0xAu ? voice.envelope : voice.volume[field == 0xCu ? 0u : 1u]);
            return true;
        }
        if (reg >= kVoiceAddrBase && reg < kVoiceAddrEnd && ((reg - kVoiceAddrBase) % 0xCu) >= 8u) // NAX
        {
            run(cycle);
            const uint32_t words = core.voices[(reg - kVoiceAddrBase) / 0xCu].position;
            value = static_cast<uint16_t>(((reg - kVoiceAddrBase) % 0xCu) == 8u ? (words >> 16u) & 0xFu : words & 0xFFFFu);
            return true;
        }
        if (reg == kRegEndxLo || reg == kRegEndxHi)
        {
            run(cycle);
            value = static_cast<uint16_t>(reg == kRegEndxLo ? core.endx & 0xFFFFu : (core.endx >> 16u) & 0xFFu);
            return true;
        }
        return false;
    }

    void IopSpu2::write16(uint32_t offset, uint16_t value, uint64_t cycle)
    {
        if (offset >= kRegisterSpan)
            return;
        run(cycle);

        if (offset >= kVolumeBase && offset < kVolumeBase + 2u * kVolumeSpan)
        {
            Core &core = m_cores[(offset - kVolumeBase) / kVolumeSpan];
            const uint32_t field = ((offset - kVolumeBase) % kVolumeSpan) / 2u;
            if (field < 2u)
                setVolume(core.masterVolume[field], value);
            else if (field < 4u)
                core.effectVolume[field - 2u] = static_cast<int16_t>(value);
            else if (field < 6u)
                core.externalVolume[field - 4u] = static_cast<int16_t>(value);
            else if (field >= 10u) // 6-9: sound data input volume and the current master volume
                core.reverb.volume[field - 10u] = static_cast<int16_t>(value);
            return;
        }

        Core &core = m_cores[offset >> 10u];
        const uint32_t reg = offset & 0x3FFu;
        if (reg < kVoiceParamEnd)
        {
            Voice &voice = core.voices[reg >> 4u];
            switch (reg & 0xEu)
            {
            case 0x0u: setVolume(voice.volume[0], value); break;
            case 0x2u: setVolume(voice.volume[1], value); break;
            case 0x4u: voice.pitch = std::min<uint16_t>(value & 0x3FFFu, 0x3FFFu); break;
            case 0x6u: voice.adsr1 = value; break;
            case 0x8u: voice.adsr2 = value; break;
            default: break;
            }
            return;
        }
        if (reg >= kRegVmixl && reg < kRegVmixEnd)
        {
            const uint32_t pair = (reg - kRegVmixl) / 4u; // VMIXL, VMIXEL, VMIXR, VMIXER
            setHalf(((pair & 1u) != 0u ? core.wetMask : core.dryMask)[pair >> 1u], (reg & 2u) != 0u, value, 0xFFu);
            return;
        }
        if (reg >= kVoiceAddrBase && reg < kVoiceAddrEnd)
        {
            Voice &voice = core.voices[(reg - kVoiceAddrBase) / 0xCu];
            const uint32_t field = (reg - kVoiceAddrBase) % 0xCu;
            if (field < 4u)
                setHalf(voice.start, field == 0u, value, 0xFu);
            else if (field < 8u)
            {
                setHalf(voice.loop, field == 4u, value, 0xFu);
                voice.loopWritten = true;
            }
            return;
        }
        if (reg >= kReverbBase && reg < kReverbBase + core.reverb.address.size() * 2u)
        {
            core.reverb.address[(reg - kReverbBase) / 2u] = value;
            if (reg < kReverbBase + 4u)
                core.reverb.cursor = 0u;
            return;
        }

        const auto key = [&](uint32_t mask, bool on)
        {
            for (uint32_t i = 0; i < kVoices; ++i)
            {
                Voice &voice = core.voices[i];
                if ((mask & (1u << i)) == 0u || (!on && voice.phase == Phase::Off))
                    continue;
                voice.envelopeCounter = 0u;
                if (!on)
                {
                    voice.phase = Phase::Release;
                    continue;
                }
                voice.phase = Phase::Attack;
                voice.envelope = 0;
                voice.started = true;
                voice.position = voice.loop = voice.start & ~(kBlockWords - 1u);
                voice.fraction = 0u;
                voice.loopWritten = false;
                voice.samples = {};
                core.endx &= ~(1u << i);
                loadBlock(voice);
            }
        };
        switch (reg)
        {
        case kRegMmix: core.mix = value; break;
        case kRegAttr:
            core.attributes = value;
            if (!core.irqEnabled())
                m_irqInfo &= static_cast<uint16_t>(~(4u << (offset >> 10u)));
            break;
        case kRegIrqaHi: setHalf(core.irqAddress, true, value, 0xFu); break;
        case kRegIrqaLo: setHalf(core.irqAddress, false, value, 0xFu); break;
        case kRegKonLo: key(value, true); break;
        case kRegKonHi: key(static_cast<uint32_t>(value & 0xFFu) << 16u, true); break;
        case kRegKoffLo: key(value, false); break;
        case kRegKoffHi: key(static_cast<uint32_t>(value & 0xFFu) << 16u, false); break;
        case kRegTsaHi: setHalf(core.transferAddress, true, value, 0xFu); break;
        case kRegTsaLo: setHalf(core.transferAddress, false, value, 0xFu); break;
        case kRegFifo:
            touch(core.transferAddress, 1u);
            setRam16(core.transferAddress, static_cast<int16_t>(value));
            core.transferAddress = (core.transferAddress + 1u) & kWordMask;
            break;
        case kRegEeaHi: core.reverb.endHigh = value; break;
        case kRegEndxLo:
        case kRegEndxHi:
            core.endx = 0u; // any write clears ENDX
            break;
        default:
            break;
        }
    }

    void IopSpu2::dmaWrite(uint32_t coreIndex, const uint8_t *source, size_t bytes, uint64_t cycle)
    {
        run(cycle);
        Core &core = m_cores[coreIndex & 1u];
        const uint32_t words = static_cast<uint32_t>(bytes / 2u);
        touch(core.transferAddress, words);
        for (uint32_t i = 0; i < words; ++i)
        {
            int16_t value;
            std::memcpy(&value, source + i * 2u, sizeof(value));
            setRam16(core.transferAddress + i, value);
        }
        core.transferAddress = (core.transferAddress + words) & kWordMask;
    }
}
