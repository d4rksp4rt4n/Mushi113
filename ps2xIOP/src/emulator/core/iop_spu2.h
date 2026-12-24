#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ps2x::iop::detail
{
    // SPU2: two cores of 24 ADPCM voices with envelopes, volumes and reverb, mixed to 48 kHz stereo.
    // It runs in emulated time: every access, and the emulator's own loop, first brings it up to the
    // given IOP cycle. Voice status (ENDX, ENVX, NAX) and the IRQA interrupt come out of that, and
    // sound drivers (libsd + modhsyn) depend on both.
    // Limitation: no noise, pitch modulation, volume sweeps or AutoDMA input; add when a game uses them.
    class IopSpu2
    {
    public:
        static constexpr uint32_t kRegisterSpan = 0x800u; // two cores, 0x400 each
        static constexpr uint32_t kRamBytes = 2u * 1024u * 1024u;
        static constexpr uint32_t kCyclesPerSample = 768u; // 36.864 MHz / 48 kHz

        IopSpu2();
        void reset();

        // Generates the samples up to this IOP cycle.
        void run(uint64_t cycle);
        // offset is relative to the SPU2 register base. Returns false when the register is not
        // modelled and the caller should use its plain register store.
        [[nodiscard]] bool read16(uint32_t offset, uint64_t cycle, uint16_t &value);
        // Always let the caller store the value too; this only applies side effects.
        void write16(uint32_t offset, uint16_t value, uint64_t cycle);
        // DMA from IOP RAM into sample RAM at the core's transfer address.
        void dmaWrite(uint32_t core, const uint8_t *source, size_t bytes, uint64_t cycle);

        // True once per raised interrupt (IOP interrupt 9).
        [[nodiscard]] bool takeInterrupt() noexcept;
        // Interleaved stereo generated so far; the caller clears it.
        [[nodiscard]] std::vector<int16_t> &output() noexcept { return m_output; }

    private:
        static constexpr uint32_t kVoices = 24u;

        enum class Phase : uint8_t
        {
            Off,
            Attack,
            Decay,
            Sustain,
            Release,
        };

        struct Voice
        {
            Phase phase = Phase::Off;
            uint8_t flags = 0u;       // of the current ADPCM block
            bool started = false;     // keyed on since the reset: from then on it never stops reading memory
            bool loopWritten = false; // LSAX was written after key-on: loop-start flags no longer move it
            uint16_t pitch = 0x1000u;
            uint16_t adsr1 = 0u;
            uint16_t adsr2 = 0u;
            std::array<int16_t, 2> volume{};
            uint32_t start = 0u;    // SSA, in 16-bit words
            uint32_t loop = 0u;     // LSAX, in 16-bit words
            uint32_t position = 0u; // current ADPCM block, in 16-bit words
            uint32_t fraction = 0u; // 20.12 position within the current block
            int32_t envelope = 0;   // 0..0x7FFF
            uint32_t envelopeCounter = 0u;
            std::array<int16_t, 3u + 28u> samples{}; // the last three of the previous block, then this one
        };

        struct Reverb
        {
            std::array<uint16_t, 46> address{}; // 0x2E0..0x33A: hi/lo pairs
            std::array<int16_t, 10> volume{};   // IIR, COMB1-4, WALL, APF1-2, IN_L, IN_R
            uint16_t endHigh = 0u;
            uint32_t cursor = 0u;
            std::array<int32_t, 2> input{};
            std::array<int32_t, 2> previous{};
            std::array<int32_t, 2> current{};
        };

        struct Core
        {
            std::array<Voice, kVoices> voices{};
            std::array<uint32_t, 2> dryMask{}; // VMIXL, VMIXR
            std::array<uint32_t, 2> wetMask{}; // VMIXEL, VMIXER
            std::array<int16_t, 2> masterVolume{};
            std::array<int16_t, 2> effectVolume{};
            std::array<int16_t, 2> externalVolume{};
            Reverb reverb{};
            uint16_t mix = 0u;        // MMIX
            uint16_t attributes = 0u; // ATTR
            uint32_t irqAddress = 0u; // IRQA, in 16-bit words
            uint32_t endx = 0u;
            uint32_t transferAddress = 0u; // TSA, in 16-bit words

            [[nodiscard]] bool irqEnabled() const noexcept { return (attributes & 0x40u) != 0u; }
        };

        using Stereo = std::array<int32_t, 2>;

        [[nodiscard]] int16_t ram16(uint32_t word) const;
        void setRam16(uint32_t word, int16_t value);
        void touch(uint32_t firstWord, uint32_t words); // raises the interrupt if IRQA is in the range
        void loadBlock(Voice &voice);
        void advance(Core &core, uint32_t index);
        static void stepEnvelope(Voice &voice);
        [[nodiscard]] int32_t stepVoice(Core &core, uint32_t index);
        void stepReverb(Core &core);
        [[nodiscard]] Stereo mixCore(Core &core, const Stereo &external);

        std::array<Core, 2> m_cores{};
        std::vector<uint8_t> m_ram;
        std::vector<int16_t> m_output;
        uint64_t m_cycle = 0u;
        uint32_t m_sample = 0u;
        uint16_t m_irqInfo = 0u;
        bool m_irqPending = false;
    };
}
