#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ps2x::iop::detail
{
    // Minimal SPU2 voice *status* model. It produces no audio; it keeps sample RAM and walks each
    // keyed-on voice's ADPCM blocks in emulated time so ENDX, ENVX and NAX behave like hardware.
    // Sound drivers (libsd + modhsyn) poll those to learn that a voice finished; without it a
    // sound effect "plays" forever and game code waiting on it never continues.
    class IopSpu2
    {
    public:
        static constexpr uint32_t kRegisterSpan = 0x800u; // two cores, 0x400 each
        static constexpr uint32_t kRamBytes = 2u * 1024u * 1024u;
        static constexpr uint32_t kCyclesPerSample = 768u; // 36.864 MHz / 48 kHz

        IopSpu2();
        void reset();

        // offset is relative to the SPU2 register base. Returns false when the register is not
        // modelled and the caller should use its plain register store.
        [[nodiscard]] bool read16(uint32_t offset, uint64_t cycle, uint16_t &value);
        // Always let the caller store the value too; this only applies side effects.
        void write16(uint32_t offset, uint16_t value, uint64_t cycle);
        // DMA from IOP RAM into sample RAM at the core's transfer address.
        void dmaWrite(uint32_t core, const uint8_t *source, size_t bytes);

    private:
        static constexpr uint32_t kVoices = 24u;

        struct Voice
        {
            bool on = false;
            bool released = false;
            uint16_t pitch = 0x1000u;
            uint32_t start = 0u;   // SSA, in 16-bit words
            uint32_t loop = 0u;    // LSAX, in 16-bit words
            uint32_t position = 0u; // current ADPCM block, byte address
            uint64_t fraction = 0u; // consumed samples in 1/4096 units within the current block
            uint64_t lastCycle = 0u;
            uint64_t releaseCycle = 0u;
        };

        struct Core
        {
            std::array<Voice, kVoices> voices{};
            uint32_t endx = 0u;
            uint32_t transferAddress = 0u; // TSA, in 16-bit words
        };

        void advance(Core &core, uint32_t voiceIndex, uint64_t cycle);
        void keyOn(Core &core, uint32_t mask, uint64_t cycle);
        void keyOff(Core &core, uint32_t mask, uint64_t cycle);

        std::array<Core, 2> m_cores{};
        std::vector<uint8_t> m_ram;
    };
}
