#include "emulator/core/iop_cpu.h"
#include "emulator/core/iop_kernel.h"
#include "emulator/core/iop_memory.h"
#include "emulator/core/iop_spu2.h"
#include "emulator/imports/iop_cdvd.h"
#include "emulator/imports/iop_imports.h"
#include "emulator/imports/iop_loadcore.h"
#include "emulator/imports/iop_timrman.h"
#include "emulator/services/iop_rpc.h"
#include "ps2x/iop/iop_host.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <string>
#include <string_view>

namespace
{
    using namespace ps2x::iop;
    using namespace ps2x::iop::detail;

    constexpr uint32_t kExportMagic = 0x41C00000u;
    constexpr int32_t kLibraryNotFound = -213;
    constexpr int32_t kIllegalLibrary = -214;

    class NullHost : public IopHost
    {
    public:
        bool readGuest(uint32_t, void *, size_t) const override { return false; }
        bool writeGuest(uint32_t, const void *, size_t) override { return false; }
        bool zeroGuest(uint32_t, size_t) override { return false; }
        bool normalizeGuestAddress(uint32_t, uint32_t &) const override { return false; }
        uint32_t allocateIopHandle(IopHandleKind) override { return 1u; }
        uint32_t allocateGuest(uint32_t, uint32_t) override { return 0u; }
        void freeGuest(uint32_t) override {}
        void audioCommand(uint32_t, uint32_t, GuestBuffer, GuestBuffer) override {}
        std::string hostPath(HostPathKind) const override { return {}; }
        std::string translateGuestPath(std::string_view path) const override { return std::string(path); }
        uint64_t openHostFile(std::string_view) override { return 0u; }
        bool hostFileSize(uint64_t, uint64_t &) const override { return false; }
        bool readHostFile(uint64_t, uint64_t, void *, size_t, size_t &) override { return false; }
        void closeHostFile(uint64_t) override {}
        int32_t memoryCard(const MemoryCardRequest &) override { return 0; }
        bool hasGuestFunction(uint32_t) const override { return false; }
        bool invokeGuestFunction(uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t *) override { return false; }
        void log(LogLevel, std::string_view) override {}
    };

    class CdRootHost final : public NullHost
    {
    public:
        explicit CdRootHost(std::filesystem::path rootPath)
            : root(std::move(rootPath))
        {
        }

        std::string hostPath(HostPathKind kind) const override
        {
            return kind == HostPathKind::CdRoot ? root.string() : std::string{};
        }

    private:
        std::filesystem::path root;
    };

    class RecordingExecutor final : public IopGuestExecutor
    {
    public:
        uint32_t executeGuestFunction(uint32_t address,
                                      uint32_t a0,
                                      uint32_t,
                                      uint32_t,
                                      uint32_t,
                                      uint32_t gp) override
        {
            ++calls;
            lastAddress = address;
            lastArgument = a0;
            lastGp = gp;
            return callbackResult;
        }

        uint32_t callbackResult = 0u;
        uint32_t calls = 0u;
        uint32_t lastAddress = 0u;
        uint32_t lastArgument = 0u;
        uint32_t lastGp = 0u;
    };

    bool expect(bool condition, std::string_view message)
    {
        if (condition)
            return true;
        std::cerr << "FAIL: " << message << '\n';
        return false;
    }

    bool testLoadcoreRebootLibraryMode()
    {
        IopMemory memory;
        IopImportRegistry imports(memory);
        IopLoadcore loadcore(memory, imports);

        IopCpuState cpu{};
        cpu.gpr[4] = 0u;
        cpu.gpr[5] = 2u;
        if (!expect(loadcore.dispatchImport(27u, cpu), "loadcore:27 was not handled") ||
            !expect(static_cast<int32_t>(cpu.gpr[2]) == kIllegalLibrary,
                    "loadcore:27 did not reject a null export table"))
            return false;

        constexpr uint32_t table = 0x1000u;
        memory.write32(table, kExportMagic);
        memory.write16(table + 8u, 0x0101u);
        memory.write16(table + 10u, 0x1234u);
        const char name[8] = {'t', 'e', 's', 't', 'l', 'i', 'b', '\0'};
        (void)memory.writeRam(table + 12u, name, sizeof(name));
        memory.write32(table + 20u, 0u);

        cpu = {};
        cpu.gpr[4] = table;
        cpu.gpr[5] = 2u;
        if (!expect(loadcore.dispatchImport(27u, cpu), "loadcore:27 rejected a valid export table") ||
            !expect(cpu.gpr[2] == 0u, "loadcore:27 returned an error for a valid export table") ||
            !expect(memory.read16(table + 10u) == 0x1232u,
                    "loadcore:27 did not replace only export mode bits 1 and 2"))
            return false;

        constexpr uint32_t invalidTable = 0x1100u;
        memory.write32(invalidTable, 0xDEADBEEFu);
        cpu = {};
        cpu.gpr[4] = invalidTable;
        cpu.gpr[5] = 6u;
        if (!expect(loadcore.dispatchImport(27u, cpu), "loadcore:27 did not consume an invalid-table call") ||
            !expect(static_cast<int32_t>(cpu.gpr[2]) == kLibraryNotFound,
                    "loadcore:27 returned the wrong invalid-table error"))
            return false;

        if (!expect(imports.registerExportTable(table), "test export table did not register"))
            return false;
        memory.write32(table, 0u);
        cpu = {};
        cpu.gpr[4] = table;
        cpu.gpr[5] = 6u;
        return expect(loadcore.dispatchImport(27u, cpu), "loadcore:27 rejected a registered table") &&
               expect(cpu.gpr[2] == 0u, "loadcore:27 returned an error for a registered table") &&
               expect(memory.read16(table + 10u) == 0x1236u,
                      "loadcore:27 did not update a registered table's mode");
    }

    bool pollEvent(IopKernel &kernel, int eventId, uint32_t bits, uint32_t resultAddress, int32_t expected)
    {
        IopCpuState cpu{};
        cpu.gpr[4] = static_cast<uint32_t>(eventId);
        cpu.gpr[5] = bits;
        cpu.gpr[6] = 0u; // WEF_AND
        cpu.gpr[7] = resultAddress;
        return expect(kernel.dispatchEventImport(11u, cpu), "PollEventFlag was not handled") &&
               expect(static_cast<int32_t>(cpu.gpr[2]) == expected, "PollEventFlag returned an unexpected result");
    }

    bool testCdvdSpecialControl()
    {
        NullHost host;
        IopMemory memory;
        IopKernel kernel(memory);
        kernel.reset();
        IopCdvd cdvd(host, memory, kernel);
        cdvd.reset();

        constexpr uint32_t param = 0x2000u;
        constexpr uint32_t eventResult = 0x2010u;
        IopCpuState cpu{};
        cpu.gpr[4] = static_cast<uint32_t>(-11); // sceCdSC: return cdvdman interrupt event flag
        cpu.gpr[5] = param;
        if (!expect(cdvd.dispatchImport(50u, cpu), "cdvdman:50 was not handled") ||
            !expect(static_cast<int32_t>(cpu.gpr[2]) > 0, "sceCdSC(-11) did not return a valid event flag"))
            return false;
        const int eventId = static_cast<int>(cpu.gpr[2]);

        if (!pollEvent(kernel, eventId, 0x29u, eventResult, 0) ||
            !expect(memory.read32(eventResult) == 0x29u, "cdvdman event flag did not start with bits 0x29"))
            return false;

        IopCpuState clear{};
        clear.gpr[4] = static_cast<uint32_t>(eventId);
        clear.gpr[5] = ~0x29u;
        if (!expect(kernel.dispatchEventImport(8u, clear), "ClearEventFlag was not handled") ||
            !pollEvent(kernel, eventId, 0x29u, eventResult, -418))
            return false;

        cpu = {};
        cpu.gpr[4] = 0x12345u;
        if (!expect(cdvd.dispatchImport(7u, cpu), "sceCdSeek was not handled") ||
            !pollEvent(kernel, eventId, 0x29u, eventResult, 0))
            return false;

        memory.write8(param, 0x30u);
        cpu = {};
        cpu.gpr[4] = static_cast<uint32_t>(-2);
        cpu.gpr[5] = param;
        if (!expect(cdvd.dispatchImport(50u, cpu), "sceCdSC(-2) was not handled") ||
            !expect(cpu.gpr[2] == 0x30u, "sceCdSC(-2) did not store the low-byte error"))
            return false;

        memory.write32(param, 0u);
        cpu = {};
        cpu.gpr[4] = static_cast<uint32_t>(-1);
        cpu.gpr[5] = param;
        if (!expect(cdvd.dispatchImport(50u, cpu), "sceCdSC(-1) was not handled") ||
            !expect(cpu.gpr[2] == 0u, "sceCdSC(-1) returned the wrong initial stream state") ||
            !expect(memory.read32(param) == 0x30u, "sceCdSC(-1) did not publish the last error"))
            return false;

        cpu = {};
        cpu.gpr[4] = 2u;
        cpu.gpr[5] = param;
        if (!expect(cdvd.dispatchImport(50u, cpu), "sceCdSC(2) was not handled") ||
            !expect(cpu.gpr[2] == 2u, "sceCdSC(2) did not update the stream state"))
            return false;

        cpu = {};
        cpu.gpr[4] = static_cast<uint32_t>(-1);
        cpu.gpr[5] = param;
        return expect(cdvd.dispatchImport(50u, cpu), "second sceCdSC(-1) was not handled") &&
               expect(cpu.gpr[2] == 2u, "sceCdSC(-1) did not preserve the stream state");
    }

    bool testCdvdSearchFile()
    {
        const auto suffix = std::to_string(
            static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count()));
        const std::filesystem::path root =
            std::filesystem::temp_directory_path() / ("ps2x-iop-cdvd-search-" + suffix);
        const std::filesystem::path movieDirectory = root / "MOVIE";
        const std::filesystem::path moviePath = movieDirectory / "OPENING.PSS";
        std::error_code error;
        std::filesystem::create_directories(movieDirectory, error);
        if (!expect(!error, "could not create the temporary CD root"))
            return false;
        {
            std::ofstream movie(moviePath, std::ios::binary);
            movie.write("PSS!", 4);
        }

        CdRootHost host(root);
        IopMemory memory;
        IopKernel kernel(memory);
        kernel.reset();
        IopCdvd cdvd(host, memory, kernel);
        cdvd.reset();

        constexpr uint32_t resultAddress = 0x2400u;
        constexpr uint32_t pathAddress = 0x2480u;
        const char path[] = "cdrom0:\\movie\\opening.pss;1";
        (void)memory.writeRam(pathAddress, path, sizeof(path));

        IopCpuState cpu{};
        cpu.gpr[4] = resultAddress;
        cpu.gpr[5] = pathAddress;
        const bool handled = cdvd.dispatchImport(10u, cpu);
        const bool passed =
            expect(handled, "cdvdman:10 was not handled") &&
            expect(cpu.gpr[2] == 1u, "sceCdSearchFile did not find a case-insensitive ISO path") &&
            expect(memory.read32(resultAddress) >= 20u, "sceCdSearchFile returned an invalid LSN") &&
            expect(memory.read32(resultAddress + 4u) == 4u, "sceCdSearchFile returned the wrong size") &&
            expect(memory.readString(resultAddress + 8u, 16u) == "OPENING.PSS",
                   "sceCdSearchFile returned the wrong file name");

        std::filesystem::remove_all(root, error);
        return passed;
    }

    bool testTimrmanPeriodicCallback()
    {
        IopTimrman timrman;
        timrman.reset();
        IopCpuState cpu{};

        cpu.gpr[4] = 1u; // SYSCLK
        cpu.gpr[5] = 32u;
        cpu.gpr[6] = 1u;
        if (!expect(timrman.dispatchImport(4u, cpu, 100u), "AllocHardTimer was not handled") ||
            !expect(static_cast<int32_t>(cpu.gpr[2]) > 0, "AllocHardTimer did not allocate a 32-bit timer"))
            return false;
        const uint32_t timerId = cpu.gpr[2];

        cpu = {};
        cpu.gpr[4] = timerId;
        cpu.gpr[5] = 100u;
        cpu.gpr[6] = 0x12340u;
        cpu.gpr[7] = 0x45670u;
        cpu.gpr[28] = 0x89AB0u;
        if (!expect(timrman.dispatchImport(20u, cpu, 100u), "SetTimerHandler was not handled") ||
            !expect(cpu.gpr[2] == 0u, "SetTimerHandler failed"))
            return false;

        cpu = {};
        cpu.gpr[4] = timerId;
        cpu.gpr[5] = 1u;
        cpu.gpr[6] = 0u;
        cpu.gpr[7] = 1u;
        if (!expect(timrman.dispatchImport(22u, cpu, 100u), "SetupHardTimer was not handled") ||
            !expect(cpu.gpr[2] == 0u, "SetupHardTimer failed"))
            return false;

        cpu = {};
        cpu.gpr[4] = timerId;
        if (!expect(timrman.dispatchImport(23u, cpu, 100u), "StartHardTimer was not handled") ||
            !expect(cpu.gpr[2] == 0u, "StartHardTimer failed") ||
            !expect(timrman.nextEventCycle(1000u) == 200u, "timer compare was scheduled at the wrong cycle"))
            return false;

        RecordingExecutor executor;
        executor.callbackResult = 100u;
        timrman.serviceDue(199u, executor);
        if (!expect(executor.calls == 0u, "timer callback ran too early"))
            return false;
        timrman.serviceDue(200u, executor);
        return expect(executor.calls == 1u, "timer callback did not run") &&
               expect(executor.lastAddress == 0x12340u, "timer called the wrong handler") &&
               expect(executor.lastArgument == 0x45670u, "timer passed the wrong common argument") &&
               expect(executor.lastGp == 0x89AB0u, "timer callback lost the registering module GP") &&
               expect(timrman.nextEventCycle(1000u) == 300u, "timer callback return did not rearm compare");
    }
    // A wakeup left over from a thread's previous run must not cut short its next SleepThread.
    bool testThreadRestartForgetsWakeups()
    {
        IopMemory memory;
        IopKernel kernel(memory);
        kernel.reset();

        constexpr uint32_t descriptor = 0x2000u;
        memory.write32(descriptor + 8u, 0x3000u);  // entry
        memory.write32(descriptor + 12u, 0x200u);  // stack size
        memory.write32(descriptor + 16u, 0x20u);   // priority
        const auto call = [&](uint16_t ordinal, uint32_t a0)
        {
            IopCpuState cpu{};
            cpu.gpr[4] = a0;
            return kernel.dispatchThreadImport(ordinal, cpu, 0u) ? static_cast<int32_t>(cpu.gpr[2]) : -9999;
        };

        const int32_t id = call(4u, descriptor);
        if (!expect(id > 0 && call(6u, id) == 0, "thread did not start") ||
            !expect(call(6u, id) == -414, "StartThread accepted a thread that is not dormant"))
            return false;
        IopThread *thread = kernel.beginNextReady(0u);
        if (!expect(thread != nullptr, "started thread is not ready") ||
            !expect(call(25u, id) == 0, "WakeupThread failed on a running thread"))
            return false;
        (void)kernel.dispatchThreadImport(8u, thread->cpu, 0u); // ExitThread
        kernel.endTimeslice(*thread, 0u);

        if (!expect(call(25u, id) == -413, "WakeupThread accepted a dormant thread") ||
            !expect(call(6u, id) == 0, "thread did not restart"))
            return false;
        thread = kernel.beginNextReady(0u);
        if (!expect(thread != nullptr, "restarted thread is not ready"))
            return false;
        (void)kernel.dispatchThreadImport(24u, thread->cpu, 0u); // SleepThread
        kernel.endTimeslice(*thread, 0u);
        return expect(kernel.beginNextReady(0u) == nullptr, "SleepThread used up a wakeup from before the restart");
    }

    bool testMessageBoxes()
    {
        IopMemory memory;
        IopKernel kernel(memory);
        kernel.reset();

        constexpr uint32_t descriptor = 0x2000u;
        constexpr uint32_t received = 0x2010u;
        constexpr uint32_t lowPriority = 0x2100u;
        constexpr uint32_t highPriority = 0x2200u;
        memory.write32(descriptor, 0x4u); // MBA_MSPRI
        memory.write8(lowPriority + 4u, 9u);
        memory.write8(highPriority + 4u, 1u);

        auto call = [&](uint16_t ordinal, uint32_t a0, uint32_t a1)
        {
            IopCpuState cpu{};
            cpu.gpr[4] = a0;
            cpu.gpr[5] = a1;
            const bool handled = kernel.dispatchMessageBoxImport(ordinal, cpu);
            return handled ? static_cast<int32_t>(cpu.gpr[2]) : -9999;
        };

        const int id = call(4u, descriptor, 0u);
        return expect(id > 0, "CreateMbx did not return an id") &&
               expect(call(9u, received, static_cast<uint32_t>(id)) == -424, "PollMbx on an empty box should fail") &&
               expect(call(6u, static_cast<uint32_t>(id), lowPriority) == 0, "SendMbx failed") &&
               expect(call(6u, static_cast<uint32_t>(id), highPriority) == 0, "SendMbx failed") &&
               expect(call(8u, received, static_cast<uint32_t>(id)) == 0, "ReceiveMbx with a queued message failed") &&
               expect(memory.read32(received) == highPriority, "MBA_MSPRI box should deliver the higher priority first") &&
               expect(call(9u, received, static_cast<uint32_t>(id)) == 0, "PollMbx with a queued message failed") &&
               expect(memory.read32(received) == lowPriority, "PollMbx returned the wrong message");
    }
    bool testHeapFallsBackBelowHeapBase()
    {
        IopMemory memory;
        memory.reset();
        const uint32_t mainHeap = IopMemory::HeapLimit - IopMemory::HeapBase;
        if (!expect(memory.allocate(mainHeap - 0x1b000u) != 0u, "main heap fill failed"))
            return false;
        memory.setHeapFloor(0x80100u); // end of loaded modules
        const uint32_t stream = memory.allocate(0x60000u); // TSNDDRVC stream buffer
        return expect(stream >= 0x80100u && stream + 0x60000u <= IopMemory::HeapBase,
                      "a 384KB request should be served from the free RAM below HeapBase") &&
               expect(!memory.isUnallocated(stream, 0x100u), "the fallback block should be marked allocated") &&
               expect(memory.isUnallocated(0x80100u, 0x1000u), "the low end of the gap should stay free for modules");
    }
    bool testSpu2VoiceStatus()
    {
        IopSpu2 spu;
        constexpr uint32_t kBlock = 28u * IopSpu2::kCyclesPerSample; // one ADPCM block at pitch 0x1000
        constexpr uint32_t kEnvx0 = 0x00Au, kEnvx1 = 0x01Au;
        constexpr uint32_t kEndxLo = 0x340u, kKonLo = 0x1A0u, kKoffLo = 0x1A4u;

        // Sample RAM: voice 0 = three blocks, one-shot (END); voice 1 = two blocks, looping (END|REPEAT).
        uint8_t samples[5 * 16] = {};
        samples[2 * 16 + 1] = 0x01u;
        samples[3 * 16 + 1] = 0x04u;
        samples[4 * 16 + 1] = 0x03u;
        spu.write16(0x1A8u, 0u, 0u);      // TSA high
        spu.write16(0x1AAu, 0x1000u, 0u); // TSA low: word address 0x1000
        spu.dmaWrite(0u, samples, sizeof(samples), 0u);

        spu.write16(0x004u, 0x1000u, 0u);       // voice 0 pitch
        spu.write16(0x1C2u, 0x1000u, 0u);       // voice 0 SSA low
        spu.write16(0x014u, 0x1000u, 0u);       // voice 1 pitch
        spu.write16(0x1CEu, 0x1000u + 24u, 0u); // voice 1 SSA low (block 3, in words)
        spu.write16(kKonLo, 0x3u, 0u);

        auto read = [&](uint32_t reg, uint64_t cycle)
        {
            uint16_t value = 0xFFFFu;
            return spu.read16(reg, cycle, value) ? value : uint16_t{0xEEEEu};
        };

        if (!expect(read(kEnvx0, kBlock) != 0u, "a keyed-on voice should report a live envelope") ||
            !expect(read(kEndxLo, kBlock) == 0u, "ENDX should stay clear before the end block"))
            return false;

        const uint64_t later = 4ull * kBlock;
        if (!expect(read(kEnvx0, later) == 0u, "a one-shot sample should mute its voice at the end block") ||
            !expect((read(kEndxLo, later) & 0x1u) != 0u, "ENDX should latch for the finished one-shot voice") ||
            !expect(read(kEnvx1, later) != 0u, "a looping sample should keep its voice alive") ||
            !expect((read(kEndxLo, later) & 0x2u) != 0u, "ENDX should latch when a looping voice passes its end block"))
            return false;

        spu.write16(kKoffLo, 0x2u, later);
        return expect(read(kEnvx1, later + 100ull * kBlock) == 0u, "key-off should release the voice");
    }

    // A finished one-shot voice is silent but keeps walking through memory from its loop address:
    // streaming drivers wait for the interrupt it raises there.
    bool testSpu2FinishedVoiceStillInterrupts()
    {
        IopSpu2 spu;
        constexpr uint32_t kBlock = 28u * IopSpu2::kCyclesPerSample;
        const uint8_t oneShot[16] = {0x00u, 0x01u}; // END without REPEAT
        spu.write16(0x1AAu, 0x1000u, 0u);
        spu.dmaWrite(0u, oneShot, sizeof(oneShot), 0u);
        spu.write16(0x19Eu, 0x0008u, 0u); // IRQA: right after where the unused voices are
        spu.write16(0x19Au, 0xC040u, 0u);
        spu.run(10ull * kBlock);
        if (!expect(!spu.takeInterrupt(), "a voice that was never keyed on should not interrupt"))
            return false;

        const uint64_t start = 10ull * kBlock;
        spu.write16(0x19Eu, 0x1108u, start);
        spu.write16(0x004u, 0x1000u, start); // pitch
        spu.write16(0x1C2u, 0x1000u, start); // SSA low
        spu.write16(0x1A0u, 0x0001u, start); // key on
        spu.write16(0x1C6u, 0x1100u, start); // LSAX low
        spu.run(start + 5ull * kBlock);
        uint16_t envelope = 0xFFFFu;
        return expect(spu.takeInterrupt(), "a finished voice should still reach IRQA") &&
               expect(spu.read16(0x00Au, start + 5ull * kBlock, envelope) && envelope == 0u, "a finished voice should stay silent");
    }

    bool testSpu2ReverbDiesAway()
    {
        IopSpu2 spu;
        const uint8_t noise[16] = {0x00u, 0x07u, 0x47u, 0xB1u, 0x3Cu, 0xE5u, 0x72u, 0x9Au, 0x04u, 0xD6u, 0x58u, 0x2Bu, 0xC3u, 0x6Fu, 0x81u, 0x1Du};
        spu.write16(0x1AAu, 0x1000u, 0u);
        spu.dmaWrite(0u, noise, sizeof(noise), 0u);

        // "Studio large" on core 1, buffer 0xFC810..0xFFFFF.
        const uint32_t addresses[23] = {0xFC810u, 0x00E3u * 4u, 0x00A9u * 4u, 0x0DFBu * 4u, 0x0B58u * 4u, 0x0D09u * 4u, 0x0A3Cu * 4u, 0x0BD9u * 4u,
                                        0x0973u * 4u, 0x0B59u * 4u, 0x08DAu * 4u, 0x08D9u * 4u, 0x05E9u * 4u, 0x07ECu * 4u, 0x04B0u * 4u, 0x06EFu * 4u,
                                        0x03D2u * 4u, 0x05EAu * 4u, 0x031Du * 4u, 0x031Cu * 4u, 0x0238u * 4u, 0x0154u * 4u, 0x00AAu * 4u};
        const uint16_t volumes[10] = {0x6F60u, 0x4FA8u, 0xBCE0u, 0x4510u, 0xBEF0u, 0xA680u, 0x5680u, 0x52C0u, 0x8000u, 0x8000u};
        for (uint32_t i = 0; i < 23u; ++i)
        {
            spu.write16(0x6E0u + i * 4u, static_cast<uint16_t>(addresses[i] >> 16u), 0u);
            spu.write16(0x6E2u + i * 4u, static_cast<uint16_t>(addresses[i]), 0u);
        }
        spu.write16(0x73Cu, 0x000Fu, 0u); // EEA
        for (uint32_t i = 0; i < 10u; ++i)
            spu.write16(0x79Cu + i * 2u, volumes[i], 0u);
        for (uint32_t reg : {0x400u, 0x402u, 0x788u, 0x78Au, 0x78Cu, 0x78Eu})
            spu.write16(reg, 0x3FFFu, 0u); // voice, master and effect volume
        spu.write16(0x404u, 0x1000u, 0u);
        spu.write16(0x406u, 0x000Fu, 0u);
        spu.write16(0x5C2u, 0x1000u, 0u);
        for (uint32_t reg : {0x58Cu, 0x594u})
            spu.write16(reg, 0x0001u, 0u); // VMIXEL, VMIXER
        spu.write16(0x598u, 0x0FF0u, 0u);
        spu.write16(0x59Au, 0xC080u, 0u); // effects on
        spu.write16(0x5A0u, 0x0001u, 0u);

        const auto peak = [&](uint64_t from, uint64_t to)
        {
            spu.output().clear();
            for (uint64_t at = from; at < to; at += 4800u)
                spu.run((at + 4800u) * IopSpu2::kCyclesPerSample);
            int highest = 0;
            for (const int16_t sample : spu.output())
                highest = std::max(highest, std::abs(static_cast<int>(sample)));
            return highest;
        };
        const int playing = peak(0u, 24000u);
        spu.write16(0x5A4u, 0x0001u, 24000u * IopSpu2::kCyclesPerSample); // key off
        (void)peak(24000u, 6u * 48000u);
        const int after = peak(6u * 48000u, 7u * 48000u);
        return expect(playing > 500, "the reverb should be audible while the voice plays") &&
               expect(after < 16, "the reverb should die away after the voice stops");
    }

    bool testSpu2OutputAndInterrupt()
    {
        IopSpu2 spu;
        // Two looping blocks of a constant: shift 0, filter 0, every nibble 4 = 0x4000.
        uint8_t samples[2 * 16];
        std::fill(std::begin(samples), std::end(samples), uint8_t{0x44u});
        samples[0] = samples[16] = 0x00u;
        samples[1] = 0x04u;  // loop start
        samples[17] = 0x03u; // end, repeat
        spu.write16(0x1AAu, 0x1000u, 0u);
        spu.dmaWrite(0u, samples, sizeof(samples), 0u);

        // Voice 0 of core 0, left only, through core 1's external input at half volume.
        spu.write16(0x000u, 0x3FFFu, 0u);
        spu.write16(0x004u, 0x1000u, 0u);
        spu.write16(0x006u, 0x000Fu, 0u); // fastest attack, sustain at full level
        spu.write16(0x1C2u, 0x1000u, 0u);
        for (uint32_t reg : {0x188u, 0x190u})
            spu.write16(reg, 0x0001u, 0u); // VMIXL, VMIXR
        spu.write16(0x198u, 0x0FF0u, 0u);
        spu.write16(0x598u, 0x0FFCu, 0u);
        for (uint32_t reg : {0x760u, 0x762u, 0x788u, 0x78Au})
            spu.write16(reg, 0x3FFFu, 0u);
        spu.write16(0x790u, 0x4000u, 0u);
        spu.write16(0x792u, 0x4000u, 0u);
        spu.write16(0x59Au, 0xC000u, 0u);
        // Interrupt when the second block is reached, 28 samples after key-on.
        spu.write16(0x19Eu, 0x1008u, 0u);
        spu.write16(0x19Au, 0xC040u, 0u);
        spu.write16(0x1A0u, 0x0001u, 0u);

        constexpr uint64_t kSample = IopSpu2::kCyclesPerSample;
        spu.run(20u * kSample);
        if (!expect(!spu.takeInterrupt(), "IRQA should not fire before the voice gets there"))
            return false;
        spu.run(400u * kSample);
        uint16_t info = 0u;
        if (!expect(spu.takeInterrupt() && !spu.takeInterrupt(), "IRQA should fire once") ||
            !expect(spu.read16(0x7C2u, 400u * kSample, info) && info == 4u, "IRQINFO should name core 0"))
            return false;
        spu.write16(0x19Au, 0xC000u, 400u * kSample);
        if (!expect(spu.read16(0x7C2u, 400u * kSample, info) && info == 0u, "disabling the interrupt should acknowledge it") ||
            !expect(spu.output().size() == 800u, "one stereo frame should come out every 768 cycles"))
            return false;
        const int left = spu.output()[798], right = spu.output()[799];
        return expect(left > 0x1F00 && left <= 0x2000, "0x4000 through a half volume should come out as 0x2000") &&
               expect(right == 0, "a muted side should stay silent");
    }
}

int main()
{
    if (!testLoadcoreRebootLibraryMode() || !testCdvdSpecialControl() || !testCdvdSearchFile() ||
        !testTimrmanPeriodicCallback() || !testThreadRestartForgetsWakeups() || !testMessageBoxes() ||
        !testHeapFallsBackBelowHeapBase() || !testSpu2VoiceStatus() ||
        !testSpu2OutputAndInterrupt() || !testSpu2ReverbDiesAway() || !testSpu2FinishedVoiceStillInterrupts())
        return 1;
    std::cout << "ps2xIOP import tests passed\n";
    return 0;
}
