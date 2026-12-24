#pragma once

#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_cpu_backend.h"

#include <atomic>
#include <bitset>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <variant>
#include <vector>

// Spreads CPU rasterization over several threads. Primitives are collected into runs; every lane then
// replays the whole run in order but only touches its own rows, so the result matches drawing them one
// by one. A run ends before anything that could observe or change memory another lane is using:
// transfers, readbacks, a new render target layout, or a texture/CLUT that overlaps drawn pages.
class GSBandedCpuBackend final : public GSRasterBackend
{
public:
    explicit GSBandedCpuBackend(uint32_t laneCount);
    ~GSBandedCpuBackend() override;

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override;

    void Submit(const GSPrimitiveBatch &batch) override;
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override;
    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override;

    void Flush() override; // draws everything collected so far
    void TextureFlush() override;
    void Sync(GSSyncReason reason) override;
    PresentationFrame Present(const GSPresentationRequest &request) override;

    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    GSTransferSnapshot GetTransferSnapshot() const override;

    using PageSet = std::bitset<512>; // the 8 KB pages of GS memory
    // Marks every page a width x height rectangle can reach; may mark too many.
    static void addPages(PageSet &set, uint32_t psm, uint32_t block, uint32_t bw, uint32_t width, uint32_t height);

private:
    struct ClutLoad
    {
        GSTex0Reg tex0;
        GSTexClutReg texclut;
    };
    using Command = std::variant<GSPrimitiveBatch, ClutLoad>;

    bool updateHazards(const GSPrimitiveBatch &batch); // false: the primitive cannot be split into bands
    void flushRun() const;
    void runLane(uint32_t lane) const;
    void workerLoop(uint32_t lane);

    // Reads of GS memory are const in the interface but must first draw what is pending.
    mutable std::mutex m_mutex;
    mutable std::vector<std::unique_ptr<GSCpuBackend>> m_lanes; // lane 0 runs on the caller's thread
    mutable std::vector<Command> m_run;

    // What the current run touches, and the state it was computed for.
    mutable PageSet m_written;
    mutable PageSet m_sampled;
    mutable bool m_haveTarget = false;
    mutable bool m_haveTexture = false;
    bool m_usesDepth = false;
    bool m_textureFlushed = false;
    GSFrameReg m_frame{};
    GSZbufReg m_zbuf{};
    GSScissorReg m_scissor{};
    GSTex0Reg m_tex0{};
    uint64_t m_clamp = 0;

    mutable std::atomic<uint32_t> m_generation{0};
    mutable std::atomic<uint32_t> m_running{0};
    std::atomic<bool> m_stop{false};
    std::vector<std::thread> m_workers;
};
