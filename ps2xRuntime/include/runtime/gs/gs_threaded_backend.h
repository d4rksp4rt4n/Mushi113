#pragma once

#include "runtime/gs/gs_backend.h"

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <variant>
#include <vector>

// Runs another raster backend on a worker thread. Drawing, CLUT loads, transfers and uploads are
// queued in order; anything that reads GS memory back (presentation, VRAM reads, local->host
// transfers, snapshots) first waits until every command queued before it has executed.
class GSThreadedBackend final : public GSRasterBackend
{
public:
    explicit GSThreadedBackend(std::unique_ptr<GSRasterBackend> inner);
    ~GSThreadedBackend() override;

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override;

    void Submit(const GSPrimitiveBatch &batch) override;
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override;
    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override;

    void Flush() override;
    void TextureFlush() override;
    void Sync(GSSyncReason reason) override;
    PresentationFrame Present(const GSPresentationRequest &request) override;
    void PresentAsync(const GSPresentationRequest &request, std::function<void(PresentationFrame &&)> done) override;

    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    GSTransferSnapshot GetTransferSnapshot() const override;

private:
    struct ClutCmd
    {
        GSTex0Reg tex0;
        GSTexClutReg texclut;
    };
    struct FlushCmd
    {
    };
    struct TextureFlushCmd
    {
    };
    struct SyncCmd
    {
        GSSyncReason reason;
    };
    struct PresentCmd
    {
        GSPresentationRequest request;
        std::function<void(PresentationFrame &&)> done;
    };
    using Command = std::variant<GSPrimitiveBatch, ClutCmd, GSTransferCommand, std::vector<uint8_t>, FlushCmd, TextureFlushCmd, SyncCmd, PresentCmd>;

    void push(Command &&command);
    void drain() const; // wait until everything queued so far has executed
    void workerLoop();
    void execute(Command &command);

    std::unique_ptr<GSRasterBackend> m_inner;
    mutable std::mutex m_mutex;
    mutable std::condition_variable m_workAvailable;
    mutable std::condition_variable m_progress;
    std::vector<Command> m_queue;
    uint64_t m_pushed = 0;   // commands ever queued
    uint64_t m_executed = 0; // commands ever executed
    mutable uint32_t m_drainers = 0; // threads waiting in drain(); the worker then takes any batch size
    bool m_urgent = false; // something queued should not wait for a full batch
    bool m_stop = false;
    std::thread m_worker;
};
