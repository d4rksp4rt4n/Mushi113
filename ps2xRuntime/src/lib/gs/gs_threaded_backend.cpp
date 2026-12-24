#include "runtime/gs/gs_threaded_backend.h"

namespace
{
    // Bounds the queue so a producer far ahead of the rasterizer cannot grow memory without limit.
    constexpr size_t kMaxQueuedCommands = 1u << 16u;
    // Smaller batches are left to grow until someone waits for them: the inner backend draws a batch in
    // parallel, which is not worth starting for a few primitives.
    constexpr size_t kMinBatchCommands = 512u;
}

GSThreadedBackend::GSThreadedBackend(std::unique_ptr<GSRasterBackend> inner)
    : m_inner(std::move(inner)), m_worker([this]() { workerLoop(); })
{
}

GSThreadedBackend::~GSThreadedBackend()
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_workAvailable.notify_all();
    if (m_worker.joinable())
        m_worker.join();
}

void GSThreadedBackend::push(Command &&command)
{
    std::unique_lock<std::mutex> lock(m_mutex);
    m_progress.wait(lock, [this]() { return m_queue.size() < kMaxQueuedCommands; });
    const bool urgent = std::holds_alternative<PresentCmd>(command);
    m_queue.push_back(std::move(command));
    ++m_pushed;
    const bool batchReady = m_queue.size() == kMinBatchCommands || urgent;
    m_urgent = m_urgent || urgent;
    lock.unlock();
    if (batchReady)
        m_workAvailable.notify_one();
}

void GSThreadedBackend::drain() const
{
    std::unique_lock<std::mutex> lock(m_mutex);
    const uint64_t target = m_pushed;
    if (m_executed >= target)
        return;
    ++m_drainers;
    m_workAvailable.notify_one();
    m_progress.wait(lock, [this, target]() { return m_executed >= target; });
    --m_drainers;
}

void GSThreadedBackend::workerLoop()
{
    std::vector<Command> batch; // swapped with m_queue, so both keep their capacity
    for (;;)
    {
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_workAvailable.wait(lock, [this]() { return m_stop || m_urgent || m_queue.size() >= kMinBatchCommands || (m_drainers != 0u && !m_queue.empty()); });
            if (m_queue.empty())
                return; // stopping with nothing left
            batch.swap(m_queue);
            m_urgent = false;
        }
        const uint64_t count = batch.size();
        for (Command &command : batch)
            execute(command);
        m_inner->Flush(); // a backend may still be collecting primitives
        batch.clear();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_executed += count;
        }
        m_progress.notify_all();
    }
}

void GSThreadedBackend::execute(Command &command)
{
    try
    {
        if (auto *batch = std::get_if<GSPrimitiveBatch>(&command))
            m_inner->Submit(*batch);
        else if (auto *clut = std::get_if<ClutCmd>(&command))
            m_inner->LoadClut(clut->tex0, clut->texclut);
        else if (auto *transfer = std::get_if<GSTransferCommand>(&command))
            m_inner->BeginTransfer(*transfer);
        else if (auto *bytes = std::get_if<std::vector<uint8_t>>(&command))
            m_inner->UploadImage(bytes->data(), static_cast<uint32_t>(bytes->size()));
        else if (std::holds_alternative<FlushCmd>(command))
            m_inner->Flush();
        else if (std::holds_alternative<TextureFlushCmd>(command))
            m_inner->TextureFlush();
        else if (auto *present = std::get_if<PresentCmd>(&command))
            m_inner->PresentAsync(present->request, present->done);
        else if (auto *sync = std::get_if<SyncCmd>(&command))
            m_inner->Sync(sync->reason);
    }
    catch (...)
    {
        // A failing command must not kill the worker; the synchronous backend would have thrown
        // into the GS frontend, which does not handle it either.
    }
}

void GSThreadedBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    drain();
    m_inner->Initialize(vram, vramSize);
}

void GSThreadedBackend::Reset()
{
    drain();
    m_inner->Reset();
}

void GSThreadedBackend::Submit(const GSPrimitiveBatch &batch) { push(batch); }

void GSThreadedBackend::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) { push(ClutCmd{tex0, texclut}); }

void GSThreadedBackend::BeginTransfer(const GSTransferCommand &command) { push(command); }

void GSThreadedBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    if (data && sizeBytes)
        push(std::vector<uint8_t>(data, data + sizeBytes));
}

void GSThreadedBackend::Flush() { push(FlushCmd{}); }

void GSThreadedBackend::TextureFlush() { push(TextureFlushCmd{}); }

void GSThreadedBackend::Sync(GSSyncReason reason)
{
    // FINISH only orders drawing; nothing observes GS memory without one of the draining calls
    // below, so it is queued instead of stalling the EE until the rasterizer catches up.
    if (reason == GSSyncReason::Finish)
    {
        push(SyncCmd{reason});
        return;
    }
    drain();
    m_inner->Sync(reason);
}

void GSThreadedBackend::PresentAsync(const GSPresentationRequest &request, std::function<void(PresentationFrame &&)> done)
{
    push(PresentCmd{request, std::move(done)});
}

PresentationFrame GSThreadedBackend::Present(const GSPresentationRequest &request)
{
    drain();
    return m_inner->Present(request);
}

bool GSThreadedBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    drain();
    return m_inner->ClearFramebuffer(context, rgba);
}

uint32_t GSThreadedBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    drain();
    return m_inner->ConsumeLocalToHostBytes(dst, maxBytes);
}

uint32_t GSThreadedBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    drain();
    return m_inner->ReadVram(psm, base, bw, x, y);
}

void GSThreadedBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    drain();
    m_inner->WriteVram(psm, base, bw, x, y, value);
}

void GSThreadedBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    drain();
    m_inner->SnapshotVram(out);
}

GSTransferSnapshot GSThreadedBackend::GetTransferSnapshot() const
{
    // Debug-history only; may trail queued transfers. The inner backend locks internally.
    return m_inner->GetTransferSnapshot();
}
