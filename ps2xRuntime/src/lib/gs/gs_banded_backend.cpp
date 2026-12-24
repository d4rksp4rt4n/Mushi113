#include "runtime/gs/gs_banded_backend.h"
#include "runtime/gs/ps2_gs_common.h"

#include <algorithm>
#include <immintrin.h>

namespace
{
    // Runs usually follow each other closely within a frame, so spin briefly before sleeping.
    constexpr uint32_t kSpinCount = 4000u;
    constexpr size_t kMaxRunCommands = 8192u;

    template <typename Done>
    bool spinUntil(Done done)
    {
        for (uint32_t i = 0; i < kSpinCount; ++i)
        {
            if (done())
                return true;
            _mm_pause();
        }
        return done();
    }
}

GSBandedCpuBackend::GSBandedCpuBackend(uint32_t laneCount)
{
    laneCount = std::max(laneCount, 1u);
    for (uint32_t lane = 0; lane < laneCount; ++lane)
        m_lanes.push_back(std::make_unique<GSCpuBackend>());
    for (uint32_t lane = 1; lane < laneCount; ++lane)
        m_workers.emplace_back([this, lane]() { workerLoop(lane); });
}

GSBandedCpuBackend::~GSBandedCpuBackend()
{
    m_stop.store(true, std::memory_order_relaxed);
    m_generation.fetch_add(1u, std::memory_order_release);
    m_generation.notify_all();
    for (std::thread &worker : m_workers)
        worker.join();
}

void GSBandedCpuBackend::workerLoop(uint32_t lane)
{
    uint32_t seen = 0u;
    for (;;)
    {
        const auto changed = [&]() { return m_generation.load(std::memory_order_acquire) != seen; };
        if (!spinUntil(changed))
            m_generation.wait(seen, std::memory_order_acquire);
        if (!changed())
            continue;
        ++seen;
        if (m_stop.load(std::memory_order_relaxed))
            return;
        runLane(lane);
        if (m_running.fetch_sub(1u, std::memory_order_acq_rel) == 1u)
            m_running.notify_one();
    }
}

void GSBandedCpuBackend::runLane(uint32_t lane) const
{
    GSCpuBackend &backend = *m_lanes[lane];
    backend.SetRowBand(lane, static_cast<uint32_t>(m_lanes.size()));
    backend.TextureFlush(); // textures are constant within a run, but may have changed since the last one
    for (const Command &command : m_run)
    {
        if (const auto *batch = std::get_if<GSPrimitiveBatch>(&command))
            backend.Submit(*batch);
        else if (const auto *clut = std::get_if<ClutLoad>(&command))
            backend.LoadClut(clut->tex0, clut->texclut);
    }
    backend.SetRowBand(0u, 1u);
}

void GSBandedCpuBackend::flushRun() const
{
    const bool draws = std::any_of(m_run.begin(), m_run.end(), [](const Command &command)
                                   { return std::holds_alternative<GSPrimitiveBatch>(command); });
    if (!draws && !m_run.empty())
    {
        // Palette loads alone take less time than waking the workers.
        for (uint32_t lane = 0; lane < m_lanes.size(); ++lane)
            runLane(lane);
        m_run.clear();
    }
    if (!m_run.empty())
    {
        m_running.store(static_cast<uint32_t>(m_workers.size()), std::memory_order_relaxed);
        m_generation.fetch_add(1u, std::memory_order_release);
        m_generation.notify_all();
        runLane(0u);
        const auto finished = [this]() { return m_running.load(std::memory_order_acquire) == 0u; };
        while (!spinUntil(finished))
        {
            if (const uint32_t left = m_running.load(std::memory_order_acquire); left != 0u)
                m_running.wait(left, std::memory_order_acquire);
        }
        m_run.clear();
    }
    m_written.reset();
    m_sampled.reset();
    m_haveTarget = false;
    m_haveTexture = false;
}

// Marks every page a width x height rectangle can reach; over-estimating only costs an extra flush.
void GSBandedCpuBackend::addPages(PageSet &set, uint32_t psm, uint32_t block, uint32_t bw, uint32_t width, uint32_t height)
{
    uint32_t pageWidth = 64u;
    uint32_t pageHeight = 32u;
    switch (psm)
    {
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S:
        pageHeight = 64u;
        break;
    case GS_PSM_T8:
        pageWidth = 128u;
        pageHeight = 64u;
        break;
    case GS_PSM_T4:
        pageWidth = 128u;
        pageHeight = 128u;
        break;
    default:
        break;
    }
    const uint32_t stride = std::max((std::max(bw, 1u) * 64u) / pageWidth, 1u);
    const uint32_t columns = std::max((width + pageWidth - 1u) / pageWidth, 1u);
    const uint32_t rows = std::max((height + pageHeight - 1u) / pageHeight, 1u);
    const uint32_t first = (block >> 5u) & 511u;
    const uint32_t count = std::min<uint32_t>((rows - 1u) * stride + std::max(columns, stride) + ((block & 31u) != 0u ? 1u : 0u), 512u);
    const PageSet run = ~PageSet{} >> (512u - count);
    set |= (run << first) | (run >> (512u - first)); // wraps around at the end of GS memory
}

bool GSBandedCpuBackend::updateHazards(const GSPrimitiveBatch &batch)
{
    const GSContext &ctx = batch.state.context;
    const auto sameTarget = [&]()
    {
        return m_haveTarget && m_frame.fbp == ctx.frame.fbp && m_frame.fbw == ctx.frame.fbw && m_frame.psm == ctx.frame.psm &&
               m_zbuf.zbp == ctx.zbuf.zbp && m_zbuf.psm == ctx.zbuf.psm;
    };
    const auto sameTexture = [&]()
    {
        const GSTex0Reg &tex = ctx.tex0;
        return m_haveTexture && m_tex0.tbp0 == tex.tbp0 && m_tex0.tbw == tex.tbw && m_tex0.psm == tex.psm &&
               m_tex0.tw == tex.tw && m_tex0.th == tex.th && m_clamp == ctx.clamp;
    };

    // ZTST GEQUAL/GREATER read the depth buffer; otherwise an unmasked ZBUF is still written.
    const bool usesDepth = ((ctx.test >> 17u) & 3u) >= 2u || !ctx.zbuf.zmask;
    if (!sameTarget() || (usesDepth && !m_usesDepth) || m_scissor.x1 < ctx.scissor.x1 || m_scissor.y1 < ctx.scissor.y1)
    {
        if (m_haveTarget && !sameTarget())
            flushRun(); // rows of two layouts can share memory

        // Rows only map to separate memory while they stay inside the buffer width.
        const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
        if (ctx.scissor.x1 >= fbw * 64u)
        {
            flushRun();
            return false;
        }
        const uint32_t height = ctx.scissor.y1 + 1u;
        PageSet frame;
        PageSet depth;
        addPages(frame, ctx.frame.psm, GSInternal::framePageBaseToBlock(ctx.frame.fbp), fbw, fbw * 64u, height);
        if (usesDepth)
            addPages(depth, ctx.zbuf.psm, GSInternal::framePageBaseToBlock(ctx.zbuf.zbp), fbw, fbw * 64u, height);
        if ((frame & depth).any())
        {
            flushRun();
            return false;
        }
        const PageSet target = frame | depth;
        if ((target & m_sampled).any())
            flushRun();
        m_written |= target;
        m_frame = ctx.frame;
        m_zbuf = ctx.zbuf;
        m_scissor = ctx.scissor;
        m_usesDepth = usesDepth || (m_haveTarget && m_usesDepth);
        m_haveTarget = true;
        m_haveTexture = false; // recheck the texture against the grown target
    }

    if (batch.state.prim.tme && !sameTexture())
    {
        const bool region = (ctx.clamp & 0xAu) != 0u; // REGION_CLAMP / REGION_REPEAT can leave the texture
        PageSet texture;
        addPages(texture, ctx.tex0.psm, ctx.tex0.tbp0, ctx.tex0.tbw,
                 region ? 1024u : batch.state.textureWidth, region ? 1024u : batch.state.textureHeight);
        if ((texture & m_written).any())
        {
            // Either an earlier draw produced this texture, or the primitive samples its own target.
            flushRun();
            PageSet target;
            const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
            addPages(target, ctx.frame.psm, GSInternal::framePageBaseToBlock(ctx.frame.fbp), fbw, fbw * 64u, ctx.scissor.y1 + 1u);
            addPages(target, ctx.zbuf.psm, GSInternal::framePageBaseToBlock(ctx.zbuf.zbp), fbw, fbw * 64u, ctx.scissor.y1 + 1u);
            if ((texture & target).any())
                return false;
            return updateHazards(batch); // the run is empty now, so this cannot recurse again
        }
        m_sampled |= texture;
        m_tex0 = ctx.tex0;
        m_clamp = ctx.clamp;
        m_haveTexture = true;
    }
    return true;
}

void GSBandedCpuBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    flushRun();
    for (auto &lane : m_lanes)
        lane->Initialize(vram, vramSize);
}

void GSBandedCpuBackend::Reset()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    flushRun();
    for (auto &lane : m_lanes)
        lane->Reset();
}

void GSBandedCpuBackend::Submit(const GSPrimitiveBatch &batch)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!updateHazards(batch))
    {
        if (m_textureFlushed)
            m_lanes[0]->TextureFlush();
        m_textureFlushed = false;
        m_lanes[0]->Submit(batch);
        return;
    }
    m_run.emplace_back(batch);
    if (m_run.size() >= kMaxRunCommands)
        flushRun();
}

void GSBandedCpuBackend::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    PageSet source;
    if (tex0.csm == 0u)
        addPages(source, tex0.cpsm, tex0.cbp, 1u, 16u, 16u);
    else
        addPages(source, tex0.cpsm, tex0.cbp, texclut.cbw, (texclut.cou << 4u) + 256u, texclut.cov + 1u);
    if ((source & m_written).any())
        flushRun();
    m_sampled |= source;
    m_run.emplace_back(ClutLoad{tex0, texclut});
}

void GSBandedCpuBackend::BeginTransfer(const GSTransferCommand &command)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    flushRun();
    m_lanes[0]->BeginTransfer(command);
}

void GSBandedCpuBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    flushRun();
    m_lanes[0]->UploadImage(data, sizeBytes);
}

void GSBandedCpuBackend::Flush()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    flushRun();
}

void GSBandedCpuBackend::TextureFlush()
{
    // Runs start with empty texture caches and never draw into their own textures, so this only matters
    // to the next primitive drawn on lane 0 alone.
    std::lock_guard<std::mutex> lock(m_mutex);
    m_textureFlushed = true;
}

void GSBandedCpuBackend::Sync(GSSyncReason reason)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    flushRun();
    m_lanes[0]->Sync(reason);
}

PresentationFrame GSBandedCpuBackend::Present(const GSPresentationRequest &request)
{
    // Convert outside the lock so drawing can continue.
    thread_local std::vector<uint8_t> snapshot;
    SnapshotVram(snapshot);
    return GSCpuBackend::PresentSnapshot(snapshot, request);
}

bool GSBandedCpuBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    flushRun();
    return m_lanes[0]->ClearFramebuffer(context, rgba);
}

uint32_t GSBandedCpuBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_lanes[0]->ConsumeLocalToHostBytes(dst, maxBytes);
}

uint32_t GSBandedCpuBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    flushRun();
    return m_lanes[0]->ReadVram(psm, base, bw, x, y);
}

void GSBandedCpuBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    flushRun();
    m_lanes[0]->WriteVram(psm, base, bw, x, y, value);
}

void GSBandedCpuBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    flushRun();
    m_lanes[0]->SnapshotVram(out);
}

GSTransferSnapshot GSBandedCpuBackend::GetTransferSnapshot() const
{
    return m_lanes[0]->GetTransferSnapshot();
}
