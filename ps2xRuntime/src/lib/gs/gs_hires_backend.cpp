#include "runtime/gs/gs_hires_backend.h"
#include "runtime/gs/ps2_gs_common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <iostream>
#include <mutex>
#include <set>
#include <string>

#if !defined(PLATFORM_VITA)
#include "external/glad.h"
#endif

namespace
{
    constexpr uint32_t kTargetLines = 512u;      // lines every mirrored target has room for
    constexpr uint32_t kMinTargetWidth = 512u;   // narrower targets are scratch buffers, not pictures
    constexpr size_t kMaxQueuedFrames = 8u;      // the window can stand still (being dragged, say) while the game runs
    constexpr uint64_t kTextureKeepFrames = 300u;
    constexpr uint64_t kCpuDrawFrames = 120u;    // how long the CPU draws along after a game read its own picture
    constexpr auto kFetchTimeout = std::chrono::milliseconds(250); // the window thread may be busy or gone

    struct Vertex
    {
        float x, y, z;
        uint8_t r, g, b, a;
        float s, t, q; // in texels, before the division by q
        float fog;
        float minU, minV, maxU, maxV; // sprites must not blend in what lies next to them in the texture
    };

    struct DrawState
    {
        uint32_t fbp = 0, fbw = 0, zbp = 0;
        GSScissorReg scissor{};
        uint64_t test = 0, alpha = 0, clamp = 0;
        uint32_t fog = 0; // colour
        bool blend = false, fogged = false, depthWrite = false, linear = false;
        bool maskR = false, maskG = false, maskB = false;
        bool quantiseDepth = false;
        uint8_t tfx = 0, tcc = 0;
        int textureWidth = 0, textureHeight = 0;
        std::shared_ptr<HiresTexture> texture; // null: untextured

        bool operator==(const DrawState &o) const
        {
            return fbp == o.fbp && fbw == o.fbw && zbp == o.zbp && scissor.x0 == o.scissor.x0 && scissor.x1 == o.scissor.x1 &&
                   scissor.y0 == o.scissor.y0 && scissor.y1 == o.scissor.y1 && test == o.test && alpha == o.alpha &&
                   clamp == o.clamp && fog == o.fog && blend == o.blend && fogged == o.fogged && depthWrite == o.depthWrite &&
                   linear == o.linear && maskR == o.maskR && maskG == o.maskG && maskB == o.maskB &&
                   quantiseDepth == o.quantiseDepth && tfx == o.tfx && tcc == o.tcc && textureWidth == o.textureWidth &&
                   textureHeight == o.textureHeight && texture == o.texture;
        }
    };

    struct Command
    {
        DrawState state;
        uint32_t first = 0, count = 0;       // vertices
        std::shared_ptr<HiresTexture> picture; // set: replace the whole target by this instead of drawing
    };

    std::mutex s_queueMutex;
    std::deque<std::unique_ptr<HiresFrame>> s_queue;
    std::vector<unsigned int> s_deadTextures;

    uint64_t mix(uint64_t hash, uint64_t value)
    {
        hash = (hash ^ value) * 0x9E3779B97F4A7C15ull;
        return hash ^ (hash >> 32u);
    }

    // Formats that live in the top byte of a 32-bit pixel, next to a 24-bit colour or depth buffer.
    bool topByteFormat(uint32_t psm) { return psm == GS_PSM_T8H || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH; }
    bool indexedFormat(uint32_t psm) { return psm == GS_PSM_T8 || psm == GS_PSM_T4 || topByteFormat(psm); }
    bool is24Bit(uint32_t psm) { return psm == GS_PSM_CT24 || psm == GS_PSM_Z24; }

    // The estimate is an upper bound. Nothing real runs past the end of GS memory into the pictures at its start.
    void addPages(std::bitset<512> &set, uint32_t psm, uint32_t block, uint32_t bw, uint32_t width, uint32_t height)
    {
        std::bitset<512> pages;
        GSBandedCpuBackend::addPages(pages, psm, block, bw, width, height);
        const uint32_t first = (block >> 5u) & 511u;
        set |= (pages >> first) << first;
    }

    float safeQ(float q) { return std::fabs(q) > 1.0e-8f ? q : 1.0f; }

    void notMirrored(const std::string &what)
    {
        static std::set<std::string> s_seen;
        if (s_seen.size() < 50u && s_seen.insert(what).second)
            std::cout << "[gs:hires] shown at the original resolution: " << what << std::endl;
    }
}

// For PS2X_TICK_LOG: pictures copied back to GS memory, and frames the CPU drew along.
std::atomic<uint32_t> g_gsHiresReadBacks{0}, g_gsHiresCpuFrames{0};

struct HiresTexture
{
    uint32_t width = 0, height = 0;
    std::vector<uint32_t> pixels; // until uploaded
    unsigned int id = 0;          // window thread only

    ~HiresTexture()
    {
        if (id != 0u)
        {
            std::lock_guard<std::mutex> lock(s_queueMutex);
            s_deadTextures.push_back(id);
        }
    }
};

struct HiresFrame
{
    std::vector<Vertex> vertices;
    std::vector<Command> commands;
    bool partial = false; // not a finished picture: sent early for readBack, target fbp at the original resolution
    std::promise<std::vector<uint32_t>> readBack;
    bool show = false; // the picture is target fbp; otherwise it has to come from GS memory
    uint32_t fbp = 0, x = 0, y = 0, width = 0, height = 0;
};

GSHiresBackend::GSHiresBackend(std::unique_ptr<GSRasterBackend> inner)
    : m_inner(std::move(inner)), m_frame(std::make_unique<HiresFrame>())
{
}

GSHiresBackend::~GSHiresBackend() = default;

void GSHiresBackend::forget()
{
    m_frame = std::make_unique<HiresFrame>();
    m_targets.clear();
    m_textures.clear();
    m_contents.clear();
    m_pending.reset();
    m_lastTargetValid = false;
}

void GSHiresBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_inner->Initialize(vram, vramSize);
    m_decoder.Initialize(vram, vramSize);
    m_vram = vram;
    forget();
}

void GSHiresBackend::Reset()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_inner->Reset();
    m_decoder.Reset();
    forget();
}

// GS memory changed other than by a mirrored primitive.
void GSHiresBackend::written(const PageSet &pages, bool colour)
{
    ++m_change;
    for (size_t page = 0; page < pages.size(); ++page)
        if (pages.test(page))
            m_pageChange[page] = m_change;
    if (colour)
        for (auto &[fbp, target] : m_targets)
            if ((target.pages & pages).any())
                target.stale = true;
}

void GSHiresBackend::flushPending(const PageSet &pages)
{
    if ((m_pending & pages).none())
        return;
    m_inner->Flush();
    written(m_pending, false);
    m_pending.reset();
    m_lastTargetValid = false;
}

GSHiresBackend::PageSet GSHiresBackend::targetPages(const Target &target)
{
    PageSet pages;
    addPages(pages, target.frame.psm, GSInternal::framePageBaseToBlock(target.frame.fbp), target.frame.fbw,
                                 target.frame.fbw * 64u, std::max(target.lines, target.linesBefore));
    return pages;
}

// Copies what the graphics card drew into GS memory.
void GSHiresBackend::fetch(Target &target)
{
    if (!target.ahead)
    {
        if (m_frameIndex < m_cpuDrawsUntil)
            m_cpuDrawsUntil = m_frameIndex + kCpuDrawFrames; // still needed
        return;
    }
    g_gsHiresReadBacks.fetch_add(1u, std::memory_order_relaxed);
    notMirrored("a picture the game read back (the CPU draws along for a while)");
    m_cpuDrawsUntil = m_frameIndex + kCpuDrawFrames;
    target.ahead = false;
    m_frame->partial = true;
    m_frame->fbp = target.frame.fbp;
    std::future<std::vector<uint32_t>> result = m_frame->readBack.get_future();
    queueFrame();
    if (result.wait_for(kFetchTimeout) != std::future_status::ready)
        return;
    const std::vector<uint32_t> pixels = result.get();
    const uint32_t width = target.frame.fbw * 64u;
    const uint32_t lines = std::min(std::max(target.lines, target.linesBefore), kTargetLines);
    if (pixels.size() < static_cast<size_t>(width) * lines)
        return;
    const uint32_t block = GSInternal::framePageBaseToBlock(target.frame.fbp);
    const bool sixteenBit = GSInternal::bitsPerPixel(target.frame.psm) == 16u;
    for (uint32_t y = 0; y < lines; ++y)
        for (uint32_t x = 0; x < width; ++x)
        {
            const uint32_t c = pixels[static_cast<size_t>(y) * width + x];
            m_inner->WriteVram(target.frame.psm, block, target.frame.fbw, x, y,
                               sixteenBit ? ((c >> 3u) & 0x1Fu) | ((c >> 6u) & 0x3E0u) | ((c >> 9u) & 0x7C00u) | ((c >> 16u) & 0x8000u) : c);
        }
    written(target.pages, false);
}

void GSHiresBackend::fetchOverlapping(const PageSet &pages)
{
    for (auto &[fbp, target] : m_targets)
        if ((target.pages & pages).any())
            fetch(target);
}

void GSHiresBackend::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!indexedFormat(tex0.psm) || tex0.cld == 0u || tex0.cld > 5u)
        return; // loads nothing, whatever address it names
    PageSet source;
    if (tex0.csm == 0u)
        addPages(source, tex0.cpsm, tex0.cbp, 1u, 16u, 16u);
    else
        addPages(source, tex0.cpsm, tex0.cbp, texclut.cbw, (texclut.cou << 4u) + 256u, texclut.cov + 1u);
    fetchOverlapping(source);
    flushPending(source);
    m_inner->LoadClut(tex0, texclut);
    m_decoder.TextureFlush();
    m_decoder.LoadClut(tex0, texclut);
    ++m_paletteId;
}

GSHiresBackend::PageSet GSHiresBackend::transferPages(bool source) const
{
    const GSBitBltBuf &blit = m_transfer.bitbltbuf;
    const GSTrxPos &at = m_transfer.trxpos;
    PageSet pages;
    if (source)
        addPages(pages, blit.spsm, blit.sbp, blit.sbw, at.ssax + m_transfer.trxreg.rrw, at.ssay + m_transfer.trxreg.rrh);
    else
        addPages(pages, blit.dpsm, blit.dbp, blit.dbw, at.dsax + m_transfer.trxreg.rrw, at.dsay + m_transfer.trxreg.rrh);
    return pages;
}

void GSHiresBackend::BeginTransfer(const GSTransferCommand &command)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_transfer = command;
    if (command.direction == 1u || command.direction == 2u)
        fetchOverlapping(transferPages(true));
    if (command.direction == 2u && !topByteFormat(command.bitbltbuf.dpsm))
        fetchOverlapping(transferPages(false));
    m_inner->BeginTransfer(command);
    if (command.direction == 2u)
        written(transferPages(false), !topByteFormat(command.bitbltbuf.dpsm));
}

void GSHiresBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const bool writes = m_transfer.direction == 0u;
    const bool colour = !topByteFormat(m_transfer.bitbltbuf.dpsm);
    const PageSet pages = writes ? transferPages(false) : PageSet{};
    if (colour)
        fetchOverlapping(pages);
    m_inner->UploadImage(data, sizeBytes);
    if (writes)
        written(pages, colour);
}

void GSHiresBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    PageSet pages;
    addPages(pages, psm, base, bw, x + 1u, y + 1u);
    if (!topByteFormat(psm))
        fetchOverlapping(pages);
    m_inner->WriteVram(psm, base, bw, x, y, value);
    written(pages, !topByteFormat(psm));
}

bool GSHiresBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_inner->ClearFramebuffer(context, rgba))
        return false;
    // The same as an untextured sprite over the scissor rectangle.
    GSPrimitiveBatch batch{};
    batch.vertexCount = 2u;
    batch.state.prim.type = GS_PRIM_SPRITE;
    batch.state.context = context;
    batch.state.context.zbuf.zmask = true;
    batch.state.context.test = 1ull << 17u; // no alpha test, depth always passes
    const float x = static_cast<float>(context.xyoffset.ofx >> 4u), y = static_cast<float>(context.xyoffset.ofy >> 4u);
    GSVertex &from = batch.vertices[0], &to = batch.vertices[1];
    from.x = x + context.scissor.x0;
    from.y = y + context.scissor.y0;
    to.x = x + context.scissor.x1 + 1.0f;
    to.y = y + context.scissor.y1 + 1.0f;
    to.r = static_cast<uint8_t>(rgba);
    to.g = static_cast<uint8_t>(rgba >> 8u);
    to.b = static_cast<uint8_t>(rgba >> 16u);
    to.a = static_cast<uint8_t>(rgba >> 24u);
    if (m_vram)
        record(batch);
    return true;
}

// Copies a target from GS memory.
void GSHiresBackend::refresh(Target &target)
{
    m_inner->Flush();
    GSDrawState state{};
    state.context.tex0.tbp0 = GSInternal::framePageBaseToBlock(target.frame.fbp);
    state.context.tex0.tbw = static_cast<uint8_t>(target.frame.fbw);
    state.context.tex0.psm = target.frame.psm;
    state.texa = {0x80u, false, 0x80u};
    auto picture = std::make_shared<HiresTexture>();
    picture->width = target.frame.fbw * 64u;
    picture->height = kTargetLines;
    picture->pixels.resize(static_cast<size_t>(picture->width) * picture->height);
    m_decoder.DecodeTexture(state, picture->width, picture->height, picture->pixels.data());

    Command command;
    command.state.fbp = target.frame.fbp;
    command.state.fbw = target.frame.fbw;
    command.picture = std::move(picture);
    m_frame->commands.push_back(std::move(command));
    target.stale = false;
}

std::shared_ptr<HiresTexture> GSHiresBackend::texture(const GSDrawState &state)
{
    const GSContext &ctx = state.context;
    const GSTex0Reg &tex = ctx.tex0;
    uint32_t width = state.textureWidth;
    uint32_t height = state.textureHeight;
    const auto region = [](uint64_t mode, uint64_t low, uint64_t high, uint32_t size) -> uint32_t
    {
        if (mode == 2u)
            size = std::max(size, static_cast<uint32_t>(high) + 1u);
        else if (mode == 3u)
            size = std::max(size, static_cast<uint32_t>(low | high) + 1u);
        return std::clamp(size, 1u, 1024u);
    };
    width = region(ctx.clamp & 3u, (ctx.clamp >> 4u) & 0x3FFu, (ctx.clamp >> 14u) & 0x3FFu, width);
    height = region((ctx.clamp >> 2u) & 3u, (ctx.clamp >> 24u) & 0x3FFu, (ctx.clamp >> 34u) & 0x3FFu, height);

    const bool indexed = indexedFormat(tex.psm);
    uint64_t key = mix(tex.tbp0 | static_cast<uint64_t>(tex.tbw) << 16u | static_cast<uint64_t>(tex.psm) << 24u |
                           static_cast<uint64_t>(width) << 32u | static_cast<uint64_t>(height) << 48u,
                       state.texa.ta0 | static_cast<uint64_t>(state.texa.ta1) << 8u | static_cast<uint64_t>(state.texa.aem) << 16u);
    if (indexed)
        key = mix(mix(key, tex.cpsm | static_cast<uint64_t>(tex.csm) << 8u | static_cast<uint64_t>(tex.csa) << 16u), m_paletteId);

    TextureEntry &entry = m_textures[key];
    if (entry.texture && entry.checked == m_change)
        return entry.texture;

    PageSet pages;
    addPages(pages, tex.psm, tex.tbp0, tex.tbw, width, height);
    if (entry.texture)
    {
        bool changed = false;
        for (size_t page = 0; page < pages.size() && !changed; ++page)
            changed = pages.test(page) && m_pageChange[page] > entry.checked;
        if (!changed)
        {
            entry.checked = m_change;
            return entry.texture;
        }
    }

    // Games upload the same textures every frame, so look at the source bytes before decoding again.
    const uint64_t mask = tex.psm == GS_PSM_T8H   ? 0xFF000000FF000000ull
                          : tex.psm == GS_PSM_T4HL ? 0x0F0000000F000000ull
                          : tex.psm == GS_PSM_T4HH ? 0xF0000000F0000000ull
                                                   : ~0ull;
    uint64_t content = mix(tex.psm | static_cast<uint64_t>(tex.tbp0 & 31u) << 8u | static_cast<uint64_t>(tex.tbw) << 16u,
                           width | static_cast<uint64_t>(height) << 32u);
    if (indexed)
    {
        std::array<uint32_t, 256> palette{};
        m_decoder.DecodePalette(state, palette);
        for (const uint32_t colour : palette)
            content = mix(content, colour);
    }
    else
    {
        content = mix(content, state.texa.ta0 | static_cast<uint64_t>(state.texa.ta1) << 8u | static_cast<uint64_t>(state.texa.aem) << 16u);
    }
    const uint32_t firstPage = tex.tbp0 >> 5u; // pages in the order the texture has them, as it may wrap around
    for (uint32_t i = 0; i < 512u; ++i)
    {
        const uint32_t page = (firstPage + i) & 511u;
        if (!pages.test(page))
            continue;
        const uint8_t *bytes = m_vram + page * 8192u;
        uint64_t lanes[4] = {content, 1u, 2u, 3u}; // side by side, as each step has to wait for the one before it
        for (uint32_t offset = 0; offset < 8192u; offset += 32u)
        {
            uint64_t words[4];
            std::memcpy(words, bytes + offset, sizeof(words));
            for (uint32_t lane = 0; lane < 4u; ++lane)
                lanes[lane] = mix(lanes[lane], words[lane] & mask);
        }
        content = mix(mix(mix(lanes[0], lanes[1]), lanes[2]), lanes[3]);
    }

    ContentEntry &stored = m_contents[content];
    if (!stored.texture)
    {
        auto decoded = std::make_shared<HiresTexture>();
        decoded->width = width;
        decoded->height = height;
        decoded->pixels.resize(static_cast<size_t>(width) * height);
        m_decoder.DecodeTexture(state, width, height, decoded->pixels.data());
        stored.texture = std::move(decoded);
    }
    stored.lastFrame = m_frameIndex;
    entry.texture = stored.texture;
    entry.checked = m_change;
    return entry.texture;
}

void GSHiresBackend::Submit(const GSPrimitiveBatch &batch)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_vram || batch.vertexCount == 0u || !record(batch))
        m_inner->Submit(batch);
}

bool GSHiresBackend::record(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const GSContext &ctx = state.context;
    const GSPrimReg &prim = state.prim;
    const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
    const uint32_t frameBlock = GSInternal::framePageBaseToBlock(ctx.frame.fbp);
    const uint32_t depthBlock = GSInternal::framePageBaseToBlock(ctx.zbuf.zbp);
    const uint32_t lines = ctx.scissor.y1 + 1u;

    PageSet texturePages;
    if (prim.tme)
    {
        const bool region = (ctx.clamp & 0xAu) != 0u;
        addPages(texturePages, ctx.tex0.psm, ctx.tex0.tbp0, ctx.tex0.tbw,
                                     region ? 1024u : state.textureWidth, region ? 1024u : state.textureHeight);
        // Drawing 24-bit colour or depth leaves the top bytes alone.
        if (topByteFormat(ctx.tex0.psm) && is24Bit(ctx.frame.psm) && (is24Bit(ctx.zbuf.psm) || ctx.zbuf.zmask))
            texturePages.reset();
        fetchOverlapping(texturePages);
        flushPending(texturePages);
    }

    PageSet colourPages;
    const bool sameTarget = m_lastTargetValid && m_lastTarget.frame.fbp == ctx.frame.fbp && m_lastTarget.frame.fbw == ctx.frame.fbw &&
                            m_lastTarget.frame.psm == ctx.frame.psm && m_lastTarget.zbuf.zbp == ctx.zbuf.zbp &&
                            m_lastTarget.zbuf.psm == ctx.zbuf.psm && m_lastTarget.scissor.y1 == ctx.scissor.y1;
    if (!sameTarget || prim.tme)
        addPages(colourPages, ctx.frame.psm, frameBlock, fbw, fbw * 64u, lines);
    if (!sameTarget)
    {
        m_pending |= colourPages;
        addPages(m_pending, ctx.zbuf.psm, depthBlock, fbw, fbw * 64u, lines);
        m_lastTarget = ctx;
        m_lastTargetValid = true;
        // Another picture drawn over (part of) this one.
        for (auto &[fbp, target] : m_targets)
            if (fbp != ctx.frame.fbp && (target.pages & colourPages).any())
            {
                fetch(target);
                target.stale = true;
            }
    }

    if (fbw * 64u < kMinTargetWidth)
        return false;

    Target &target = m_targets[ctx.frame.fbp];
    target.stale = target.stale || target.frame.fbw != fbw;
    target.frame = ctx.frame;
    target.frame.fbw = fbw;
    if (!sameTarget)
    {
        target.lines = std::max(target.lines, lines);
        target.pages = targetPages(target);
    }

    const auto colourMask = [&](uint32_t shift)
    { return ((ctx.frame.fbmsk >> shift) & 0xFFu); };
    const char *problem = nullptr;
    if (prim.type != GS_PRIM_SPRITE && prim.type != GS_PRIM_TRIANGLE && prim.type != GS_PRIM_TRISTRIP && prim.type != GS_PRIM_TRIFAN)
        problem = "lines and points";
    else if (prim.tme && (texturePages & colourPages).any())
        problem = "drawing a picture onto itself";
    else if (((ctx.test >> 14u) & 1u) != 0u && !is24Bit(ctx.frame.psm))
        problem = "destination alpha test";
    else if (prim.abe && ((ctx.alpha >> 4u) & 3u) == 1u && !is24Bit(ctx.frame.psm))
        problem = "destination alpha blending";
    else if (prim.abe && state.pabe)
        problem = "per-pixel alpha blending";
    else if ((colourMask(0) != 0u && colourMask(0) != 0xFFu) || (colourMask(8) != 0u && colourMask(8) != 0xFFu) ||
             (colourMask(16) != 0u && colourMask(16) != 0xFFu))
        problem = "partial colour mask";
    else if (lines > kTargetLines && ctx.scissor.y0 >= kTargetLines)
        problem = "tall picture";
    if (problem)
    {
        notMirrored(problem);
        fetch(target);
        target.stale = true;
        return false;
    }

    const uint32_t depthTest = (ctx.test >> 17u) & 3u;
    if (depthTest == 0u)
        return true;

    DrawState draw;
    draw.fbp = ctx.frame.fbp;
    draw.fbw = fbw;
    draw.zbp = ctx.zbuf.zbp;
    draw.scissor = ctx.scissor;
    draw.test = ctx.test;
    draw.blend = prim.abe;
    draw.alpha = prim.abe ? ctx.alpha : 0u;
    draw.fogged = prim.fge;
    draw.fog = prim.fge ? (state.fogR | state.fogG << 8u | state.fogB << 16u) : 0u;
    draw.depthWrite = !ctx.zbuf.zmask;
    draw.maskR = colourMask(0) == 0u;
    draw.maskG = colourMask(8) == 0u;
    draw.maskB = colourMask(16) == 0u;
    const bool shortDepth = ctx.zbuf.psm == GS_PSM_Z16 || ctx.zbuf.psm == GS_PSM_Z16S;
    draw.quantiseDepth = ctx.zbuf.psm == GS_PSM_Z24;
    if (prim.tme)
    {
        draw.texture = texture(state);
        draw.clamp = ctx.clamp & 0xFFFFFFFFFFFull;
        draw.linear = state.linearFilter;
        draw.tfx = ctx.tex0.tfx;
        draw.tcc = ctx.tex0.tcc;
        draw.textureWidth = state.textureWidth;
        draw.textureHeight = state.textureHeight;
    }

    if (target.stale)
        refresh(target);

    const double depthRange = shortDepth ? 65536.0 : ctx.zbuf.psm == GS_PSM_Z24 ? 16777216.0 : 4294967296.0;
    const auto depth = [&](double z)
    { return static_cast<float>(std::clamp(z / depthRange, 0.0, 1.0) * 2.0 - 1.0); };
    const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4u); // the fraction only moves odd fields by half a line
    const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4u);

    Vertex out[6];
    uint32_t count = 0;
    const GSVertex *v = batch.vertices.data();
    if (prim.type == GS_PRIM_SPRITE)
    {
        // Same pixel and texel rectangles as GSCpuBackend::DrawSprite.
        float x0 = static_cast<float>(static_cast<int>(v[0].x)) - ofx, x1 = static_cast<float>(static_cast<int>(v[1].x)) - ofx;
        float y0 = static_cast<float>(static_cast<int>(v[0].y)) - ofy, y1 = static_cast<float>(static_cast<int>(v[1].y)) - ofy;
        if (x0 > x1)
            std::swap(x0, x1);
        if (y0 > y1)
            std::swap(y0, y1);
        x1 = std::max(x1, x0 + 1.0f);
        y1 = std::max(y1, y0 + 1.0f);
        float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
        if (prim.fst)
        {
            u0 = static_cast<float>(v[0].u >> 4u);
            v0 = static_cast<float>(v[0].v >> 4u);
            u1 = static_cast<float>(v[1].u >> 4u);
            v1 = static_cast<float>(v[1].v >> 4u);
        }
        else if (prim.tme)
        {
            u0 = v[0].s / safeQ(v[0].q) * state.textureWidth;
            v0 = v[0].t / safeQ(v[0].q) * state.textureHeight;
            u1 = v[1].s / safeQ(v[1].q) * state.textureWidth;
            v1 = v[1].t / safeQ(v[1].q) * state.textureHeight;
        }
        const auto bounds = [](float a, float b, float &low, float &high)
        {
            low = std::min(a, b) + 0.5f;
            high = std::max(a, b) - 0.5f;
            if (low > high)
                low = high = (a + b) * 0.5f;
        };
        Vertex corner{x0, y0, depth(static_cast<double>(static_cast<uint32_t>(v[1].z))), v[1].r, v[1].g, v[1].b, v[1].a, u0, v0, 1.0f, static_cast<float>(v[1].fog), 0, 0, 0, 0};
        bounds(u0, u1, corner.minU, corner.maxU);
        bounds(v0, v1, corner.minV, corner.maxV);
        Vertex right = corner, below = corner, opposite = corner;
        right.x = opposite.x = x1;
        right.s = opposite.s = u1;
        below.y = opposite.y = y1;
        below.t = opposite.t = v1;
        out[0] = corner, out[1] = right, out[2] = below, out[3] = below, out[4] = right, out[5] = opposite;
        count = 6;
    }
    else
    {
        for (uint32_t i = 0; i < 3u; ++i)
        {
            const GSVertex &in = v[i];
            const GSVertex &colour = prim.iip ? in : v[2];
            Vertex &o = out[i];
            o = {in.x - ofx, in.y - ofy, depth(in.z), colour.r, colour.g, colour.b, colour.a, 0.0f, 0.0f, 1.0f, static_cast<float>(in.fog), -1.0e9f, -1.0e9f, 1.0e9f, 1.0e9f};
            if (prim.fst)
            {
                o.s = in.u / 16.0f;
                o.t = in.v / 16.0f;
            }
            else
            {
                o.s = in.s * state.textureWidth;
                o.t = in.t * state.textureHeight;
                o.q = in.q;
            }
        }
        count = 3;
    }

    HiresFrame &frame = *m_frame;
    const auto add = [&frame](const DrawState &how, const Vertex *vertices, uint32_t number)
    {
        if (frame.commands.empty() || frame.commands.back().picture || !(frame.commands.back().state == how))
        {
            Command command;
            command.state = how;
            command.first = static_cast<uint32_t>(frame.vertices.size());
            frame.commands.push_back(std::move(command));
        }
        frame.vertices.insert(frame.vertices.end(), vertices, vertices + number);
        frame.commands.back().count += number;
    };

    // Widescreen: the picture is shown 16:9, and the game's camera is wider to match (game_overrides.cpp).
    // What the game draws flat (menus, text, gauges, films) keeps its shape in the middle; fades cover everything.
    if (Widescreen())
    {
        constexpr double kFront = 0xFFFF00; // flat things are in front of all others; shadows on the ground are not
        const bool sprite = prim.type == GS_PRIM_SPRITE;
        const bool flat = sprite ? !prim.tme || prim.fst : prim.tme && prim.fst && v[2].z >= kFront;
        m_sceneDrawn = m_sceneDrawn || !flat;
        const float width = static_cast<float>(fbw * 64u), side = width / 8.0f;
        const bool covers = sprite && out[0].x <= 0.0f && out[5].x >= width;
        if (flat && covers && prim.tme && m_sceneDrawn)
        {
            // A still picture hides the scene behind it, so hide that at its sides too.
            DrawState black = draw;
            black.texture = nullptr;
            Vertex sides[6];
            std::copy(out, out + 6, sides);
            for (Vertex &corner : sides)
                corner.r = corner.g = corner.b = 0;
            add(black, sides, 6);
        }
        if (flat && !(covers && !prim.tme))
        {
            for (uint32_t i = 0; i < count; ++i)
                out[i].x = side + out[i].x * 0.75f;
            draw.scissor.x0 = static_cast<uint16_t>(side + draw.scissor.x0 * 0.75f);
            draw.scissor.x1 = static_cast<uint16_t>(side + (draw.scissor.x1 + 1u) * 0.75f - 1.0f);
        }
    }

    add(draw, out, count);

    if (m_frameIndex < m_cpuDrawsUntil)
        return false;
    target.ahead = true;
    return true;
}

void GSHiresBackend::queueFrame()
{
    const size_t vertices = m_frame->vertices.size();
    std::unique_ptr<HiresFrame> dropped;
    {
        std::lock_guard<std::mutex> lock(s_queueMutex);
        s_queue.push_back(std::move(m_frame));
        if (s_queue.size() > kMaxQueuedFrames)
        {
            dropped = std::move(s_queue.front());
            s_queue.pop_front();
        }
    }
    if (dropped && dropped->partial)
        dropped->readBack.set_value({});
    m_frame = std::make_unique<HiresFrame>();
    m_frame->vertices.reserve(vertices + vertices / 4u);
}

PresentationFrame GSHiresBackend::Present(const GSPresentationRequest &request)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    uint32_t x = 0u, y = 0u;
    PresentationFrame picture = GSCpuBackend::DescribePresentation(request, x, y);
    const auto target = m_targets.find(picture.displayFbp);
    const uint64_t dispfb = (request.pmode & 1u) != 0u ? request.dispfb1 : request.dispfb2;
    if (picture && target != m_targets.end() && target->second.frame.fbw == ((dispfb >> 9u) & 0x3Fu))
    {
        if (target->second.stale)
            refresh(target->second);
        m_frame->show = true;
        m_frame->fbp = picture.displayFbp;
        m_frame->x = x;
        m_frame->y = y;
        m_frame->width = picture.width;
        m_frame->height = picture.height;
    }
    else
    {
        fetchOverlapping(~PageSet{});
        picture = m_inner->Present(request);
    }

    for (auto &[fbp, drawn] : m_targets)
        if (drawn.lines != 0u)
        {
            drawn.linesBefore = drawn.lines;
            drawn.lines = 0u;
        }
    m_lastTargetValid = false;
    m_sceneDrawn = false;
    queueFrame();

    if (m_frameIndex < m_cpuDrawsUntil)
        g_gsHiresCpuFrames.fetch_add(1u, std::memory_order_relaxed);
    ++m_frameIndex;
    if (m_frameIndex % 60u == 0u)
    {
        m_textures.clear(); // cheap to look up again
        std::erase_if(m_contents, [&](const auto &item)
                      { return item.second.lastFrame + kTextureKeepFrames < m_frameIndex; });
    }
    return picture;
}

uint32_t GSHiresBackend::Scale()
{
#if defined(PLATFORM_VITA)
    return 0u;
#else
    static const uint32_t s_scale = []()
    {
        const char *text = std::getenv("PS2X_GS_SCALE");
        return std::min(text ? static_cast<uint32_t>(std::strtoul(text, nullptr, 10)) : 3u, 8u);
    }();
    return s_scale;
#endif
}

bool GSHiresBackend::Widescreen()
{
    static const bool s_wide = []
    {
        const char *text = std::getenv("PS2X_WIDESCREEN");
        return text && std::strcmp(text, "1") == 0 && Scale() != 0u;
    }();
    return s_wide;
}

#if defined(PLATFORM_VITA)
bool GSHiresBackend::DrawPending(uint32_t, Picture &) { return false; }
#else
namespace
{
    const char *const kVertexShader = R"(#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec4 colour;
layout(location=2) in vec3 stq;
layout(location=3) in float fog;
layout(location=4) in vec4 bounds;
uniform vec2 size;
out vec4 vColour; out vec3 vStq; out float vFog; flat out vec4 vBounds;
void main()
{
    gl_Position = vec4(position.xy / size * 2.0 - 1.0, position.z, 1.0);
    vColour = colour * 255.0; vStq = stq; vFog = fog; vBounds = bounds;
}
)";

    // Follows GSCpuBackend (SampleTexture, combineTexture, WritePixel), in 0..255 steps where the rounding shows.
    const char *const kFragmentShader = R"(#version 330 core
in vec4 vColour; in vec3 vStq; in float vFog; flat in vec4 vBounds;
layout(location=0, index=0) out vec4 outColour;
layout(location=0, index=1) out vec4 outFactor;
uniform sampler2D tex;
uniform bool textured, linearFilter, fogged, textureAlpha, quantiseDepth, wantPass, alphaTest;
uniform int tfx, atst, aref;
uniform ivec2 texSize, wrapMode, regionLow, regionHigh;
uniform vec3 fogColour;
uniform ivec4 blend; // A B C D
uniform float fixedAlpha;

int wrap(int c, int size, int mode, int low, int high)
{
    if (mode == 0) return c & (size - 1);
    if (mode == 1) return clamp(c, 0, size - 1);
    if (mode == 2) return min(max(c, low), high);
    return (c & low) | high;
}
vec4 texel(ivec2 c)
{
    c.x = wrap(c.x, texSize.x, wrapMode.x, regionLow.x, regionHigh.x);
    c.y = wrap(c.y, texSize.y, wrapMode.y, regionLow.y, regionHigh.y);
    return texelFetch(tex, c, 0) * 255.0;
}
bool passes(int a)
{
    if (atst == 0) return false;
    if (atst == 1) return true;
    if (atst == 2) return a < aref;
    if (atst == 3) return a <= aref;
    if (atst == 4) return a == aref;
    if (atst == 5) return a >= aref;
    if (atst == 6) return a > aref;
    return a != aref;
}
void main()
{
    vec4 c = floor(vColour + 0.01);
    if (textured)
    {
        vec2 uv = vStq.xy / (abs(vStq.z) > 1.0e-8 ? vStq.z : 1.0);
        uv = clamp(uv, vBounds.xy, vBounds.zw);
        vec4 t;
        if (linearFilter)
        {
            vec2 p = uv - 0.5;
            vec2 f = floor(p);
            vec2 w = p - f;
            ivec2 i = ivec2(f);
            t = floor(mix(mix(texel(i), texel(i + ivec2(1, 0)), w.x), mix(texel(i + ivec2(0, 1)), texel(i + ivec2(1, 1)), w.x), w.y) + 0.5);
        }
        else
            t = floor(texel(ivec2(uv)) + 0.5);
        vec3 lit = floor(t.rgb * c.rgb / 128.0);
        float a = textureAlpha ? t.a : c.a;
        if (tfx == 0) c = vec4(lit, textureAlpha ? floor(t.a * c.a / 128.0) : c.a);
        else if (tfx == 1) c = vec4(t.rgb, a);
        else c = vec4(lit + c.a, tfx == 2 && textureAlpha ? t.a + c.a : a);
        c = min(c, 255.0);
    }
    if (alphaTest && passes(int(c.a + 0.5)) != wantPass) discard;
    if (fogged)
    {
        float f = floor(vFog + 0.01);
        c.rgb = floor(f * c.rgb / 256.0) + floor((255.0 - f) * fogColour / 256.0);
    }
    // (A - B) * C + D as source * s + destination * d; the caller sets the signs.
    float alpha = blend.z == 0 ? c.a / 128.0 : blend.z == 1 ? 1.0 : fixedAlpha;
    float s = (blend.x == 0 ? alpha : 0.0) - (blend.y == 0 ? alpha : 0.0) + (blend.w == 0 ? 1.0 : 0.0);
    float d = (blend.x == 1 ? alpha : 0.0) - (blend.y == 1 ? alpha : 0.0) + (blend.w == 1 ? 1.0 : 0.0);
    if (blend.y == 1 && blend.w == 1) d = max(d, 0.0); // more than full opacity
    if (blend.y == 0 && blend.w == 0) s = max(s, 0.0);
    outColour = vec4(c.rgb / 255.0 * abs(s), c.a / 255.0);
    outFactor = vec4(abs(d));
    gl_FragDepth = quantiseDepth ? floor(gl_FragCoord.z * 16777216.0 + 0.5) / 16777216.0 : gl_FragCoord.z;
}
)";

    class Renderer
    {
    public:
        void draw(HiresFrame &frame, uint32_t scale)
        {
            if (!m_program)
                create();
            m_scale = scale;
            GLint viewport[4] = {};
            glGetIntegerv(GL_VIEWPORT, viewport);
            glBindVertexArray(m_array);
            glBindBuffer(GL_ARRAY_BUFFER, m_buffer);
            glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(frame.vertices.size() * sizeof(Vertex)), frame.vertices.data(), GL_STREAM_DRAW);
            glUseProgram(m_program);
            glActiveTexture(GL_TEXTURE0);
            glEnable(GL_SCISSOR_TEST);
            glDisable(GL_CULL_FACE);
            for (const Command &command : frame.commands)
            {
                if (command.picture)
                    replace(command);
                else
                    run(command);
            }
            // What raylib expects.
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
            glDisable(GL_SCISSOR_TEST);
            glDisable(GL_DEPTH_TEST);
            glDepthMask(GL_TRUE);
            glDepthFunc(GL_LEQUAL);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glEnable(GL_BLEND);
            glBlendEquation(GL_FUNC_ADD);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glEnable(GL_CULL_FACE);
            glBindVertexArray(0);
            glBindBuffer(GL_ARRAY_BUFFER, 0);
            glBindTexture(GL_TEXTURE_2D, 0);
            glUseProgram(0);
        }

        bool find(uint32_t fbp, GSHiresBackend::Picture &out) const
        {
            const auto found = m_colours.find(fbp);
            if (found == m_colours.end())
                return false;
            out.textureId = found->second.texture;
            out.textureWidth = found->second.width;
            out.textureHeight = found->second.height;
            return true;
        }

        // A target at the original resolution.
        std::vector<uint32_t> read(uint32_t fbp, uint32_t scale)
        {
            const auto found = m_colours.find(fbp);
            if (found == m_colours.end())
                return {};
            const Surface &colour = found->second;
            const int width = colour.width / static_cast<int>(scale), height = static_cast<int>(kTargetLines);
            GLuint texture = 0, framebuffer = 0;
            glGenTextures(1, &texture);
            glBindTexture(GL_TEXTURE_2D, texture);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glGenFramebuffers(1, &framebuffer);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, framebuffer);
            glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, colour.framebuffer);
            glBlitFramebuffer(0, 0, colour.width, colour.height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_LINEAR);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
            std::vector<uint32_t> pixels(static_cast<size_t>(width) * height);
            glPixelStorei(GL_PACK_ALIGNMENT, 4);
            glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glBindTexture(GL_TEXTURE_2D, 0);
            glDeleteFramebuffers(1, &framebuffer);
            glDeleteTextures(1, &texture);
            return pixels;
        }

    private:
        struct Surface
        {
            GLuint texture = 0, framebuffer = 0;
            int width = 0, height = 0;
        };

        GLint uniform(const char *name) const { return glGetUniformLocation(m_program, name); }

        void create()
        {
            const auto compile = [](GLenum type, const char *source)
            {
                const GLuint shader = glCreateShader(type);
                glShaderSource(shader, 1, &source, nullptr);
                glCompileShader(shader);
                GLint ok = 0;
                glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
                if (!ok)
                {
                    char log[2048] = {};
                    glGetShaderInfoLog(shader, sizeof(log) - 1, nullptr, log);
                    std::cerr << "[gs:hires] shader: " << log << std::endl;
                }
                return shader;
            };
            const GLuint vertex = compile(GL_VERTEX_SHADER, kVertexShader), fragment = compile(GL_FRAGMENT_SHADER, kFragmentShader);
            m_program = glCreateProgram();
            glAttachShader(m_program, vertex);
            glAttachShader(m_program, fragment);
            glLinkProgram(m_program);
            glDeleteShader(vertex);
            glDeleteShader(fragment);

            glGenVertexArrays(1, &m_array);
            glGenBuffers(1, &m_buffer);
            glBindVertexArray(m_array);
            glBindBuffer(GL_ARRAY_BUFFER, m_buffer);
            const auto attribute = [](GLuint index, GLint size, GLenum type, GLboolean normalised, size_t offset)
            {
                glEnableVertexAttribArray(index);
                glVertexAttribPointer(index, size, type, normalised, sizeof(Vertex), reinterpret_cast<const void *>(offset));
            };
            attribute(0, 3, GL_FLOAT, GL_FALSE, offsetof(Vertex, x));
            attribute(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, offsetof(Vertex, r));
            attribute(2, 3, GL_FLOAT, GL_FALSE, offsetof(Vertex, s));
            attribute(3, 1, GL_FLOAT, GL_FALSE, offsetof(Vertex, fog));
            attribute(4, 4, GL_FLOAT, GL_FALSE, offsetof(Vertex, minU));
        }

        Surface &surface(std::unordered_map<uint32_t, Surface> &surfaces, uint32_t base, uint32_t fbw, bool depth)
        {
            Surface &s = surfaces[base];
            const int width = static_cast<int>(fbw * 64u * m_scale);
            const int height = static_cast<int>(kTargetLines * 2u * m_scale);
            if (s.width == width && s.height == height)
                return s;
            if (!s.texture)
                glGenTextures(1, &s.texture);
            s.width = width;
            s.height = height;
            glBindTexture(GL_TEXTURE_2D, s.texture);
            if (depth)
                glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, width, height, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
            else
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, depth ? GL_NEAREST : GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, depth ? GL_NEAREST : GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            return s;
        }

        void bindTarget(uint32_t fbp, uint32_t fbw, uint32_t zbp)
        {
            const GLuint depth = surface(m_depths, zbp, fbw, true).texture;
            Surface &colour = surface(m_colours, fbp, fbw, false);
            if (!colour.framebuffer)
                glGenFramebuffers(1, &colour.framebuffer);
            glBindFramebuffer(GL_FRAMEBUFFER, colour.framebuffer);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colour.texture, 0);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth, 0);
            glViewport(0, 0, colour.width, colour.height);
        }

        static void upload(HiresTexture &texture)
        {
            if (texture.id)
            {
                glBindTexture(GL_TEXTURE_2D, texture.id);
                return;
            }
            glGenTextures(1, &texture.id);
            glBindTexture(GL_TEXTURE_2D, texture.id);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(texture.width), static_cast<GLsizei>(texture.height), 0,
                         GL_RGBA, GL_UNSIGNED_BYTE, texture.pixels.data());
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            texture.pixels = {};
        }

        void replace(const Command &command)
        {
            Surface &colour = surface(m_colours, command.state.fbp, command.state.fbw, false);
            if (!colour.framebuffer)
                glGenFramebuffers(1, &colour.framebuffer);
            if (!m_copyFramebuffer)
                glGenFramebuffers(1, &m_copyFramebuffer);
            upload(*command.picture);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, m_copyFramebuffer);
            glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, command.picture->id, 0);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, colour.framebuffer);
            glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colour.texture, 0);
            glDisable(GL_SCISSOR_TEST);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glBlitFramebuffer(0, 0, static_cast<GLint>(command.picture->width), static_cast<GLint>(command.picture->height),
                              0, 0, colour.width, colour.height, GL_COLOR_BUFFER_BIT, GL_LINEAR);
            glEnable(GL_SCISSOR_TEST);
        }

        void run(const Command &command)
        {
            const DrawState &s = command.state;
            bindTarget(s.fbp, s.fbw, s.zbp);
            const GLint sx = static_cast<GLint>(m_scale), sy = static_cast<GLint>(m_scale * 2u);
            glScissor(s.scissor.x0 * sx, s.scissor.y0 * sy, std::max(0, s.scissor.x1 + 1 - s.scissor.x0) * sx,
                      std::max(0, s.scissor.y1 + 1 - s.scissor.y0) * sy);
            glUniform2f(uniform("size"), static_cast<float>(s.fbw * 64u), static_cast<float>(kTargetLines));

            glUniform1i(uniform("textured"), s.texture ? 1 : 0);
            if (s.texture)
            {
                upload(*s.texture);
                glUniform1i(uniform("tex"), 0);
                glUniform1i(uniform("linearFilter"), s.linear);
                glUniform1i(uniform("textureAlpha"), s.tcc != 0u);
                glUniform1i(uniform("tfx"), s.tfx);
                glUniform2i(uniform("texSize"), s.textureWidth, s.textureHeight);
                const auto bits = [&](uint32_t shift, uint64_t mask)
                { return static_cast<GLint>((s.clamp >> shift) & mask); };
                glUniform2i(uniform("wrapMode"), bits(0, 3), bits(2, 3));
                glUniform2i(uniform("regionLow"), bits(4, 0x3FF), bits(24, 0x3FF));
                glUniform2i(uniform("regionHigh"), bits(14, 0x3FF), bits(34, 0x3FF));
            }
            glUniform1i(uniform("fogged"), s.fogged);
            glUniform3f(uniform("fogColour"), static_cast<float>(s.fog & 0xFFu), static_cast<float>((s.fog >> 8u) & 0xFFu), static_cast<float>((s.fog >> 16u) & 0xFFu));
            glUniform1i(uniform("quantiseDepth"), s.quantiseDepth);

            GLint a = 0, b = 0, c = 2, d = 0; // source as it is
            if (s.blend)
            {
                a = static_cast<GLint>(s.alpha & 3u);
                b = static_cast<GLint>((s.alpha >> 2u) & 3u);
                c = static_cast<GLint>((s.alpha >> 4u) & 3u);
                d = static_cast<GLint>((s.alpha >> 6u) & 3u);
                glEnable(GL_BLEND);
                const bool sourceNegative = a != 0 && b == 0 && d != 0;
                const bool destinationNegative = a != 1 && b == 1 && d != 1;
                glBlendEquationSeparate(sourceNegative ? GL_FUNC_REVERSE_SUBTRACT : destinationNegative ? GL_FUNC_SUBTRACT : GL_FUNC_ADD, GL_FUNC_ADD);
                glBlendFuncSeparate(GL_ONE, GL_SRC1_COLOR, GL_ONE, GL_ZERO);
            }
            else
            {
                glDisable(GL_BLEND);
            }
            glUniform4i(uniform("blend"), a, b, c, d);
            glUniform1f(uniform("fixedAlpha"), s.blend ? static_cast<float>((s.alpha >> 32u) & 0xFFu) / 128.0f : 0.0f);

            const uint32_t depthTest = static_cast<uint32_t>((s.test >> 17u) & 3u);
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(depthTest == 1u ? GL_ALWAYS : depthTest == 2u ? GL_GEQUAL : GL_GREATER);

            const bool alphaTest = (s.test & 1u) != 0u;
            const uint32_t atst = static_cast<uint32_t>((s.test >> 1u) & 7u);
            const uint32_t onFail = static_cast<uint32_t>((s.test >> 12u) & 3u);
            glUniform1i(uniform("atst"), static_cast<GLint>(atst));
            glUniform1i(uniform("aref"), static_cast<GLint>((s.test >> 4u) & 0xFFu));
            glUniform1i(uniform("alphaTest"), alphaTest && atst != 1u);
            const GLint wantPass = uniform("wantPass");
            const auto pass = [&](bool wanted, bool colour, bool depth, uint32_t first, uint32_t count)
            {
                glUniform1i(wantPass, wanted);
                glColorMask(colour && s.maskR, colour && s.maskG, colour && s.maskB, colour);
                glDepthMask(depth && s.depthWrite);
                glDrawArrays(GL_TRIANGLES, static_cast<GLint>(first), static_cast<GLsizei>(count));
            };
            const bool drawPassing = !alphaTest || atst != 0u;
            // Pixels that fail may still write some of it. Not worth it for those too transparent to see.
            const bool invisible = s.blend && (s.alpha & 0xFFu) == 0x44u && (atst == 5u || atst == 6u) && ((s.test >> 4u) & 0xFFu) <= 1u && onFail != 2u;
            const bool drawFailing = alphaTest && atst != 1u && onFail != 0u && !invisible;
            if (drawPassing && drawFailing)
            {
                // Both kinds of pixels have to appear in the order of the triangles: glass, then what is behind it.
                for (uint32_t i = command.first; i < command.first + command.count; i += 3u)
                {
                    pass(true, true, true, i, 3u);
                    pass(false, onFail != 2u, onFail == 2u, i, 3u);
                }
            }
            else if (drawPassing)
                pass(true, true, true, command.first, command.count);
            else if (drawFailing)
                pass(false, onFail != 2u, onFail == 2u, command.first, command.count);
        }

        GLuint m_program = 0, m_array = 0, m_buffer = 0, m_copyFramebuffer = 0;
        uint32_t m_scale = 1;
        std::unordered_map<uint32_t, Surface> m_colours, m_depths; // by FBP and ZBP
    };
}

bool GSHiresBackend::DrawPending(uint32_t scale, Picture &out)
{
    static Renderer s_renderer;
    static bool s_show = false;
    static Picture s_picture;

    std::deque<std::unique_ptr<HiresFrame>> frames;
    std::vector<unsigned int> dead;
    {
        std::lock_guard<std::mutex> lock(s_queueMutex);
        frames.swap(s_queue);
        dead.swap(s_deadTextures);
    }
    if (!dead.empty())
        glDeleteTextures(static_cast<GLsizei>(dead.size()), dead.data());
    for (const auto &frame : frames)
    {
        s_renderer.draw(*frame, scale);
        if (frame->partial)
        {
            frame->readBack.set_value(s_renderer.read(frame->fbp, scale));
            continue;
        }
        s_show = frame->show && s_renderer.find(frame->fbp, s_picture);
        if (s_show)
        {
            s_picture.x = static_cast<float>(frame->x * scale);
            s_picture.y = static_cast<float>(frame->y * scale * 2u);
            s_picture.width = static_cast<float>(frame->width * scale);
            s_picture.height = static_cast<float>(frame->height * scale * 2u);
        }
    }
    out = s_picture;
    return s_show;
}
#endif
