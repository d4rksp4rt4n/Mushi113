#pragma once

#include "runtime/gs/gs_banded_backend.h"
#include "runtime/gs/gs_cpu_backend.h"

#include <bitset>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

struct HiresFrame;
struct HiresTexture;

// Draws on the graphics card at a higher resolution. This records the triangles and decoded textures of each frame and
// the window thread replays them with OpenGL. The wrapped CPU backend does everything else: transfers, palettes, small
// scratch targets, and drawing that cannot be mirrored, which is then copied over at the original resolution. When a
// game reads a picture that only the graphics card has, it is copied back and the CPU draws along for a while.
class GSHiresBackend final : public GSRasterBackend
{
public:
    explicit GSHiresBackend(std::unique_ptr<GSRasterBackend> inner);
    ~GSHiresBackend() override;

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override;
    void Submit(const GSPrimitiveBatch &batch) override;
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override;
    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override;
    void Flush() override { m_inner->Flush(); }
    void TextureFlush() override { m_inner->TextureFlush(); }
    void Sync(GSSyncReason reason) override { m_inner->Sync(reason); }
    PresentationFrame Present(const GSPresentationRequest &request) override;
    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override { return m_inner->ConsumeLocalToHostBytes(dst, maxBytes); }
    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override { return m_inner->ReadVram(psm, base, bw, x, y); }
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override { m_inner->SnapshotVram(out); }
    GSTransferSnapshot GetTransferSnapshot() const override { return m_inner->GetTransferSnapshot(); }

    // PS2X_GS_SCALE: how many times the original width the graphics card draws (default 3), 0 to not use this at all.
    static uint32_t Scale();

    // PS2X_WIDESCREEN=1: show a 16:9 picture. Needs the graphics card (Scale() above 0).
    static bool Widescreen();

    struct Picture
    {
        uint32_t textureId = 0;
        int textureWidth = 0, textureHeight = 0;                     // whole texture, in its own pixels
        float x = 0.0f, y = 0.0f, width = 0.0f, height = 0.0f;       // shown part, in its own pixels
    };
    // Window thread, with its OpenGL context current: draws what was recorded, at scale times the original width and
    // twice that in height. False if the newest picture has to come from GS memory instead.
    static bool DrawPending(uint32_t scale, Picture &out);

private:
    using PageSet = std::bitset<512>;
    struct Target
    {
        GSFrameReg frame{};
        PageSet pages;
        uint32_t lines = 0, linesBefore = 0; // drawn to in this and in the previous picture
        bool stale = true;                   // GS memory has changes the mirror does not
        bool ahead = false;                  // the mirror has drawing GS memory does not
    };
    struct TextureEntry
    {
        uint64_t checked = 0; // value of m_change when the content was last compared
        std::shared_ptr<HiresTexture> texture;
    };
    struct ContentEntry
    {
        std::shared_ptr<HiresTexture> texture;
        uint64_t lastFrame = 0;
    };

    void forget();
    void written(const PageSet &pages, bool colour);
    void refresh(Target &target);
    void fetch(Target &target);
    void fetchOverlapping(const PageSet &pages);
    static PageSet targetPages(const Target &target);
    PageSet transferPages(bool source) const;
    void flushPending(const PageSet &pages);
    std::shared_ptr<HiresTexture> texture(const GSDrawState &state);
    bool record(const GSPrimitiveBatch &batch); // false if the CPU has to draw it
    void queueFrame();

    std::mutex m_mutex; // the game clears the picture from its own thread
    std::unique_ptr<GSRasterBackend> m_inner;
    GSCpuBackend m_decoder; // follows the palette loads and reads textures; never draws
    const uint8_t *m_vram = nullptr;
    std::unique_ptr<HiresFrame> m_frame;
    std::unordered_map<uint32_t, Target> m_targets; // by FBP
    std::unordered_map<uint64_t, TextureEntry> m_textures; // by registers
    std::unordered_map<uint64_t, ContentEntry> m_contents; // by registers, palette and source bytes
    PageSet m_pending;                                     // drawn to since the inner backend was last flushed
    std::array<uint64_t, 512> m_pageChange{};
    uint64_t m_change = 1;
    uint64_t m_frameIndex = 0;
    uint64_t m_cpuDrawsUntil = 0; // frame index
    uint64_t m_paletteId = 0;
    GSTransferCommand m_transfer{};
    GSContext m_lastTarget{}; // frame, zbuf and scissor of the previous primitive, already in m_pending if valid
    bool m_lastTargetValid = false;
    bool m_sceneDrawn = false; // something 3D since the last Present()
};
