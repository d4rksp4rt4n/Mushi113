#ifndef PS2_VU1_H
#define PS2_VU1_H

#include <array>
#include <cstring>
#include <smmintrin.h>
#include <cstdint>

class GS;
class PS2Memory;
struct VU1CompiledImage;

struct VU1State
{
    float vf[32][4];
    int32_t vi[16];
    float acc[4];
    float q;
    float p;
    float i;
    uint32_t r;
    uint32_t pc;
    uint32_t mac;
    uint32_t clip;
    uint32_t status;
    uint64_t cycles;
    bool ebit;
    bool haltAfterDelaySlot;
    bool dBitEnabled;
    bool tBitEnabled;
    bool stoppedByD;
    bool stoppedByT;
    uint32_t top;  // VIF TOP visible to XTOP
    uint32_t itop; // VIF ITOP visible to XITOP

    bool branchPending;
    uint32_t branchTarget;
    uint32_t branchDelay;
};

class VU1Interpreter
{
public:
    enum class Unit : uint8_t
    {
        VU0,
        VU1
    };

    explicit VU1Interpreter(Unit unit = Unit::VU1);

    void reset();

    void execute(uint8_t *vuCode, uint32_t codeSize,
                 uint8_t *vuData, uint32_t dataSize,
                 GS &gs, PS2Memory *memory = nullptr,
                 uint32_t startPC = 0, uint32_t top = 0, uint32_t itop = 0,
                 uint32_t maxCycles = 65536);

    void resume(uint8_t *vuCode, uint32_t codeSize,
                uint8_t *vuData, uint32_t dataSize,
                GS &gs, PS2Memory *memory = nullptr,
                uint32_t top = 0, uint32_t itop = 0, uint32_t maxCycles = 65536);

    // Testing: skip the vector FMAC path so results can be compared with the exact one.
    void setExactFmacOnly(bool enabled) { m_exactFmacOnly = enabled; }
    VU1State &state() { return m_state; }
    const VU1State &state() const { return m_state; }

private:
    friend struct VU1CompiledPrograms; // generated, see ps2_vu1_compiled.h

    enum Pipeline : uint8_t
    {
        PipelineNone = 0,
        PipelineFmac,
        PipelineLsu,
        PipelineFdiv,
        PipelineEfu,
        PipelineIalu,
        PipelineBranch,
        PipelineXgkick
    };

    struct VfAccess
    {
        uint8_t reg = 0;
        uint8_t lanes = 0;
    };

    struct InstructionUsage
    {
        std::array<VfAccess, 2> vfRead{};
        VfAccess vfWrite{};
        uint8_t vfReadCount = 0;
        uint16_t viRead = 0;
        uint16_t viWrite = 0;
        uint8_t accRead = 0;
        uint8_t accWrite = 0;
        uint8_t latency = 0;
        uint8_t vfLatency = 0;
        uint8_t viLatency = 0;
        Pipeline pipeline = PipelineNone;
        bool waitQ = false;
        bool waitP = false;
        bool readsClip = false;
        bool writesClip = false;
        bool delaysNextBranchRead = false;
        bool reserved = false;
    };

    using InstructionHandler = void (*)(VU1Interpreter &, uint32_t);

    // Ordered so that everything the issue loop reads for an ordinary pair is in the first cache line.
    struct alignas(64) DecodedInstructionPair
    {
        uint32_t lower = 0;
        uint32_t upper = 0;
        InstructionHandler upperHandler = nullptr; // null for NOP
        InstructionHandler lowerHandler = nullptr; // null when there is nothing to execute

        // Derived at decode time so the issue loop does not have to walk the usages. Unused slots name register 0
        // with no lanes, which never stalls: a fixed number of slots avoids hard to predict branches.
        std::array<VfAccess, 4> interlockVf{};
        std::array<VfAccess, 2> markVf{}; // lower, upper
        std::array<uint8_t, 2> markVfLatency{};
        std::array<uint8_t, 2> interlockVi{};
        uint8_t markVi = 0;
        uint8_t markViLatency = 0;
        uint8_t branchBackupVi = 0; // VI whose old value a branch in the next pair still sees

        bool iBit = false;
        bool eBit = false;
        bool mBit = false;
        bool dBit = false;
        bool tBit = false;
        uint8_t upperVfShadowReg = 0;
        uint8_t suppressedLowerVf = 0;
        bool hasLower = false;
        bool readsFlags = false;     // FSxx / FMxx / FCxx: queued flag results must be retired first
        bool usesSlowUnit = false;   // FDIV / EFU / XGKICK / WAITQ / WAITP
        bool hasControlBits = false; // E, D or T
        bool reserved = false;
        InstructionUsage lowerUsage{};
        InstructionUsage upperUsage{};
    };

    enum FlagWrite : uint32_t
    {
        FlagWriteMac = 1u,
        FlagWriteStatus = 2u, // current status bits, accumulated into the sticky ones
        FlagWriteSticky = 4u, // FSSET
        FlagWriteClip = 8u
    };

    struct FlagPipelineEntry
    {
        uint64_t issueCycle;
        uint32_t writes; // FlagWrite bits
        uint32_t mac;
        uint32_t status;
        uint32_t extraSticky;
        uint32_t clip;
    };

    struct ScalarPipelineEntry
    {
        uint64_t readyCycle = 0;
        float value = 0.0f;
        uint32_t statusDi = 0;
        bool valid = false;
    };

    struct XgkickPipeline
    {
        static constexpr uint32_t kBufferSize = 0x10000u;
        uint32_t sourceAddress = 0;
        uint32_t totalBytes = 0;
        uint32_t copiedBytes = 0;
        uint32_t currentTagEnd = 0;
        uint32_t cycleCredit = 0;
        uint64_t syncedCycle = 0; // PATH1 progress is accounted up to this cycle
        bool active = false;
        bool currentTagEop = false;
    };

    static constexpr uint32_t kFmacLatency = 4u;
    static constexpr uint32_t kMaxFlagEntries = 16u; // at most 2 per cycle for 4 cycles in flight; the rest are retired lazily
    static constexpr uint32_t kMaxDecodedPairs = 0x4000u / 8u;

    Unit m_unit;
    VU1State m_state;
    std::array<DecodedInstructionPair, kMaxDecodedPairs> m_decodedCodeCache{};
    const uint8_t *m_cachedVuCode = nullptr;
    const PS2Memory *m_cachedMemory = nullptr;
    uint32_t m_cachedCodeSize = 0;
    uint64_t m_cachedCodeGeneration = 0;
    bool m_decodedCodeCacheValid = false;
    const VU1CompiledImage *m_compiled = nullptr; // set while micro memory holds its code

    std::array<FlagPipelineEntry, kMaxFlagEntries> m_flagPipeline{}; // ring, oldest at m_flagHead
    bool m_exactFmacOnly = false;
    uint32_t m_flagHead = 0;
    uint32_t m_flagCount = 0;
    ScalarPipelineEntry m_fdiv{};
    std::array<ScalarPipelineEntry, 2> m_efu{};
    XgkickPipeline m_xgkick{};
    // Kept outside XgkickPipeline so resetting the pipeline (every XGKICK/MSCAL) does not clear 64 KB;
    // only bytes [0, copiedBytes) are read, and they are written first.
    std::array<uint8_t, XgkickPipeline::kBufferSize> m_xgkickPacket{};
    // Interlock scoreboard, in cycles relative to m_readyBase. ACC forwards to the next pair and never stalls.
    alignas(16) std::array<std::array<uint32_t, 4>, 32> m_vfReady{};
    std::array<uint32_t, 16> m_viReady{};
    uint64_t m_readyBase = 0;

    uint64_t m_cycle = 0;
    uint64_t m_efuResourceReady = 0;
    uint64_t m_nextScalarCycle = UINT64_MAX; // earliest readyCycle of a pending Q or P
    uint32_t m_workingClip = 0;
    uint32_t m_currentUpperInstruction = 0;
    int32_t m_viBranchBackupValue = 0;
    uint8_t m_viBranchBackupReg = 0;
    bool m_viBranchBackupValid = false;
    uint8_t *m_activeVuData = nullptr;
    uint32_t m_activeVuDataSize = 0;
    GS *m_activeGs = nullptr;
    PS2Memory *m_activeMemory = nullptr;
    bool m_stopRequested = false;
    bool m_pendingHaltD = false;
    bool m_pendingHaltT = false;

    void run(uint8_t *vuCode, uint32_t codeSize,
             uint8_t *vuData, uint32_t dataSize,
             GS &gs, PS2Memory *memory, uint32_t maxCycles);

    InstructionUsage decodeUpperUsage(uint32_t upper) const;
    InstructionUsage decodeLowerUsage(uint32_t lower) const;
    static void addVfRead(InstructionUsage &usage, uint8_t reg, uint8_t lanes);
    static void addVfWrite(InstructionUsage &usage, uint8_t reg, uint8_t lanes);
    static uint8_t vfReadLanes(const InstructionUsage &usage, uint8_t reg);
    DecodedInstructionPair decodeInstructionPair(const uint8_t *vuCode, uint32_t pc) const;
    DecodedInstructionPair m_uncachedPair{}; // backing store for pairs decoded outside the cache
    void rebuildDecodedCodeCache(const uint8_t *vuCode, uint32_t codeSize, const PS2Memory *memory, uint64_t generation);

    void execUpper(uint32_t instr);
    void execLower(uint32_t instr, uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory, uint32_t upperInstr);

    void applyDest(float *dst, const float *result, uint8_t dest);
    void applyDestAcc(const float *result, uint8_t dest);
    void applyFmacDest(float *dst, float *result, uint8_t dest);
    void applyFmacDestAcc(float *result, uint8_t dest);
    void normalizeFmacResult(float *result, uint8_t dest, uint8_t laneFlags[4]);
    bool calculateFmacExactResult(uint32_t component, long double &result) const;
    uint8_t normalizeFmacExactResult(float &value, long double exactResult) const;
    uint32_t calculateFmacProductSticky(uint8_t dest) const;
    void updateFmacFlags(const uint8_t laneFlags[4], uint8_t dest, uint32_t extraSticky);
    // Every flag result has the same latency, so entries complete in issue order: a ring is enough.
    // The caller fills in the fields its FlagWrite bits name.
    FlagPipelineEntry *pushFlagEntry(uint32_t writes)
    {
        if (m_flagCount == kMaxFlagEntries)
        {
            retireFlags();
            if (m_flagCount == kMaxFlagEntries)
                return nullptr;
        }
        FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + m_flagCount++) % kMaxFlagEntries];
        entry.issueCycle = m_cycle;
        entry.writes = writes;
        return &entry;
    }
    static InstructionHandler selectUpperHandler(uint32_t instr);
    static InstructionHandler selectLowerHandler(uint32_t instr);
    static void lowerGeneric(VU1Interpreter &vu, uint32_t instr);
    template <int Op>
    static void lowerSimple(VU1Interpreter &vu, uint32_t instr);
    void branchTo(uint32_t instr);
    static void upperGeneric(VU1Interpreter &vu, uint32_t instr);
    template <bool IsMax, int Source>
    static void upperMinMax(VU1Interpreter &vu, uint32_t instr);
    template <int FractionBits, bool ToFloat>
    static void upperConvert(VU1Interpreter &vu, uint32_t instr);
    template <int Kind, int Source, bool ToAcc>
    static void upperFmac(VU1Interpreter &vu, uint32_t instr);
    void queueFsset(uint16_t immediate);
    void queueClip(uint32_t clip);
    void queueFcset(uint32_t clip);
    void queueQ(float value, uint32_t latency, uint32_t statusDi);
    void queueP(float value, uint32_t latency);
    void storeQuad(uint32_t address, const uint32_t words[4], uint8_t laneMask);
    void startXgkick(uint32_t qwordAddress);

    void resetScheduler();
    void retireFlags();                      // apply queued flag results that are due
    void commitScalars();                    // make due Q and P results visible
    void advanceXgkick(uint64_t targetCycle); // let PATH1 catch up to targetCycle
    void flushPipelines();
    void finishXgkick();
    uint64_t calculatePairReadyCycle(const DecodedInstructionPair &decoded) const;
    void markPairWrites(const DecodedInstructionPair &decoded);
    const DecodedInstructionPair *decodedCacheFor(const uint8_t *vuCode, uint32_t codeSize, PS2Memory *memory);

    // Hot (every FMAC operand): defined inline. Denormals read as signed zero, exponent 255 as +-max.
    float normalizeOperand(float value) const
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        const uint32_t exponent = bits & 0x7F800000u;
        if (exponent == 0u)
            bits &= 0x80000000u;
        else if (exponent == 0x7F800000u)
            bits = (bits & 0x80000000u) | 0x7F7FFFFFu;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    float normalizeResult(float value, uint32_t &laneFlags) const;
    uint32_t microAddressMask() const;
    int32_t readBranchVi(uint8_t reg) const;
    void reportReservedInstruction(bool upper, uint32_t instruction);
    float broadcast(const float *vf, uint8_t bc);
};

#endif
