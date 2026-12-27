// vu1gen <program or 16 KB micro memory dump> <out.cpp> <entry pc, hex>...
// Takes the microprograms from the VIF packets in the game's program (ELF), or from a dump of VU1 micro memory.
// Translates VU1 microprograms to C++. All timing apart from XGKICK stalls depends only on the path taken, so
// every block is generated once per set of latencies still running when it is entered, and the interlocks are
// resolved here. Whatever this does not handle leaves to the interpreter with the scoreboard filled in.
// Links against the runtime, whose decoder it uses.
#include <array>
#include <bit>
#include <cstring>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "../src/lib/vu/ps2_vu1_ops.inl"

// Under the name of the generated code, which the interpreter lets in.
struct VU1CompiledPrograms
{
    using Pair = VU1Interpreter::DecodedInstructionPair;
    static constexpr uint32_t kCodeSize = 0x4000u;
    static inline std::vector<uint8_t> g_code;
    static inline std::vector<Pair> g_pairs;
    static inline std::set<uint32_t> g_targets; // of branches: blocks end there so that paths can join

    static std::string format(const char *text, auto... args)
    {
        char buffer[512];
        std::snprintf(buffer, sizeof(buffer), text, args...);
        return buffer;
    }

    // What the timing of a block depends on, relative to its first cycle.
    struct State
    {
        uint32_t pc = 0;
        std::array<std::array<uint8_t, 4>, 32> vf{}; // cycles until ready
        std::array<uint8_t, 16> vi{};
        uint8_t fdiv = 0;                // cycles until Q arrives, 0: nothing on its way
        uint8_t backup = 0;              // the VI whose old value a branch in the first pair sees
        std::array<int32_t, 16> link{};  // return addresses in VI registers, -1: unknown
        auto operator<=>(const State &) const = default;
    };

    static uint32_t opHi(const Pair &p) { return p.hasLower ? p.lower >> 25 : 0xFFu; }
    static bool isConditional(const Pair &p) { return p.hasLower && opHi(p) >= 0x28u && opHi(p) <= 0x2Fu; }
    static bool isBranch(const Pair &p) { return p.hasLower && opHi(p) >= 0x20u && opHi(p) <= 0x2Fu; }
    static uint32_t specialOp(const Pair &p)
    {
        return p.hasLower && opHi(p) == 0x40u && (p.lower & 0x3Fu) >= 0x3Cu ? (p.lower & 3u) | ((p.lower >> 4) & 0x7Cu) : 0u;
    }
    static bool isXgkick(const Pair &p) { return specialOp(p) == 0x6Cu; }
    static uint32_t branchTarget(uint32_t pc, const Pair &p) { return (pc + 8u + IMM11(p.lower) * 8) & (kCodeSize - 1u); }

    static bool supported(const Pair &p)
    {
        return !p.reserved && p.lowerUsage.pipeline != VU1Interpreter::PipelineEfu && !p.lowerUsage.waitP &&
               opHi(p) != 0x25u; // JALR
    }

    static std::string upperCall(uint32_t instr)
    {
        const uint32_t op = instr & 0x3Fu;
        const bool toAcc = op >= 0x3Cu;
        const uint32_t index = toAcc ? ((instr & 3u) | ((instr >> 4) & 0x7Cu)) : op;
        std::string name = "execUpper(";
        const char *args = "";
        if (toAcc && index >= 0x10u && index <= 0x17u)
        {
            constexpr int bits[4] = {0, 4, 12, 15};
            name = format("upperConvert<%d, %s>(", bits[index & 3u], index < 0x14u ? "true" : "false");
            args = "vu, ";
        }
        else if (!toAcc && ((index >= 0x10u && index <= 0x17u) || index == 0x1Du || index == 0x1Fu || index == 0x2Bu || index == 0x2Fu))
        {
            const bool isMax = index <= 0x13u || index == 0x1Du || index == 0x2Bu;
            name = format("upperMinMax<%s, %d>(", isMax ? "true" : "false", index <= 0x17u ? 0 : index < 0x20u ? 3 : 1);
            args = "vu, ";
        }
        else if (index < kFmacTable.size() && kFmacTable[index].kind != FmacKind::None && DEST(instr) != 0u)
        {
            name = format("upperFmac<%d, %d, %s>(", static_cast<int>(kFmacTable[index].kind), static_cast<int>(kFmacTable[index].source), toAcc ? "true" : "false");
            args = "vu, ";
        }
        return "vu." + name + args + format("0x%08xu);", instr);
    }

    // Empty for instructions with no effect of their own.
    static std::string lowerCall(const Pair &p)
    {
        if (!p.lowerHandler)
            return "";
        const char *name = nullptr;
        switch (opHi(p))
        {
        case 0x00: name = "Lq"; break;
        case 0x01: name = "Sq"; break;
        case 0x05: name = "Isw"; break;
        case 0x08: name = "Iaddiu"; break;
        case 0x09: name = "Isubiu"; break;
        case 0x16: name = "Fsand"; break;
        case 0x15: return format("vu.queueFsset(0x%xu);", ((p.lower >> 10) & 0x800u) | (p.lower & 0x7FFu));
        case 0x11: return format("vu.queueFcset(0x%xu);", p.lower & 0xFFFFFFu);
        case 0x40:
            switch (p.lower & 0x3Fu)
            {
            case 0x30: name = "Iadd"; break;
            case 0x32: name = "Iaddi"; break;
            case 0x34: name = "Iand"; break;
            case 0x35: name = "Ior"; break;
            default: break;
            }
            switch (specialOp(p))
            {
            case 0x30: name = "Move"; break;
            case 0x34: name = "Lqi"; break;
            case 0x35: name = "Sqi"; break;
            case 0x3C: name = "Mtir"; break;
            case 0x3D: name = "Mfir"; break;
            case 0x68: return VIT(p.lower) == 0u ? "" : format("vi[%u] = static_cast<int32_t>(vu.m_state.top & 0x3FFu);", VIT(p.lower));
            default: break;
            }
            break;
        default: break;
        }
        return name ? format("vu.lowerSimple<%s>(vu, 0x%08xu);", name, p.lower) : format("vu.lowerGeneric(vu, 0x%08xu);", p.lower);
    }

    // Whether the pair looks at the cycle counter.
    static bool needsCycle(const Pair &p)
    {
        const std::string upper = p.upperHandler ? upperCall(p.upper) : "";
        const std::string lower = lowerCall(p);
        const bool plainUpper = upper.empty() || upper.find("upperConvert") != std::string::npos || upper.find("upperMinMax") != std::string::npos;
        bool plainLower = lower.empty() || lower.find("vi[") == 0 || isBranch(p);
        for (const char *name : {"<Lq>", "<Lqi>", "<Iaddiu>", "<Isubiu>", "<Iadd>", "<Iaddi>", "<Iand>", "<Ior>", "<Move>", "<Mtir>", "<Mfir>"})
            plainLower = plainLower || lower.find(name) != std::string::npos;
        return !plainUpper || !plainLower || p.readsFlags;
    }

    struct Program
    {
        std::map<State, int> ids;
        std::deque<State> todo;
        std::string body;
        uint32_t cycles = 0, pairs = 0;
        int leaves = 0;

        // During the generation of one block, in cycles since its start.
        std::array<std::array<uint32_t, 4>, 32> vf{};
        std::array<uint32_t, 16> vi{};
        uint32_t now = 0, fdiv = 0;
        uint8_t backup = 0;
        std::array<int32_t, 16> link{};

        void line(const std::string &text) { body += "        " + text + "\n"; }

        int id(const State &state)
        {
            const auto [it, added] = ids.try_emplace(state, static_cast<int>(ids.size()));
            if (added)
                todo.push_back(state);
            return it->second;
        }

        std::string scoreboard() const
        {
            std::string text;
            for (uint32_t reg = 1; reg < 32u; ++reg)
                for (uint32_t lane = 0; lane < 4u; ++lane)
                    if (vf[reg][lane] > now)
                        text += format("vu.m_vfReady[%u][%u] = at + %u; ", reg, lane, vf[reg][lane]);
            for (uint32_t reg = 1; reg < 16u; ++reg)
                if (vi[reg] > now)
                    text += format("vu.m_viReady[%u] = at + %u; ", reg, vi[reg]);
            return text.empty() ? text : "{ const uint32_t at = static_cast<uint32_t>(c - vu.m_readyBase); " + text + "} ";
        }

        std::string leave(uint32_t pc)
        {
            ++leaves;
            std::string text = "{ " + scoreboard() + format("vu.m_cycle = c + %u; vu.m_state.pc = 0x%x; ", now, pc);
            if (backup != 0u)
                text += format("vu.m_viBranchBackupReg = %u; vu.m_viBranchBackupValue = bk; vu.m_viBranchBackupValid = true; ", backup);
            return text + "return false; }";
        }

        std::string go(uint32_t pc, int from)
        {
            State next;
            next.pc = pc;
            for (uint32_t reg = 1; reg < 32u; ++reg)
                for (uint32_t lane = 0; lane < 4u; ++lane)
                    next.vf[reg][lane] = static_cast<uint8_t>(vf[reg][lane] > now ? vf[reg][lane] - now : 0u);
            for (uint32_t reg = 1; reg < 16u; ++reg)
                next.vi[reg] = static_cast<uint8_t>(vi[reg] > now ? vi[reg] - now : 0u);
            next.fdiv = static_cast<uint8_t>(fdiv == 0u ? 0u : fdiv > now ? fdiv - now : 1u);
            const Pair &p = g_pairs[pc / 8u];
            next.backup = isConditional(p) && (VIS(p.lower) == backup || VIT(p.lower) == backup) ? backup : uint8_t{0};
            next.link = link;
            const int target = id(next);
            // Every loop passes through a jump to an earlier block.
            const std::string check = target <= from ? "if (c + kLongestPath > budgetEnd || vu.m_stopRequested) goto x" + std::to_string(target) + "; " : "";
            if (target <= from)
                m_loopHeads.insert(target);
            return format("{ c += %u; ", now) + check + "goto b" + std::to_string(target) + "; }";
        }
        std::set<int> m_loopHeads;

        // Generates pc's instructions up to the next branch or label. False: the program or the block ended.
        void issue(uint32_t pc, bool allowKick)
        {
            const Pair &p = g_pairs[pc / 8u];
            uint32_t ready = now;
            for (const auto &access : p.interlockVf)
                for (uint32_t lane = 0; lane < 4u; ++lane)
                    if (access.reg != 0u && (access.lanes & (8u >> lane)) != 0u)
                        ready = std::max(ready, vf[access.reg][lane]);
            ready = std::max({ready, vi[p.interlockVi[0]], vi[p.interlockVi[1]]});
            if ((p.lowerUsage.pipeline == VU1Interpreter::PipelineFdiv || p.lowerUsage.waitQ) && fdiv != 0u)
                ready = std::max(ready, fdiv);
            now = ready;

            const bool commits = fdiv != 0u && now >= fdiv;
            if (commits || needsCycle(p))
                line(format("vu.m_cycle = c + %u; // %x", now, pc));
            if (commits)
            {
                line("vu.commitScalars();");
                fdiv = 0;
            }
            if (isXgkick(p))
            {
                if (!allowKick)
                {
                    std::fprintf(stderr, "XGKICK in a delay slot at %x\n", pc);
                    std::exit(1);
                }
                line("if (vu.m_xgkick.active) { vu.advanceXgkick(vu.m_cycle); if (vu.m_xgkick.active) " + leave(pc) + " }");
            }
            if (p.readsFlags)
                line("vu.retireFlags();");
            if (p.branchBackupVi != 0u)
                line(format("bk = vi[%u];", p.branchBackupVi));

            const std::string upper = p.upperHandler ? upperCall(p.upper) : "";
            const std::string lower = lowerCall(p);
            if (p.iBit)
            {
                line(upper);
                VU1Interpreter vu;
                float value;
                std::memcpy(&value, &p.lower, sizeof(value));
                line(format("vu.m_state.i = std::bit_cast<float>(0x%08xu);", std::bit_cast<uint32_t>(vu.normalizeOperand(value))));
            }
            else
            {
                const bool shadow = p.upperVfShadowReg != 0u && !lower.empty() && !isBranch(p);
                if (shadow)
                    line(format("{ float *const shadowed = vu.m_state.vf[%u]; const __m128 before = _mm_loadu_ps(shadowed);", p.upperVfShadowReg));
                if (!upper.empty())
                    line(upper);
                if (shadow)
                    line("const __m128 after = _mm_loadu_ps(shadowed); _mm_storeu_ps(shadowed, before);");
                if (!lower.empty() && !isBranch(p))
                    line(lower);
                if (shadow)
                    line("_mm_storeu_ps(shadowed, after); }");
            }
            const bool touchesZero = (!upper.empty() && FD(p.upper) == 0u) || (upper.find("upperConvert") != std::string::npos && FT(p.upper) == 0u) ||
                                     (!lower.empty() && !isBranch(p) && FT(p.lower) == 0u);
            if (touchesZero)
                line("_mm_storeu_ps(vu.m_state.vf[0], _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f));");

            for (uint32_t index = 0; index < 2u; ++index)
                for (uint32_t lane = 0; lane < 4u; ++lane)
                    if (p.markVf[index].reg != 0u && (p.markVf[index].lanes & (8u >> lane)) != 0u)
                        vf[p.markVf[index].reg][lane] = now + p.markVfLatency[index];
            if (p.markVi != 0u)
                vi[p.markVi] = now + p.markViLatency;
            for (uint32_t reg = 1; reg < 16u; ++reg)
                if ((p.lowerUsage.viWrite >> reg) & 1u)
                    link[reg] = -1;
            if (p.lowerUsage.pipeline == VU1Interpreter::PipelineFdiv)
            {
                if (const uint32_t op = specialOp(p); op == 0x38u || op == 0x39u || op == 0x3Au)
                    fdiv = now + (op == 0x3Au ? 13u : 7u);
            }
            backup = p.branchBackupVi;
            ++now;
            ++pairs;
        }

        void end(uint32_t pc)
        {
            line(scoreboard() + format("vu.m_cycle = c + %u; vu.m_state.pc = 0x%x; return true;", now, pc & (kCodeSize - 1u)));
        }

        // The value a conditional branch compares.
        std::string branchVi(uint8_t reg) const
        {
            if (reg == 0u)
                return "0";
            return reg == backup ? "static_cast<int16_t>(bk)" : format("static_cast<int16_t>(vi[%u])", reg);
        }

        void block(const State &state, int number)
        {
            now = 0;
            for (uint32_t reg = 0; reg < 32u; ++reg)
                for (uint32_t lane = 0; lane < 4u; ++lane)
                    vf[reg][lane] = state.vf[reg][lane];
            for (uint32_t reg = 0; reg < 16u; ++reg)
                vi[reg] = state.vi[reg];
            fdiv = state.fdiv;
            backup = state.backup;
            link = state.link;
            body += format("    b%d: // %x\n", number, state.pc);
            for (uint32_t pc = state.pc;; pc += 8u)
            {
                const Pair &p = g_pairs[pc / 8u];
                const bool last = pc + 16u >= kCodeSize;
                if (pc != state.pc && g_targets.count(pc))
                {
                    line(go(pc, number));
                    break;
                }
                const Pair &slot = g_pairs[(pc + 8u) / 8u % g_pairs.size()];
                if (last || !supported(p) || ((p.eBit || isBranch(p)) && (!supported(slot) || slot.eBit || isBranch(slot) || isXgkick(slot))) ||
                    (p.eBit && isBranch(p)) || (opHi(p) == 0x24u && link[VIS(p.lower)] < 0))
                {
                    line(leave(pc));
                    break;
                }
                if (p.eBit)
                {
                    issue(pc, true);
                    issue(pc + 8u, false);
                    end(pc + 16u);
                    break;
                }
                if (!isBranch(p))
                {
                    issue(pc, true);
                    continue;
                }

                // Branches read their registers when they issue; the delay slot runs either way.
                const uint8_t s = VIS(p.lower), t = VIT(p.lower);
                std::string condition;
                const char *const zeroTests[4] = {" < 0", " > 0", " <= 0", " >= 0"};
                if (opHi(p) == 0x28u || opHi(p) == 0x29u)
                    condition = branchVi(s) + (opHi(p) == 0x28u ? " == " : " != ") + branchVi(t);
                else if (opHi(p) >= 0x2Cu)
                    condition = branchVi(s) + zeroTests[opHi(p) - 0x2Cu];
                uint32_t target = branchTarget(pc, p);
                if (opHi(p) == 0x24u)
                    target = static_cast<uint32_t>(link[s]) * 8u & (kCodeSize - 1u);
                const int32_t returnTo = static_cast<int32_t>((pc + 16u) / 8u);
                line("{");
                issue(pc, true);
                if (!condition.empty())
                    line("const bool taken = " + condition + ";");
                if (opHi(p) == 0x21u && t != 0u)
                {
                    line(format("vi[%u] = %d;", t, returnTo));
                    link[t] = returnTo;
                }
                if (opHi(p) == 0x24u)
                    link[s] = -1; // used up; remembering it would only multiply the paths
                issue(pc + 8u, false);
                line((condition.empty() ? "" : "if (taken) ") + format("{ vu.m_state.branchTarget = 0x%x; ", target) + go(target, number) + " }");
                if (!condition.empty())
                    line(go(pc + 16u, number));
                line("}");
                break;
            }
            cycles += now;
        }

        std::string generate(uint32_t pc)
        {
            State start;
            start.pc = pc;
            start.link.fill(-1);
            id(start);
            for (int number = 0; !todo.empty(); ++number)
            {
                const State state = todo.front();
                todo.pop_front();
                block(state, number);
            }
            // Out of budget: hand over at the head of the loop.
            for (const auto &[state, number] : ids)
            {
                if (!m_loopHeads.count(number))
                    continue;
                now = 0;
                for (uint32_t reg = 0; reg < 32u; ++reg)
                    for (uint32_t lane = 0; lane < 4u; ++lane)
                        vf[reg][lane] = state.vf[reg][lane];
                for (uint32_t reg = 0; reg < 16u; ++reg)
                    vi[reg] = state.vi[reg];
                backup = state.backup;
                body += format("    x%d: ", number) + leave(state.pc) + "\n";
            }
            std::fprintf(stderr, "%4x: %zu blocks, %u pairs, %d exits to the interpreter\n", pc, ids.size(), pairs, leaves);
            return format("    static bool program_%x(VU1Interpreter &vu, uint64_t budgetEnd)\n    {\n", pc) +
                   format("        constexpr uint64_t kLongestPath = %u;\n", cycles + 16u) +
                   "        uint64_t c = vu.m_cycle;\n        if (c + kLongestPath > budgetEnd || vu.m_state.dBitEnabled || vu.m_state.tBitEnabled)\n            return false;\n"
                   "        int32_t *const vi = vu.m_state.vi;\n        [[maybe_unused]] int32_t bk = 0;\n" +
                   body + "    }\n\n";
        }
    };
    // The longest run of VIF MPG packets that fills micro memory from address 0 without a gap, padded with zeros.
    static std::vector<uint8_t> findImage(const std::vector<uint8_t> &elf)
    {
        const auto word = [&](size_t at) { uint32_t w = 0u; if (at + 4u <= elf.size()) std::memcpy(&w, elf.data() + at, 4u); return w; };
        std::vector<uint8_t> best;
        for (size_t start = 0; start + 4u <= elf.size(); start += 4u)
        {
            std::vector<uint8_t> image;
            for (size_t at = start; at + 4u <= elf.size();)
            {
                const uint32_t code = word(at);
                if (code == 0u && !image.empty() && at < start + image.size() + 256u) // VIF NOP between packets
                {
                    at += 4u;
                    continue;
                }
                const size_t bytes = ((code >> 16u) & 0xFFu ? (code >> 16u) & 0xFFu : 256u) * 8u;
                if ((code >> 24u) != 0x4Au || (code & 0xFFFFu) * 8u != image.size() || image.size() + bytes > kCodeSize || at + 4u + bytes > elf.size())
                    break;
                image.insert(image.end(), elf.begin() + at + 4u, elf.begin() + at + 4u + bytes);
                at += 4u + bytes;
            }
            if (image.size() > best.size())
                best = std::move(image);
        }
        best.resize(best.empty() ? 0u : kCodeSize);
        return best;
    }

    static int run(int argc, char **argv)
    {
        if (argc < 4)
            return std::fprintf(stderr, "vu1gen <program or micro memory dump> <out.cpp> <entry pc, hex>...\n"), 2;
        std::ifstream in(argv[1], std::ios::binary);
        g_code.assign(std::istreambuf_iterator<char>(in), {});
        if (g_code.size() != kCodeSize)
            g_code = findImage(g_code);
        if (g_code.empty())
            return std::fprintf(stderr, "no VU1 microprograms in %s\n", argv[1]), 2;
        const VU1Interpreter vu;
        for (uint32_t pc = 0; pc < kCodeSize; pc += 8u)
            g_pairs.push_back(vu.decodeInstructionPair(g_code.data(), pc));
        for (uint32_t pc = 0; pc < kCodeSize; pc += 8u)
            if (isBranch(g_pairs[pc / 8u]) && opHi(g_pairs[pc / 8u]) != 0x24u && opHi(g_pairs[pc / 8u]) != 0x25u)
                g_targets.insert(branchTarget(pc, g_pairs[pc / 8u]));

        std::ofstream out(argv[2]);
        out << "// Generated by tools/vu1gen.cpp. Do not edit.\n#include \"../lib/vu/ps2_vu1_compiled.h\"\n#include \"../lib/vu/ps2_vu1_ops.inl\"\n\n#include <bit>\n\n"
               "struct VU1CompiledPrograms\n{\n";
        std::string entries;
        for (int i = 3; i < argc; ++i)
        {
            const uint32_t pc = std::stoul(argv[i], nullptr, 16);
            out << Program{}.generate(pc);
            entries += format("        {0x%xu, &VU1CompiledPrograms::program_%x},\n", pc, pc);
        }
        out << "};\n\nnamespace\n{\n    alignas(16) constexpr uint32_t kVu1Code[] = {";
        for (uint32_t offset = 0; offset < kCodeSize; offset += 4u)
        {
            uint32_t word;
            std::memcpy(&word, g_code.data() + offset, sizeof(word));
            out << (offset % 64u == 0u ? "\n        " : " ") << format("0x%xu,", word);
        }
        out << "};\n    constexpr VU1CompiledImage::Entry kVu1Entries[] = {\n" << entries << "    };\n"
            << "    constexpr VU1CompiledImage kVu1Image = {kVu1Code, sizeof(kVu1Code), kVu1Entries, " << argc - 3 << "u};\n"
            << "    [[maybe_unused]] const bool kVu1Registered = registerVU1CompiledImage(kVu1Image);\n}\n";
        return 0;
    }
};

int main(int argc, char **argv)
{
    return VU1CompiledPrograms::run(argc, argv);
}
