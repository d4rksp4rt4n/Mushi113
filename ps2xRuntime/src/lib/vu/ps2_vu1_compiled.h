// VU1 microprograms translated to C++ ahead of time by tools/vu1gen.cpp.
#ifndef PS2_VU1_COMPILED_H
#define PS2_VU1_COMPILED_H

#include <cstdint>

class VU1Interpreter;

struct VU1CompiledImage
{
    // Starts with nothing in flight. Returns true once the program has ended; false leaves the exact state
    // of the instruction at the VU's PC for the interpreter to continue from.
    using Program = bool (*)(VU1Interpreter &vu, uint64_t budgetEnd);
    struct Entry
    {
        uint32_t pc;
        Program run;
    };

    const uint32_t *code; // the micro memory contents it was made from
    uint32_t codeSize;    // in bytes
    const Entry *entries;
    uint32_t entryCount;
};

// Used whenever micro memory holds exactly this code. The image has to stay alive.
bool registerVU1CompiledImage(const VU1CompiledImage &image);

#endif
