#include "runtime/ps2_pad.h"
#include "ps2_host_backend.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    constexpr uint8_t kPadAnalogMarker = 0x73;
    constexpr uint8_t kPadStickCenter = 0x80;

    constexpr uint16_t PAD_LEFT = 0x0080u;
    constexpr uint16_t PAD_DOWN = 0x0040u;
    constexpr uint16_t PAD_RIGHT = 0x0020u;
    constexpr uint16_t PAD_UP = 0x0010u;
    constexpr uint16_t PAD_START = 0x0008u;
    constexpr uint16_t PAD_R3 = 0x0004u;
    constexpr uint16_t PAD_L3 = 0x0002u;
    constexpr uint16_t PAD_SELECT = 0x0001u;
    constexpr uint16_t PAD_SQUARE = 0x8000u;
    constexpr uint16_t PAD_CROSS = 0x4000u;
    constexpr uint16_t PAD_CIRCLE = 0x2000u;
    constexpr uint16_t PAD_TRIANGLE = 0x1000u;
    constexpr uint16_t PAD_R1 = 0x0800u;
    constexpr uint16_t PAD_L1 = 0x0400u;
    constexpr uint16_t PAD_R2 = 0x0200u;
    constexpr uint16_t PAD_L2 = 0x0100u;
}

// For PS2X_TICK_LOG: how often the game read the pad, and how often a button went down.
std::atomic<uint32_t> g_ps2PadReads{0}, g_ps2PadPresses{0};

bool PSPadBackend::readState(int /*port*/, int /*slot*/, uint8_t *data, size_t size)
{
    if (!data || size < 32)
        return false;

    std::memset(data, 0, 32);
    data[0] = 0x01;
    data[1] = kPadAnalogMarker;
    data[2] = 0xFF;
    data[3] = 0xFF;
    data[4] = data[5] = data[6] = data[7] = kPadStickCenter;

    uint16_t btns = 0xFFFFu;
    constexpr int kGamepad = 0;
    // Gamepads reach unfocused windows too, which would disturb scripted runs (PS2X_AUTOPAD, below).
    static const bool s_scripted = std::getenv("PS2X_AUTOPAD") != nullptr;
    const bool useGamepad = !s_scripted && IsGamepadAvailable(kGamepad);
    auto clearBit = [&btns](uint16_t mask)
    { btns &= ~mask; };

    if (useGamepad)
    {
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_UP))
            clearBit(PAD_UP);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_DOWN))
            clearBit(PAD_DOWN);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_LEFT))
            clearBit(PAD_LEFT);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_RIGHT))
            clearBit(PAD_RIGHT);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_DOWN))
            clearBit(PAD_CROSS);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_RIGHT))
            clearBit(PAD_CIRCLE);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_LEFT))
            clearBit(PAD_SQUARE);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_UP))
            clearBit(PAD_TRIANGLE);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_TRIGGER_1))
            clearBit(PAD_L1);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_TRIGGER_1))
            clearBit(PAD_R1);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_TRIGGER_2))
            clearBit(PAD_L2);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_TRIGGER_2))
            clearBit(PAD_R2);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_MIDDLE_RIGHT))
            clearBit(PAD_START);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_MIDDLE_LEFT))
            clearBit(PAD_SELECT);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_THUMB))
            clearBit(PAD_L3);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_THUMB))
            clearBit(PAD_R3);

        float lx = GetGamepadAxisMovement(kGamepad, GAMEPAD_AXIS_LEFT_X);
        float ly = GetGamepadAxisMovement(kGamepad, GAMEPAD_AXIS_LEFT_Y);
        float rx = GetGamepadAxisMovement(kGamepad, GAMEPAD_AXIS_RIGHT_X);
        float ry = GetGamepadAxisMovement(kGamepad, GAMEPAD_AXIS_RIGHT_Y);
        data[6] = static_cast<uint8_t>(128 + lx * 127);
        data[7] = static_cast<uint8_t>(128 + ly * 127);
        data[4] = static_cast<uint8_t>(128 + rx * 127);
        data[5] = static_cast<uint8_t>(128 + ry * 127);
    }

    // The keyboard works next to a connected gamepad. WASD is the left stick and the arrow keys are the
    // D-pad, never both from one key: in Tairyou Jigoku, D-pad up opens the quick inventory and stops the
    // walking that the stick does.
    uint16_t stick = 0u;
    if (IsKeyDown(KEY_W))
        stick |= PAD_UP;
    if (IsKeyDown(KEY_S))
        stick |= PAD_DOWN;
    if (IsKeyDown(KEY_A))
        stick |= PAD_LEFT;
    if (IsKeyDown(KEY_D))
        stick |= PAD_RIGHT;
    if (IsKeyDown(KEY_UP))
        clearBit(PAD_UP);
    if (IsKeyDown(KEY_DOWN))
        clearBit(PAD_DOWN);
    if (IsKeyDown(KEY_LEFT))
        clearBit(PAD_LEFT);
    if (IsKeyDown(KEY_RIGHT))
        clearBit(PAD_RIGHT);
    if (IsKeyDown(KEY_X) || IsKeyDown(KEY_SPACE))
        clearBit(PAD_CROSS);
    if (IsKeyDown(KEY_C) || IsKeyDown(KEY_ESCAPE))
        clearBit(PAD_CIRCLE);
    if (IsKeyDown(KEY_Z) || IsKeyDown(KEY_KP_0))
        clearBit(PAD_SQUARE);
    if (IsKeyDown(KEY_V) || IsKeyDown(KEY_KP_1))
        clearBit(PAD_TRIANGLE);
    if (IsKeyDown(KEY_Q))
        clearBit(PAD_L1);
    if (IsKeyDown(KEY_E))
        clearBit(PAD_R1);
    if (IsKeyDown(KEY_LEFT_SHIFT))
        clearBit(PAD_L2);
    if (IsKeyDown(KEY_RIGHT_SHIFT))
        clearBit(PAD_R2);
    if (IsKeyDown(KEY_ENTER))
        clearBit(PAD_START);
    if (IsKeyDown(KEY_TAB))
        clearBit(PAD_SELECT);

    // Debug: PS2X_AUTOPAD="seconds:mask,..." holds a PAD_* button mask (hex) from that time on,
    // e.g. "40:8,40.5:0" taps START at 40s. Lets automated runs reach in-game states. Directions also
    // push the left stick.
    static const std::vector<std::pair<double, uint16_t>> s_script = []
    {
        std::vector<std::pair<double, uint16_t>> script;
        if (const char *env = std::getenv("PS2X_AUTOPAD"))
        {
            std::stringstream ss(env);
            std::string item;
            while (std::getline(ss, item, ','))
            {
                const size_t colon = item.find(':');
                if (colon != std::string::npos)
                    script.emplace_back(std::stod(item.substr(0, colon)),
                                        static_cast<uint16_t>(std::stoul(item.substr(colon + 1), nullptr, 16)));
            }
        }
        return script;
    }();
    if (!s_script.empty())
    {
        static const auto s_start = std::chrono::steady_clock::now();
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - s_start).count();
        uint16_t held = 0u;
        for (const auto &[at, mask] : s_script)
            if (now >= at)
                held = mask;
        clearBit(held);
        stick |= held;
    }

    const bool left = (stick & PAD_LEFT) != 0u, right = (stick & PAD_RIGHT) != 0u;
    const bool up = (stick & PAD_UP) != 0u, down = (stick & PAD_DOWN) != 0u;
    if (left != right)
        data[6] = left ? 0x00u : 0xFFu;
    if (up != down)
        data[7] = up ? 0x00u : 0xFFu;

    static std::atomic<uint16_t> s_lastBtns{0xFFFFu};
    g_ps2PadReads.fetch_add(1u, std::memory_order_relaxed);
    if ((s_lastBtns.exchange(btns, std::memory_order_relaxed) & ~btns) != 0)
        g_ps2PadPresses.fetch_add(1u, std::memory_order_relaxed);

    data[2] = static_cast<uint8_t>(btns & 0xFF);
    data[3] = static_cast<uint8_t>(btns >> 8);
    return true;
}
