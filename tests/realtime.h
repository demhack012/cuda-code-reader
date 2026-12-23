// Asks Windows to treat this process like a real-time vision process: high priority class and no
// execution-speed throttling (Windows 11 moves windowless processes to efficiency mode). Affects only
// the calling process. DM_NORMAL_PRIORITY=1 leaves the defaults.
#pragma once
#include <cstdlib>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
inline void enableRealtime() {
    if (std::getenv("DM_NORMAL_PRIORITY")) return;
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    PROCESS_POWER_THROTTLING_STATE s{};
    s.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    s.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;  // state 0 = never throttle
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &s, sizeof s);
}
#else
inline void enableRealtime() {}
#endif
