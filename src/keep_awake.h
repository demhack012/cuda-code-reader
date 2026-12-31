// Keeps the GPU in its fast state between frames.
#pragma once
#include <memory>

namespace cuda_code_reader {

// An idle GPU leaves its performance state after some milliseconds, and the next frame then takes several times longer.
// CUDA work in the pauses does not prevent that reliably, an open Direct3D device with a tiny job now and then does.
// Runs on the adapter with this LUID (cudaDeviceProp::luid). Windows only; elsewhere, or without Direct3D, it does nothing.
class KeepAwake {
public:
    KeepAwake(const char luid[8], int periodMs);
    ~KeepAwake();
    void frame();          // a frame starts now: no job is due for one period
    bool active() const;   // false: no Direct3D device on this adapter
private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

}  // namespace cuda_code_reader
