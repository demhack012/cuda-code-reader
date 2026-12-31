#include "keep_awake.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <wrl/client.h>

#include <atomic>
#include <cstring>
#include <future>
#include <thread>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace cuda_code_reader {
using Microsoft::WRL::ComPtr;

namespace {
struct Device {
    ComPtr<ID3D11Device> dev; ComPtr<ID3D11DeviceContext> ctx; ComPtr<ID3D11RenderTargetView> view; float shade = 0;
    bool open(const char* luid) {
        *this = {};
        ComPtr<IDXGIFactory1> factory; if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return false;
        ComPtr<IDXGIAdapter1> a;
        for (UINT i = 0; factory->EnumAdapters1(i, &a) == S_OK; ++i, a.Reset()) {
            DXGI_ADAPTER_DESC1 d; if (SUCCEEDED(a->GetDesc1(&d)) && !std::memcmp(&d.AdapterLuid, luid, sizeof d.AdapterLuid)) break;
        }
        if (!a || FAILED(D3D11CreateDevice(a.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) return false;
        ComPtr<IDXGIDevice> x; if (SUCCEEDED(dev.As(&x))) x->SetGPUThreadPriority(-7);  // CUDA first
        const D3D11_TEXTURE2D_DESC t{256, 256, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET, 0, 0};
        ComPtr<ID3D11Texture2D> tex; return SUCCEEDED(dev->CreateTexture2D(&t, nullptr, &tex)) && SUCCEEDED(dev->CreateRenderTargetView(tex.Get(), nullptr, &view));
    }
    bool tick() {
        for (int i = 0; i < 4; ++i) { shade = shade < 1 ? shade + .01f : 0; const float c[4] = {shade, 0, 0, 1}; ctx->ClearRenderTargetView(view.Get(), c); }
        ctx->Flush(); return dev->GetDeviceRemovedReason() == S_OK;
    }
};
}  // namespace

struct KeepAwake::Impl {
    HANDLE stop = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    std::atomic<ULONGLONG> last{0}; std::atomic<bool> ok{false}; std::thread thread;
    void run(LUID luid, int ms, std::promise<void> ready) {
        Device dev; ok = dev.open(reinterpret_cast<const char*>(&luid)); ready.set_value();
        HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if (!timer) timer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
        const HANDLE h[2] = {stop, timer}; bool lost = false;
        while (ok && timer) {
            LARGE_INTEGER due; due.QuadPart = -10000LL * (lost ? 1000 : ms);
            if (!SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE) || WaitForMultipleObjects(2, h, FALSE, INFINITE) == WAIT_OBJECT_0) break;
            if (lost) { lost = !dev.open(reinterpret_cast<const char*>(&luid)); continue; }  // driver was reset or updated
            if (GetTickCount64() - last.load(std::memory_order_relaxed) >= ULONGLONG(ms)) lost = !dev.tick();
        }
        if (timer) CloseHandle(timer);
    }
};

KeepAwake::KeepAwake(const char luid[8], int periodMs) : d(new Impl) {
    LUID l; std::memcpy(&l, luid, sizeof l); std::promise<void> ready; auto done = ready.get_future();
    d->thread = std::thread(&Impl::run, d.get(), l, periodMs < 1 ? 1 : periodMs, std::move(ready)); done.wait();
}
KeepAwake::~KeepAwake() { SetEvent(d->stop); d->thread.join(); CloseHandle(d->stop); }
void KeepAwake::frame() { d->last.store(GetTickCount64(), std::memory_order_relaxed); }
bool KeepAwake::active() const { return d->ok; }

}  // namespace cuda_code_reader
#else
namespace cuda_code_reader {
struct KeepAwake::Impl {};
KeepAwake::KeepAwake(const char*, int) {}
KeepAwake::~KeepAwake() = default;
void KeepAwake::frame() {}
bool KeepAwake::active() const { return false; }
}  // namespace cuda_code_reader
#endif
