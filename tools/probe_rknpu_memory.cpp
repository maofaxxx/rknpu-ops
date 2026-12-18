/*
 * Build from the repository root with an Android NDK aarch64 C++ compiler:
 *   aarch64-linux-android28-clang++ -std=c++17 -O2 -static-libstdc++ -Iinclude \
 *     tools/probe_rknpu_memory.cpp src/rk_npu_core.cpp -Wl,--wrap=ioctl \
 *     -o probe_rknpu_memory
 * Usage on the board: ./probe_rknpu_memory /dev/dri/renderD129
 */
#include "../src/rk_npu_internal.h"

#include <cerrno>
#include <cstdio>
#include <cstring>

namespace {

const char* ioctl_name(unsigned long request) {
    switch (request) {
        case rk_iowr<rknpu_action>(0x40): return "ACTION";
        case IOCTL_MEM_CREATE: return "MEM_CREATE";
        case IOCTL_MEM_MAP: return "MEM_MAP";
        case IOCTL_MEM_SYNC: return "MEM_SYNC";
        case IOCTL_MEM_DESTROY: return "MEM_DESTROY";
        default: return "DRM";
    }
}

bool check(const char* operation, int result) {
    if (result == RK_NPU_OK) return true;
    const int error = errno;
    std::fprintf(stderr, "%s: %s (errno=%d)\n",
                 operation, rk_npu_strerror(result), error);
    return false;
}

bool probe_memory(rk_npu_ctx* ctx, rk_npu_iommu_domain* domain,
                  const char* label, uint32_t flags) {
    std::fprintf(stderr, "Testing %s memory\n", label);
    rk_npu_mem mem{};
    constexpr size_t bytes = 4096;
    if (!check("rk_npu_mem_alloc", rk_npu_mem_alloc(domain, bytes, flags, &mem)))
        return false;

    bool ok = mem.vaddr && mem.size >= bytes;
    if (ok) {
        std::memset(mem.vaddr, 0xa5, bytes);
        if (flags & RK_NPU_MEM_CACHEABLE) {
            ok = check("sync to device", rk_npu_mem_sync(ctx, &mem, RK_NPU_SYNC_TO_DEVICE));
            if (ok)
                ok = check("sync from device", rk_npu_mem_sync(ctx, &mem, RK_NPU_SYNC_FROM_DEVICE));
        }
        const auto* data = static_cast<const unsigned char*>(mem.vaddr);
        for (size_t i = 0; ok && i < bytes; ++i)
            ok = data[i] == 0xa5;
    }

    const bool freed = check("rk_npu_mem_free", rk_npu_mem_free(ctx, &mem));
    std::fprintf(stderr, "%s memory: %s\n", label, ok && freed ? "PASS" : "FAIL");
    return ok && freed;
}

} // namespace

extern "C" int __real_ioctl(int fd, unsigned long request, void* arg);

extern "C" int __wrap_ioctl(int fd, unsigned long request, void* arg) {
    const int result = __real_ioctl(fd, request, arg);
    const int error = errno;
    std::fprintf(stderr, "%s (0x%lx)", ioctl_name(request), request);
    if (request == IOCTL_ACTION)
        std::fprintf(stderr, " action=%u", static_cast<rknpu_action*>(arg)->flags);
    if (result < 0)
        std::fprintf(stderr, ": %s (errno=%d)\n", std::strerror(error), error);
    else
        std::fprintf(stderr, ": OK\n");
    errno = error;
    return result;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s /dev/dri/renderDN\n", argv[0]);
        return 2;
    }

    rk_npu_ctx* ctx = rk_npu_open(argv[1]);
    if (!ctx) {
        std::perror("rk_npu_open");
        return 1;
    }
    std::fprintf(stderr, "Driver version code: %u, IOMMU enabled: %d\n",
                 ctx->driver_version, ctx->iommu_enabled);

    rk_npu_iommu_domain* domain = rk_npu_iommu_domain_create(ctx, 0);
    if (!domain) {
        std::fprintf(stderr, "Failed to create IOMMU domain 0\n");
        rk_npu_close(ctx);
        return 1;
    }

    const bool task_ok = probe_memory(ctx, domain, "task", RK_NPU_MEM_KERNEL_MAPPING);
    const bool data_ok = probe_memory(ctx, domain, "data", RK_NPU_MEM_DATA_DEFAULT);
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    return task_ok && data_ok ? 0 : 1;
}