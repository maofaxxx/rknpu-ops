/* LD_PRELOAD shim counting vendor rknpu DRM driver interactions.
 * Not part of the CMake build. Build on board:
 *   g++ -O2 -shared -fPIC -o ioctl_count.so tools/rk3576_ioctl_count.cpp -ldl
 * Run:
 *   LD_PRELOAD=./ioctl_count.so ./program ... 2> counts.txt
 * Prints a summary on exit to stderr:
 *   RKIOCTL submit=<n> tasks=<sum> sync=<n> to=<n> from=<n> create=<n>
 *         submit_us=<total> sync_us=<total>
 *   IOCTL_MASK mask=<m> submits=<n> top_tasks=<sum> slot_tasks=<sum>
 * for each core_mask used. */
#define _GNU_SOURCE
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <dlfcn.h>
#include <sys/ioctl.h>

namespace {
struct Counts {
    unsigned long submit = 0, tasks = 0, sync_to = 0, sync_from = 0, create = 0;
    unsigned long by_mask[8] = {0}, slot_tasks[8] = {0}, top_tasks[8] = {0};
    double submit_us = 0, sync_us = 0;
};
Counts g;
double now_us() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}
extern "C" void report() {
    std::fprintf(stderr,
                 "RKIOCTL submit=%lu tasks=%lu sync=%lu to=%lu from=%lu create=%lu "
                 "submit_us=%.0f sync_us=%.0f\n",
                 g.submit, g.tasks, g.sync_to + g.sync_from, g.sync_to, g.sync_from,
                 g.create, g.submit_us, g.sync_us);
    for (unsigned m = 0; m < 8; ++m)
        if (g.by_mask[m])
            std::fprintf(stderr,
                         "IOCTL_MASK mask=%x submits=%lu top_tasks=%lu slot_tasks=%lu\n",
                         m, g.by_mask[m], g.top_tasks[m], g.slot_tasks[m]);
}
__attribute__((constructor)) void init() { std::atexit(report); }
}  // namespace

extern "C" int ioctl(int fd, unsigned long req, ...) {
    using fn_t = int (*)(int, unsigned long, ...);
    static fn_t real = reinterpret_cast<fn_t>(dlsym(RTLD_NEXT, "ioctl"));
    va_list ap;
    va_start(ap, req);
    void* arg = va_arg(ap, void*);
    va_end(ap);
    const unsigned nr = unsigned(req) & 0xffu;
    const double t0 = now_us();
    const int rc = real(fd, req, arg);
    const double dt = now_us() - t0;
    if (nr == 0x41u && arg) {  // IOCTL_SUBMIT
        const auto* words = static_cast<const uint32_t*>(arg);
        /* rknpu_submit: task_number is the fourth u32, core_mask the 15th,
         * subcore_task[5] follows at byte 64. */
        g.submit++;
        g.tasks += words[3];
        g.submit_us += dt;
        const uint32_t mask = words[14] & 7u;
        g.by_mask[mask]++;
        g.top_tasks[mask] += words[3];
        unsigned long slot = 0;
        for (unsigned i = 0; i < 5; ++i) slot += words[17 + 2 * i];
        g.slot_tasks[mask] += slot;
    } else if (nr == 0x45u && arg) {  // IOCTL_MEM_SYNC
        /* rknpu_mem_sync: flags is the first u32 (1 TO_DEVICE, 2 FROM_DEVICE) */
        const uint32_t flags = *static_cast<const uint32_t*>(arg);
        if (flags & 1u) g.sync_to++;
        if (flags & 2u) g.sync_from++;
        g.sync_us += dt;
    } else if (nr == 0x42u && arg) {  // IOCTL_MEM_CREATE
        g.create++;
    }
    return rc;
}
