#include <rtthread.h>
#include <dfs_fs.h>
#include <sys/stat.h>
#include <stdint.h>
#include <stdio.h>
#include "rk2118_mt_staging_addr.h"
#include "dfs_ramfs.h"

static int mt_ramfs(void)
{
    static void *pool;
    if (pool)
        return 0;
    enum { POOL_BYTES = 7 * 1024 * 1024 };
    const char *directory = "/data/mt_ram";
    struct stat info;
    if (stat(directory, &info) && mkdir(directory, 0777))
        return -1;
    void *memory = rt_malloc(POOL_BYTES);
    if (!memory)
        return -2;
    struct dfs_ramfs *fs = dfs_ramfs_create(memory, POOL_BYTES);
    if (!fs || dfs_mount(RT_NULL, directory, "ram", 0, fs)) {
        rt_free(memory);
        return -3;
    }
    pool = memory;
    rt_kprintf("MT_RAMFS ready %s\n", directory);
    return 0;
}
MSH_CMD_EXPORT(mt_ramfs, Mount temporary DDR filesystem for model validation);

/* Addresses are generated from the matching DSP ELF. */
static int mt_stage(void)
{
    enum { MT_WAITING = 0x4d545754, MT_READY = 0x4d545244 };
    volatile uint32_t *state = (volatile uint32_t *)(uintptr_t)MT_STATE_ADDRESS;
    void *bundle = (void *)(uintptr_t)MT_BUNDLE_ADDRESS;
    rt_hw_cpu_dcache_ops(RT_HW_CACHE_INVALIDATE, (void *)state, sizeof(*state));
    if (*state != MT_WAITING) {
        rt_kprintf("MT_STAGE DSP not ready, state=%08x\n", (unsigned)*state);
        return -1;
    }

    FILE *file = fopen("/data/mt_ram/rk2118_multitarget.bin", "rb");
    if (!file)
        file = fopen("/udisk/multi_target_usb/rk2118_multitarget.bin", "rb");
    if (!file)
        return -2;
    size_t size = fread(bundle, 1, MT_BUNDLE_BYTES, file);
    fclose(file);
    if (size != MT_BUNDLE_BYTES) {
        rt_kprintf("MT_STAGE short read=%u\n", (unsigned)size);
        return -3;
    }
    rt_hw_cpu_dcache_ops(RT_HW_CACHE_FLUSH, bundle, size);
    *state = MT_READY;
    rt_hw_cpu_dcache_ops(RT_HW_CACHE_FLUSH, (void *)state, sizeof(*state));
    rt_kprintf("MT_STAGE ready bytes=%u\n", (unsigned)size);
    return 0;
}
MSH_CMD_EXPORT(mt_stage, Stage a validated-model fixture into DSP0 DDR);
