#include "rk_npu_rk2118.h"
#include "hal_base.h"
#include "rk_system_call.h"
#include "rk_utility.h"
#include "rk2118_multitarget_fixture.h"

#include <math.h>

int rk2118_graph_run(void *arena, size_t arena_size, const void *constants,
                     size_t constants_size, const float *const *inputs,
                     float *const *outputs, rk2118_linear_submit submit, void *device);

static unsigned char arena[GRAPH_ARENA_BYTES] __attribute__((aligned(64)));
static float signal[GRAPH_SIGNAL_ELEMENTS];
static float states[4][GRAPH_STATE_ELEMENTS];
static unsigned jobs;

enum { MT_WAITING = 0x4d545754, MT_READY = 0x4d545244 };
uint8_t mt_graph_bundle[GRAPH_BUNDLE_BYTES] __attribute__((aligned(64)));
volatile uint32_t mt_graph_state __attribute__((aligned(64)));

static int submit_tile(void *context, const uint16_t *input,
                       const void *weights, uint16_t *output)
{
    ++jobs;
    return rk2118_dsp_submit(context, input, weights, output);
}

static int compare(const float *actual, const float *reference, size_t count,
                   float max_limit, float rms_limit, unsigned frame, unsigned tensor)
{
    float max_abs = 0, squares = 0;
    for (size_t i = 0; i < count; ++i) {
        float err = fabsf(actual[i] - reference[i]);
        if (!isfinite(err))
            return -1;
        if (err > max_abs)
            max_abs = err;
        squares += err * err;
    }
    float rms = sqrtf(squares / (float)count);
    HAL_DBG("MT_GRAPH frame=%u tensor=%u count=%u max_abs=%f rmse=%f\n",
            frame, tensor, (unsigned)count, (double)max_abs, (double)rms);
    return (max_abs > max_limit || rms > rms_limit) ? -1 : 0;
}

int main(void)
{
    HAL_DBG("MT_GRAPH boot standalone\n");
    rk_system_call_init();
    mt_graph_state = MT_WAITING;
    rknpu_device_flush_cache((void *)&mt_graph_state, sizeof(mt_graph_state));
    HAL_DBG("MT_GRAPH waiting for MCU staging\n");
    for (unsigned i = 0; i < 600; ++i) {
        rknpu_device_invalidate_cache((void *)&mt_graph_state, sizeof(mt_graph_state));
        if (mt_graph_state == MT_READY)
            break;
        HAL_DelayMs(500);
    }
    if (mt_graph_state != MT_READY) {
        HAL_DBG("MT_GRAPH staging timeout\n");
        return 1;
    }
    uint8_t *bundle = mt_graph_bundle;
    rknpu_device_invalidate_cache(bundle, GRAPH_BUNDLE_BYTES);
    HAL_DBG("MT_GRAPH checking assembled data\n");
    uint32_t hash = UINT32_C(2166136261);
    for (uint32_t i = 0; i < GRAPH_BUNDLE_BYTES; ++i)
        hash = (hash ^ bundle[i]) * UINT32_C(16777619);
    if (hash != GRAPH_BUNDLE_HASH) {
        HAL_DBG("MT_GRAPH bundle hash mismatch=%08x\n", hash);
        return 2;
    }
    HAL_DBG("MT_GRAPH bundle verified\n");
    if (rk2118_dsp_init()) {
        return 3;
    }
    const float *frame_data = (const float *)(bundle + GRAPH_CONSTANT_BYTES);
    float *outputs[] = {signal, states[0], states[1], states[2], states[3]};
    int failed = 0;
    for (unsigned frame = 0; frame < GRAPH_FRAMES; ++frame) {
        const float *inputs[] = {frame_data, states[0], states[1], states[2], states[3]};
        const float *expected = frame_data + GRAPH_INPUT_ELEMENTS;
        jobs = 0;
        uint32_t start = HAL_GetTick();
        int status = rk2118_graph_run(arena, sizeof(arena), bundle, GRAPH_CONSTANT_BYTES,
                                     inputs, outputs, submit_tile, NULL);
        HAL_DBG("MT_GRAPH frame=%u status=%d jobs=%u ms=%u\n",
                frame, status, jobs, (unsigned)(HAL_GetTick() - start));
        if (status || !jobs) {
            failed = 1;
            break;
        }
        failed |= compare(signal, expected, GRAPH_SIGNAL_ELEMENTS, 0.035f, 0.005f, frame, 0) != 0;
        expected += GRAPH_SIGNAL_ELEMENTS;
        for (unsigned i = 0; i < 4; ++i) {
            failed |= compare(states[i], expected, GRAPH_STATE_ELEMENTS,
                              0.0002f, 0.0001f, frame, i + 1) != 0;
            expected += GRAPH_STATE_ELEMENTS;
        }
        frame_data = expected;
    }
    HAL_DBG("MT_GRAPH DONE result=%s\n", failed ? "FAIL" : "PASS");
    return failed;
}
