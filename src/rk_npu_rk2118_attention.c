#include "rk_npu_rk2118.h"
#include "rk2118_fp16.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct rk2118_attention {
    size_t heads, head_dim, max_query_rows, max_key_rows;
    int causal;
    float scale;
    rk2118_linear *qk;
    rk2118_linear *pv;
    float *scores;
    uint16_t *probabilities;
    uint16_t *weights;
};

void rk2118_attention_destroy(rk2118_attention *plan)
{
    if (!plan)
        return;
    rk2118_linear_destroy(plan->qk);
    rk2118_linear_destroy(plan->pv);
    free(plan->scores);
    free(plan->probabilities);
    free(plan->weights);
    free(plan);
}

rk2118_attention *rk2118_attention_create(const rk2118_attention_desc *desc)
{
    if (!desc || !desc->heads || !desc->head_dim || !desc->max_query_rows ||
        !desc->max_key_rows || (desc->scale != 0.0f &&
                                (desc->scale < 0.0f || desc->scale > FLT_MAX ||
                                 desc->scale != desc->scale)) ||
        desc->max_query_rows > SIZE_MAX / desc->max_key_rows ||
        desc->max_key_rows > SIZE_MAX / desc->head_dim)
        return NULL;
    size_t score_elements = desc->max_query_rows * desc->max_key_rows;
    size_t weight_elements = desc->max_key_rows * desc->head_dim;
    if (score_elements > SIZE_MAX / sizeof(float) ||
        score_elements > SIZE_MAX / sizeof(uint16_t) ||
        weight_elements > SIZE_MAX / sizeof(uint16_t))
        return NULL;

    rk2118_attention *plan = calloc(1, sizeof(*plan));
    if (!plan)
        return NULL;
    plan->heads = desc->heads;
    plan->head_dim = desc->head_dim;
    plan->max_query_rows = desc->max_query_rows;
    plan->max_key_rows = desc->max_key_rows;
    plan->causal = desc->causal != 0;
    plan->scale = desc->scale != 0.0f ? desc->scale :
                  1.0f / sqrtf((float)desc->head_dim);
    plan->scores = malloc(score_elements * sizeof(*plan->scores));
    plan->probabilities = malloc(score_elements * sizeof(*plan->probabilities));
    plan->weights = calloc(weight_elements, sizeof(*plan->weights));
    if (!plan->scores || !plan->probabilities || !plan->weights)
        goto fail;

    plan->qk = rk2118_linear_create(desc->head_dim, desc->max_key_rows,
                                    plan->weights, NULL);
    plan->pv = rk2118_linear_create(desc->max_key_rows, desc->head_dim,
                                    plan->weights, NULL);
    if (!plan->qk || !plan->pv)
        goto fail;
    return plan;

fail:
    rk2118_attention_destroy(plan);
    return NULL;
}

int rk2118_attention_run(rk2118_attention *plan, size_t query_rows, size_t key_rows,
                         size_t query_start, const uint16_t *query, const uint16_t *key,
                         const uint16_t *value, float *output,
                         rk2118_linear_submit submit, void *device)
{
    if (!plan || !query_rows || !key_rows || !query || !key || !value || !output ||
        !submit || query_rows > plan->max_query_rows || key_rows > plan->max_key_rows)
        return -1;
    if (plan->causal && (query_start > key_rows ||
                         query_rows > key_rows - query_start))
        return -1;
    if (plan->heads > SIZE_MAX / query_rows / plan->head_dim ||
        query_rows * plan->head_dim > SIZE_MAX / key_rows ||
        plan->heads > SIZE_MAX / (query_rows * plan->head_dim) ||
        plan->heads > SIZE_MAX / (key_rows * plan->head_dim))
        return -1;

    const size_t score_elements = plan->max_query_rows * plan->max_key_rows;
    const size_t weight_elements = plan->max_key_rows * plan->head_dim;
    const size_t q_head_elements = query_rows * plan->head_dim;
    const size_t kv_head_elements = key_rows * plan->head_dim;

    for (size_t head = 0; head < plan->heads; ++head) {
        const uint16_t *head_key = key + head * kv_head_elements;
        memset(plan->weights, 0, weight_elements * sizeof(*plan->weights));
        for (size_t row = 0; row < key_rows; ++row)
            memcpy(plan->weights + row * plan->head_dim,
                   head_key + row * plan->head_dim,
                   plan->head_dim * sizeof(*plan->weights));
        if (rk2118_linear_set_weights(plan->qk, plan->weights, NULL))
            return -1;

        const uint16_t *head_query = query + head * q_head_elements;
        int result = rk2118_linear_run(plan->qk, query_rows, head_query,
                                       plan->scores, submit, device);
        if (result)
            return result;

        memset(plan->probabilities, 0, score_elements * sizeof(*plan->probabilities));
        for (size_t row = 0; row < query_rows; ++row) {
            size_t limit = plan->causal ?
                (query_start + row + 1 < key_rows ? query_start + row + 1 : key_rows) :
                key_rows;
            float maximum = -FLT_MAX;
            for (size_t column = 0; column < limit; ++column) {
                float score = plan->scores[row * plan->max_key_rows + column] * plan->scale;
                plan->scores[row * plan->max_key_rows + column] = score;
                if (score > maximum)
                    maximum = score;
            }
            float sum = 0.0f;
            for (size_t column = 0; column < limit; ++column) {
                float probability = expf(plan->scores[row * plan->max_key_rows + column] -
                                         maximum);
                plan->scores[row * plan->max_key_rows + column] = probability;
                sum += probability;
            }
            if (sum > 0.0f) {
                float inverse = 1.0f / sum;
                for (size_t column = 0; column < limit; ++column)
                    plan->probabilities[row * plan->max_key_rows + column] =
                        rk2118_float_to_half(
                            plan->scores[row * plan->max_key_rows + column] * inverse);
            }
        }

        const uint16_t *head_value = value + head * kv_head_elements;
        memset(plan->weights, 0, weight_elements * sizeof(*plan->weights));
        for (size_t row = 0; row < key_rows; ++row)
            for (size_t column = 0; column < plan->head_dim; ++column)
                plan->weights[column * plan->max_key_rows + row] =
                    head_value[row * plan->head_dim + column];
        if (rk2118_linear_set_weights(plan->pv, plan->weights, NULL))
            return -1;

        result = rk2118_linear_run(plan->pv, query_rows, plan->probabilities,
                                   output + head * q_head_elements, submit, device);
        if (result)
            return result;
    }
    return 0;
}
