// Private handoff for the short solo verification window.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

namespace basalt::models::mistral5 {

struct RingPlan {
    void* q8;
    unsigned long long* ptr;
    int32_t *start, *ng, *dst, *tok;
};

// moe_ring and moe_plan_q8 for 2..4 rows, 10 routes, 512 experts, width 768.
// The handoff and the plan read the same router results. Neither consumes the other.
void moe_ring_plan_q8(const int32_t* ids, int rows, const unsigned long long* tab, const float* lat, int layer,
                      float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, RingPlan plan, void* stream);

}  // namespace basalt::models::mistral5
