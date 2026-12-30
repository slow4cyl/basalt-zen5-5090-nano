// Window-only launch for the two independent cache writes made by sdsa_keys.
#pragma once
#include "basalt/models/mistral5/kernels.hpp"

namespace basalt::models::mistral5 {

// Consecutive K and V heads start at kv[r * ld]. KV, index keys, query
// codes and weights occupy disjoint storage. The original strides apply.
void sdsa_window_store(const float* kv, int64_t ld, const float* q, const float* kw, int64_t ld_kw,
                       const float* kn, const float* kb, float eps, const int32_t* pos, int rows, int heads,
                       float head_scale, const SdsaCache& c, float* qf, float* qw, void* stream, bool fragments);

}  // namespace basalt::models::mistral5
