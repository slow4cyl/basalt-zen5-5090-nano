// The mixed-format prompt products and their activation boundary.
#pragma once
#include <cstdint>

namespace basalt::models::mistral5 {

struct PromptCuts {
    uint32_t scale[128];
    uint32_t value[128][128];
};

// Fill the thresholds on the device whose activation this table represents.
void prompt_cuts(PromptCuts* mapped, float cap, void* stream);

// In a compact grouped pass only, keep the activation boundaries of
// the small groups the single-chunk reader sends to its host pool.
struct PromptReplay {
    static constexpr int rows = 128;
    const PromptCuts* cuts;
    uint32_t late[16];
    int workers;
};

// Store the plan and the selected up rows in the split plan and the
// output space that the full down product will overwrite on this stream.
struct PromptReplayScratch {
    int32_t token[PromptReplay::rows], original[PromptReplay::rows], expert[PromptReplay::rows];
    int32_t rejected[512];
    float up[PromptReplay::rows][4096];
    uint8_t code[PromptReplay::rows][4096], scale[PromptReplay::rows][128];
    uint8_t active[PromptReplay::rows][24 + 128];
};
static_assert(sizeof(PromptReplayScratch) <= 2048 * 10 * 768 * sizeof(float));
void prompt_replay_plan(const PromptReplay& choice, const int32_t* bounds, const int32_t* tokens,
                        int32_t* plan, PromptReplayScratch* scratch, void* stream);
void prompt_replay_apply(const PromptReplay& choice, const int32_t* plan, PromptReplayScratch* scratch,
                         const unsigned long long* up, const unsigned long long* down, bool sectors,
                         const void* act, int rows, void* hidden, void* stream);

// Return false when this pair requires the original device calculation.
bool prompt_pair(const PromptCuts& cuts, const uint8_t* weights, const uint8_t* act, const uint8_t* scales, float* out, bool down_sectors = false);

}  // namespace basalt::models::mistral5
