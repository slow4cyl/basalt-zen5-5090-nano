#pragma once

namespace basalt::platform {

// Credit an existing, fully locked host range against physical capture
// headroom only with the verified mlock backend. Keep working-set and
// commit accounting on the full reservation everywhere else.
#if defined(__linux__)
inline constexpr bool kCreditLockedRanges = true;
#else
inline constexpr bool kCreditLockedRanges = false;
#endif

}  // namespace basalt::platform
