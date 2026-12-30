#pragma once
#include <cstdint>

namespace basalt::platform {

/// Prevent a huge fault in an unpopulated live prefix from covering its unused allocation padding.
/// False leaves the caller on the ordinary full-capacity registration path.
bool exclude_ram_padding(uint8_t* base, uint64_t live, uint64_t capacity);

}  // namespace basalt::platform
