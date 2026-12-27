// Room for repeated buffered reads from a regular file.
#pragma once

#include "basalt/platform/memory.hpp"

namespace basalt::platform {

// On Linux the kernel may reclaim clean file pages. Keep the host and cgroup
// reserves intact and fall back to the original reader on a failed query.
inline bool file_cache_fits(uint64_t bytes) {
#ifdef __linux__
    HostMemory m{};
    return host_available_memory(m) && ram_usable(m, ram_reserve(), false) >= bytes;
#else
    (void) bytes;
    return false;
#endif
}

}  // namespace basalt::platform
