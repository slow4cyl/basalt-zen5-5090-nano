// Room for repeated buffered reads from a regular file.
#pragma once

#include "basalt/platform/memory.hpp"

#if defined(__linux__)
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(SYS_cachestat) && __has_include(<linux/mman.h>)
#include <linux/mman.h>
#endif
#endif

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

// A snapshot of the actual file range, independent of capacity. Never fault in, pin or
// map the file. An unreadable counter or a partial range is a reason to read serially.
inline bool file_range_cached(int fd, uint64_t off, uint64_t bytes) {
#if defined(__linux__) && defined(SYS_cachestat) && __has_include(<linux/mman.h>)
    struct stat st{};
    if (fd < 0 || !bytes || ::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
        st.st_size <= 0 || off >= (uint64_t) st.st_size || bytes > (uint64_t) st.st_size - off) return false;
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) return false;
    const uint64_t page = (uint64_t) ps;
    const uint64_t pages = (off + bytes - 1) / page - off / page + 1;
    struct cachestat_range range{off, bytes};
    struct cachestat cs{};
    return ::syscall(SYS_cachestat, fd, &range, &cs, 0u) == 0 && cs.nr_cache == pages &&
           !cs.nr_evicted && !cs.nr_dirty && !cs.nr_writeback;
#else
    (void) fd;
    (void) off;
    (void) bytes;
    return false;
#endif
}

}  // namespace basalt::platform
