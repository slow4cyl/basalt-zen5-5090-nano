// Fail one bookkeeping allocation. No actual memory pressure, page locking or device work.
#include "conversation_cache_fixture.hpp"

using namespace conversation_cache_test;

namespace {
thread_local size_t countdown = 0;
thread_local bool failed = false;
void arm(size_t nth = 1) { countdown = nth; failed = false; }
bool injected() { countdown = 0; return failed; }
void free_new(void* p) { std::free(p); }
void (*volatile release)(void*) = free_new;
}  // namespace

void* operator new(std::size_t n) {
    if (countdown && --countdown == 0) {
        failed = true;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }

namespace {
size_t lock_calls = 0, fail_at = 0;
size_t lock_then_fail(const void* p, size_t n) {
    if (++lock_calls != fail_at) return fake_lock(p, n);
    arm();
    return half_lock(p, n);
}
constexpr HostRangeLock hooks{lock_then_fail, fake_unlock};

void range_refusal() {
    ConversationCache cache(1 << 20, 4);
    cache.set_lock(&hooks, SIZE_MAX);
    auto park = kv_image({1, 2}, 64);
    park.kv[0].pooled.resize(32);
    fail_at = 2;
    const auto figures = cache.put_slot(std::move(park), 1);
    check(injected() && lock_calls == 2, "no lock attempts after a failed record");
    check(figures.locked == 64 && figures.skipped == 96, "partial untracked range and later bytes skipped");
    check(g_unlocked == 32 && g_locked == 64 && cache.locked_bytes() == 64, "only the untracked lock unwound");
    auto restored = cache.take(0);
    check(restored.live.ids.size() == 2 && restored.kv[0].v.size() == 64, "the park survived");
    check(!g_locked && !cache.locked_bytes() && g_unlocked == 96, "prior locks released exactly once");
}

void shared_prefix() {
    ConversationCache cache(1 << 20, 4);
    auto prefix = std::make_shared<ConversationPrefix>();
    prefix->host_copy = true;
    prefix->storage.resize(128, 7);
    auto branch = [&](int id) {
        auto s = image({id});
        s.kv.emplace_back().prefix = prefix;
        s.kv[0].k.resize(16);
        return s;
    };
    bool refuse_prefix = true;
    cache.set_lock(&hooks, [&] {
        if (std::exchange(refuse_prefix, false)) arm();
        return SIZE_MAX;
    });
    auto first = branch(1);
    const auto cost = first.bytes();
    check(cache.put(std::move(first)) && injected(), "missing shared-owner record leaves the park intact");
    check(!g_locked && cache.lock_skipped_bytes() == 144, "prefix and tail stay pageable");
    check(cache.put(branch(2)) && cache.put(branch(3)), "later branches can register the prefix");
    check(g_locked == 160 && cache.bytes() == 3 * cost - 256, "shared payload charged and locked once");
    cache.take(0);
    check(g_locked == 160 && cache.bytes() == 2 * cost - 128, "unregistered branch leaves tracked owners alone");
    cache.take(0);
    check(g_locked == 144 && cache.bytes() == cost, "first tracked departure keeps shared pages");
    cache.clear();
    check(!g_locked && !cache.locked_bytes(), "last tracked owner releases shared pages");

    fail_at = lock_calls + 1;
    check(cache.put(branch(4)) && injected(), "a registered prefix tolerates a failed range record");
    check(!g_locked && cache.put(branch(5)) && g_locked == 16, "a refused prefix stays pageable across branches");
    cache.take(1);
    check(!g_locked && cache.bytes() == cost, "reverse departure keeps the first park");
    cache.clear();
    check(cache.put(branch(6)) && g_locked == 144, "a new park can lock after refused owners leave");
    cache.clear();
    check(!g_locked, "shared locks balanced");
}

using Alloc = CheckpointBytes::allocator_type;
constexpr size_t piece = Alloc::kMinBytes, whole = 4 * piece;
size_t pin_calls = 0, unpins = 0, fault_after_pin = 0;
bool pin_block(void*, size_t) {
    if (++pin_calls == 2 && fault_after_pin) arm(fault_after_pin);
    return true;
}
void unpin_block(void*) { ++unpins; }
constexpr HostPin pins{pin_block, unpin_block};

void give_reserved(uint8_t* block, size_t n) {
    arm();
    Alloc().deallocate(block, n);
    check(!injected(), "a reserved return needs no allocation");
}

void refuse_slice(uint8_t* expected, size_t n) {
    arm();
    bool threw = false;
    try { (void) Alloc().allocate(n); } catch (const std::bad_alloc&) { threw = true; }
    check(threw && injected(), "allocation fails before publishing the slice");
    auto* intact = Alloc::try_locked_block(whole);
    check(intact == expected, "the failed request left the whole reservation available");
    give_reserved(intact, whole);
}

void checkpoint_pool() {
    Alloc alloc;
    auto* fresh = alloc.allocate(piece);
    arm();
    alloc.deallocate(fresh, piece);
    check(injected() && Alloc::release_pooled() == 0, "a failed optional cache insertion releases the block");
    // Fail each map insertion and the free-list allocation after the second pin.
    for (fault_after_pin = 1; fault_after_pin <= 8; ++fault_after_pin) {
        pin_calls = unpins = 0;
        const bool ok = Alloc::reserve(whole, 2, &pins);
        if (!injected()) {
            check(ok, "reservation succeeds without a fault");
            break;
        }
        check(!ok && unpins == 2 && !Alloc::locked_bytes() && !Alloc::reserved_bytes(),
              "metadata failure unwinds both pins without publishing blocks");
    }
    check(fault_after_pin > 1 && Alloc::reserved_bytes() == 2 * whole && Alloc::locked_bytes() == 2 * whole,
          "only a complete reservation was published");
    auto* held = Alloc::try_locked_block(whole);
    auto* other = Alloc::try_locked_block(whole);
    check(held && other && held != other, "both whole blocks can be borrowed");
    give_reserved(other, whole);
    refuse_slice(other, piece);   // a split needs another return slot
    check(Alloc::try_locked_block(whole) == other, "the block can be borrowed again");
    fresh = alloc.allocate(piece);
    alloc.deallocate(fresh, piece);
    give_reserved(other, whole);
    check(Alloc::release_pooled() == piece, "fresh block does not take a borrowed block's return slot");

    // With capacity now available, fail the size record for a split and for an unsplit, rounded-up tail.
    refuse_slice(other, piece);
    refuse_slice(other, whole - 1);
    uint8_t* parts[4];
    for (auto& ptr : parts) ptr = alloc.allocate(piece);
    for (int i : {0, 3, 1, 2}) give_reserved(parts[i], piece);
    auto* joined = alloc.allocate(whole);
    check(joined == other, "out-of-order returns rejoin the reserved block");
    give_reserved(joined, whole);
    give_reserved(held, whole);
    check(!unpins && Alloc::locked_bytes() == 2 * whole, "reservations remain pinned");
}
}  // namespace

int main() {
    range_refusal();
    shared_prefix();
    checkpoint_pool();
    std::printf("conversation allocation: %d checks passed\n", checks);
    return 0;
}
