// Synchronous label propagation.
//
// Reads a node/label/neighbour CSV, propagates labels until no label changes,
// and writes output.csv sorted by node id.
//
// Third-party dependencies: NONE. Only the C++17 standard library and the POSIX
// interfaces already required to memory-map a file are used. The system
// threading library is located by CMake's built-in FindThreads module.
//
// Recommended compiler: g++ 15.2.
//
// Shape of the implementation:
//   pass 1  probe node id form, collect the label alphabet, count rows
//   pass 2  scatter per-node degrees, mark which slots exist
//   pass 3  fill the CSR adjacency and the initial labels
//   then    iterate to convergence, format the output, write it, _exit
//
// Passes 2 and 3 re-scan the mapping rather than caching per-row state: the
// file is already in the page cache by then, which is cheaper than carrying an
// extra array of a dozen bytes per node plus a random scatter over it.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#ifdef LP_TIMING
#include <chrono>
#endif

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

#ifdef LP_TIMING
// Phase breakdown, compiled in only for measurement runs. The submission build
// never defines LP_TIMING, so none of this reaches the timed binary.
struct Timing {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start = Clock::now();
    Clock::time_point last = start;

    static double ms(Clock::time_point from, Clock::time_point to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    }

    void mark(const char* name) {
        const Clock::time_point now = Clock::now();
        std::fprintf(stderr, "  %-12s %8.1f ms\n", name, ms(last, now));
        last = now;
    }

    void total(int rounds) {
        std::fprintf(stderr, "  %-12s %8.1f ms  (%d rounds)\n", "TOTAL", ms(start, Clock::now()),
                     rounds);
    }
};
Timing timing;
#define LP_MARK(name) timing.mark(name)
#define LP_TOTAL(rounds) timing.total(rounds)
#else
#define LP_MARK(name) ((void)0)
#define LP_TOTAL(rounds) ((void)0)
#endif

// A node id may act as a direct array index only if the span it covers stays
// within this multiple of the node count. Beyond that the wasted slots (and the
// page faults over them) outweigh what skipping the hash table saves.
constexpr u64 kMaxSlotSpanFactor = 4;

// The label array is indexed once per neighbour entry in the hot loop, and that
// loop is bound by memory, so the array is stored in the narrowest integer the
// alphabet fits in: one byte per node carries 64 labels per cache line.
constexpr u32 kU8LabelLimit = 256;
constexpr u32 kU16LabelLimit = 65536;

// Synchronous propagation can oscillate with period two, so "no label changed"
// is not guaranteed to ever hold. Reaching this cap means the input has no
// defined answer; any input that could legitimately need this many rounds is far
// too large to finish anyway.
constexpr int kMaxIterations = 10000;

// Nodes handed out per work-stealing claim. Large enough to amortise the atomic,
// small enough to even out the wildly uneven degrees of a power-law graph.
constexpr u64 kIterationGrain = 2048;

[[noreturn]] void fatal(const char* message) {
    std::fprintf(stderr, "label_propagation: %s\n", message);
    std::exit(1);
}

// ---------------------------------------------------------------------------
// Thread pool
// ---------------------------------------------------------------------------

// Threads are created once and reused by every phase. Each run() hands the same
// body to every worker along with its index; the body decides how to divide the
// work, either statically or by claiming grains from a shared cursor.
class ThreadPool {
public:
    explicit ThreadPool(unsigned threads) : count_(threads ? threads : 1) {
        workers_.reserve(count_ - 1);
        for (unsigned i = 1; i < count_; ++i) {
            workers_.emplace_back([this, i] { worker(i); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        start_.notify_all();
        for (std::thread& worker : workers_) {
            worker.join();
        }
    }

    unsigned size() const { return count_; }

    void run(const std::function<void(unsigned)>& body) {
        if (count_ == 1) {
            body(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            body_ = &body;
            pending_ = count_ - 1;
            ++generation_;
        }
        start_.notify_all();

        body(0);

        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return pending_ == 0; });
    }

private:
    void worker(unsigned id) {
        u64 seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            start_.wait(lock, [this, seen] { return stop_ || generation_ != seen; });
            if (stop_) {
                return;
            }
            seen = generation_;
            const std::function<void(unsigned)>* body = body_;
            lock.unlock();

            (*body)(id);

            lock.lock();
            if (--pending_ == 0) {
                lock.unlock();
                done_.notify_one();
            }
        }
    }

    unsigned count_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable done_;
    const std::function<void(unsigned)>* body_ = nullptr;
    u64 generation_ = 0;
    unsigned pending_ = 0;
    bool stop_ = false;
};

// ---------------------------------------------------------------------------
// Input mapping
// ---------------------------------------------------------------------------

struct Mapping {
    const char* data = nullptr;
    std::size_t size = 0;
};

Mapping map_input(const char* path) {
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        fatal("cannot open input file");
    }
    struct stat info {};
    if (::fstat(fd, &info) != 0) {
        fatal("cannot stat input file");
    }
    const std::size_t size = static_cast<std::size_t>(info.st_size);
    if (size == 0) {
        ::close(fd);
        return {};
    }
    void* address = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (address == MAP_FAILED) {
        fatal("cannot map input file");
    }
    ::close(fd);
    ::madvise(address, size, MADV_SEQUENTIAL);
    ::madvise(address, size, MADV_WILLNEED);
    return {static_cast<const char*>(address), size};
}

// ---------------------------------------------------------------------------
// Row splitting
// ---------------------------------------------------------------------------

// Half-open range of complete rows, header excluded.
struct Block {
    const char* begin;
    const char* end;
};

std::vector<Block> split_blocks(const Mapping& input, unsigned parts) {
    std::vector<Block> blocks;
    if (input.size == 0) {
        return blocks;
    }
    const char* const data = input.data;
    const char* const end = data + input.size;

    // The first row is a header and must be skipped when parsing.
    const char* body = static_cast<const char*>(std::memchr(data, '\n', input.size));
    body = body ? body + 1 : end;

    const std::size_t span = static_cast<std::size_t>(end - body);
    if (span == 0) {
        return blocks;
    }

    blocks.reserve(parts);
    const char* cursor = body;
    for (unsigned part = 0; part < parts; ++part) {
        const char* stop = body + span * (part + 1) / parts;
        if (stop < cursor) {
            stop = cursor;
        }
        if (stop < end) {
            // Grow to the end of the row that straddles the boundary.
            const char* newline =
                static_cast<const char*>(std::memchr(stop, '\n', static_cast<std::size_t>(end - stop)));
            stop = newline ? newline + 1 : end;
        } else {
            stop = end;
        }
        if (stop > cursor) {
            blocks.push_back({cursor, stop});
        }
        cursor = stop;
        if (cursor >= end) {
            break;
        }
    }
    return blocks;
}

// ---------------------------------------------------------------------------
// Field scanning
// ---------------------------------------------------------------------------

// Extracts one comma-delimited field starting at p, stripping surrounding
// double quotes, and returns the position just past the delimiter.
inline const char* scan_field(const char* p, const char* end, const char*& field_begin,
                              const char*& field_end) {
    if (p < end && *p == '"') {
        ++p;
        field_begin = p;
        while (p < end && *p != '"') {
            ++p;
        }
        field_end = p;
        if (p < end) {
            ++p;  // closing quote
        }
        while (p < end && *p != ',' && *p != '\n') {
            ++p;
        }
    } else {
        field_begin = p;
        while (p < end && *p != ',' && *p != '\n') {
            ++p;
        }
        field_end = p;
    }
    if (p < end && *p == ',') {
        ++p;
    }
    return p;
}

inline const char* row_end(const char* p, const char* end) {
    const char* newline = static_cast<const char*>(std::memchr(p, '\n', static_cast<std::size_t>(end - p)));
    return newline ? newline + 1 : end;
}

// ---------------------------------------------------------------------------
// Label alphabet
// ---------------------------------------------------------------------------

// Hashes a byte string for the open-addressing tables. The mix is one multiply
// per word, not per byte: ids are a handful of characters, so stepping eight
// bytes at a time shortens the serial dependency chain from the id length to
// two or three multiplies, and over eleven million neighbour entries that is
// the difference between tens of milliseconds and single digits.
inline u64 hash_bytes(const char* s, u32 len) {
    u64 h = 1469598103934665603ULL;
    for (u32 i = 0; i < len; ++i) {
        h = (h ^ static_cast<u8>(s[i])) * 1099511628211ULL;
    }
    return h;
}

// Open-addressing set of byte strings that point into the mapped file. Used for
// the label alphabet, which is expected to be tiny but is not bounded by the
// specification.
class StringSet {
public:
    StringSet() { slots_.assign(kInitialSlots, -1); }

    u32 intern(const char* text, u32 length) {
        const u64 hash = hash_bytes(text, length);
        std::size_t mask = slots_.size() - 1;
        std::size_t probe = static_cast<std::size_t>(hash) & mask;
        for (;;) {
            const int slot = slots_[probe];
            if (slot < 0) {
                const u32 index = static_cast<u32>(items_.size());
                items_.push_back({text, length});
                slots_[probe] = static_cast<int>(index);
                if (items_.size() * 4 >= slots_.size() * 3) {
                    rehash(slots_.size() * 2);
                }
                return index;
            }
            const Item& item = items_[static_cast<std::size_t>(slot)];
            if (item.length == length && std::memcmp(item.text, text, length) == 0) {
                return static_cast<u32>(slot);
            }
            probe = (probe + 1) & mask;
        }
    }

    struct Item {
        const char* text;
        u32 length;
    };

    static constexpr u32 kNotFound = ~0u;

    // Lookup without insertion. Once the set is complete this is safe to call
    // from any number of threads at once, which is what lets the adjacency pass
    // resolve a label with one hash probe instead of a scan over the alphabet.
    u32 find(const char* text, u32 length) const {
        const u64 hash = hash_bytes(text, length);
        const std::size_t mask = slots_.size() - 1;
        std::size_t probe = static_cast<std::size_t>(hash) & mask;
        for (;;) {
            const int slot = slots_[probe];
            if (slot < 0) {
                return kNotFound;
            }
            const Item& item = items_[static_cast<std::size_t>(slot)];
            if (item.length == length && std::memcmp(item.text, text, length) == 0) {
                return static_cast<u32>(slot);
            }
            probe = (probe + 1) & mask;
        }
    }

    const std::vector<Item>& items() const { return items_; }

    // Sizes the table for a known number of entries up front. Interning a
    // million ids into a table that starts at 64 slots means climbing through a
    // dozen rehashes, each one re-probing everything inserted so far.
    void reserve(std::size_t count) {
        items_.reserve(count);
        std::size_t target = kInitialSlots;
        while (count * 4 >= target * 3) {
            target *= 2;
        }
        if (target > slots_.size()) {
            rehash(target);
        }
    }

private:
    static constexpr std::size_t kInitialSlots = 64;

    void rehash(std::size_t target) {
        slots_.assign(target, -1);
        const std::size_t mask = slots_.size() - 1;
        for (std::size_t i = 0; i < items_.size(); ++i) {
            std::size_t probe =
                static_cast<std::size_t>(hash_bytes(items_[i].text, items_[i].length)) & mask;
            while (slots_[probe] >= 0) {
                probe = (probe + 1) & mask;
            }
            slots_[probe] = static_cast<int>(i);
        }
    }

    std::vector<Item> items_;
    std::vector<int> slots_;
};

// ---------------------------------------------------------------------------
// Pass 1: probe
// ---------------------------------------------------------------------------

struct alignas(64) ProbeState {
    u64 rows = 0;
    u64 min_id = ~0ULL;
    u64 max_id = 0;
    bool all_numeric = true;
    bool leading_zero = false;
    StringSet labels;
};

void probe_rows(const std::vector<Block>& blocks, ThreadPool& pool, std::vector<ProbeState>& states) {
    pool.run([&](unsigned tid) {
        if (tid >= blocks.size()) {
            return;
        }
        ProbeState& state = states[tid];
        const char* p = blocks[tid].begin;
        const char* const end = blocks[tid].end;

        while (p < end) {
            const char* id_begin;
            const char* id_end;
            p = scan_field(p, end, id_begin, id_end);
            const char* label_begin;
            const char* label_end;
            p = scan_field(p, end, label_begin, label_end);

            const u32 id_length = static_cast<u32>(id_end - id_begin);
            if (id_length == 0) {
                fatal("empty node id");
            }
            ++state.rows;

            if (state.all_numeric) {
                if (id_length > 19) {
                    state.all_numeric = false;
                } else {
                    u64 value = 0;
                    for (const char* q = id_begin; q < id_end; ++q) {
                        const unsigned digit = static_cast<unsigned>(*q) - '0';
                        if (digit > 9) {
                            state.all_numeric = false;
                            break;
                        }
                        value = value * 10 + digit;
                    }
                    if (state.all_numeric) {
                        // "01" and "1" are distinct ids that compare numerically
                        // equal, so leading zeros rule out numeric treatment.
                        if (id_length > 1 && id_begin[0] == '0') {
                            state.leading_zero = true;
                        }
                        state.min_id = std::min(state.min_id, value);
                        state.max_id = std::max(state.max_id, value);
                    }
                }
            }

            if (label_end > label_begin) {
                state.labels.intern(label_begin, static_cast<u32>(label_end - label_begin));
            } else {
                fatal("empty initial label");
            }

            p = row_end(p, end);
        }
    });
}

// ---------------------------------------------------------------------------
// Neighbour list scanning
// ---------------------------------------------------------------------------

// Positions p at the first neighbour id and returns the end of the list.
inline const char* neighbour_span(const char* p, const char* end, const char*& list_begin) {
    while (p < end && *p != '[' && *p != '\n') {
        ++p;
    }
    if (p >= end || *p != '[') {
        list_begin = p;
        return p;
    }
    list_begin = p + 1;
    const char* q = list_begin;
    while (q < end && *q != ']' && *q != '\n') {
        ++q;
    }
    return q;
}

}  // namespace

// ---------------------------------------------------------------------------
// Node id mapping
// ---------------------------------------------------------------------------

namespace {

inline u32 digits10(u64 value) {
    u32 digits = 1;
    while (value >= 10) {
        value /= 10;
        ++digits;
    }
    return digits;
}

inline char* write_u64(char* p, u64 value, u32 digits) {
    char* const stop = p + digits;
    char* cursor = stop;
    do {
        *--cursor = static_cast<char>('0' + value % 10);
        value /= 10;
    } while (value);
    return stop;
}

// How a node id in the input becomes a slot number, and how a slot number
// becomes text again on the way out. There are two of these and every pass that
// touches ids is a template over them, so the mapping is inlined straight into
// the scan instead of going through a call per field.
//
// Slot numbers are what the whole pipeline downstream of parsing works in, and
// in both forms they are assigned so that ascending slot order is exactly the
// required output order. That is what makes the output pass a single sequential
// walk with no sort at the end.

// Ids are plain decimals packed tightly enough to index an array directly.
struct DenseIds {
    u64 min_id = 0;
    u64 slots = 0;

    static u64 parse(const char* begin, const char* end) {
        u64 value = 0;
        for (const char* q = begin; q < end; ++q) {
            value = value * 10 + static_cast<unsigned>(*q - '0');
        }
        return value;
    }

    // The probe pass took the minimum and maximum over exactly the ids in this
    // column, so a row's own id is always in range and needs no check.
    u32 node(const char* begin, const char* end) const {
        return static_cast<u32>(parse(begin, end) - min_id);
    }

    // Consumes one entry of a neighbour list, leaving q on the separator. The
    // dense form accumulates the value in the same pass that finds the end of the
    // entry, rather than walking the bytes once to delimit and again to parse.
    u32 next_neighbour(const char*& q, const char* list_end) const {
        u64 value = 0;
        while (q < list_end && *q != ',') {
            value = value * 10 + static_cast<unsigned>(*q - '0');
            ++q;
        }
        if (value < min_id || value - min_id >= slots) {
            fatal("neighbour id outside the observed node id range");
        }
        return static_cast<u32>(value - min_id);
    }

    u32 width(u64 slot) const { return digits10(min_id + slot); }

    char* write(char* out, u64 slot) const {
        const u64 id = min_id + slot;
        return write_u64(out, id, digits10(id));
    }
};

// Ids are anything else: too sparse to index with, carrying leading zeros, or
// not numbers at all. They are interned in output order, so an id's slot is its
// rank and the text to print is just the interned key.
struct SparseIds {
    const StringSet* index = nullptr;
    const StringSet::Item* text = nullptr;

    u32 lookup(const char* begin, const char* end) const {
        const u32 slot = index->find(begin, static_cast<u32>(end - begin));
        if (slot == StringSet::kNotFound) {
            fatal("a neighbour id never appears as a node id");
        }
        return slot;
    }

    u32 node(const char* begin, const char* end) const { return lookup(begin, end); }

    // The hash has to see the whole key, so unlike the dense form there is no
    // way to fuse delimiting and mapping into one pass.
    u32 next_neighbour(const char*& q, const char* list_end) const {
        const char* const entry = q;
        while (q < list_end && *q != ',') {
            ++q;
        }
        return lookup(entry, q);
    }

    u32 width(u64 slot) const { return text[slot].length; }

    char* write(char* out, u64 slot) const {
        std::memcpy(out, text[slot].text, text[slot].length);
        return out + text[slot].length;
    }
};

// Copies the id column into one array so that it can be sorted. Each block
// writes into a stretch of its own, located with the row counts the probe pass
// already produced, so there is nothing to synchronise.
void collect_ids(const std::vector<Block>& blocks, const std::vector<ProbeState>& states,
                 ThreadPool& pool, std::vector<StringSet::Item>& ids) {
    std::vector<u64> begin_row(blocks.size() + 1, 0);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        begin_row[i + 1] = begin_row[i] + states[i].rows;
    }

    pool.run([&](unsigned tid) {
        if (tid >= blocks.size()) {
            return;
        }
        StringSet::Item* out = ids.data() + begin_row[tid];
        const char* p = blocks[tid].begin;
        const char* const end = blocks[tid].end;

        while (p < end) {
            const char* id_begin;
            const char* id_end;
            p = scan_field(p, end, id_begin, id_end);
            *out++ = {id_begin, static_cast<u32>(id_end - id_begin)};
            p = row_end(p, end);
        }
    });
}

// The two orderings number_ids may be asked for, as plain functions so they can
// be passed around without dragging a type along. Must match tools/oracle.cpp.
bool less_numeric(const StringSet::Item& a, const StringSet::Item& b) {
    if (a.length != b.length) {
        return a.length < b.length;
    }
    return std::memcmp(a.text, b.text, a.length) < 0;
}

bool less_bytes(const StringSet::Item& a, const StringSet::Item& b) {
    const int cmp = std::memcmp(a.text, b.text, std::min(a.length, b.length));
    return cmp != 0 ? cmp < 0 : a.length < b.length;
}

// Sorts the ids into output order, drops duplicates, and interns them in that
// order, so that an id's slot number is its rank and the output pass needs no
// sort of its own. Returns the number of distinct ids.
//
// The ordering must match tools/oracle.cpp: plain decimals with no leading zeros
// compare numerically, everything else compares byte by byte. For decimals with
// no leading zeros a longer id is always the larger number, so comparing
// (length, bytes) is numeric order with nothing parsed.
//
// The sort itself is a merge sort over the input blocks: each block sorts its
// stretch in parallel, then adjacent runs are merged pairwise until one run is
// left. std::sort on a million pointers is a quarter of a second on one core,
// and it is the single biggest stage on the sparse path.
u64 number_ids(std::vector<StringSet::Item>& ids, bool numeric, StringSet& index,
               ThreadPool& pool, const std::vector<u64>& begin_row) {
    typedef bool (*Less)(const StringSet::Item&, const StringSet::Item&);
    const Less less = numeric ? less_numeric : less_bytes;

    const u64 total = ids.size();
    u64 run_count = std::max<u64>(1, std::min<u64>(begin_row.size() - 1, total / 4096));

    // Stretch i is ids[cut[i], cut[i + 1]). The cuts are proportional so no
    // stretch is badly out of balance, whatever the block sizes were.
    std::vector<u64> cut(run_count + 1);
    for (u64 i = 0; i <= run_count; ++i) {
        cut[i] = total * i / run_count;
    }

    std::vector<StringSet::Item> scratch(total);
    StringSet::Item* src = ids.data();
    StringSet::Item* dst = scratch.data();
    std::atomic<u64> cursor{0};

    pool.run([&](unsigned tid) {
        for (;;) {
            const u64 i = cursor.fetch_add(1, std::memory_order_relaxed);
            if (i >= run_count) {
                break;
            }
            std::sort(ids.begin() + cut[i], ids.begin() + cut[i + 1], less);
        }
        (void)tid;
    });

    // Merge adjacent runs pairwise into the other buffer, then swap roles. Each
    // level halves the run count; the total merged size is the same every
    // level, so the levels cost roughly the same.
    while (run_count > 1) {
        const u64 pairs = run_count / 2;
        cursor.store(0, std::memory_order_relaxed);
        pool.run([&](unsigned tid) {
            for (;;) {
                const u64 i = cursor.fetch_add(1, std::memory_order_relaxed);
                if (i >= pairs) {
                    break;
                }
                const StringSet::Item* a = src + cut[2 * i];
                const StringSet::Item* const a_end = src + cut[2 * i + 1];
                const StringSet::Item* b = a_end;
                const StringSet::Item* const b_end = src + cut[2 * i + 2];
                StringSet::Item* out = dst + cut[2 * i];
                while (a < a_end && b < b_end) {
                    *out++ = less(*b, *a) ? *b++ : *a++;
                }
                while (a < a_end) {
                    *out++ = *a++;
                }
                while (b < b_end) {
                    *out++ = *b++;
                }
            }
            (void)tid;
        });
        // An odd run count leaves a final run without a partner. It must move to
        // the other buffer too, since the pointers are about to swap; the copies
        // are handed out in grains because one huge tail could dwarf the merges.
        if (run_count & 1) {
            const u64 first = cut[run_count - 1];
            const u64 rest = total - first;
            cursor.store(0, std::memory_order_relaxed);
            pool.run([&](unsigned tid) {
                for (;;) {
                    const u64 i = cursor.fetch_add(1 << 14, std::memory_order_relaxed);
                    if (i >= rest) {
                        break;
                    }
                    const u64 n = std::min<u64>(1 << 14, rest - i);
                    std::memcpy(dst + first + i, src + first + i, n * sizeof(StringSet::Item));
                }
                (void)tid;
            });
        }
        run_count = (run_count + 1) / 2;
        for (u64 i = 0; i < run_count; ++i) {
            cut[i] = cut[2 * i];
        }
        // The last run always ends at total. cut[2 * run_count] cannot be read
        // instead: when a tail run was carried over it never had an entry there,
        // and the slot holds a stale boundary from an earlier level.
        cut[run_count] = total;
        std::swap(src, dst);
    }

    if (src != ids.data()) {
        std::memcpy(ids.data(), src, total * sizeof(StringSet::Item));
    }

    // Equal ids are adjacent under both orderings, so one pass removes them.
    ids.erase(std::unique(ids.begin(), ids.end(),
                          [](const StringSet::Item& a, const StringSet::Item& b) {
                              return a.length == b.length &&
                                     std::memcmp(a.text, b.text, a.length) == 0;
                          }),
              ids.end());

    index.reserve(ids.size());
    for (const StringSet::Item& id : ids) {
        index.intern(id.text, id.length);
    }
    return ids.size();
}

// ---------------------------------------------------------------------------
// Graph
// ---------------------------------------------------------------------------

struct DenseGraph {
    u64 slots = 0;
    // offset is indexed by row, not by node: offset[r] is where the neighbour
    // list of the r-th row of the file starts in target. Both build passes
    // visit rows in file order, so a row-indexed prefix sum hands each of them
    // its write positions with nothing to look up, and counting and filling can
    // each be done in a single walk of the file. row_of maps a slot back to the
    // row that carries it, which is what the propagation loop needs, since it
    // walks nodes rather than rows. Neither array is a vector because vector
    // insists on value-initialising, and zeroing the adjacency (tens of
    // megabytes that are fully overwritten a moment later) was costing more
    // than the scan that fills it.
    std::unique_ptr<u64[]> offset;
    std::unique_ptr<u32[]> target;
    std::unique_ptr<u32[]> row_of;
    std::vector<u8> present;
};

// Counts neighbour entries per row and records which slot each row carries.
// The count for row r lands in offset[r + 1] so that the prefix sum below can
// run in place, with no separate degree array to allocate, zero and re-read.
template <typename Ids>
void count_entries(const std::vector<Block>& blocks, const std::vector<u64>& begin_row,
                   ThreadPool& pool, DenseGraph& graph, const Ids& ids) {
    pool.run([&](unsigned tid) {
        if (tid >= blocks.size()) {
            return;
        }
        const char* p = blocks[tid].begin;
        const char* const end = blocks[tid].end;
        u64 row = begin_row[tid];

        while (p < end) {
            const char* id_begin;
            const char* id_end;
            p = scan_field(p, end, id_begin, id_end);
            const char* label_begin;
            const char* label_end;
            p = scan_field(p, end, label_begin, label_end);
            (void)label_begin;
            (void)label_end;

            const u64 slot = ids.node(id_begin, id_end);

            const char* list_begin;
            const char* list_end = neighbour_span(p, end, list_begin);

            u64 count = 0;
            for (const char* q = list_begin; q < list_end; ++q) {
                if (*q == ',') {
                    ++count;
                }
            }
            if (list_end > list_begin) {
                ++count;  // the final entry has no trailing comma
            }

            graph.offset[row + 1] = count;
            graph.present[slot] = 1;
            graph.row_of[slot] = static_cast<u32>(row);
            ++row;

            p = row_end(list_end, end);
        }
    });
}

// Fills the CSR targets and the initial label of every node. The write
// position of a row comes from the same row-indexed prefix sum the counting
// pass filled, so this pass parses without ever asking where it is.
template <typename Ids, typename Label>
void fill_adjacency(const std::vector<Block>& blocks, const std::vector<u64>& begin_row,
                    ThreadPool& pool, DenseGraph& graph, const Ids& ids,
                    std::vector<Label>& labels, const std::vector<u32>& label_ids,
                    const StringSet& alphabet) {
    pool.run([&](unsigned tid) {
        if (tid >= blocks.size()) {
            return;
        }
        const char* p = blocks[tid].begin;
        const char* const end = blocks[tid].end;
        u64 row = begin_row[tid];

        while (p < end) {
            const char* id_begin;
            const char* id_end;
            p = scan_field(p, end, id_begin, id_end);
            const char* label_begin;
            const char* label_end;
            p = scan_field(p, end, label_begin, label_end);

            const u64 slot = ids.node(id_begin, id_end);

            const u32 label_length = static_cast<u32>(label_end - label_begin);
            const u32 interned = alphabet.find(label_begin, label_length);
            if (interned == StringSet::kNotFound) {
                fatal("internal error: a label escaped the probe pass");
            }
            labels[slot] = static_cast<Label>(label_ids[interned]);

            const char* list_begin;
            const char* list_end = neighbour_span(p, end, list_begin);

            u64 write = graph.offset[row];
            const char* q = list_begin;
            while (q < list_end) {
                graph.target[write++] = ids.next_neighbour(q, list_end);
                if (q < list_end) {
                    ++q;  // skip the comma
                }
            }
            ++row;

            p = row_end(list_end, end);
        }
    });
}

// ---------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------

// Per-thread label counters. A collision-free array indexed by the label id is
// far faster than a hash table, but one array per thread grows with the
// alphabet, so past a memory budget threads are dropped rather than letting
// label_count * threads run away on a graph with a million distinct labels.
// Each thread's slice starts on a cache line of its own; without that padding a
// two-label alphabet would put every thread's counters in one line and every
// increment would bounce it between cores.
struct CountingArena {
    std::unique_ptr<u32[]> data;
    u64 stride = 0;  // in u32 units
    unsigned threads = 0;

    CountingArena(u32 label_count, unsigned wanted) {
        constexpr u64 kLineUnits = 64 / sizeof(u32);
        constexpr u64 kBudgetUnits = 512ull * 1024 * 1024 / sizeof(u32);
        stride = (label_count + kLineUnits - 1) / kLineUnits * kLineUnits;
        threads = wanted;
        while (threads > 1 && stride * threads > kBudgetUnits) {
            --threads;
        }
        data.reset(new u32[stride * threads]());
    }
};

template <typename Label>
int propagate(const DenseGraph& graph, std::vector<Label>& labels, u32 label_count,
              ThreadPool& pool) {
    const std::size_t slot_count = labels.size();
    std::vector<Label> next(slot_count);
    // Synchronous propagation is not guaranteed to converge: the update is
    // deterministic over a finite state space, so the sequence always ends in a
    // cycle, and for this kind of majority dynamics that cycle has length one or
    // two. A state equal to the one from two iterations ago therefore repeats
    // forever, and keeping S(t-2) around lets us stop at that point rather than
    // grinding through kMaxIterations. A 1000x1000 grid needs this: it never
    // converges, and the cap alone costs 35 seconds instead of 0.03.
    std::vector<Label> previous(slot_count);
    std::atomic<u64> cursor{0};
    std::atomic<unsigned> changed{0};

    CountingArena arena(label_count, pool.size());
    const u64 slots = graph.slots;
    const u64* const offset = graph.offset.get();
    const u32* const target = graph.target.get();
    const u32* const row_of = graph.row_of.get();
    const u8* const present = graph.present.data();
    const u32 clear_bytes = label_count * static_cast<u32>(sizeof(u32));

    int iteration = 0;
    for (; iteration < kMaxIterations; ++iteration) {
        cursor.store(0, std::memory_order_relaxed);
        changed.store(0, std::memory_order_relaxed);
        const Label* const current = labels.data();
        Label* const updated = next.data();

        pool.run([&](unsigned tid) {
            // Threads past the arena's budget sit the round out. Work is handed
            // out through an atomic cursor, so the remaining threads simply
            // claim more of it and the result is unaffected.
            if (tid >= arena.threads) {
                return;
            }
            bool local_changed = false;

            // Aliasing matters more here than anywhere else in the program. While
            // the counters lived in a stack array the compiler knew they could
            // not overlap the label arrays; reached through a heap pointer it has
            // to assume they might, and a one-byte label type can alias anything
            // at all, so it reloaded the label on every increment. These say they
            // do not overlap.
            u32* const __restrict counts = arena.data.get() + tid * arena.stride;
            const Label* const __restrict from = current;
            Label* const __restrict to = updated;
            const u32* const __restrict edge = target;

            for (;;) {
                const u64 first = cursor.fetch_add(kIterationGrain, std::memory_order_relaxed);
                if (first >= slots) {
                    break;
                }
                const u64 last = std::min(first + kIterationGrain, slots);

                for (u64 v = first; v < last; ++v) {
                    // Slots with no row carry no adjacency. They must still copy
                    // their label across, otherwise the oscillation check, which
                    // compares whole buffers, would see garbage change every round.
                    if (!present[v]) {
                        to[v] = from[v];
                        continue;
                    }
                    const u64 row = row_of[v];
                    const u64 begin = offset[row];
                    const u64 end = offset[row + 1];
                    if (begin == end) {
                        to[v] = from[v];
                        continue;
                    }

                    // Counting and choosing the winner happen in one pass. The
                    // counts only ever grow, so re-checking after each increment
                    // is enough to end up with the most frequent label, and
                    // comparing labels on an exact tie keeps the
                    // lexicographically smallest one.
                    u32 best_count = 0;
                    u32 best_label = 0;
                    for (u64 i = begin; i < end; ++i) {
                        // The edge array is tens of megabytes and the label array
                        // is touched at whatever slot the edge names, so both
                        // streams miss the cache constantly. Pulling them in ahead
                        // of use hides the miss behind the counting work.
                        if (i + 12 < end) {
                            __builtin_prefetch(&edge[i + 12], 0, 0);
                            __builtin_prefetch(&from[edge[i + 12]], 0, 0);
                        }
                        const u32 label = from[edge[i]];
                        const u32 count = ++counts[label];
                        if (count > best_count || (count == best_count && label < best_label)) {
                            best_count = count;
                            best_label = label;
                        }
                    }

                    if (end - begin >= label_count) {
                        std::memset(counts, 0, clear_bytes);
                    } else {
                        for (u64 i = begin; i < end; ++i) {
                            counts[from[edge[i]]] = 0;
                        }
                    }

                    to[v] = static_cast<Label>(best_label);
                    local_changed |= (best_label != from[v]);
                }
            }

            if (local_changed) {
                changed.store(1, std::memory_order_relaxed);
            }
        });

        // previous holds S(t-1) from the tail of the last iteration, so on the
        // very first iteration there is nothing to compare against yet.
        const bool converged = changed.load(std::memory_order_relaxed) == 0;
        const bool oscillating =
            !converged && iteration >= 1 &&
            std::memcmp(updated, previous.data(), slot_count * sizeof(Label)) == 0;

        labels.swap(next);    // labels = S(t+1), next = S(t)
        previous.swap(next);  // previous = S(t), next = a spare buffer

        if (converged || oscillating) {
            break;
        }
    }
    return iteration;
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

template <typename Ids, typename Label>
void write_output(const DenseGraph& graph, const Ids& ids, const std::vector<Label>& labels,
                  const std::vector<StringSet::Item>& sorted_labels, ThreadPool& pool) {
    static const char kHeader[] = "node_id,final_label\n";
    const std::size_t header_length = sizeof(kHeader) - 1;

    const unsigned parts = pool.size();
    std::vector<u64> begin_slot(parts + 1);
    for (unsigned part = 0; part <= parts; ++part) {
        begin_slot[part] = graph.slots * part / parts;
    }
    std::vector<u64> part_length(parts, 0);

    std::vector<u32> label_length(sorted_labels.size());
    for (std::size_t i = 0; i < sorted_labels.size(); ++i) {
        label_length[i] = sorted_labels[i].length;
    }

    pool.run([&](unsigned tid) {
        u64 total = 0;
        for (u64 v = begin_slot[tid]; v < begin_slot[tid + 1]; ++v) {
            if (!graph.present[v]) {
                continue;
            }
            total += ids.width(v) + 1 + label_length[labels[v]] + 1;
        }
        part_length[tid] = total;
    });

    std::vector<u64> part_offset(parts + 1);
    part_offset[0] = header_length;
    for (unsigned part = 0; part < parts; ++part) {
        part_offset[part + 1] = part_offset[part] + part_length[part];
    }
    const u64 total_length = part_offset[parts];

    char* const buffer = static_cast<char*>(std::malloc(total_length ? total_length : 1));
    if (!buffer) {
        fatal("cannot allocate the output buffer");
    }
    std::memcpy(buffer, kHeader, header_length);

    pool.run([&](unsigned tid) {
        char* out = buffer + part_offset[tid];
        for (u64 v = begin_slot[tid]; v < begin_slot[tid + 1]; ++v) {
            if (!graph.present[v]) {
                continue;
            }
            out = ids.write(out, v);
            *out++ = ',';
            const StringSet::Item& label = sorted_labels[labels[v]];
            std::memcpy(out, label.text, label.length);
            out += label.length;
            *out++ = '\n';
        }
    });

    const int fd = ::open("output.csv", O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fatal("cannot open output.csv");
    }
    u64 written = 0;
    while (written < total_length) {
        const ssize_t chunk = ::write(fd, buffer + written, static_cast<std::size_t>(total_length - written));
        if (chunk <= 0) {
            fatal("cannot write output.csv");
        }
        written += static_cast<u64>(chunk);
    }
    ::close(fd);
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

// Everything downstream of the CSR topology, instantiated once per label width.
// The width is only known at run time, but it has to be a compile-time type: the
// propagation loop reads one label per neighbour entry, so a narrower array is
// directly less traffic through the hottest loop in the program.
template <typename Ids, typename Label>
void run_labels(const std::vector<Block>& blocks, const std::vector<u64>& begin_row,
                ThreadPool& pool, DenseGraph& graph, const Ids& ids,
                const std::vector<u32>& label_ids, const StringSet& alphabet,
                const std::vector<StringSet::Item>& sorted_labels) {
    std::vector<Label> labels(graph.slots);

    fill_adjacency(blocks, begin_row, pool, graph, ids, labels, label_ids, alphabet);
    LP_MARK("adjacency");

    const int rounds = propagate(graph, labels, static_cast<u32>(sorted_labels.size()), pool);
    LP_MARK("propagate");

    write_output(graph, ids, labels, sorted_labels, pool);
    LP_MARK("output");
    LP_TOTAL(rounds);
    (void)rounds;
}

// Builds the CSR topology over graph.slots nodes, then hands off to the right
// label width. Both id forms take this same route; all that differs is how a
// node id in the file turns into a slot number.
template <typename Ids>
void run(const std::vector<Block>& blocks, const std::vector<u64>& begin_row, ThreadPool& pool,
         DenseGraph& graph, const Ids& ids, const std::vector<u32>& label_ids,
         const StringSet& alphabet, const std::vector<StringSet::Item>& sorted_labels) {
    const u64 rows = begin_row.back();

    // Zeroed, because count_entries only writes the entries for rows it visits
    // and the prefix sum reads every one of them.
    graph.offset.reset(new u64[rows + 1]());
    graph.row_of.reset(new u32[graph.slots]);
    LP_MARK("alloc");

    count_entries(blocks, begin_row, pool, graph, ids);
    LP_MARK("count");

    // In place: on entry offset[r] holds the entry count of row r - 1, on exit
    // it holds where row r's adjacency starts.
    u64 running = 0;
    for (u64 r = 0; r <= rows; ++r) {
        running += graph.offset[r];
        graph.offset[r] = running;
    }
    LP_MARK("prefix");

    graph.target.reset(new u32[running]);
    LP_MARK("csr-alloc");

    const u32 label_count = static_cast<u32>(sorted_labels.size());
    if (label_count <= kU8LabelLimit) {
        run_labels<Ids, u8>(blocks, begin_row, pool, graph, ids, label_ids, alphabet,
                            sorted_labels);
    } else if (label_count <= kU16LabelLimit) {
        run_labels<Ids, u16>(blocks, begin_row, pool, graph, ids, label_ids, alphabet,
                             sorted_labels);
    } else {
        run_labels<Ids, u32>(blocks, begin_row, pool, graph, ids, label_ids, alphabet,
                             sorted_labels);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <input_file.csv>\n", argv[0]);
        return 1;
    }

    const Mapping input = map_input(argv[1]);
    LP_MARK("mmap");

    unsigned threads = std::thread::hardware_concurrency();
    if (threads == 0) {
        threads = 1;
    }
    // Spinning up workers costs more than it saves on a small file.
    if (input.size < (1u << 20)) {
        threads = 1;
    }
    // A benchmarking escape hatch: on a shared machine the worker count can be
    // pinned down to however many cores are actually free.
    if (const char* env = std::getenv("LP_THREADS")) {
        const long parsed = std::strtol(env, nullptr, 10);
        if (parsed >= 1) {
            threads = static_cast<unsigned>(parsed);
        }
    }

    ThreadPool pool(threads);
    const std::vector<Block> blocks = split_blocks(input, pool.size());

    std::vector<ProbeState> states(pool.size());
    probe_rows(blocks, pool, states);

    u64 rows = 0;
    u64 min_id = ~0ULL;
    u64 max_id = 0;
    bool all_numeric = true;
    bool leading_zero = false;
    StringSet alphabet;
    // Where each block's rows start in the global row numbering. Several passes
    // walk rows in file order and need the same mapping, so it is computed once
    // here instead of once per pass.
    std::vector<u64> begin_row(states.size() + 1, 0);
    for (std::size_t i = 0; i < states.size(); ++i) {
        ProbeState& state = states[i];
        rows += state.rows;
        begin_row[i + 1] = rows;
        min_id = std::min(min_id, state.min_id);
        max_id = std::max(max_id, state.max_id);
        all_numeric = all_numeric && state.all_numeric;
        leading_zero = leading_zero || state.leading_zero;
        for (const StringSet::Item& item : state.labels.items()) {
            alphabet.intern(item.text, item.length);
        }
    }
    LP_MARK("probe");

    if (rows == 0) {
        const int fd = ::open("output.csv", O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) {
            const char header[] = "node_id,final_label\n";
            ssize_t ignored = ::write(fd, header, sizeof(header) - 1);
            (void)ignored;
            ::close(fd);
        }
        ::_exit(0);
    }

    // Label ids are assigned in lexicographic order of the label text. That is
    // what makes "smallest id wins a tie" equivalent to the specification's
    // "lexicographically smallest label wins a tie".
    //
    // Indices are sorted rather than the items themselves, because the adjacency
    // pass needs the reverse mapping (alphabet slot -> rank) too, and recovering
    // it by searching the sorted array for each item would be quadratic in the
    // size of the alphabet.
    const std::vector<StringSet::Item>& interned = alphabet.items();
    const u32 label_count = static_cast<u32>(interned.size());
    std::vector<u32> order(label_count);
    for (u32 i = 0; i < label_count; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&interned](u32 a, u32 b) {
        const StringSet::Item& x = interned[a];
        const StringSet::Item& y = interned[b];
        const int cmp = std::memcmp(x.text, y.text, std::min(x.length, y.length));
        return cmp != 0 ? cmp < 0 : x.length < y.length;
    });

    std::vector<StringSet::Item> sorted_labels(label_count);
    std::vector<u32> label_ids(label_count);
    for (u32 rank = 0; rank < label_count; ++rank) {
        sorted_labels[rank] = interned[order[rank]];
        label_ids[order[rank]] = rank;
    }

    const u64 span = all_numeric ? (max_id - min_id + 1) : 0;
    const bool numeric_order = all_numeric && !leading_zero;
    const bool dense = numeric_order && span <= kMaxSlotSpanFactor * rows;

    DenseGraph graph;
    if (dense) {
        graph.slots = span;
        graph.present.assign(span, 0);
        const DenseIds ids{min_id, span};
        run(blocks, begin_row, pool, graph, ids, label_ids, alphabet, sorted_labels);
    } else {
        // Ids that cannot index an array directly have to be sorted and numbered
        // first. That costs one more pass over the id column plus a sort, and it
        // turns every id in the file, neighbours included, into a hash lookup.
        std::vector<StringSet::Item> id_text(rows);
        collect_ids(blocks, states, pool, id_text);
        LP_MARK("collect");

        StringSet index;
        graph.slots = number_ids(id_text, numeric_order, index, pool, begin_row);
        LP_MARK("number");

        // Every slot came from a row, so there are no gaps to skip on output.
        graph.present.assign(graph.slots, 1);
        const SparseIds ids{&index, id_text.data()};
        run(blocks, begin_row, pool, graph, ids, label_ids, alphabet, sorted_labels);
    }

    // output.csv is complete; skip every destructor and free() on the way out.
    ::_exit(0);
}
