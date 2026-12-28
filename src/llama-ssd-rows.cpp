#include "llama-ssd-rows.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

struct llama_ssd_rows::impl {
    size_t page_size = 16384;
    uint64_t page_origin = 0;
    struct page { uint64_t offset; std::vector<uint8_t> data; };
    int fd = -1;
    uint64_t offset, end, file_size;
    int64_t columns, rows;
    size_t row_bytes, capacity;
    ggml_to_float_t decode;
    mutable std::mutex mutex;
    std::list<page> lru;
    std::unordered_map<uint64_t, std::list<page>::iterator> pages;
    uint64_t reads = 0;

    ~impl() { if (fd >= 0) close(fd); }

    page & reserve(uint64_t pos, bool & miss) {
        const uint64_t aligned = page_origin + (pos - page_origin) / page_size * page_size;
        auto found = pages.find(aligned);
        if (found != pages.end()) {
            miss = false;
            lru.splice(lru.begin(), lru, found->second);
            return *lru.begin();
        }
        // Reuse the evicted allocation to keep cache memory bounded even during misses.
        if (lru.size() == capacity) {
            pages.erase(lru.back().offset);
            lru.splice(lru.begin(), lru, std::prev(lru.end()));
        } else {
            lru.push_front({0, std::vector<uint8_t>(page_size)});
        }
        auto & p = lru.front();
        p.offset = aligned;
        pages.emplace(aligned, lru.begin());
        miss = true;
        return p;
    }

    size_t load(page & p) const {
        const size_t size = std::min<uint64_t>(page_size, file_size - p.offset);
        size_t done = 0;
        while (done < size) {
            ssize_t n = pread(fd, p.data.data() + done, size - done, p.offset + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return 0;
            done += size_t(n);
        }
        return done;
    }

    void finish(page & p, size_t bytes) {
        if (!bytes) {
            auto it = pages.find(p.offset);
            lru.erase(it->second);
            pages.erase(it);
            throw std::runtime_error("PLE SSD read failed or file was truncated");
        }
        reads += bytes;
    }

    const page & get(uint64_t pos) {
        bool miss;
        auto & p = reserve(pos, miss);
        if (miss) finish(p, load(p));
        return p;
    }

#ifdef __APPLE__
    static constexpr size_t gather_rows = 256;

    // At most two pages per row. The mutex and the batch bound keep every
    // reserved page in the LRU until all the disjoint reads have finished.
    void gather(const int32_t * ids, size_t count) {
        struct batch {
            impl * reader;
            page * targets[2*gather_rows];
            size_t sizes[2*gather_rows];
        } work{this, {}, {}};
        size_t n = 0;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t start = offset + uint64_t(ids[i])*row_bytes;
            for (uint64_t pos = start; pos < start + row_bytes;) {
                bool miss;
                auto & p = reserve(pos, miss);
                if (miss) work.targets[n++] = &p;
                pos = p.offset + page_size;
            }
        }
        if (!n) return;
        dispatch_apply_f(n, DISPATCH_APPLY_AUTO, &work, [](void * ctx, size_t i) {
            auto & b = *static_cast<batch *>(ctx);
            b.sizes[i] = b.reader->load(*b.targets[i]);
        });
        for (size_t i = 0; i < n; ++i) {
            if (!work.sizes[i]) {
                // Never expose partially filled pages to a later request.
                pages.clear();
                lru.clear();
                throw std::runtime_error("PLE SSD read failed or file was truncated");
            }
            reads += work.sizes[i];
        }
    }
#endif
};

llama_ssd_rows::llama_ssd_rows(int fd, uint64_t offset, ggml_type type, int64_t columns,
                             int64_t rows, size_t cache_bytes) : pimpl(new impl) {
    auto & p = *pimpl;
    if (columns <= 0 || rows <= 0 || cache_bytes < p.page_size ||
        type < 0 || type >= GGML_TYPE_COUNT || columns % ggml_blck_size(type)) {
        throw std::invalid_argument("invalid PLE SSD row geometry or cache budget");
    }
    p.row_bytes = ggml_row_size(type, columns);
    if (uint64_t(rows) > (std::numeric_limits<uint64_t>::max() - offset) / p.row_bytes) {
        throw std::invalid_argument("PLE SSD tensor extent overflows");
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 0 || offset + uint64_t(rows)*p.row_bytes > uint64_t(st.st_size)) {
        throw std::invalid_argument("PLE SSD tensor exceeds source file");
    }
    p.decode = ggml_get_type_traits(type)->to_float;
    if (!p.decode && type != GGML_TYPE_F32) throw std::invalid_argument("unsupported PLE SSD type");
    p.offset = offset; p.end = offset + uint64_t(rows)*p.row_bytes; p.file_size = st.st_size;
    // Qwen4 and HY Flash hash each head into a separate part of the BF16 table.
    // Neighbouring rows rarely share a request, so cache just the selected row.
    if (type == GGML_TYPE_BF16 && (columns == 128 || columns == 96)) {
        p.page_size = p.row_bytes;
        p.page_origin = offset;
    }
    p.columns = columns; p.rows = rows; p.capacity = cache_bytes / p.page_size;
    p.fd = dup(fd);
    if (p.fd < 0) throw std::runtime_error("cannot duplicate PLE SSD descriptor");
#ifdef __APPLE__
    if (fcntl(p.fd, F_NOCACHE, 1) != 0 || fcntl(p.fd, F_RDAHEAD, 0) != 0) {
        throw std::runtime_error("cannot disable filesystem caching for PLE SSD reads");
    }
#endif
}

llama_ssd_rows::~llama_ssd_rows() = default;

void llama_ssd_rows::read_rows(const int32_t * ids, size_t count, float * output) {
    auto & p = *pimpl;
    if (count && (!ids || !output)) throw std::invalid_argument("null PLE SSD input/output");
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] < 0 || ids[i] >= p.rows) throw std::out_of_range("PLE SSD row index");
    }
    std::lock_guard<std::mutex> lock(p.mutex);
    std::vector<uint8_t> row(p.row_bytes);
#ifdef __APPLE__
    const size_t batch = std::min(p.capacity/2, impl::gather_rows);
#endif
    for (size_t i = 0; i < count; ++i) {
#ifdef __APPLE__
        if (p.capacity >= 32 && p.row_bytes <= p.page_size && i % batch == 0) {
            p.gather(ids + i, std::min(batch, count - i));
        }
#endif
        const uint64_t pos = p.offset + uint64_t(ids[i])*p.row_bytes;
        size_t done = 0;
        while (done < p.row_bytes) {
            const auto & page = p.get(pos + done);
            const size_t within = pos + done - page.offset;
            const size_t n = std::min(p.row_bytes - done, p.page_size - within);
            memcpy(row.data() + done, page.data.data() + within, n);
            done += n;
        }
        if (p.decode) p.decode(row.data(), output + i*p.columns, p.columns);
        else memcpy(output + i*p.columns, row.data(), p.row_bytes);
    }
}
size_t llama_ssd_rows::cached_bytes() const {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    return pimpl->lru.size()*pimpl->page_size;
}
uint64_t llama_ssd_rows::bytes_read() const {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    return pimpl->reads;
}
