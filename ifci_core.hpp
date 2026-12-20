#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <limits>
#if defined(__linux__)
#include <malloc.h>
#endif

namespace ifci {

struct BlasLapackAPI {
    void (*dsyevd)(char *jobz, char *uplo, int *n, double *a, int *lda, double *w, double *work, int *lwork, int *iwork, int *liwork, int *info);
    void (*ssyevd)(char *jobz, char *uplo, int *n, float *a, int *lda, float *w, float *work, int *lwork, int *iwork, int *liwork, int *info);
};

// Stack-first, uninitialized-chunk scratch arena (zero global state, zero cold page-fault waste).
struct ScratchArena {
    static constexpr size_t STACK_BYTES = 65536; // 64 KiB inline on stack
    struct Chunk {
        Chunk *prev;
        Chunk *next;
        size_t cap;
        size_t off;
        uint8_t *data;
        void *raw;
    };

    alignas(64) uint8_t stack_buf[STACK_BYTES];
    Chunk base_chunk;
    Chunk *cur;

    ScratchArena() noexcept {
#if defined(__linux__)
        mallopt(M_MMAP_THRESHOLD, 2 * 1024 * 1024);
        mallopt(M_TRIM_THRESHOLD, -1);
#endif
        base_chunk.prev = nullptr;
        base_chunk.next = nullptr;
        base_chunk.cap = STACK_BYTES;
        base_chunk.off = 0;
        base_chunk.data = stack_buf;
        base_chunk.raw = nullptr;
        cur = &base_chunk;
    }

    ~ScratchArena() noexcept {
        Chunk *c = base_chunk.next;
        while (c != nullptr) {
            Chunk *nx = c->next;
            std::free(c->raw);
            std::free(c);
            c = nx;
        }
    }

    ScratchArena(const ScratchArena &) = delete;
    ScratchArena &operator=(const ScratchArena &) = delete;

    struct Mark {
        Chunk *chunk;
        size_t off;
    };

    Mark mark() const noexcept { return {cur, cur->off}; }

    void restore(Mark m) noexcept {
        cur = m.chunk;
        cur->off = m.off;
    }

    template <typename T>
    T *alloc(size_t count) noexcept {
        if (count == 0) count = 1;
        size_t bytes = count * sizeof(T);
        size_t aligned_off = (cur->off + 63ULL) & ~63ULL;
        if (aligned_off + bytes <= cur->cap) {
            cur->off = aligned_off + bytes;
            return reinterpret_cast<T *>(cur->data + aligned_off);
        }
        for (Chunk *nx = cur->next; nx != nullptr; nx = nx->next) {
            if (nx->cap >= bytes) {
                nx->off = bytes;
                cur = nx;
                return reinterpret_cast<T *>(nx->data);
            }
        }
        size_t new_cap = (bytes <= 786432ULL) ? 786432ULL : ((bytes + 63ULL) & ~63ULL);
        Chunk *nc = static_cast<Chunk *>(std::malloc(sizeof(Chunk)));
        void *raw = std::malloc(new_cap + 64ULL);
        uint8_t *nd = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(raw) + 63ULL) & ~63ULL);
        nc->cap = new_cap;
        nc->off = bytes;
        nc->data = nd;
        nc->raw = raw;
        nc->prev = cur;
        nc->next = cur->next;
        if (cur->next) cur->next->prev = nc;
        cur->next = nc;
        cur = nc;
        return reinterpret_cast<T *>(nd);
    }

    template <typename T>
    T *alloc_zero(size_t count) noexcept {
        T *p = alloc<T>(count);
        std::memset(p, 0, count * sizeof(T));
        return p;
    }
};

struct ArenaScope {
    ScratchArena &arena;
    ScratchArena::Mark m;
    explicit ArenaScope(ScratchArena &a) noexcept : arena(a), m(a.mark()) {}
    ~ArenaScope() noexcept { arena.restore(m); }
};

inline double hsum_pd(__m256d v) noexcept {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_add_sd(lo, sh));
}

inline float hsum_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

inline __m128 hsum4_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) noexcept {
    __m256 t0 = _mm256_hadd_ps(v0, v1);
    __m256 t1 = _mm256_hadd_ps(v2, v3);
    __m256 s = _mm256_hadd_ps(t0, t1);
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

#if defined(__GNUC__) || defined(__clang__)
#define IFCI_NOINLINE __attribute__((noinline))
#define IFCI_COLD __attribute__((cold, noinline, optimize("Os")))
#else
#define IFCI_NOINLINE
#define IFCI_COLD
#endif

// --- Pure C++20 AVX2+FMA Cache-Blocked Linear Algebra Kernels (zero OpenBLAS cold-start latency) ---

IFCI_NOINLINE inline void sgemm_nn_ld(
    const BlasLapackAPI &, int m, int n, int k,
    float alpha, const float *A, int lda, const float *B, int ldb,
    float beta, float *C, int ldc, int64_t &flops
) noexcept {
    if (m <= 0 || n <= 0) return;
    flops += 2LL * m * n * k + (beta != 0.0f ? int64_t(m) * n : 0LL);
    if (k <= 0) {
        if (beta == 0.0f) {
            for (int i = 0; i < m; ++i) std::memset(C + size_t(i) * ldc, 0, size_t(n) * sizeof(float));
        } else if (beta != 1.0f) {
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < n; ++j) C[size_t(i) * ldc + j] *= beta;
        }
        return;
    }
    constexpr int MC = 96, NC = 96, KC = 128;
    const __m256 valpha = _mm256_set1_ps(alpha);
    for (int jc = 0; jc < n; jc += NC) {
        int j1 = std::min(n, jc + NC);
        for (int pc = 0; pc < k; pc += KC) {
            int p1 = std::min(k, pc + KC);
            float beta_eff = (pc == 0) ? beta : 1.0f;
            bool init_zero = (beta_eff == 0.0f);
            __m256 vbeta = _mm256_set1_ps(beta_eff);
            for (int ic = 0; ic < m; ic += MC) {
                int i1 = std::min(m, ic + MC);
                int i = ic;
                for (; i + 6 <= i1; i += 6) {
                    const float *a0p = A + size_t(i + 0) * lda, *a1p = A + size_t(i + 1) * lda;
                    const float *a2p = A + size_t(i + 2) * lda, *a3p = A + size_t(i + 3) * lda;
                    const float *a4p = A + size_t(i + 4) * lda, *a5p = A + size_t(i + 5) * lda;
                    float *c0p = C + size_t(i + 0) * ldc, *c1p = C + size_t(i + 1) * ldc;
                    float *c2p = C + size_t(i + 2) * ldc, *c3p = C + size_t(i + 3) * ldc;
                    float *c4p = C + size_t(i + 4) * ldc, *c5p = C + size_t(i + 5) * ldc;
                    int j = jc;
                    for (; j + 16 <= j1; j += 16) {
                        __m256 c00=_mm256_setzero_ps(), c01=_mm256_setzero_ps(), c10=_mm256_setzero_ps(), c11=_mm256_setzero_ps();
                        __m256 c20=_mm256_setzero_ps(), c21=_mm256_setzero_ps(), c30=_mm256_setzero_ps(), c31=_mm256_setzero_ps();
                        __m256 c40=_mm256_setzero_ps(), c41=_mm256_setzero_ps(), c50=_mm256_setzero_ps(), c51=_mm256_setzero_ps();
                        for (int p = pc; p < p1; ++p) {
                            const float *bp = B + size_t(p) * ldb + j;
                            __m256 b0 = _mm256_loadu_ps(bp), b1 = _mm256_loadu_ps(bp + 8), aa;
                            aa=_mm256_set1_ps(a0p[p]); c00=_mm256_fmadd_ps(aa,b0,c00); c01=_mm256_fmadd_ps(aa,b1,c01);
                            aa=_mm256_set1_ps(a1p[p]); c10=_mm256_fmadd_ps(aa,b0,c10); c11=_mm256_fmadd_ps(aa,b1,c11);
                            aa=_mm256_set1_ps(a2p[p]); c20=_mm256_fmadd_ps(aa,b0,c20); c21=_mm256_fmadd_ps(aa,b1,c21);
                            aa=_mm256_set1_ps(a3p[p]); c30=_mm256_fmadd_ps(aa,b0,c30); c31=_mm256_fmadd_ps(aa,b1,c31);
                            aa=_mm256_set1_ps(a4p[p]); c40=_mm256_fmadd_ps(aa,b0,c40); c41=_mm256_fmadd_ps(aa,b1,c41);
                            aa=_mm256_set1_ps(a5p[p]); c50=_mm256_fmadd_ps(aa,b0,c50); c51=_mm256_fmadd_ps(aa,b1,c51);
                        }
                        if (init_zero) {
                            _mm256_storeu_ps(c0p+j,_mm256_mul_ps(valpha,c00)); _mm256_storeu_ps(c0p+j+8,_mm256_mul_ps(valpha,c01));
                            _mm256_storeu_ps(c1p+j,_mm256_mul_ps(valpha,c10)); _mm256_storeu_ps(c1p+j+8,_mm256_mul_ps(valpha,c11));
                            _mm256_storeu_ps(c2p+j,_mm256_mul_ps(valpha,c20)); _mm256_storeu_ps(c2p+j+8,_mm256_mul_ps(valpha,c21));
                            _mm256_storeu_ps(c3p+j,_mm256_mul_ps(valpha,c30)); _mm256_storeu_ps(c3p+j+8,_mm256_mul_ps(valpha,c31));
                            _mm256_storeu_ps(c4p+j,_mm256_mul_ps(valpha,c40)); _mm256_storeu_ps(c4p+j+8,_mm256_mul_ps(valpha,c41));
                            _mm256_storeu_ps(c5p+j,_mm256_mul_ps(valpha,c50)); _mm256_storeu_ps(c5p+j+8,_mm256_mul_ps(valpha,c51));
                        } else if (beta_eff == 1.0f) {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_loadu_ps(c0p+j))); _mm256_storeu_ps(c0p+j+8,_mm256_fmadd_ps(valpha,c01,_mm256_loadu_ps(c0p+j+8)));
                            _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_loadu_ps(c1p+j))); _mm256_storeu_ps(c1p+j+8,_mm256_fmadd_ps(valpha,c11,_mm256_loadu_ps(c1p+j+8)));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_loadu_ps(c2p+j))); _mm256_storeu_ps(c2p+j+8,_mm256_fmadd_ps(valpha,c21,_mm256_loadu_ps(c2p+j+8)));
                            _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_loadu_ps(c3p+j))); _mm256_storeu_ps(c3p+j+8,_mm256_fmadd_ps(valpha,c31,_mm256_loadu_ps(c3p+j+8)));
                            _mm256_storeu_ps(c4p+j,_mm256_fmadd_ps(valpha,c40,_mm256_loadu_ps(c4p+j))); _mm256_storeu_ps(c4p+j+8,_mm256_fmadd_ps(valpha,c41,_mm256_loadu_ps(c4p+j+8)));
                            _mm256_storeu_ps(c5p+j,_mm256_fmadd_ps(valpha,c50,_mm256_loadu_ps(c5p+j))); _mm256_storeu_ps(c5p+j+8,_mm256_fmadd_ps(valpha,c51,_mm256_loadu_ps(c5p+j+8)));
                        } else {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j)))); _mm256_storeu_ps(c0p+j+8,_mm256_fmadd_ps(valpha,c01,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j+8))));
                            _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j)))); _mm256_storeu_ps(c1p+j+8,_mm256_fmadd_ps(valpha,c11,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j+8))));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j)))); _mm256_storeu_ps(c2p+j+8,_mm256_fmadd_ps(valpha,c21,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j+8))));
                            _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j)))); _mm256_storeu_ps(c3p+j+8,_mm256_fmadd_ps(valpha,c31,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j+8))));
                            _mm256_storeu_ps(c4p+j,_mm256_fmadd_ps(valpha,c40,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c4p+j)))); _mm256_storeu_ps(c4p+j+8,_mm256_fmadd_ps(valpha,c41,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c4p+j+8))));
                            _mm256_storeu_ps(c5p+j,_mm256_fmadd_ps(valpha,c50,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c5p+j)))); _mm256_storeu_ps(c5p+j+8,_mm256_fmadd_ps(valpha,c51,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c5p+j+8))));
                        }
                    }
                    for (; j + 8 <= j1; j += 8) {
                        __m256 c00=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c20=_mm256_setzero_ps(),c30=_mm256_setzero_ps(),c40=_mm256_setzero_ps(),c50=_mm256_setzero_ps();
                        for (int p = pc; p < p1; ++p) {
                            __m256 b0 = _mm256_loadu_ps(B + size_t(p) * ldb + j);
                            c00=_mm256_fmadd_ps(_mm256_set1_ps(a0p[p]),b0,c00); c10=_mm256_fmadd_ps(_mm256_set1_ps(a1p[p]),b0,c10);
                            c20=_mm256_fmadd_ps(_mm256_set1_ps(a2p[p]),b0,c20); c30=_mm256_fmadd_ps(_mm256_set1_ps(a3p[p]),b0,c30);
                            c40=_mm256_fmadd_ps(_mm256_set1_ps(a4p[p]),b0,c40); c50=_mm256_fmadd_ps(_mm256_set1_ps(a5p[p]),b0,c50);
                        }
                        if (init_zero) {
                            _mm256_storeu_ps(c0p+j,_mm256_mul_ps(valpha,c00)); _mm256_storeu_ps(c1p+j,_mm256_mul_ps(valpha,c10));
                            _mm256_storeu_ps(c2p+j,_mm256_mul_ps(valpha,c20)); _mm256_storeu_ps(c3p+j,_mm256_mul_ps(valpha,c30));
                            _mm256_storeu_ps(c4p+j,_mm256_mul_ps(valpha,c40)); _mm256_storeu_ps(c5p+j,_mm256_mul_ps(valpha,c50));
                        } else if (beta_eff == 1.0f) {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_loadu_ps(c0p+j))); _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_loadu_ps(c1p+j)));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_loadu_ps(c2p+j))); _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_loadu_ps(c3p+j)));
                            _mm256_storeu_ps(c4p+j,_mm256_fmadd_ps(valpha,c40,_mm256_loadu_ps(c4p+j))); _mm256_storeu_ps(c5p+j,_mm256_fmadd_ps(valpha,c50,_mm256_loadu_ps(c5p+j)));
                        } else {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j)))); _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j))));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j)))); _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j))));
                            _mm256_storeu_ps(c4p+j,_mm256_fmadd_ps(valpha,c40,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c4p+j)))); _mm256_storeu_ps(c5p+j,_mm256_fmadd_ps(valpha,c50,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c5p+j))));
                        }
                    }
                    for (; j < j1; ++j) {
                        float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0;
                        for (int p = pc; p < p1; ++p) { float bp = B[size_t(p)*ldb+j]; s0+=a0p[p]*bp; s1+=a1p[p]*bp; s2+=a2p[p]*bp; s3+=a3p[p]*bp; s4+=a4p[p]*bp; s5+=a5p[p]*bp; }
                        if (init_zero) { c0p[j]=alpha*s0; c1p[j]=alpha*s1; c2p[j]=alpha*s2; c3p[j]=alpha*s3; c4p[j]=alpha*s4; c5p[j]=alpha*s5; }
                        else { c0p[j]=beta_eff*c0p[j]+alpha*s0; c1p[j]=beta_eff*c1p[j]+alpha*s1; c2p[j]=beta_eff*c2p[j]+alpha*s2; c3p[j]=beta_eff*c3p[j]+alpha*s3; c4p[j]=beta_eff*c4p[j]+alpha*s4; c5p[j]=beta_eff*c5p[j]+alpha*s5; }
                    }
                }
                for (; i + 4 <= i1; i += 4) {
                    const float *a0p = A + size_t(i + 0) * lda;
                    const float *a1p = A + size_t(i + 1) * lda;
                    const float *a2p = A + size_t(i + 2) * lda;
                    const float *a3p = A + size_t(i + 3) * lda;
                    float *c0p = C + size_t(i + 0) * ldc;
                    float *c1p = C + size_t(i + 1) * ldc;
                    float *c2p = C + size_t(i + 2) * ldc;
                    float *c3p = C + size_t(i + 3) * ldc;
                    int j = jc;
                    for (; j + 16 <= j1; j += 16) {
                        __m256 c00=_mm256_setzero_ps(), c01=_mm256_setzero_ps(), c10=_mm256_setzero_ps(), c11=_mm256_setzero_ps();
                        __m256 c20=_mm256_setzero_ps(), c21=_mm256_setzero_ps(), c30=_mm256_setzero_ps(), c31=_mm256_setzero_ps();
                        for (int p = pc; p < p1; ++p) {
                            const float *bp = B + size_t(p) * ldb + j;
                            __m256 b0 = _mm256_loadu_ps(bp), b1 = _mm256_loadu_ps(bp + 8);
                            __m256 aa;
                            aa=_mm256_set1_ps(a0p[p]); c00=_mm256_fmadd_ps(aa,b0,c00); c01=_mm256_fmadd_ps(aa,b1,c01);
                            aa=_mm256_set1_ps(a1p[p]); c10=_mm256_fmadd_ps(aa,b0,c10); c11=_mm256_fmadd_ps(aa,b1,c11);
                            aa=_mm256_set1_ps(a2p[p]); c20=_mm256_fmadd_ps(aa,b0,c20); c21=_mm256_fmadd_ps(aa,b1,c21);
                            aa=_mm256_set1_ps(a3p[p]); c30=_mm256_fmadd_ps(aa,b0,c30); c31=_mm256_fmadd_ps(aa,b1,c31);
                        }
                        if (init_zero) {
                            _mm256_storeu_ps(c0p+j,_mm256_mul_ps(valpha,c00)); _mm256_storeu_ps(c0p+j+8,_mm256_mul_ps(valpha,c01));
                            _mm256_storeu_ps(c1p+j,_mm256_mul_ps(valpha,c10)); _mm256_storeu_ps(c1p+j+8,_mm256_mul_ps(valpha,c11));
                            _mm256_storeu_ps(c2p+j,_mm256_mul_ps(valpha,c20)); _mm256_storeu_ps(c2p+j+8,_mm256_mul_ps(valpha,c21));
                            _mm256_storeu_ps(c3p+j,_mm256_mul_ps(valpha,c30)); _mm256_storeu_ps(c3p+j+8,_mm256_mul_ps(valpha,c31));
                        } else if (beta_eff == 1.0f) {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_loadu_ps(c0p+j))); _mm256_storeu_ps(c0p+j+8,_mm256_fmadd_ps(valpha,c01,_mm256_loadu_ps(c0p+j+8)));
                            _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_loadu_ps(c1p+j))); _mm256_storeu_ps(c1p+j+8,_mm256_fmadd_ps(valpha,c11,_mm256_loadu_ps(c1p+j+8)));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_loadu_ps(c2p+j))); _mm256_storeu_ps(c2p+j+8,_mm256_fmadd_ps(valpha,c21,_mm256_loadu_ps(c2p+j+8)));
                            _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_loadu_ps(c3p+j))); _mm256_storeu_ps(c3p+j+8,_mm256_fmadd_ps(valpha,c31,_mm256_loadu_ps(c3p+j+8)));
                        } else {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j)))); _mm256_storeu_ps(c0p+j+8,_mm256_fmadd_ps(valpha,c01,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j+8))));
                            _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j)))); _mm256_storeu_ps(c1p+j+8,_mm256_fmadd_ps(valpha,c11,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j+8))));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j)))); _mm256_storeu_ps(c2p+j+8,_mm256_fmadd_ps(valpha,c21,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j+8))));
                            _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j)))); _mm256_storeu_ps(c3p+j+8,_mm256_fmadd_ps(valpha,c31,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j+8))));
                        }
                    }
                    for (; j + 8 <= j1; j += 8) {
                        __m256 c00=_mm256_setzero_ps(), c10=_mm256_setzero_ps(), c20=_mm256_setzero_ps(), c30=_mm256_setzero_ps();
                        for (int p = pc; p < p1; ++p) {
                            __m256 b0 = _mm256_loadu_ps(B + size_t(p) * ldb + j);
                            c00=_mm256_fmadd_ps(_mm256_set1_ps(a0p[p]),b0,c00); c10=_mm256_fmadd_ps(_mm256_set1_ps(a1p[p]),b0,c10);
                            c20=_mm256_fmadd_ps(_mm256_set1_ps(a2p[p]),b0,c20); c30=_mm256_fmadd_ps(_mm256_set1_ps(a3p[p]),b0,c30);
                        }
                        if (init_zero) {
                            _mm256_storeu_ps(c0p+j,_mm256_mul_ps(valpha,c00)); _mm256_storeu_ps(c1p+j,_mm256_mul_ps(valpha,c10));
                            _mm256_storeu_ps(c2p+j,_mm256_mul_ps(valpha,c20)); _mm256_storeu_ps(c3p+j,_mm256_mul_ps(valpha,c30));
                        } else if (beta_eff == 1.0f) {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_loadu_ps(c0p+j))); _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_loadu_ps(c1p+j)));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_loadu_ps(c2p+j))); _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_loadu_ps(c3p+j)));
                        } else {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j)))); _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j))));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j)))); _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j))));
                        }
                    }
                    for (; j < j1; ++j) {
                        float s0=0,s1=0,s2=0,s3=0;
                        for (int p = pc; p < p1; ++p) { float bp = B[size_t(p)*ldb+j]; s0+=a0p[p]*bp; s1+=a1p[p]*bp; s2+=a2p[p]*bp; s3+=a3p[p]*bp; }
                        if (init_zero) { c0p[j]=alpha*s0; c1p[j]=alpha*s1; c2p[j]=alpha*s2; c3p[j]=alpha*s3; }
                        else { c0p[j]=beta_eff*c0p[j]+alpha*s0; c1p[j]=beta_eff*c1p[j]+alpha*s1; c2p[j]=beta_eff*c2p[j]+alpha*s2; c3p[j]=beta_eff*c3p[j]+alpha*s3; }
                    }
                }
                for (; i < i1; ++i) {
                    const float *ap = A + size_t(i) * lda;
                    float *cp = C + size_t(i) * ldc;
                    int j = jc;
                    for (; j + 8 <= j1; j += 8) {
                        __m256 c0 = _mm256_setzero_ps();
                        for (int p = pc; p < p1; ++p) c0 = _mm256_fmadd_ps(_mm256_set1_ps(ap[p]), _mm256_loadu_ps(B + size_t(p)*ldb + j), c0);
                        if (init_zero) _mm256_storeu_ps(cp+j,_mm256_mul_ps(valpha,c0));
                        else if (beta_eff == 1.0f) _mm256_storeu_ps(cp+j,_mm256_fmadd_ps(valpha,c0,_mm256_loadu_ps(cp+j)));
                        else _mm256_storeu_ps(cp+j,_mm256_fmadd_ps(valpha,c0,_mm256_mul_ps(vbeta,_mm256_loadu_ps(cp+j))));
                    }
                    for (; j < j1; ++j) {
                        float s = 0; for (int p = pc; p < p1; ++p) s += ap[p] * B[size_t(p)*ldb + j];
                        cp[j] = init_zero ? alpha * s : beta_eff * cp[j] + alpha * s;
                    }
                }
            }
        }
    }
}

inline void sgemm_nn(
    const BlasLapackAPI &api, int m, int n, int k,
    float alpha, const float *A, const float *B, float beta, float *C, int64_t &flops
) noexcept {
    sgemm_nn_ld(api, m, n, k, alpha, A, k, B, n, beta, C, n, flops);
}

// Fast 1e-7f A-row-banded C = A * B (beta=0) specifically for F_orth32/T1_32 * C in SCF.
IFCI_NOINLINE inline void sgemm_banded_A_nn_zero(
    int m, int n, int k,
    const float *A, const float *B, float *C, int64_t &flops, float band_eps = 1e-7f
) noexcept {
    if (m <= 0 || n <= 0) return;
    if (k <= 0) { std::memset(C, 0, size_t(m) * n * sizeof(float)); return; }
    int a_lo[512], a_hi[512];
    const bool use_band = (m <= 512 && (std::fabs(A[k - 1]) <= band_eps || std::fabs(A[size_t(m - 1) * k]) <= band_eps));
    if (use_band) {
        for (int r = 0; r < m; ++r) {
            const float *ar = A + size_t(r) * k;
            int l = 0, h = k - 1;
            while (l < k && std::fabs(ar[l]) <= band_eps) ++l;
            while (h >= l && std::fabs(ar[h]) <= band_eps) --h;
            a_lo[r] = l; a_hi[r] = h;
        }
    }
    int64_t ops = 0;
    int i = 0;
    for (; i + 6 <= m; i += 6) {
        int p0 = 0, p1 = k - 1;
        if (use_band) {
            p0 = std::min({a_lo[i], a_lo[i+1], a_lo[i+2], a_lo[i+3], a_lo[i+4], a_lo[i+5]});
            p1 = std::max({a_hi[i], a_hi[i+1], a_hi[i+2], a_hi[i+3], a_hi[i+4], a_hi[i+5]});
        }
        const float *a0 = A+size_t(i+0)*k, *a1 = A+size_t(i+1)*k, *a2 = A+size_t(i+2)*k;
        const float *a3 = A+size_t(i+3)*k, *a4 = A+size_t(i+4)*k, *a5 = A+size_t(i+5)*k;
        float *c0p = C+size_t(i+0)*n, *c1p = C+size_t(i+1)*n, *c2p = C+size_t(i+2)*n;
        float *c3p = C+size_t(i+3)*n, *c4p = C+size_t(i+4)*n, *c5p = C+size_t(i+5)*n;
        int j = 0;
        for (; j + 16 <= n; j += 16) {
            __m256 c00=_mm256_setzero_ps(),c01=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c11=_mm256_setzero_ps();
            __m256 c20=_mm256_setzero_ps(),c21=_mm256_setzero_ps(),c30=_mm256_setzero_ps(),c31=_mm256_setzero_ps();
            __m256 c40=_mm256_setzero_ps(),c41=_mm256_setzero_ps(),c50=_mm256_setzero_ps(),c51=_mm256_setzero_ps();
            if (p0 <= p1) {
                ops += 2LL * 6 * 16 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) {
                    const float *bp = B + size_t(p) * n + j;
                    __m256 b0 = _mm256_loadu_ps(bp), b1 = _mm256_loadu_ps(bp + 8), aa;
                    aa=_mm256_set1_ps(a0[p]); c00=_mm256_fmadd_ps(aa,b0,c00); c01=_mm256_fmadd_ps(aa,b1,c01);
                    aa=_mm256_set1_ps(a1[p]); c10=_mm256_fmadd_ps(aa,b0,c10); c11=_mm256_fmadd_ps(aa,b1,c11);
                    aa=_mm256_set1_ps(a2[p]); c20=_mm256_fmadd_ps(aa,b0,c20); c21=_mm256_fmadd_ps(aa,b1,c21);
                    aa=_mm256_set1_ps(a3[p]); c30=_mm256_fmadd_ps(aa,b0,c30); c31=_mm256_fmadd_ps(aa,b1,c31);
                    aa=_mm256_set1_ps(a4[p]); c40=_mm256_fmadd_ps(aa,b0,c40); c41=_mm256_fmadd_ps(aa,b1,c41);
                    aa=_mm256_set1_ps(a5[p]); c50=_mm256_fmadd_ps(aa,b0,c50); c51=_mm256_fmadd_ps(aa,b1,c51);
                }
            }
            _mm256_storeu_ps(c0p+j,c00); _mm256_storeu_ps(c0p+j+8,c01); _mm256_storeu_ps(c1p+j,c10); _mm256_storeu_ps(c1p+j+8,c11);
            _mm256_storeu_ps(c2p+j,c20); _mm256_storeu_ps(c2p+j+8,c21); _mm256_storeu_ps(c3p+j,c30); _mm256_storeu_ps(c3p+j+8,c31);
            _mm256_storeu_ps(c4p+j,c40); _mm256_storeu_ps(c4p+j+8,c41); _mm256_storeu_ps(c5p+j,c50); _mm256_storeu_ps(c5p+j+8,c51);
        }
        for (; j + 8 <= n; j += 8) {
            __m256 c00=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c20=_mm256_setzero_ps(),c30=_mm256_setzero_ps(),c40=_mm256_setzero_ps(),c50=_mm256_setzero_ps();
            if (p0 <= p1) {
                ops += 2LL * 6 * 8 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) {
                    __m256 b0 = _mm256_loadu_ps(B + size_t(p) * n + j);
                    c00=_mm256_fmadd_ps(_mm256_set1_ps(a0[p]),b0,c00); c10=_mm256_fmadd_ps(_mm256_set1_ps(a1[p]),b0,c10);
                    c20=_mm256_fmadd_ps(_mm256_set1_ps(a2[p]),b0,c20); c30=_mm256_fmadd_ps(_mm256_set1_ps(a3[p]),b0,c30);
                    c40=_mm256_fmadd_ps(_mm256_set1_ps(a4[p]),b0,c40); c50=_mm256_fmadd_ps(_mm256_set1_ps(a5[p]),b0,c50);
                }
            }
            _mm256_storeu_ps(c0p+j,c00); _mm256_storeu_ps(c1p+j,c10); _mm256_storeu_ps(c2p+j,c20);
            _mm256_storeu_ps(c3p+j,c30); _mm256_storeu_ps(c4p+j,c40); _mm256_storeu_ps(c5p+j,c50);
        }
        for (; j < n; ++j) {
            float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0;
            if (p0 <= p1) {
                ops += 2LL * 6 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) { float bp = B[size_t(p)*n+j]; s0+=a0[p]*bp; s1+=a1[p]*bp; s2+=a2[p]*bp; s3+=a3[p]*bp; s4+=a4[p]*bp; s5+=a5[p]*bp; }
            }
            c0p[j]=s0; c1p[j]=s1; c2p[j]=s2; c3p[j]=s3; c4p[j]=s4; c5p[j]=s5;
        }
    }
    for (; i + 4 <= m; i += 4) {
        int p0 = 0, p1 = k - 1;
        if (use_band) {
            p0 = std::min({a_lo[i], a_lo[i+1], a_lo[i+2], a_lo[i+3]});
            p1 = std::max({a_hi[i], a_hi[i+1], a_hi[i+2], a_hi[i+3]});
        }
        const float *a0 = A+size_t(i+0)*k, *a1 = A+size_t(i+1)*k, *a2 = A+size_t(i+2)*k, *a3 = A+size_t(i+3)*k;
        float *c0p = C+size_t(i+0)*n, *c1p = C+size_t(i+1)*n, *c2p = C+size_t(i+2)*n, *c3p = C+size_t(i+3)*n;
        int j = 0;
        for (; j + 16 <= n; j += 16) {
            __m256 c00=_mm256_setzero_ps(),c01=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c11=_mm256_setzero_ps();
            __m256 c20=_mm256_setzero_ps(),c21=_mm256_setzero_ps(),c30=_mm256_setzero_ps(),c31=_mm256_setzero_ps();
            if (p0 <= p1) {
                ops += 2LL * 4 * 16 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) {
                    const float *bp = B + size_t(p) * n + j;
                    __m256 b0 = _mm256_loadu_ps(bp), b1 = _mm256_loadu_ps(bp + 8), aa;
                    aa=_mm256_set1_ps(a0[p]); c00=_mm256_fmadd_ps(aa,b0,c00); c01=_mm256_fmadd_ps(aa,b1,c01);
                    aa=_mm256_set1_ps(a1[p]); c10=_mm256_fmadd_ps(aa,b0,c10); c11=_mm256_fmadd_ps(aa,b1,c11);
                    aa=_mm256_set1_ps(a2[p]); c20=_mm256_fmadd_ps(aa,b0,c20); c21=_mm256_fmadd_ps(aa,b1,c21);
                    aa=_mm256_set1_ps(a3[p]); c30=_mm256_fmadd_ps(aa,b0,c30); c31=_mm256_fmadd_ps(aa,b1,c31);
                }
            }
            _mm256_storeu_ps(c0p+j,c00); _mm256_storeu_ps(c0p+j+8,c01); _mm256_storeu_ps(c1p+j,c10); _mm256_storeu_ps(c1p+j+8,c11);
            _mm256_storeu_ps(c2p+j,c20); _mm256_storeu_ps(c2p+j+8,c21); _mm256_storeu_ps(c3p+j,c30); _mm256_storeu_ps(c3p+j+8,c31);
        }
        for (; j + 8 <= n; j += 8) {
            __m256 c00=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c20=_mm256_setzero_ps(),c30=_mm256_setzero_ps();
            if (p0 <= p1) {
                ops += 2LL * 4 * 8 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) {
                    __m256 b0 = _mm256_loadu_ps(B + size_t(p) * n + j);
                    c00=_mm256_fmadd_ps(_mm256_set1_ps(a0[p]),b0,c00); c10=_mm256_fmadd_ps(_mm256_set1_ps(a1[p]),b0,c10);
                    c20=_mm256_fmadd_ps(_mm256_set1_ps(a2[p]),b0,c20); c30=_mm256_fmadd_ps(_mm256_set1_ps(a3[p]),b0,c30);
                }
            }
            _mm256_storeu_ps(c0p+j,c00); _mm256_storeu_ps(c1p+j,c10); _mm256_storeu_ps(c2p+j,c20); _mm256_storeu_ps(c3p+j,c30);
        }
        for (; j < n; ++j) {
            float s0=0,s1=0,s2=0,s3=0;
            if (p0 <= p1) {
                ops += 2LL * 4 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) { float bp = B[size_t(p)*n+j]; s0+=a0[p]*bp; s1+=a1[p]*bp; s2+=a2[p]*bp; s3+=a3[p]*bp; }
            }
            c0p[j]=s0; c1p[j]=s1; c2p[j]=s2; c3p[j]=s3;
        }
    }
    for (; i < m; ++i) {
        int p0 = use_band ? a_lo[i] : 0, p1 = use_band ? a_hi[i] : (k - 1);
        const float *ai = A + size_t(i) * k; float *ci = C + size_t(i) * n; int j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256 c0 = _mm256_setzero_ps();
            if (p0 <= p1) {
                ops += 2LL * 8 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) c0 = _mm256_fmadd_ps(_mm256_set1_ps(ai[p]), _mm256_loadu_ps(B + size_t(p)*n + j), c0);
            }
            _mm256_storeu_ps(ci + j, c0);
        }
        for (; j < n; ++j) {
            float s = 0;
            if (p0 <= p1) { ops += 2LL * (p1 - p0 + 1); for (int p = p0; p <= p1; ++p) s += ai[p] * B[size_t(p)*n + j]; }
            ci[j] = s;
        }
    }
    flops += ops;
}

IFCI_NOINLINE inline void sgemm_tn(
    const BlasLapackAPI &, int m, int n, int k,
    float alpha, const float *A, const float *B, float beta, float *C, int64_t &flops
) noexcept {
    if (m <= 0 || n <= 0) return;
    flops += 2LL * m * n * k + (beta != 0.0f ? int64_t(m) * n : 0LL);
    if (k <= 0) {
        if (beta == 0.0f) std::memset(C, 0, size_t(m) * n * sizeof(float));
        else if (beta != 1.0f) for (int i = 0; i < m * n; ++i) C[i] *= beta;
        return;
    }
    constexpr int MC = 96, NC = 96, KC = 128;
    const __m256 valpha = _mm256_set1_ps(alpha);
    for (int jc = 0; jc < n; jc += NC) {
        int j1 = std::min(n, jc + NC);
        for (int pc = 0; pc < k; pc += KC) {
            int p1 = std::min(k, pc + KC);
            float beta_eff = (pc == 0) ? beta : 1.0f;
            bool init_zero = (beta_eff == 0.0f);
            __m256 vbeta = _mm256_set1_ps(beta_eff);
            for (int ic = 0; ic < m; ic += MC) {
                int i1 = std::min(m, ic + MC);
                int i = ic;
                for (; i + 6 <= i1; i += 6) {
                    float *c0p = C + size_t(i + 0) * n, *c1p = C + size_t(i + 1) * n;
                    float *c2p = C + size_t(i + 2) * n, *c3p = C + size_t(i + 3) * n;
                    float *c4p = C + size_t(i + 4) * n, *c5p = C + size_t(i + 5) * n;
                    int j = jc;
                    for (; j + 16 <= j1; j += 16) {
                        __m256 c00=_mm256_setzero_ps(),c01=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c11=_mm256_setzero_ps();
                        __m256 c20=_mm256_setzero_ps(),c21=_mm256_setzero_ps(),c30=_mm256_setzero_ps(),c31=_mm256_setzero_ps();
                        __m256 c40=_mm256_setzero_ps(),c41=_mm256_setzero_ps(),c50=_mm256_setzero_ps(),c51=_mm256_setzero_ps();
                        for (int p = pc; p < p1; ++p) {
                            const float *ap = A + size_t(p) * m + i;
                            const float *bp = B + size_t(p) * n + j;
                            __m256 b0 = _mm256_loadu_ps(bp), b1 = _mm256_loadu_ps(bp + 8), aa;
                            aa=_mm256_set1_ps(ap[0]); c00=_mm256_fmadd_ps(aa,b0,c00); c01=_mm256_fmadd_ps(aa,b1,c01);
                            aa=_mm256_set1_ps(ap[1]); c10=_mm256_fmadd_ps(aa,b0,c10); c11=_mm256_fmadd_ps(aa,b1,c11);
                            aa=_mm256_set1_ps(ap[2]); c20=_mm256_fmadd_ps(aa,b0,c20); c21=_mm256_fmadd_ps(aa,b1,c21);
                            aa=_mm256_set1_ps(ap[3]); c30=_mm256_fmadd_ps(aa,b0,c30); c31=_mm256_fmadd_ps(aa,b1,c31);
                            aa=_mm256_set1_ps(ap[4]); c40=_mm256_fmadd_ps(aa,b0,c40); c41=_mm256_fmadd_ps(aa,b1,c41);
                            aa=_mm256_set1_ps(ap[5]); c50=_mm256_fmadd_ps(aa,b0,c50); c51=_mm256_fmadd_ps(aa,b1,c51);
                        }
                        if (init_zero) {
                            _mm256_storeu_ps(c0p+j,_mm256_mul_ps(valpha,c00)); _mm256_storeu_ps(c0p+j+8,_mm256_mul_ps(valpha,c01));
                            _mm256_storeu_ps(c1p+j,_mm256_mul_ps(valpha,c10)); _mm256_storeu_ps(c1p+j+8,_mm256_mul_ps(valpha,c11));
                            _mm256_storeu_ps(c2p+j,_mm256_mul_ps(valpha,c20)); _mm256_storeu_ps(c2p+j+8,_mm256_mul_ps(valpha,c21));
                            _mm256_storeu_ps(c3p+j,_mm256_mul_ps(valpha,c30)); _mm256_storeu_ps(c3p+j+8,_mm256_mul_ps(valpha,c31));
                            _mm256_storeu_ps(c4p+j,_mm256_mul_ps(valpha,c40)); _mm256_storeu_ps(c4p+j+8,_mm256_mul_ps(valpha,c41));
                            _mm256_storeu_ps(c5p+j,_mm256_mul_ps(valpha,c50)); _mm256_storeu_ps(c5p+j+8,_mm256_mul_ps(valpha,c51));
                        } else if (beta_eff == 1.0f) {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_loadu_ps(c0p+j))); _mm256_storeu_ps(c0p+j+8,_mm256_fmadd_ps(valpha,c01,_mm256_loadu_ps(c0p+j+8)));
                            _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_loadu_ps(c1p+j))); _mm256_storeu_ps(c1p+j+8,_mm256_fmadd_ps(valpha,c11,_mm256_loadu_ps(c1p+j+8)));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_loadu_ps(c2p+j))); _mm256_storeu_ps(c2p+j+8,_mm256_fmadd_ps(valpha,c21,_mm256_loadu_ps(c2p+j+8)));
                            _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_loadu_ps(c3p+j))); _mm256_storeu_ps(c3p+j+8,_mm256_fmadd_ps(valpha,c31,_mm256_loadu_ps(c3p+j+8)));
                            _mm256_storeu_ps(c4p+j,_mm256_fmadd_ps(valpha,c40,_mm256_loadu_ps(c4p+j))); _mm256_storeu_ps(c4p+j+8,_mm256_fmadd_ps(valpha,c41,_mm256_loadu_ps(c4p+j+8)));
                            _mm256_storeu_ps(c5p+j,_mm256_fmadd_ps(valpha,c50,_mm256_loadu_ps(c5p+j))); _mm256_storeu_ps(c5p+j+8,_mm256_fmadd_ps(valpha,c51,_mm256_loadu_ps(c5p+j+8)));
                        } else {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j)))); _mm256_storeu_ps(c0p+j+8,_mm256_fmadd_ps(valpha,c01,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j+8))));
                            _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j)))); _mm256_storeu_ps(c1p+j+8,_mm256_fmadd_ps(valpha,c11,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j+8))));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j)))); _mm256_storeu_ps(c2p+j+8,_mm256_fmadd_ps(valpha,c21,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j+8))));
                            _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j)))); _mm256_storeu_ps(c3p+j+8,_mm256_fmadd_ps(valpha,c31,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j+8))));
                            _mm256_storeu_ps(c4p+j,_mm256_fmadd_ps(valpha,c40,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c4p+j)))); _mm256_storeu_ps(c4p+j+8,_mm256_fmadd_ps(valpha,c41,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c4p+j+8))));
                            _mm256_storeu_ps(c5p+j,_mm256_fmadd_ps(valpha,c50,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c5p+j)))); _mm256_storeu_ps(c5p+j+8,_mm256_fmadd_ps(valpha,c51,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c5p+j+8))));
                        }
                    }
                    for (; j + 8 <= j1; j += 8) {
                        __m256 c00=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c20=_mm256_setzero_ps(),c30=_mm256_setzero_ps(),c40=_mm256_setzero_ps(),c50=_mm256_setzero_ps();
                        for (int p = pc; p < p1; ++p) {
                            const float *ap = A + size_t(p) * m + i;
                            __m256 b0 = _mm256_loadu_ps(B + size_t(p) * n + j);
                            c00=_mm256_fmadd_ps(_mm256_set1_ps(ap[0]),b0,c00); c10=_mm256_fmadd_ps(_mm256_set1_ps(ap[1]),b0,c10);
                            c20=_mm256_fmadd_ps(_mm256_set1_ps(ap[2]),b0,c20); c30=_mm256_fmadd_ps(_mm256_set1_ps(ap[3]),b0,c30);
                            c40=_mm256_fmadd_ps(_mm256_set1_ps(ap[4]),b0,c40); c50=_mm256_fmadd_ps(_mm256_set1_ps(ap[5]),b0,c50);
                        }
                        if (init_zero) {
                            _mm256_storeu_ps(c0p+j,_mm256_mul_ps(valpha,c00)); _mm256_storeu_ps(c1p+j,_mm256_mul_ps(valpha,c10));
                            _mm256_storeu_ps(c2p+j,_mm256_mul_ps(valpha,c20)); _mm256_storeu_ps(c3p+j,_mm256_mul_ps(valpha,c30));
                            _mm256_storeu_ps(c4p+j,_mm256_mul_ps(valpha,c40)); _mm256_storeu_ps(c5p+j,_mm256_mul_ps(valpha,c50));
                        } else if (beta_eff == 1.0f) {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_loadu_ps(c0p+j))); _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_loadu_ps(c1p+j)));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_loadu_ps(c2p+j))); _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_loadu_ps(c3p+j)));
                            _mm256_storeu_ps(c4p+j,_mm256_fmadd_ps(valpha,c40,_mm256_loadu_ps(c4p+j))); _mm256_storeu_ps(c5p+j,_mm256_fmadd_ps(valpha,c50,_mm256_loadu_ps(c5p+j)));
                        } else {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j)))); _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j))));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j)))); _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j))));
                            _mm256_storeu_ps(c4p+j,_mm256_fmadd_ps(valpha,c40,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c4p+j)))); _mm256_storeu_ps(c5p+j,_mm256_fmadd_ps(valpha,c50,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c5p+j))));
                        }
                    }
                    for (; j < j1; ++j) {
                        float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0;
                        for (int p = pc; p < p1; ++p) { const float *ap = A + size_t(p)*m + i; float bp = B[size_t(p)*n+j]; s0+=ap[0]*bp; s1+=ap[1]*bp; s2+=ap[2]*bp; s3+=ap[3]*bp; s4+=ap[4]*bp; s5+=ap[5]*bp; }
                        if (init_zero) { c0p[j]=alpha*s0; c1p[j]=alpha*s1; c2p[j]=alpha*s2; c3p[j]=alpha*s3; c4p[j]=alpha*s4; c5p[j]=alpha*s5; }
                        else { c0p[j]=beta_eff*c0p[j]+alpha*s0; c1p[j]=beta_eff*c1p[j]+alpha*s1; c2p[j]=beta_eff*c2p[j]+alpha*s2; c3p[j]=beta_eff*c3p[j]+alpha*s3; c4p[j]=beta_eff*c4p[j]+alpha*s4; c5p[j]=beta_eff*c5p[j]+alpha*s5; }
                    }
                }
                for (; i + 4 <= i1; i += 4) {
                    float *c0p = C + size_t(i + 0) * n, *c1p = C + size_t(i + 1) * n;
                    float *c2p = C + size_t(i + 2) * n, *c3p = C + size_t(i + 3) * n;
                    int j = jc;
                    for (; j + 16 <= j1; j += 16) {
                        __m256 c00=_mm256_setzero_ps(),c01=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c11=_mm256_setzero_ps();
                        __m256 c20=_mm256_setzero_ps(),c21=_mm256_setzero_ps(),c30=_mm256_setzero_ps(),c31=_mm256_setzero_ps();
                        for (int p = pc; p < p1; ++p) {
                            const float *ap = A + size_t(p) * m + i;
                            const float *bp = B + size_t(p) * n + j;
                            __m256 b0 = _mm256_loadu_ps(bp), b1 = _mm256_loadu_ps(bp + 8), aa;
                            aa=_mm256_set1_ps(ap[0]); c00=_mm256_fmadd_ps(aa,b0,c00); c01=_mm256_fmadd_ps(aa,b1,c01);
                            aa=_mm256_set1_ps(ap[1]); c10=_mm256_fmadd_ps(aa,b0,c10); c11=_mm256_fmadd_ps(aa,b1,c11);
                            aa=_mm256_set1_ps(ap[2]); c20=_mm256_fmadd_ps(aa,b0,c20); c21=_mm256_fmadd_ps(aa,b1,c21);
                            aa=_mm256_set1_ps(ap[3]); c30=_mm256_fmadd_ps(aa,b0,c30); c31=_mm256_fmadd_ps(aa,b1,c31);
                        }
                        if (init_zero) {
                            _mm256_storeu_ps(c0p+j,_mm256_mul_ps(valpha,c00)); _mm256_storeu_ps(c0p+j+8,_mm256_mul_ps(valpha,c01));
                            _mm256_storeu_ps(c1p+j,_mm256_mul_ps(valpha,c10)); _mm256_storeu_ps(c1p+j+8,_mm256_mul_ps(valpha,c11));
                            _mm256_storeu_ps(c2p+j,_mm256_mul_ps(valpha,c20)); _mm256_storeu_ps(c2p+j+8,_mm256_mul_ps(valpha,c21));
                            _mm256_storeu_ps(c3p+j,_mm256_mul_ps(valpha,c30)); _mm256_storeu_ps(c3p+j+8,_mm256_mul_ps(valpha,c31));
                        } else if (beta_eff == 1.0f) {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_loadu_ps(c0p+j))); _mm256_storeu_ps(c0p+j+8,_mm256_fmadd_ps(valpha,c01,_mm256_loadu_ps(c0p+j+8)));
                            _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_loadu_ps(c1p+j))); _mm256_storeu_ps(c1p+j+8,_mm256_fmadd_ps(valpha,c11,_mm256_loadu_ps(c1p+j+8)));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_loadu_ps(c2p+j))); _mm256_storeu_ps(c2p+j+8,_mm256_fmadd_ps(valpha,c21,_mm256_loadu_ps(c2p+j+8)));
                            _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_loadu_ps(c3p+j))); _mm256_storeu_ps(c3p+j+8,_mm256_fmadd_ps(valpha,c31,_mm256_loadu_ps(c3p+j+8)));
                        } else {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j)))); _mm256_storeu_ps(c0p+j+8,_mm256_fmadd_ps(valpha,c01,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j+8))));
                            _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j)))); _mm256_storeu_ps(c1p+j+8,_mm256_fmadd_ps(valpha,c11,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j+8))));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j)))); _mm256_storeu_ps(c2p+j+8,_mm256_fmadd_ps(valpha,c21,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j+8))));
                            _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j)))); _mm256_storeu_ps(c3p+j+8,_mm256_fmadd_ps(valpha,c31,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j+8))));
                        }
                    }
                    for (; j + 8 <= j1; j += 8) {
                        __m256 c00=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c20=_mm256_setzero_ps(),c30=_mm256_setzero_ps();
                        for (int p = pc; p < p1; ++p) {
                            const float *ap = A + size_t(p) * m + i;
                            __m256 b0 = _mm256_loadu_ps(B + size_t(p) * n + j);
                            c00=_mm256_fmadd_ps(_mm256_set1_ps(ap[0]),b0,c00); c10=_mm256_fmadd_ps(_mm256_set1_ps(ap[1]),b0,c10);
                            c20=_mm256_fmadd_ps(_mm256_set1_ps(ap[2]),b0,c20); c30=_mm256_fmadd_ps(_mm256_set1_ps(ap[3]),b0,c30);
                        }
                        if (init_zero) {
                            _mm256_storeu_ps(c0p+j,_mm256_mul_ps(valpha,c00)); _mm256_storeu_ps(c1p+j,_mm256_mul_ps(valpha,c10));
                            _mm256_storeu_ps(c2p+j,_mm256_mul_ps(valpha,c20)); _mm256_storeu_ps(c3p+j,_mm256_mul_ps(valpha,c30));
                        } else if (beta_eff == 1.0f) {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_loadu_ps(c0p+j))); _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_loadu_ps(c1p+j)));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_loadu_ps(c2p+j))); _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_loadu_ps(c3p+j)));
                        } else {
                            _mm256_storeu_ps(c0p+j,_mm256_fmadd_ps(valpha,c00,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c0p+j)))); _mm256_storeu_ps(c1p+j,_mm256_fmadd_ps(valpha,c10,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c1p+j))));
                            _mm256_storeu_ps(c2p+j,_mm256_fmadd_ps(valpha,c20,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c2p+j)))); _mm256_storeu_ps(c3p+j,_mm256_fmadd_ps(valpha,c30,_mm256_mul_ps(vbeta,_mm256_loadu_ps(c3p+j))));
                        }
                    }
                    for (; j < j1; ++j) {
                        float s0=0,s1=0,s2=0,s3=0;
                        for (int p = pc; p < p1; ++p) { const float *ap = A + size_t(p)*m + i; float bp = B[size_t(p)*n+j]; s0+=ap[0]*bp; s1+=ap[1]*bp; s2+=ap[2]*bp; s3+=ap[3]*bp; }
                        if (init_zero) { c0p[j]=alpha*s0; c1p[j]=alpha*s1; c2p[j]=alpha*s2; c3p[j]=alpha*s3; }
                        else { c0p[j]=beta_eff*c0p[j]+alpha*s0; c1p[j]=beta_eff*c1p[j]+alpha*s1; c2p[j]=beta_eff*c2p[j]+alpha*s2; c3p[j]=beta_eff*c3p[j]+alpha*s3; }
                    }
                }
                for (; i < i1; ++i) {
                    float *cp = C + size_t(i) * n;
                    int j = jc;
                    for (; j + 8 <= j1; j += 8) {
                        __m256 c0 = _mm256_setzero_ps();
                        for (int p = pc; p < p1; ++p) c0 = _mm256_fmadd_ps(_mm256_set1_ps(A[size_t(p)*m + i]), _mm256_loadu_ps(B + size_t(p)*n + j), c0);
                        if (init_zero) _mm256_storeu_ps(cp+j,_mm256_mul_ps(valpha,c0));
                        else if (beta_eff == 1.0f) _mm256_storeu_ps(cp+j,_mm256_fmadd_ps(valpha,c0,_mm256_loadu_ps(cp+j)));
                        else _mm256_storeu_ps(cp+j,_mm256_fmadd_ps(valpha,c0,_mm256_mul_ps(vbeta,_mm256_loadu_ps(cp+j))));
                    }
                    for (; j < j1; ++j) {
                        float s = 0; for (int p = pc; p < p1; ++p) s += A[size_t(p)*m + i] * B[size_t(p)*n + j];
                        cp[j] = init_zero ? alpha * s : beta_eff * cp[j] + alpha * s;
                    }
                }
            }
        }
    }
}

IFCI_NOINLINE inline void sgemm_tn_sym(
    const BlasLapackAPI &, int m, int k, float alpha, const float *A, const float *B, float *C, int64_t &flops
) noexcept {
    if (m <= 0) return;
    if (k <= 0) { std::memset(C, 0, size_t(m) * m * sizeof(float)); return; }
    const __m256 valpha = _mm256_set1_ps(alpha);
    int i = 0;
    for (; i + 6 <= m; i += 6) {
        float *c0p=C+size_t(i+0)*m,*c1p=C+size_t(i+1)*m,*c2p=C+size_t(i+2)*m;
        float *c3p=C+size_t(i+3)*m,*c4p=C+size_t(i+4)*m,*c5p=C+size_t(i+5)*m;
        int j = i;
        for (; j + 16 <= m; j += 16) {
            __m256 c00=_mm256_setzero_ps(),c01=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c11=_mm256_setzero_ps();
            __m256 c20=_mm256_setzero_ps(),c21=_mm256_setzero_ps(),c30=_mm256_setzero_ps(),c31=_mm256_setzero_ps();
            __m256 c40=_mm256_setzero_ps(),c41=_mm256_setzero_ps(),c50=_mm256_setzero_ps(),c51=_mm256_setzero_ps();
            for (int p = 0; p < k; ++p) {
                const float *ap=A+size_t(p)*m+i, *bp=B+size_t(p)*m+j;
                __m256 b0=_mm256_loadu_ps(bp), b1=_mm256_loadu_ps(bp+8), aa;
                aa=_mm256_set1_ps(ap[0]); c00=_mm256_fmadd_ps(aa,b0,c00); c01=_mm256_fmadd_ps(aa,b1,c01);
                aa=_mm256_set1_ps(ap[1]); c10=_mm256_fmadd_ps(aa,b0,c10); c11=_mm256_fmadd_ps(aa,b1,c11);
                aa=_mm256_set1_ps(ap[2]); c20=_mm256_fmadd_ps(aa,b0,c20); c21=_mm256_fmadd_ps(aa,b1,c21);
                aa=_mm256_set1_ps(ap[3]); c30=_mm256_fmadd_ps(aa,b0,c30); c31=_mm256_fmadd_ps(aa,b1,c31);
                aa=_mm256_set1_ps(ap[4]); c40=_mm256_fmadd_ps(aa,b0,c40); c41=_mm256_fmadd_ps(aa,b1,c41);
                aa=_mm256_set1_ps(ap[5]); c50=_mm256_fmadd_ps(aa,b0,c50); c51=_mm256_fmadd_ps(aa,b1,c51);
            }
            _mm256_storeu_ps(c0p+j,_mm256_mul_ps(valpha,c00)); _mm256_storeu_ps(c0p+j+8,_mm256_mul_ps(valpha,c01));
            _mm256_storeu_ps(c1p+j,_mm256_mul_ps(valpha,c10)); _mm256_storeu_ps(c1p+j+8,_mm256_mul_ps(valpha,c11));
            _mm256_storeu_ps(c2p+j,_mm256_mul_ps(valpha,c20)); _mm256_storeu_ps(c2p+j+8,_mm256_mul_ps(valpha,c21));
            _mm256_storeu_ps(c3p+j,_mm256_mul_ps(valpha,c30)); _mm256_storeu_ps(c3p+j+8,_mm256_mul_ps(valpha,c31));
            _mm256_storeu_ps(c4p+j,_mm256_mul_ps(valpha,c40)); _mm256_storeu_ps(c4p+j+8,_mm256_mul_ps(valpha,c41));
            _mm256_storeu_ps(c5p+j,_mm256_mul_ps(valpha,c50)); _mm256_storeu_ps(c5p+j+8,_mm256_mul_ps(valpha,c51));
        }
        for (; j + 8 <= m; j += 8) {
            __m256 c00=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c20=_mm256_setzero_ps();
            __m256 c30=_mm256_setzero_ps(),c40=_mm256_setzero_ps(),c50=_mm256_setzero_ps();
            for (int p = 0; p < k; ++p) {
                const float *ap=A+size_t(p)*m+i; __m256 b0=_mm256_loadu_ps(B+size_t(p)*m+j);
                c00=_mm256_fmadd_ps(_mm256_set1_ps(ap[0]),b0,c00); c10=_mm256_fmadd_ps(_mm256_set1_ps(ap[1]),b0,c10);
                c20=_mm256_fmadd_ps(_mm256_set1_ps(ap[2]),b0,c20); c30=_mm256_fmadd_ps(_mm256_set1_ps(ap[3]),b0,c30);
                c40=_mm256_fmadd_ps(_mm256_set1_ps(ap[4]),b0,c40); c50=_mm256_fmadd_ps(_mm256_set1_ps(ap[5]),b0,c50);
            }
            _mm256_storeu_ps(c0p+j,_mm256_mul_ps(valpha,c00)); _mm256_storeu_ps(c1p+j,_mm256_mul_ps(valpha,c10));
            _mm256_storeu_ps(c2p+j,_mm256_mul_ps(valpha,c20)); _mm256_storeu_ps(c3p+j,_mm256_mul_ps(valpha,c30));
            _mm256_storeu_ps(c4p+j,_mm256_mul_ps(valpha,c40)); _mm256_storeu_ps(c5p+j,_mm256_mul_ps(valpha,c50));
        }
        for (; j < m; ++j) {
            float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0;
            for (int p = 0; p < k; ++p) {
                const float *ap=A+size_t(p)*m+i; float bj=B[size_t(p)*m+j];
                s0+=ap[0]*bj; s1+=ap[1]*bj; s2+=ap[2]*bj; s3+=ap[3]*bj; s4+=ap[4]*bj; s5+=ap[5]*bj;
            }
            c0p[j]=alpha*s0; c1p[j]=alpha*s1; c2p[j]=alpha*s2; c3p[j]=alpha*s3; c4p[j]=alpha*s4; c5p[j]=alpha*s5;
        }
    }
    for (; i < m; ++i) {
        float *cip = C + size_t(i) * m; int j = i;
        for (; j + 8 <= m; j += 8) {
            __m256 c0=_mm256_setzero_ps();
            for (int p = 0; p < k; ++p) c0=_mm256_fmadd_ps(_mm256_set1_ps(A[size_t(p)*m+i]),_mm256_loadu_ps(B+size_t(p)*m+j),c0);
            _mm256_storeu_ps(cip+j,_mm256_mul_ps(valpha,c0));
        }
        for (; j < m; ++j) {
            float s=0; for (int p = 0; p < k; ++p) s+=A[size_t(p)*m+i]*B[size_t(p)*m+j];
            cip[j]=alpha*s;
        }
    }
    for (int r = 1; r < m; ++r)
        for (int c = 0; c < r; ++c) C[size_t(r) * m + c] = C[size_t(c) * m + r];
    flops += int64_t(m) * (m + 1) * k;
}

IFCI_NOINLINE inline void sgemm_nt(const BlasLapackAPI &, int m, int n, int k, float alpha, const float *A, const float *B, float beta, float *C, int64_t &flops) noexcept {
    if (m <= 0 || n <= 0) return;
    flops += 2LL * m * n * k + (beta != 0.0f ? int64_t(m) * n : 0LL);
    const __m128 valpha4 = _mm_set1_ps(alpha), vbeta4 = _mm_set1_ps(beta);
    int i = 0;
    for (; i + 3 <= m; i += 3) {
        const float *a0=A+size_t(i+0)*k, *a1=A+size_t(i+1)*k, *a2=A+size_t(i+2)*k;
        float *c0=C+size_t(i+0)*n, *c1=C+size_t(i+1)*n, *c2=C+size_t(i+2)*n;
        int j = 0;
        for (; j + 4 <= n; j += 4) {
            const float *b0=B+size_t(j+0)*k, *b1=B+size_t(j+1)*k, *b2=B+size_t(j+2)*k, *b3=B+size_t(j+3)*k;
            __m256 v00=_mm256_setzero_ps(),v01=_mm256_setzero_ps(),v02=_mm256_setzero_ps(),v03=_mm256_setzero_ps();
            __m256 v10=_mm256_setzero_ps(),v11=_mm256_setzero_ps(),v12=_mm256_setzero_ps(),v13=_mm256_setzero_ps();
            __m256 v20=_mm256_setzero_ps(),v21=_mm256_setzero_ps(),v22=_mm256_setzero_ps(),v23=_mm256_setzero_ps();
            int p = 0;
            for (; p + 16 <= k; p += 16) {
                for (int u = 0; u < 16; u += 8) {
                    __m256 va0=_mm256_loadu_ps(a0+p+u), va1=_mm256_loadu_ps(a1+p+u), va2=_mm256_loadu_ps(a2+p+u);
                    __m256 vb0=_mm256_loadu_ps(b0+p+u); v00=_mm256_fmadd_ps(va0,vb0,v00); v10=_mm256_fmadd_ps(va1,vb0,v10); v20=_mm256_fmadd_ps(va2,vb0,v20);
                    __m256 vb1=_mm256_loadu_ps(b1+p+u); v01=_mm256_fmadd_ps(va0,vb1,v01); v11=_mm256_fmadd_ps(va1,vb1,v11); v21=_mm256_fmadd_ps(va2,vb1,v21);
                    __m256 vb2=_mm256_loadu_ps(b2+p+u); v02=_mm256_fmadd_ps(va0,vb2,v02); v12=_mm256_fmadd_ps(va1,vb2,v12); v22=_mm256_fmadd_ps(va2,vb2,v22);
                    __m256 vb3=_mm256_loadu_ps(b3+p+u); v03=_mm256_fmadd_ps(va0,vb3,v03); v13=_mm256_fmadd_ps(va1,vb3,v13); v23=_mm256_fmadd_ps(va2,vb3,v23);
                }
            }
            for (; p + 8 <= k; p += 8) {
                __m256 va0=_mm256_loadu_ps(a0+p), va1=_mm256_loadu_ps(a1+p), va2=_mm256_loadu_ps(a2+p);
                __m256 vb0=_mm256_loadu_ps(b0+p); v00=_mm256_fmadd_ps(va0,vb0,v00); v10=_mm256_fmadd_ps(va1,vb0,v10); v20=_mm256_fmadd_ps(va2,vb0,v20);
                __m256 vb1=_mm256_loadu_ps(b1+p); v01=_mm256_fmadd_ps(va0,vb1,v01); v11=_mm256_fmadd_ps(va1,vb1,v11); v21=_mm256_fmadd_ps(va2,vb1,v21);
                __m256 vb2=_mm256_loadu_ps(b2+p); v02=_mm256_fmadd_ps(va0,vb2,v02); v12=_mm256_fmadd_ps(va1,vb2,v12); v22=_mm256_fmadd_ps(va2,vb2,v22);
                __m256 vb3=_mm256_loadu_ps(b3+p); v03=_mm256_fmadd_ps(va0,vb3,v03); v13=_mm256_fmadd_ps(va1,vb3,v13); v23=_mm256_fmadd_ps(va2,vb3,v23);
            }
            __m128 r0=hsum4_ps(v00,v01,v02,v03), r1=hsum4_ps(v10,v11,v12,v13), r2=hsum4_ps(v20,v21,v22,v23);
            if (p < k) {
                float s00=0,s01=0,s02=0,s03=0,s10=0,s11=0,s12=0,s13=0,s20=0,s21=0,s22=0,s23=0;
                for (; p < k; ++p) {
                    float va0=a0[p],va1=a1[p],va2=a2[p],vb0=b0[p],vb1=b1[p],vb2=b2[p],vb3=b3[p];
                    s00+=va0*vb0; s01+=va0*vb1; s02+=va0*vb2; s03+=va0*vb3;
                    s10+=va1*vb0; s11+=va1*vb1; s12+=va1*vb2; s13+=va1*vb3;
                    s20+=va2*vb0; s21+=va2*vb1; s22+=va2*vb2; s23+=va2*vb3;
                }
                r0=_mm_add_ps(r0,_mm_set_ps(s03,s02,s01,s00)); r1=_mm_add_ps(r1,_mm_set_ps(s13,s12,s11,s10)); r2=_mm_add_ps(r2,_mm_set_ps(s23,s22,s21,s20));
            }
            if (beta == 0.0f) {
                _mm_storeu_ps(c0+j,_mm_mul_ps(valpha4,r0)); _mm_storeu_ps(c1+j,_mm_mul_ps(valpha4,r1)); _mm_storeu_ps(c2+j,_mm_mul_ps(valpha4,r2));
            } else {
                _mm_storeu_ps(c0+j,_mm_fmadd_ps(valpha4,r0,_mm_mul_ps(vbeta4,_mm_loadu_ps(c0+j))));
                _mm_storeu_ps(c1+j,_mm_fmadd_ps(valpha4,r1,_mm_mul_ps(vbeta4,_mm_loadu_ps(c1+j))));
                _mm_storeu_ps(c2+j,_mm_fmadd_ps(valpha4,r2,_mm_mul_ps(vbeta4,_mm_loadu_ps(c2+j))));
            }
        }
        for (; j < n; ++j) {
            const float *bj=B+size_t(j)*k; __m256 vs0=_mm256_setzero_ps(),vs1=_mm256_setzero_ps(),vs2=_mm256_setzero_ps(); int p=0;
            for (; p+8<=k; p+=8) { __m256 vb=_mm256_loadu_ps(bj+p); vs0=_mm256_fmadd_ps(_mm256_loadu_ps(a0+p),vb,vs0); vs1=_mm256_fmadd_ps(_mm256_loadu_ps(a1+p),vb,vs1); vs2=_mm256_fmadd_ps(_mm256_loadu_ps(a2+p),vb,vs2); }
            float r0=hsum_ps(vs0), r1=hsum_ps(vs1), r2=hsum_ps(vs2);
            for (; p<k; ++p) { float bv=bj[p]; r0+=a0[p]*bv; r1+=a1[p]*bv; r2+=a2[p]*bv; }
            if (beta==0.0f) { c0[j]=alpha*r0; c1[j]=alpha*r1; c2[j]=alpha*r2; }
            else { c0[j]=beta*c0[j]+alpha*r0; c1[j]=beta*c1[j]+alpha*r1; c2[j]=beta*c2[j]+alpha*r2; }
        }
    }
    for (; i < m; ++i) {
        const float *ai=A+size_t(i)*k; float *ci=C+size_t(i)*n; int j=0;
        for (; j + 4 <= n; j += 4) {
            const float *b0=B+size_t(j+0)*k,*b1=B+size_t(j+1)*k,*b2=B+size_t(j+2)*k,*b3=B+size_t(j+3)*k;
            __m256 v0=_mm256_setzero_ps(),v1=_mm256_setzero_ps(),v2=_mm256_setzero_ps(),v3=_mm256_setzero_ps(); int p=0;
            for (; p+8<=k; p+=8) { __m256 va=_mm256_loadu_ps(ai+p); v0=_mm256_fmadd_ps(va,_mm256_loadu_ps(b0+p),v0); v1=_mm256_fmadd_ps(va,_mm256_loadu_ps(b1+p),v1); v2=_mm256_fmadd_ps(va,_mm256_loadu_ps(b2+p),v2); v3=_mm256_fmadd_ps(va,_mm256_loadu_ps(b3+p),v3); }
            __m128 r=hsum4_ps(v0,v1,v2,v3);
            if (p < k) { float s0=0,s1=0,s2=0,s3=0; for (;p<k;++p){float va=ai[p]; s0+=va*b0[p]; s1+=va*b1[p]; s2+=va*b2[p]; s3+=va*b3[p];} r=_mm_add_ps(r,_mm_set_ps(s3,s2,s1,s0)); }
            if (beta==0.0f) _mm_storeu_ps(ci+j,_mm_mul_ps(valpha4,r));
            else _mm_storeu_ps(ci+j,_mm_fmadd_ps(valpha4,r,_mm_mul_ps(vbeta4,_mm_loadu_ps(ci+j))));
        }
        for (; j < n; ++j) {
            const float *bj=B+size_t(j)*k; __m256 vs=_mm256_setzero_ps(); int p=0;
            for (; p+8<=k; p+=8) vs=_mm256_fmadd_ps(_mm256_loadu_ps(ai+p),_mm256_loadu_ps(bj+p),vs);
            float r=hsum_ps(vs); for (;p<k;++p) r+=ai[p]*bj[p];
            ci[j]=(beta==0.0f)?alpha*r:beta*ci[j]+alpha*r;
        }
    }
}

IFCI_NOINLINE inline void ssyrk_aaT(const BlasLapackAPI &, int m, int k, float alpha, const float *A, float beta, float *C, int64_t &flops) noexcept {
    if (m <= 0) return;
    flops += int64_t(m) * (m + 1) * k + (beta != 0.0f ? int64_t(m) * (m + 1) / 2 : 0LL);
    if (k <= 0) {
        if (beta == 0.0f) std::memset(C, 0, size_t(m) * m * sizeof(float));
        else if (beta != 1.0f) for (int i = 0; i < m * m; ++i) C[i] *= beta;
        return;
    }
    const __m128 valpha4 = _mm_set1_ps(alpha), vbeta4 = _mm_set1_ps(beta);
    int i = 0;
    for (; i + 3 <= m; i += 3) {
        const float *a0=A+size_t(i+0)*k, *a1=A+size_t(i+1)*k, *a2=A+size_t(i+2)*k;
        float *c0=C+size_t(i+0)*m, *c1=C+size_t(i+1)*m, *c2=C+size_t(i+2)*m;
        int j = i;
        for (; j + 4 <= m; j += 4) {
            const float *b0=A+size_t(j+0)*k, *b1=A+size_t(j+1)*k, *b2=A+size_t(j+2)*k, *b3=A+size_t(j+3)*k;
            __m256 v00=_mm256_setzero_ps(),v01=_mm256_setzero_ps(),v02=_mm256_setzero_ps(),v03=_mm256_setzero_ps();
            __m256 v10=_mm256_setzero_ps(),v11=_mm256_setzero_ps(),v12=_mm256_setzero_ps(),v13=_mm256_setzero_ps();
            __m256 v20=_mm256_setzero_ps(),v21=_mm256_setzero_ps(),v22=_mm256_setzero_ps(),v23=_mm256_setzero_ps();
            int p = 0;
            for (; p + 8 <= k; p += 8) {
                __m256 va0=_mm256_loadu_ps(a0+p), va1=_mm256_loadu_ps(a1+p), va2=_mm256_loadu_ps(a2+p);
                __m256 vb0=_mm256_loadu_ps(b0+p); v00=_mm256_fmadd_ps(va0,vb0,v00); v10=_mm256_fmadd_ps(va1,vb0,v10); v20=_mm256_fmadd_ps(va2,vb0,v20);
                __m256 vb1=_mm256_loadu_ps(b1+p); v01=_mm256_fmadd_ps(va0,vb1,v01); v11=_mm256_fmadd_ps(va1,vb1,v11); v21=_mm256_fmadd_ps(va2,vb1,v21);
                __m256 vb2=_mm256_loadu_ps(b2+p); v02=_mm256_fmadd_ps(va0,vb2,v02); v12=_mm256_fmadd_ps(va1,vb2,v12); v22=_mm256_fmadd_ps(va2,vb2,v22);
                __m256 vb3=_mm256_loadu_ps(b3+p); v03=_mm256_fmadd_ps(va0,vb3,v03); v13=_mm256_fmadd_ps(va1,vb3,v13); v23=_mm256_fmadd_ps(va2,vb3,v23);
            }
            __m128 r0=hsum4_ps(v00,v01,v02,v03), r1=hsum4_ps(v10,v11,v12,v13), r2=hsum4_ps(v20,v21,v22,v23);
            if (p < k) {
                float s00=0,s01=0,s02=0,s03=0,s10=0,s11=0,s12=0,s13=0,s20=0,s21=0,s22=0,s23=0;
                for (; p < k; ++p) {
                    float va0=a0[p],va1=a1[p],va2=a2[p],vb0=b0[p],vb1=b1[p],vb2=b2[p],vb3=b3[p];
                    s00+=va0*vb0; s01+=va0*vb1; s02+=va0*vb2; s03+=va0*vb3;
                    s10+=va1*vb0; s11+=va1*vb1; s12+=va1*vb2; s13+=va1*vb3;
                    s20+=va2*vb0; s21+=va2*vb1; s22+=va2*vb2; s23+=va2*vb3;
                }
                r0=_mm_add_ps(r0,_mm_set_ps(s03,s02,s01,s00)); r1=_mm_add_ps(r1,_mm_set_ps(s13,s12,s11,s10)); r2=_mm_add_ps(r2,_mm_set_ps(s23,s22,s21,s20));
            }
            if (beta == 0.0f) {
                _mm_storeu_ps(c0+j,_mm_mul_ps(valpha4,r0)); _mm_storeu_ps(c1+j,_mm_mul_ps(valpha4,r1)); _mm_storeu_ps(c2+j,_mm_mul_ps(valpha4,r2));
            } else {
                _mm_storeu_ps(c0+j,_mm_fmadd_ps(valpha4,r0,_mm_mul_ps(vbeta4,_mm_loadu_ps(c0+j))));
                _mm_storeu_ps(c1+j,_mm_fmadd_ps(valpha4,r1,_mm_mul_ps(vbeta4,_mm_loadu_ps(c1+j))));
                _mm_storeu_ps(c2+j,_mm_fmadd_ps(valpha4,r2,_mm_mul_ps(vbeta4,_mm_loadu_ps(c2+j))));
            }
        }
        for (; j < m; ++j) {
            const float *bj=A+size_t(j)*k; __m256 vs0=_mm256_setzero_ps(),vs1=_mm256_setzero_ps(),vs2=_mm256_setzero_ps(); int p=0;
            for (; p+8<=k; p+=8) { __m256 vb=_mm256_loadu_ps(bj+p); vs0=_mm256_fmadd_ps(_mm256_loadu_ps(a0+p),vb,vs0); vs1=_mm256_fmadd_ps(_mm256_loadu_ps(a1+p),vb,vs1); vs2=_mm256_fmadd_ps(_mm256_loadu_ps(a2+p),vb,vs2); }
            float r0=hsum_ps(vs0), r1=hsum_ps(vs1), r2=hsum_ps(vs2);
            for (; p<k; ++p) { float bv=bj[p]; r0+=a0[p]*bv; r1+=a1[p]*bv; r2+=a2[p]*bv; }
            if (beta==0.0f) { c0[j]=alpha*r0; c1[j]=alpha*r1; c2[j]=alpha*r2; }
            else { c0[j]=beta*c0[j]+alpha*r0; c1[j]=beta*c1[j]+alpha*r1; c2[j]=beta*c2[j]+alpha*r2; }
        }
    }
    for (; i < m; ++i) {
        const float *ai=A+size_t(i)*k; float *ci=C+size_t(i)*m; int j=i;
        for (; j + 4 <= m; j += 4) {
            const float *b0=A+size_t(j+0)*k,*b1=A+size_t(j+1)*k,*b2=A+size_t(j+2)*k,*b3=A+size_t(j+3)*k;
            __m256 v0=_mm256_setzero_ps(),v1=_mm256_setzero_ps(),v2=_mm256_setzero_ps(),v3=_mm256_setzero_ps(); int p=0;
            for (; p+8<=k; p+=8) { __m256 va=_mm256_loadu_ps(ai+p); v0=_mm256_fmadd_ps(va,_mm256_loadu_ps(b0+p),v0); v1=_mm256_fmadd_ps(va,_mm256_loadu_ps(b1+p),v1); v2=_mm256_fmadd_ps(va,_mm256_loadu_ps(b2+p),v2); v3=_mm256_fmadd_ps(va,_mm256_loadu_ps(b3+p),v3); }
            __m128 r=hsum4_ps(v0,v1,v2,v3);
            if (p < k) { float s0=0,s1=0,s2=0,s3=0; for (;p<k;++p){float va=ai[p]; s0+=va*b0[p]; s1+=va*b1[p]; s2+=va*b2[p]; s3+=va*b3[p];} r=_mm_add_ps(r,_mm_set_ps(s3,s2,s1,s0)); }
            if (beta==0.0f) _mm_storeu_ps(ci+j,_mm_mul_ps(valpha4,r));
            else _mm_storeu_ps(ci+j,_mm_fmadd_ps(valpha4,r,_mm_mul_ps(vbeta4,_mm_loadu_ps(ci+j))));
        }
        for (; j < m; ++j) {
            const float *bj=A+size_t(j)*k; __m256 vs=_mm256_setzero_ps(); int p=0;
            for (; p+8<=k; p+=8) vs=_mm256_fmadd_ps(_mm256_loadu_ps(ai+p),_mm256_loadu_ps(bj+p),vs);
            float r=hsum_ps(vs); for (;p<k;++p) r+=ai[p]*bj[p];
            ci[j]=(beta==0.0f)?alpha*r:beta*ci[j]+alpha*r;
        }
    }
    for (int r = 1; r < m; ++r)
        for (int c = 0; c < r; ++c) C[size_t(r) * m + c] = C[size_t(c) * m + r];
}

IFCI_NOINLINE inline void ssyrk_sym_nn(const BlasLapackAPI &, int n, const float *M, float *M2, int64_t &flops) noexcept {
    if (n <= 0) return;
    int lo_arr[512], hi_arr[512];
    const bool use_band = (n <= 512);
    if (use_band) {
        for (int r = 0; r < n; ++r) {
            const float *mr = M + size_t(r) * n;
            int l = 0, hi = n - 1;
            while (l < n && std::fabs(mr[l]) <= 3e-6f) ++l;
            while (hi >= l && std::fabs(mr[hi]) <= 3e-6f) --hi;
            lo_arr[r] = l; hi_arr[r] = hi;
        }
    }
    int64_t ops = 0;
    int i = 0;
    for (; i + 6 <= n; i += 6) {
        int i_lo = 0, i_hi = n - 1;
        if (use_band) {
            i_lo = lo_arr[i]; i_hi = hi_arr[i];
            for (int r = 1; r < 6; ++r) { if (lo_arr[i+r] < i_lo) i_lo = lo_arr[i+r]; if (hi_arr[i+r] > i_hi) i_hi = hi_arr[i+r]; }
        }
        float *c0p=M2+size_t(i+0)*n,*c1p=M2+size_t(i+1)*n,*c2p=M2+size_t(i+2)*n;
        float *c3p=M2+size_t(i+3)*n,*c4p=M2+size_t(i+4)*n,*c5p=M2+size_t(i+5)*n;
        int j = i;
        for (; j + 16 <= n; j += 16) {
            int p0 = 0, p1 = n - 1;
            if (use_band) {
                int j_lo = lo_arr[j], j_hi = hi_arr[j];
                for (int c = 1; c < 16; ++c) { if (lo_arr[j+c] < j_lo) j_lo = lo_arr[j+c]; if (hi_arr[j+c] > j_hi) j_hi = hi_arr[j+c]; }
                p0 = std::max(i_lo, j_lo); p1 = std::min(i_hi, j_hi);
            }
            __m256 c00=_mm256_setzero_ps(),c01=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c11=_mm256_setzero_ps();
            __m256 c20=_mm256_setzero_ps(),c21=_mm256_setzero_ps(),c30=_mm256_setzero_ps(),c31=_mm256_setzero_ps();
            __m256 c40=_mm256_setzero_ps(),c41=_mm256_setzero_ps(),c50=_mm256_setzero_ps(),c51=_mm256_setzero_ps();
            if (p0 <= p1) {
                ops += 2LL * 6 * 16 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) {
                    const float *mp = M + size_t(p) * n;
                    __m256 b0 = _mm256_loadu_ps(mp + j), b1 = _mm256_loadu_ps(mp + j + 8);
                    const float *ai = mp + i; __m256 aa;
                    aa=_mm256_set1_ps(ai[0]); c00=_mm256_fmadd_ps(aa,b0,c00); c01=_mm256_fmadd_ps(aa,b1,c01);
                    aa=_mm256_set1_ps(ai[1]); c10=_mm256_fmadd_ps(aa,b0,c10); c11=_mm256_fmadd_ps(aa,b1,c11);
                    aa=_mm256_set1_ps(ai[2]); c20=_mm256_fmadd_ps(aa,b0,c20); c21=_mm256_fmadd_ps(aa,b1,c21);
                    aa=_mm256_set1_ps(ai[3]); c30=_mm256_fmadd_ps(aa,b0,c30); c31=_mm256_fmadd_ps(aa,b1,c31);
                    aa=_mm256_set1_ps(ai[4]); c40=_mm256_fmadd_ps(aa,b0,c40); c41=_mm256_fmadd_ps(aa,b1,c41);
                    aa=_mm256_set1_ps(ai[5]); c50=_mm256_fmadd_ps(aa,b0,c50); c51=_mm256_fmadd_ps(aa,b1,c51);
                }
            }
            _mm256_storeu_ps(c0p+j,c00); _mm256_storeu_ps(c0p+j+8,c01); _mm256_storeu_ps(c1p+j,c10); _mm256_storeu_ps(c1p+j+8,c11);
            _mm256_storeu_ps(c2p+j,c20); _mm256_storeu_ps(c2p+j+8,c21); _mm256_storeu_ps(c3p+j,c30); _mm256_storeu_ps(c3p+j+8,c31);
            _mm256_storeu_ps(c4p+j,c40); _mm256_storeu_ps(c4p+j+8,c41); _mm256_storeu_ps(c5p+j,c50); _mm256_storeu_ps(c5p+j+8,c51);
        }
        for (; j + 8 <= n; j += 8) {
            int p0 = 0, p1 = n - 1;
            if (use_band) {
                int j_lo = lo_arr[j], j_hi = hi_arr[j];
                for (int c = 1; c < 8; ++c) { if (lo_arr[j+c] < j_lo) j_lo = lo_arr[j+c]; if (hi_arr[j+c] > j_hi) j_hi = hi_arr[j+c]; }
                p0 = std::max(i_lo, j_lo); p1 = std::min(i_hi, j_hi);
            }
            __m256 c00=_mm256_setzero_ps(),c10=_mm256_setzero_ps(),c20=_mm256_setzero_ps(),c30=_mm256_setzero_ps(),c40=_mm256_setzero_ps(),c50=_mm256_setzero_ps();
            if (p0 <= p1) {
                ops += 2LL * 6 * 8 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) {
                    const float *mp=M+size_t(p)*n; __m256 b0=_mm256_loadu_ps(mp+j); const float *ai=mp+i;
                    c00=_mm256_fmadd_ps(_mm256_set1_ps(ai[0]),b0,c00); c10=_mm256_fmadd_ps(_mm256_set1_ps(ai[1]),b0,c10);
                    c20=_mm256_fmadd_ps(_mm256_set1_ps(ai[2]),b0,c20); c30=_mm256_fmadd_ps(_mm256_set1_ps(ai[3]),b0,c30);
                    c40=_mm256_fmadd_ps(_mm256_set1_ps(ai[4]),b0,c40); c50=_mm256_fmadd_ps(_mm256_set1_ps(ai[5]),b0,c50);
                }
            }
            _mm256_storeu_ps(c0p+j,c00); _mm256_storeu_ps(c1p+j,c10); _mm256_storeu_ps(c2p+j,c20);
            _mm256_storeu_ps(c3p+j,c30); _mm256_storeu_ps(c4p+j,c40); _mm256_storeu_ps(c5p+j,c50);
        }
        for (; j < n; ++j) {
            int p0 = use_band ? std::max(i_lo, lo_arr[j]) : 0, p1 = use_band ? std::min(i_hi, hi_arr[j]) : (n - 1);
            float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0;
            if (p0 <= p1) {
                ops += 2LL * 6 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) { const float *mp=M+size_t(p)*n; float bj=mp[j]; const float *ai=mp+i; s0+=ai[0]*bj; s1+=ai[1]*bj; s2+=ai[2]*bj; s3+=ai[3]*bj; s4+=ai[4]*bj; s5+=ai[5]*bj; }
            }
            c0p[j]=s0; c1p[j]=s1; c2p[j]=s2; c3p[j]=s3; c4p[j]=s4; c5p[j]=s5;
        }
    }
    for (; i < n; ++i) {
        int i_lo = use_band ? lo_arr[i] : 0, i_hi = use_band ? hi_arr[i] : (n - 1);
        float *cip = M2 + size_t(i) * n; int j = i;
        for (; j + 8 <= n; j += 8) {
            int p0 = 0, p1 = n - 1;
            if (use_band) {
                int j_lo = lo_arr[j], j_hi = hi_arr[j];
                for (int c = 1; c < 8; ++c) { if (lo_arr[j+c] < j_lo) j_lo = lo_arr[j+c]; if (hi_arr[j+c] > j_hi) j_hi = hi_arr[j+c]; }
                p0 = std::max(i_lo, j_lo); p1 = std::min(i_hi, j_hi);
            }
            __m256 c0 = _mm256_setzero_ps();
            if (p0 <= p1) {
                ops += 2LL * 8 * (p1 - p0 + 1);
                for (int p = p0; p <= p1; ++p) { const float *mp=M+size_t(p)*n; c0=_mm256_fmadd_ps(_mm256_set1_ps(mp[i]),_mm256_loadu_ps(mp+j),c0); }
            }
            _mm256_storeu_ps(cip + j, c0);
        }
        for (; j < n; ++j) {
            int p0 = use_band ? std::max(i_lo, lo_arr[j]) : 0, p1 = use_band ? std::min(i_hi, hi_arr[j]) : (n - 1);
            float s = 0;
            if (p0 <= p1) { ops += 2LL * (p1 - p0 + 1); for (int p = p0; p <= p1; ++p) { const float *mp=M+size_t(p)*n; s+=mp[i]*mp[j]; } }
            cip[j] = s;
        }
    }
    for (int r = 1; r < n; ++r)
        for (int c = 0; c < r; ++c) M2[size_t(r) * n + c] = M2[size_t(c) * n + r];
    flops += ops;
}

inline void sgemv_n(const BlasLapackAPI &, int m, int n, float alpha, const float *A, const float *x, float beta, float *y, int64_t &flops) noexcept {
    if (m <= 0 || n <= 0) return;
    flops += 2LL * m * n + (beta != 0.0f ? m : 0LL);
    int i = 0;
    for (; i + 4 <= m; i += 4) {
        const float *a0 = A + size_t(i + 0) * n, *a1 = A + size_t(i + 1) * n, *a2 = A + size_t(i + 2) * n, *a3 = A + size_t(i + 3) * n;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256 vx = _mm256_loadu_ps(x + j);
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + j), vx, s0); s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + j), vx, s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + j), vx, s2); s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + j), vx, s3);
        }
        float r0 = hsum_ps(s0), r1 = hsum_ps(s1), r2 = hsum_ps(s2), r3 = hsum_ps(s3);
        for (; j < n; ++j) { float xj = x[j]; r0 += a0[j] * xj; r1 += a1[j] * xj; r2 += a2[j] * xj; r3 += a3[j] * xj; }
        if (beta == 0.0f) { y[i+0] = alpha*r0; y[i+1] = alpha*r1; y[i+2] = alpha*r2; y[i+3] = alpha*r3; }
        else { y[i+0] = beta*y[i+0]+alpha*r0; y[i+1] = beta*y[i+1]+alpha*r1; y[i+2] = beta*y[i+2]+alpha*r2; y[i+3] = beta*y[i+3]+alpha*r3; }
    }
    for (; i < m; ++i) {
        const float *ai = A + size_t(i) * n;
        __m256 s0 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= n; j += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ai + j), _mm256_loadu_ps(x + j), s0);
        float r0 = hsum_ps(s0);
        for (; j < n; ++j) r0 += ai[j] * x[j];
        y[i] = (beta == 0.0f) ? alpha * r0 : beta * y[i] + alpha * r0;
    }
}

IFCI_COLD inline void dgemm_nn(const BlasLapackAPI &, int m, int n, int k, double alpha, const double *A, const double *B, double beta, double *C, int64_t &flops) noexcept {
    if (m <= 0 || n <= 0) return;
    flops += 2LL * m * n * k + (beta != 0.0 ? int64_t(m) * n : 0LL);
    if (k <= 0) {
        if (beta == 0.0) std::memset(C, 0, size_t(m) * n * sizeof(double));
        else if (beta != 1.0) for (int i = 0; i < m * n; ++i) C[i] *= beta;
        return;
    }
    constexpr int MC = 48, NC = 48, KC = 96;
    const __m256d valpha = _mm256_set1_pd(alpha);
    for (int jc = 0; jc < n; jc += NC) {
        int j1 = std::min(n, jc + NC);
        for (int pc = 0; pc < k; pc += KC) {
            int p1 = std::min(k, pc + KC);
            const bool init_zero = (pc == 0 && beta == 0.0);
            const double beta_eff = (pc == 0 ? beta : 1.0);
            const __m256d vbeta = _mm256_set1_pd(beta_eff);
            for (int ic = 0; ic < m; ic += MC) {
                int i1 = std::min(m, ic + MC);
                int i = ic;
                for (; i + 4 <= i1; i += 4) {
                    const double *a0p = A + size_t(i + 0) * k, *a1p = A + size_t(i + 1) * k, *a2p = A + size_t(i + 2) * k, *a3p = A + size_t(i + 3) * k;
                    double *c0p = C + size_t(i + 0) * n, *c1p = C + size_t(i + 1) * n, *c2p = C + size_t(i + 2) * n, *c3p = C + size_t(i + 3) * n;
                    int j = jc;
                    for (; j + 8 <= j1; j += 8) {
                        __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
                        __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
                        __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
                        __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
                        for (int p = pc; p < p1; ++p) {
                            const double *bp = B + size_t(p) * n + j;
                            __m256d b0 = _mm256_loadu_pd(bp), b1 = _mm256_loadu_pd(bp + 4);
                            __m256d a0 = _mm256_set1_pd(a0p[p]); c00 = _mm256_fmadd_pd(a0, b0, c00); c01 = _mm256_fmadd_pd(a0, b1, c01);
                            __m256d a1 = _mm256_set1_pd(a1p[p]); c10 = _mm256_fmadd_pd(a1, b0, c10); c11 = _mm256_fmadd_pd(a1, b1, c11);
                            __m256d a2 = _mm256_set1_pd(a2p[p]); c20 = _mm256_fmadd_pd(a2, b0, c20); c21 = _mm256_fmadd_pd(a2, b1, c21);
                            __m256d a3 = _mm256_set1_pd(a3p[p]); c30 = _mm256_fmadd_pd(a3, b0, c30); c31 = _mm256_fmadd_pd(a3, b1, c31);
                        }
                        if (init_zero) {
                            _mm256_storeu_pd(c0p + j, _mm256_mul_pd(valpha, c00)); _mm256_storeu_pd(c0p + j + 4, _mm256_mul_pd(valpha, c01));
                            _mm256_storeu_pd(c1p + j, _mm256_mul_pd(valpha, c10)); _mm256_storeu_pd(c1p + j + 4, _mm256_mul_pd(valpha, c11));
                            _mm256_storeu_pd(c2p + j, _mm256_mul_pd(valpha, c20)); _mm256_storeu_pd(c2p + j + 4, _mm256_mul_pd(valpha, c21));
                            _mm256_storeu_pd(c3p + j, _mm256_mul_pd(valpha, c30)); _mm256_storeu_pd(c3p + j + 4, _mm256_mul_pd(valpha, c31));
                        } else if (beta_eff == 1.0) {
                            _mm256_storeu_pd(c0p + j, _mm256_fmadd_pd(valpha, c00, _mm256_loadu_pd(c0p + j))); _mm256_storeu_pd(c0p + j + 4, _mm256_fmadd_pd(valpha, c01, _mm256_loadu_pd(c0p + j + 4)));
                            _mm256_storeu_pd(c1p + j, _mm256_fmadd_pd(valpha, c10, _mm256_loadu_pd(c1p + j))); _mm256_storeu_pd(c1p + j + 4, _mm256_fmadd_pd(valpha, c11, _mm256_loadu_pd(c1p + j + 4)));
                            _mm256_storeu_pd(c2p + j, _mm256_fmadd_pd(valpha, c20, _mm256_loadu_pd(c2p + j))); _mm256_storeu_pd(c2p + j + 4, _mm256_fmadd_pd(valpha, c21, _mm256_loadu_pd(c2p + j + 4)));
                            _mm256_storeu_pd(c3p + j, _mm256_fmadd_pd(valpha, c30, _mm256_loadu_pd(c3p + j))); _mm256_storeu_pd(c3p + j + 4, _mm256_fmadd_pd(valpha, c31, _mm256_loadu_pd(c3p + j + 4)));
                        } else {
                            _mm256_storeu_pd(c0p + j, _mm256_fmadd_pd(valpha, c00, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c0p + j)))); _mm256_storeu_pd(c0p + j + 4, _mm256_fmadd_pd(valpha, c01, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c0p + j + 4))));
                            _mm256_storeu_pd(c1p + j, _mm256_fmadd_pd(valpha, c10, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c1p + j)))); _mm256_storeu_pd(c1p + j + 4, _mm256_fmadd_pd(valpha, c11, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c1p + j + 4))));
                            _mm256_storeu_pd(c2p + j, _mm256_fmadd_pd(valpha, c20, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c2p + j)))); _mm256_storeu_pd(c2p + j + 4, _mm256_fmadd_pd(valpha, c21, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c2p + j + 4))));
                            _mm256_storeu_pd(c3p + j, _mm256_fmadd_pd(valpha, c30, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c3p + j)))); _mm256_storeu_pd(c3p + j + 4, _mm256_fmadd_pd(valpha, c31, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c3p + j + 4))));
                        }
                    }
                    for (; j + 4 <= j1; j += 4) {
                        __m256d c00 = _mm256_setzero_pd(), c10 = _mm256_setzero_pd(), c20 = _mm256_setzero_pd(), c30 = _mm256_setzero_pd();
                        for (int p = pc; p < p1; ++p) {
                            __m256d b0 = _mm256_loadu_pd(B + size_t(p) * n + j);
                            c00 = _mm256_fmadd_pd(_mm256_set1_pd(a0p[p]), b0, c00); c10 = _mm256_fmadd_pd(_mm256_set1_pd(a1p[p]), b0, c10);
                            c20 = _mm256_fmadd_pd(_mm256_set1_pd(a2p[p]), b0, c20); c30 = _mm256_fmadd_pd(_mm256_set1_pd(a3p[p]), b0, c30);
                        }
                        if (init_zero) {
                            _mm256_storeu_pd(c0p + j, _mm256_mul_pd(valpha, c00)); _mm256_storeu_pd(c1p + j, _mm256_mul_pd(valpha, c10));
                            _mm256_storeu_pd(c2p + j, _mm256_mul_pd(valpha, c20)); _mm256_storeu_pd(c3p + j, _mm256_mul_pd(valpha, c30));
                        } else if (beta_eff == 1.0) {
                            _mm256_storeu_pd(c0p + j, _mm256_fmadd_pd(valpha, c00, _mm256_loadu_pd(c0p + j))); _mm256_storeu_pd(c1p + j, _mm256_fmadd_pd(valpha, c10, _mm256_loadu_pd(c1p + j)));
                            _mm256_storeu_pd(c2p + j, _mm256_fmadd_pd(valpha, c20, _mm256_loadu_pd(c2p + j))); _mm256_storeu_pd(c3p + j, _mm256_fmadd_pd(valpha, c30, _mm256_loadu_pd(c3p + j)));
                        } else {
                            _mm256_storeu_pd(c0p + j, _mm256_fmadd_pd(valpha, c00, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c0p + j)))); _mm256_storeu_pd(c1p + j, _mm256_fmadd_pd(valpha, c10, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c1p + j))));
                            _mm256_storeu_pd(c2p + j, _mm256_fmadd_pd(valpha, c20, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c2p + j)))); _mm256_storeu_pd(c3p + j, _mm256_fmadd_pd(valpha, c30, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c3p + j))));
                        }
                    }
                    for (; j < j1; ++j) {
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                        for (int p = pc; p < p1; ++p) { double bp = B[size_t(p) * n + j]; s0 += a0p[p]*bp; s1 += a1p[p]*bp; s2 += a2p[p]*bp; s3 += a3p[p]*bp; }
                        if (init_zero) { c0p[j] = alpha*s0; c1p[j] = alpha*s1; c2p[j] = alpha*s2; c3p[j] = alpha*s3; }
                        else { c0p[j] = beta_eff*c0p[j]+alpha*s0; c1p[j] = beta_eff*c1p[j]+alpha*s1; c2p[j] = beta_eff*c2p[j]+alpha*s2; c3p[j] = beta_eff*c3p[j]+alpha*s3; }
                    }
                }
                for (; i < i1; ++i) {
                    const double *ap = A + size_t(i) * k; double *cp = C + size_t(i) * n; int j = jc;
                    for (; j + 4 <= j1; j += 4) {
                        __m256d c0 = _mm256_setzero_pd();
                        for (int p = pc; p < p1; ++p) c0 = _mm256_fmadd_pd(_mm256_set1_pd(ap[p]), _mm256_loadu_pd(B + size_t(p) * n + j), c0);
                        if (init_zero) _mm256_storeu_pd(cp + j, _mm256_mul_pd(valpha, c0));
                        else if (beta_eff == 1.0) _mm256_storeu_pd(cp + j, _mm256_fmadd_pd(valpha, c0, _mm256_loadu_pd(cp + j)));
                        else _mm256_storeu_pd(cp + j, _mm256_fmadd_pd(valpha, c0, _mm256_mul_pd(vbeta, _mm256_loadu_pd(cp + j))));
                    }
                    for (; j < j1; ++j) {
                        double s = 0.0; for (int p = pc; p < p1; ++p) s += ap[p] * B[size_t(p) * n + j];
                        cp[j] = init_zero ? alpha * s : beta_eff * cp[j] + alpha * s;
                    }
                }
            }
        }
    }
}

IFCI_COLD inline void dgemm_tn(const BlasLapackAPI &, int m, int n, int k, double alpha, const double *A, const double *B, double beta, double *C, int64_t &flops) noexcept {
    if (m <= 0 || n <= 0) return;
    flops += 2LL * m * n * k + (beta != 0.0 ? int64_t(m) * n : 0LL);
    if (k <= 0) {
        if (beta == 0.0) std::memset(C, 0, size_t(m) * n * sizeof(double));
        else if (beta != 1.0) for (int i = 0; i < m * n; ++i) C[i] *= beta;
        return;
    }
    constexpr int MC = 48, NC = 48, KC = 96;
    const __m256d valpha = _mm256_set1_pd(alpha);
    for (int jc = 0; jc < n; jc += NC) {
        int j1 = std::min(n, jc + NC);
        for (int pc = 0; pc < k; pc += KC) {
            int p1 = std::min(k, pc + KC);
            const bool init_zero = (pc == 0 && beta == 0.0);
            const double beta_eff = (pc == 0 ? beta : 1.0);
            const __m256d vbeta = _mm256_set1_pd(beta_eff);
            for (int ic = 0; ic < m; ic += MC) {
                int i1 = std::min(m, ic + MC);
                int i = ic;
                for (; i + 4 <= i1; i += 4) {
                    double *c0p = C + size_t(i + 0) * n, *c1p = C + size_t(i + 1) * n, *c2p = C + size_t(i + 2) * n, *c3p = C + size_t(i + 3) * n;
                    int j = jc;
                    for (; j + 8 <= j1; j += 8) {
                        __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
                        __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
                        __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
                        __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
                        for (int p = pc; p < p1; ++p) {
                            const double *ap = A + size_t(p) * m + i;
                            const double *bp = B + size_t(p) * n + j;
                            __m256d b0 = _mm256_loadu_pd(bp), b1 = _mm256_loadu_pd(bp + 4);
                            __m256d a0 = _mm256_set1_pd(ap[0]); c00 = _mm256_fmadd_pd(a0, b0, c00); c01 = _mm256_fmadd_pd(a0, b1, c01);
                            __m256d a1 = _mm256_set1_pd(ap[1]); c10 = _mm256_fmadd_pd(a1, b0, c10); c11 = _mm256_fmadd_pd(a1, b1, c11);
                            __m256d a2 = _mm256_set1_pd(ap[2]); c20 = _mm256_fmadd_pd(a2, b0, c20); c21 = _mm256_fmadd_pd(a2, b1, c21);
                            __m256d a3 = _mm256_set1_pd(ap[3]); c30 = _mm256_fmadd_pd(a3, b0, c30); c31 = _mm256_fmadd_pd(a3, b1, c31);
                        }
                        if (init_zero) {
                            _mm256_storeu_pd(c0p + j, _mm256_mul_pd(valpha, c00)); _mm256_storeu_pd(c0p + j + 4, _mm256_mul_pd(valpha, c01));
                            _mm256_storeu_pd(c1p + j, _mm256_mul_pd(valpha, c10)); _mm256_storeu_pd(c1p + j + 4, _mm256_mul_pd(valpha, c11));
                            _mm256_storeu_pd(c2p + j, _mm256_mul_pd(valpha, c20)); _mm256_storeu_pd(c2p + j + 4, _mm256_mul_pd(valpha, c21));
                            _mm256_storeu_pd(c3p + j, _mm256_mul_pd(valpha, c30)); _mm256_storeu_pd(c3p + j + 4, _mm256_mul_pd(valpha, c31));
                        } else if (beta_eff == 1.0) {
                            _mm256_storeu_pd(c0p + j, _mm256_fmadd_pd(valpha, c00, _mm256_loadu_pd(c0p + j))); _mm256_storeu_pd(c0p + j + 4, _mm256_fmadd_pd(valpha, c01, _mm256_loadu_pd(c0p + j + 4)));
                            _mm256_storeu_pd(c1p + j, _mm256_fmadd_pd(valpha, c10, _mm256_loadu_pd(c1p + j))); _mm256_storeu_pd(c1p + j + 4, _mm256_fmadd_pd(valpha, c11, _mm256_loadu_pd(c1p + j + 4)));
                            _mm256_storeu_pd(c2p + j, _mm256_fmadd_pd(valpha, c20, _mm256_loadu_pd(c2p + j))); _mm256_storeu_pd(c2p + j + 4, _mm256_fmadd_pd(valpha, c21, _mm256_loadu_pd(c2p + j + 4)));
                            _mm256_storeu_pd(c3p + j, _mm256_fmadd_pd(valpha, c30, _mm256_loadu_pd(c3p + j))); _mm256_storeu_pd(c3p + j + 4, _mm256_fmadd_pd(valpha, c31, _mm256_loadu_pd(c3p + j + 4)));
                        } else {
                            _mm256_storeu_pd(c0p + j, _mm256_fmadd_pd(valpha, c00, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c0p + j)))); _mm256_storeu_pd(c0p + j + 4, _mm256_fmadd_pd(valpha, c01, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c0p + j + 4))));
                            _mm256_storeu_pd(c1p + j, _mm256_fmadd_pd(valpha, c10, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c1p + j)))); _mm256_storeu_pd(c1p + j + 4, _mm256_fmadd_pd(valpha, c11, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c1p + j + 4))));
                            _mm256_storeu_pd(c2p + j, _mm256_fmadd_pd(valpha, c20, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c2p + j)))); _mm256_storeu_pd(c2p + j + 4, _mm256_fmadd_pd(valpha, c21, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c2p + j + 4))));
                            _mm256_storeu_pd(c3p + j, _mm256_fmadd_pd(valpha, c30, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c3p + j)))); _mm256_storeu_pd(c3p + j + 4, _mm256_fmadd_pd(valpha, c31, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c3p + j + 4))));
                        }
                    }
                    for (; j + 4 <= j1; j += 4) {
                        __m256d c00 = _mm256_setzero_pd(), c10 = _mm256_setzero_pd(), c20 = _mm256_setzero_pd(), c30 = _mm256_setzero_pd();
                        for (int p = pc; p < p1; ++p) {
                            const double *ap = A + size_t(p) * m + i;
                            __m256d b0 = _mm256_loadu_pd(B + size_t(p) * n + j);
                            c00 = _mm256_fmadd_pd(_mm256_set1_pd(ap[0]), b0, c00); c10 = _mm256_fmadd_pd(_mm256_set1_pd(ap[1]), b0, c10);
                            c20 = _mm256_fmadd_pd(_mm256_set1_pd(ap[2]), b0, c20); c30 = _mm256_fmadd_pd(_mm256_set1_pd(ap[3]), b0, c30);
                        }
                        if (init_zero) {
                            _mm256_storeu_pd(c0p + j, _mm256_mul_pd(valpha, c00)); _mm256_storeu_pd(c1p + j, _mm256_mul_pd(valpha, c10));
                            _mm256_storeu_pd(c2p + j, _mm256_mul_pd(valpha, c20)); _mm256_storeu_pd(c3p + j, _mm256_mul_pd(valpha, c30));
                        } else if (beta_eff == 1.0) {
                            _mm256_storeu_pd(c0p + j, _mm256_fmadd_pd(valpha, c00, _mm256_loadu_pd(c0p + j))); _mm256_storeu_pd(c1p + j, _mm256_fmadd_pd(valpha, c10, _mm256_loadu_pd(c1p + j)));
                            _mm256_storeu_pd(c2p + j, _mm256_fmadd_pd(valpha, c20, _mm256_loadu_pd(c2p + j))); _mm256_storeu_pd(c3p + j, _mm256_fmadd_pd(valpha, c30, _mm256_loadu_pd(c3p + j)));
                        } else {
                            _mm256_storeu_pd(c0p + j, _mm256_fmadd_pd(valpha, c00, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c0p + j)))); _mm256_storeu_pd(c1p + j, _mm256_fmadd_pd(valpha, c10, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c1p + j))));
                            _mm256_storeu_pd(c2p + j, _mm256_fmadd_pd(valpha, c20, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c2p + j)))); _mm256_storeu_pd(c3p + j, _mm256_fmadd_pd(valpha, c30, _mm256_mul_pd(vbeta, _mm256_loadu_pd(c3p + j))));
                        }
                    }
                    for (; j < j1; ++j) {
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                        for (int p = pc; p < p1; ++p) { const double *ap = A + size_t(p)*m + i; double bp = B[size_t(p)*n + j]; s0 += ap[0]*bp; s1 += ap[1]*bp; s2 += ap[2]*bp; s3 += ap[3]*bp; }
                        if (init_zero) { c0p[j] = alpha*s0; c1p[j] = alpha*s1; c2p[j] = alpha*s2; c3p[j] = alpha*s3; }
                        else { c0p[j] = beta_eff*c0p[j]+alpha*s0; c1p[j] = beta_eff*c1p[j]+alpha*s1; c2p[j] = beta_eff*c2p[j]+alpha*s2; c3p[j] = beta_eff*c3p[j]+alpha*s3; }
                    }
                }
                for (; i < i1; ++i) {
                    double *cp = C + size_t(i) * n; int j = jc;
                    for (; j + 4 <= j1; j += 4) {
                        __m256d c0 = _mm256_setzero_pd();
                        for (int p = pc; p < p1; ++p) c0 = _mm256_fmadd_pd(_mm256_set1_pd(A[size_t(p) * m + i]), _mm256_loadu_pd(B + size_t(p) * n + j), c0);
                        if (init_zero) _mm256_storeu_pd(cp + j, _mm256_mul_pd(valpha, c0));
                        else if (beta_eff == 1.0) _mm256_storeu_pd(cp + j, _mm256_fmadd_pd(valpha, c0, _mm256_loadu_pd(cp + j)));
                        else _mm256_storeu_pd(cp + j, _mm256_fmadd_pd(valpha, c0, _mm256_mul_pd(vbeta, _mm256_loadu_pd(cp + j))));
                    }
                    for (; j < j1; ++j) {
                        double s = 0.0; for (int p = pc; p < p1; ++p) s += A[size_t(p) * m + i] * B[size_t(p) * n + j];
                        cp[j] = init_zero ? alpha * s : beta_eff * cp[j] + alpha * s;
                    }
                }
            }
        }
    }
}

IFCI_COLD inline void dgemm_nt(const BlasLapackAPI &, int m, int n, int k, double alpha, const double *A, const double *B, double beta, double *C, int64_t &flops) noexcept {
    if (m <= 0 || n <= 0) return;
    flops += 2LL * m * n * k + (beta != 0.0 ? int64_t(m) * n : 0LL);
    int i = 0;
    for (; i + 3 <= m; i += 3) {
        const double *a0 = A + size_t(i + 0) * k, *a1 = A + size_t(i + 1) * k, *a2 = A + size_t(i + 2) * k;
        double *c0 = C + size_t(i + 0) * n, *c1 = C + size_t(i + 1) * n, *c2 = C + size_t(i + 2) * n;
        int j = 0;
        for (; j + 4 <= n; j += 4) {
            const double *b0 = B + size_t(j + 0) * k, *b1 = B + size_t(j + 1) * k, *b2 = B + size_t(j + 2) * k, *b3 = B + size_t(j + 3) * k;
            __m256d v00 = _mm256_setzero_pd(), v01 = _mm256_setzero_pd(), v02 = _mm256_setzero_pd(), v03 = _mm256_setzero_pd();
            __m256d v10 = _mm256_setzero_pd(), v11 = _mm256_setzero_pd(), v12 = _mm256_setzero_pd(), v13 = _mm256_setzero_pd();
            __m256d v20 = _mm256_setzero_pd(), v21 = _mm256_setzero_pd(), v22 = _mm256_setzero_pd(), v23 = _mm256_setzero_pd();
            int p = 0;
            for (; p + 4 <= k; p += 4) {
                __m256d va0 = _mm256_loadu_pd(a0 + p), va1 = _mm256_loadu_pd(a1 + p), va2 = _mm256_loadu_pd(a2 + p);
                __m256d vb0 = _mm256_loadu_pd(b0 + p); v00 = _mm256_fmadd_pd(va0, vb0, v00); v10 = _mm256_fmadd_pd(va1, vb0, v10); v20 = _mm256_fmadd_pd(va2, vb0, v20);
                __m256d vb1 = _mm256_loadu_pd(b1 + p); v01 = _mm256_fmadd_pd(va0, vb1, v01); v11 = _mm256_fmadd_pd(va1, vb1, v11); v21 = _mm256_fmadd_pd(va2, vb1, v21);
                __m256d vb2 = _mm256_loadu_pd(b2 + p); v02 = _mm256_fmadd_pd(va0, vb2, v02); v12 = _mm256_fmadd_pd(va1, vb2, v12); v22 = _mm256_fmadd_pd(va2, vb2, v22);
                __m256d vb3 = _mm256_loadu_pd(b3 + p); v03 = _mm256_fmadd_pd(va0, vb3, v03); v13 = _mm256_fmadd_pd(va1, vb3, v13); v23 = _mm256_fmadd_pd(va2, vb3, v23);
            }
            double s00 = hsum_pd(v00), s01 = hsum_pd(v01), s02 = hsum_pd(v02), s03 = hsum_pd(v03);
            double s10 = hsum_pd(v10), s11 = hsum_pd(v11), s12 = hsum_pd(v12), s13 = hsum_pd(v13);
            double s20 = hsum_pd(v20), s21 = hsum_pd(v21), s22 = hsum_pd(v22), s23 = hsum_pd(v23);
            for (; p < k; ++p) {
                double va0 = a0[p], va1 = a1[p], va2 = a2[p], vb0 = b0[p], vb1 = b1[p], vb2 = b2[p], vb3 = b3[p];
                s00 += va0*vb0; s01 += va0*vb1; s02 += va0*vb2; s03 += va0*vb3;
                s10 += va1*vb0; s11 += va1*vb1; s12 += va1*vb2; s13 += va1*vb3;
                s20 += va2*vb0; s21 += va2*vb1; s22 += va2*vb2; s23 += va2*vb3;
            }
            if (beta == 0.0) {
                c0[j+0]=alpha*s00; c0[j+1]=alpha*s01; c0[j+2]=alpha*s02; c0[j+3]=alpha*s03;
                c1[j+0]=alpha*s10; c1[j+1]=alpha*s11; c1[j+2]=alpha*s12; c1[j+3]=alpha*s13;
                c2[j+0]=alpha*s20; c2[j+1]=alpha*s21; c2[j+2]=alpha*s22; c2[j+3]=alpha*s23;
            } else {
                c0[j+0]=beta*c0[j+0]+alpha*s00; c0[j+1]=beta*c0[j+1]+alpha*s01; c0[j+2]=beta*c0[j+2]+alpha*s02; c0[j+3]=beta*c0[j+3]+alpha*s03;
                c1[j+0]=beta*c1[j+0]+alpha*s10; c1[j+1]=beta*c1[j+1]+alpha*s11; c1[j+2]=beta*c1[j+2]+alpha*s12; c1[j+3]=beta*c1[j+3]+alpha*s13;
                c2[j+0]=beta*c2[j+0]+alpha*s20; c2[j+1]=beta*c2[j+1]+alpha*s21; c2[j+2]=beta*c2[j+2]+alpha*s22; c2[j+3]=beta*c2[j+3]+alpha*s23;
            }
        }
        for (; j < n; ++j) {
            const double *bj = B + size_t(j) * k;
            __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd(), v2 = _mm256_setzero_pd();
            int p = 0;
            for (; p + 4 <= k; p += 4) {
                __m256d vb = _mm256_loadu_pd(bj + p);
                v0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + p), vb, v0);
                v1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + p), vb, v1);
                v2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + p), vb, v2);
            }
            double s0 = hsum_pd(v0), s1 = hsum_pd(v1), s2 = hsum_pd(v2);
            for (; p < k; ++p) { double vb = bj[p]; s0 += a0[p]*vb; s1 += a1[p]*vb; s2 += a2[p]*vb; }
            if (beta == 0.0) { c0[j]=alpha*s0; c1[j]=alpha*s1; c2[j]=alpha*s2; }
            else { c0[j]=beta*c0[j]+alpha*s0; c1[j]=beta*c1[j]+alpha*s1; c2[j]=beta*c2[j]+alpha*s2; }
        }
    }
    for (; i < m; ++i) {
        const double *ai = A + size_t(i) * k; double *ci = C + size_t(i) * n;
        for (int j = 0; j < n; ++j) {
            const double *bj = B + size_t(j) * k;
            __m256d v0 = _mm256_setzero_pd(); int p = 0;
            for (; p + 4 <= k; p += 4) v0 = _mm256_fmadd_pd(_mm256_loadu_pd(ai + p), _mm256_loadu_pd(bj + p), v0);
            double s = hsum_pd(v0); for (; p < k; ++p) s += ai[p] * bj[p];
            ci[j] = (beta == 0.0) ? alpha * s : beta * ci[j] + alpha * s;
        }
    }
}

IFCI_COLD inline void dsyrk_aaT(const BlasLapackAPI &, int m, int k, double alpha, const double *A, double beta, double *C, int64_t &flops) noexcept {
    if (m <= 0) return;
    flops += int64_t(m) * (m + 1) * k + (beta != 0.0 ? int64_t(m) * (m + 1) / 2 : 0LL);
    for (int i = 0; i < m; ++i) {
        const double *ai = A + size_t(i) * k;
        double *ci = C + size_t(i) * m;
        int j = i;
        for (; j + 4 <= m; j += 4) {
            const double *b0 = A + size_t(j+0)*k, *b1 = A + size_t(j+1)*k, *b2 = A + size_t(j+2)*k, *b3 = A + size_t(j+3)*k;
            __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd(), v2 = _mm256_setzero_pd(), v3 = _mm256_setzero_pd();
            int p = 0;
            for (; p + 4 <= k; p += 4) {
                __m256d va = _mm256_loadu_pd(ai + p);
                v0 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b0 + p), v0); v1 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b1 + p), v1);
                v2 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b2 + p), v2); v3 = _mm256_fmadd_pd(va, _mm256_loadu_pd(b3 + p), v3);
            }
            double s0 = hsum_pd(v0), s1 = hsum_pd(v1), s2 = hsum_pd(v2), s3 = hsum_pd(v3);
            for (; p < k; ++p) { double va = ai[p]; s0 += va*b0[p]; s1 += va*b1[p]; s2 += va*b2[p]; s3 += va*b3[p]; }
            if (beta == 0.0) { ci[j+0]=alpha*s0; ci[j+1]=alpha*s1; ci[j+2]=alpha*s2; ci[j+3]=alpha*s3; }
            else { ci[j+0]=beta*ci[j+0]+alpha*s0; ci[j+1]=beta*ci[j+1]+alpha*s1; ci[j+2]=beta*ci[j+2]+alpha*s2; ci[j+3]=beta*ci[j+3]+alpha*s3; }
        }
        for (; j < m; ++j) {
            const double *bj = A + size_t(j) * k;
            __m256d v0 = _mm256_setzero_pd(); int p = 0;
            for (; p + 4 <= k; p += 4) v0 = _mm256_fmadd_pd(_mm256_loadu_pd(ai + p), _mm256_loadu_pd(bj + p), v0);
            double s = hsum_pd(v0); for (; p < k; ++p) s += ai[p] * bj[p];
            ci[j] = (beta == 0.0) ? alpha * s : beta * ci[j] + alpha * s;
        }
    }
    for (int i = 1; i < m; ++i)
        for (int j = 0; j < i; ++j) C[size_t(i) * m + j] = C[size_t(j) * m + i];
}

IFCI_COLD inline int dsyevd_row(const BlasLapackAPI &api, int n, double *A, double *w, double *work, int lwork, int *iwork, int liwork, int64_t &flops) noexcept {
    char jobz = 'V', uplo = 'L';
    int info = 0;
    api.dsyevd(&jobz, &uplo, &n, A, &n, w, work, &lwork, iwork, &liwork, &info);
    flops += 4LL * n * n * n / 3 + 3LL * n * n * n;
    return info;
}

IFCI_COLD inline int ssyevd_row(const BlasLapackAPI &api, int n, float *A, float *w, float *work, int lwork, int *iwork, int liwork, int64_t &flops) noexcept {
    char jobz = 'V', uplo = 'L';
    int info = 0;
    api.ssyevd(&jobz, &uplo, &n, A, &n, w, work, &lwork, iwork, &liwork, &info);
    flops += 4LL * n * n * n / 3 + 3LL * n * n * n;
    return info;
}

// Compute row-major upper-triangular U (i <= j) such that U^T * U = A (matches Fortran potrf('L')).
inline int spotrf_upper_row(int n, float *A) noexcept {
    for (int i = 0; i < n; ++i) {
        float *Ai = A + size_t(i) * n;
        float diag = Ai[i];
        if (!(diag > 0.0f)) return i + 1;
        float r = std::sqrt(diag), inv_r = 1.0f / r;
        Ai[i] = r;
        __m256 vinv = _mm256_set1_ps(inv_r);
        int j = i + 1;
        for (; j + 8 <= n; j += 8) _mm256_storeu_ps(Ai + j, _mm256_mul_ps(_mm256_loadu_ps(Ai + j), vinv));
        for (; j < n; ++j) Ai[j] *= inv_r;
        int hi = n - 1;
        while (hi > i && std::fabs(Ai[hi]) <= 1e-7f) --hi;
        for (int k = i + 1; k <= hi; ++k) {
            const float aik = Ai[k];
            if (std::fabs(aik) <= 1e-7f) continue;
            float *Ak = A + size_t(k) * n;
            __m256 vaik = _mm256_set1_ps(aik);
            int c = k;
            for (; c + 8 <= hi + 1; c += 8)
                _mm256_storeu_ps(Ak + c, _mm256_fnmadd_ps(vaik, _mm256_loadu_ps(Ai + c), _mm256_loadu_ps(Ak + c)));
            for (; c <= hi; ++c) Ak[c] -= aik * Ai[c];
        }
    }
    return 0;
}

inline int strtri_upper_row(int n, float *U, ScratchArena &arena) noexcept {
    ArenaScope sc(arena);
    float *tmp = arena.alloc<float>(n);
    int u_hi[512];
    const bool use_band = (n <= 512);
    for (int i = n - 1; i >= 0; --i) {
        float *Ui = U + size_t(i) * n;
        if (Ui[i] == 0.0f) return i + 1;
        float inv_d = 1.0f / Ui[i];
        Ui[i] = inv_d;
        int hi_i = i;
        for (int k = i + 1; k < n; ++k) { tmp[k] = Ui[k]; Ui[k] = 0.0f; }
        for (int k = i + 1; k < n; ++k) {
            if (std::fabs(tmp[k]) <= 1e-7f) continue;
            const float factor = -inv_d * tmp[k];
            const float *Uk = U + size_t(k) * n;
            const int jend = use_band ? (u_hi[k] + 1) : n;
            if (use_band && u_hi[k] > hi_i) hi_i = u_hi[k];
            __m256 vf = _mm256_set1_ps(factor);
            int j = k;
            for (; j + 8 <= jend; j += 8)
                _mm256_storeu_ps(Ui + j, _mm256_fmadd_ps(vf, _mm256_loadu_ps(Uk + j), _mm256_loadu_ps(Ui + j)));
            for (; j < jend; ++j) Ui[j] += factor * Uk[j];
        }
        if (use_band) {
            while (hi_i > i && std::fabs(Ui[hi_i]) <= 1e-7f) --hi_i;
            u_hi[i] = hi_i;
        }
    }
    return 0;
}

IFCI_COLD inline int dpotrf_upper_row(int n, double *A) noexcept {
    for (int i = 0; i < n; ++i) {
        double *Ai = A + size_t(i) * n;
        double diag = Ai[i];
        if (!(diag > 0.0)) return i + 1;
        double r = std::sqrt(diag), inv_r = 1.0 / r;
        Ai[i] = r;
        __m256d vinv = _mm256_set1_pd(inv_r);
        int j = i + 1;
        for (; j + 4 <= n; j += 4) _mm256_storeu_pd(Ai + j, _mm256_mul_pd(_mm256_loadu_pd(Ai + j), vinv));
        for (; j < n; ++j) Ai[j] *= inv_r;
        for (int k = i + 1; k < n; ++k) {
            double *Ak = A + size_t(k) * n;
            const double aik = Ai[k];
            __m256d vaik = _mm256_set1_pd(aik);
            int c = k;
            for (; c + 4 <= n; c += 4)
                _mm256_storeu_pd(Ak + c, _mm256_fnmadd_pd(vaik, _mm256_loadu_pd(Ai + c), _mm256_loadu_pd(Ak + c)));
            for (; c < n; ++c) Ak[c] -= aik * Ai[c];
        }
    }
    return 0;
}

IFCI_COLD inline int dtrtri_upper_row(int n, double *U, ScratchArena &arena) noexcept {
    ArenaScope sc(arena);
    double *tmp = arena.alloc<double>(n);
    for (int i = n - 1; i >= 0; --i) {
        double *Ui = U + size_t(i) * n;
        if (Ui[i] == 0.0) return i + 1;
        double inv_d = 1.0 / Ui[i];
        Ui[i] = inv_d;
        for (int k = i + 1; k < n; ++k) { tmp[k] = Ui[k]; Ui[k] = 0.0; }
        for (int k = i + 1; k < n; ++k) {
            const double factor = -inv_d * tmp[k];
            const double *Uk = U + size_t(k) * n;
            __m256d vf = _mm256_set1_pd(factor);
            int j = k;
            for (; j + 4 <= n; j += 4)
                _mm256_storeu_pd(Ui + j, _mm256_fmadd_pd(vf, _mm256_loadu_pd(Uk + j), _mm256_loadu_pd(Ui + j)));
            for (; j < n; ++j) Ui[j] += factor * Uk[j];
        }
    }
    return 0;
}

IFCI_COLD inline void dtrmm_X_left(const BlasLapackAPI &, int n, int m, const double *X, double *B, int64_t &flops) noexcept {
    for (int i = 0; i < n; ++i) {
        double *Bi = B + size_t(i) * m;
        const double xii = X[size_t(i) * n + i];
        __m256d vxii = _mm256_set1_pd(xii);
        int j = 0;
        for (; j + 4 <= m; j += 4) _mm256_storeu_pd(Bi + j, _mm256_mul_pd(_mm256_loadu_pd(Bi + j), vxii));
        for (; j < m; ++j) Bi[j] *= xii;
        for (int k = i + 1; k < n; ++k) {
            const double xik = X[size_t(i) * n + k];
            const double *Bk = B + size_t(k) * m;
            __m256d vxik = _mm256_set1_pd(xik);
            int c = 0;
            for (; c + 4 <= m; c += 4)
                _mm256_storeu_pd(Bi + c, _mm256_fmadd_pd(vxik, _mm256_loadu_pd(Bk + c), _mm256_loadu_pd(Bi + c)));
            for (; c < m; ++c) Bi[c] += xik * Bk[c];
        }
    }
    flops += int64_t(n) * n * m;
}

IFCI_COLD inline void dtrmm_XT_A_X(const BlasLapackAPI &, int n, const double *X, double *A, int64_t &flops) noexcept {
    for (int i = 0; i < n; ++i) {
        double *Ai = A + size_t(i) * n;
        for (int k = n - 1; k >= 0; --k) {
            const double aik = Ai[k];
            const double *Xk = X + size_t(k) * n;
            __m256d vaik = _mm256_set1_pd(aik);
            int j = k + 1;
            for (; j + 4 <= n; j += 4)
                _mm256_storeu_pd(Ai + j, _mm256_fmadd_pd(vaik, _mm256_loadu_pd(Xk + j), _mm256_loadu_pd(Ai + j)));
            for (; j < n; ++j) Ai[j] += aik * Xk[j];
            Ai[k] = aik * Xk[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double *Ai = A + size_t(i) * n;
        const double xii = X[size_t(i) * n + i];
        __m256d vxii = _mm256_set1_pd(xii);
        int j = 0;
        for (; j + 4 <= n; j += 4) _mm256_storeu_pd(Ai + j, _mm256_mul_pd(_mm256_loadu_pd(Ai + j), vxii));
        for (; j < n; ++j) Ai[j] *= xii;
        for (int k = 0; k < i; ++k) {
            const double xki = X[size_t(k) * n + i];
            const double *Ak = A + size_t(k) * n;
            __m256d vxki = _mm256_set1_pd(xki);
            int c = 0;
            for (; c + 4 <= n; c += 4)
                _mm256_storeu_pd(Ai + c, _mm256_fmadd_pd(vxki, _mm256_loadu_pd(Ak + c), _mm256_loadu_pd(Ai + c)));
            for (; c < n; ++c) Ai[c] += xki * Ak[c];
        }
    }
    flops += 2LL * n * n * n;
}

inline void strmm_X_left_banded(int n, int m, const float *X32, const int *x32_hi, float *B32, int64_t &flops) noexcept {
    int64_t ops = 0;
    for (int i = 0; i < n; ++i) {
        float *Bi = B32 + size_t(i) * m;
        const float xii = X32[size_t(i) * n + i];
        __m256 vxii = _mm256_set1_ps(xii);
        int j = 0;
        for (; j + 16 <= m; j += 16) {
            _mm256_storeu_ps(Bi + j, _mm256_mul_ps(_mm256_loadu_ps(Bi + j), vxii));
            _mm256_storeu_ps(Bi + j + 8, _mm256_mul_ps(_mm256_loadu_ps(Bi + j + 8), vxii));
        }
        for (; j + 8 <= m; j += 8) _mm256_storeu_ps(Bi + j, _mm256_mul_ps(_mm256_loadu_ps(Bi + j), vxii));
        for (; j < m; ++j) Bi[j] *= xii;
        int khi = x32_hi[i];
        for (int k = i + 1; k <= khi; ++k) {
            const float xik = X32[size_t(i) * n + k];
            const float *Bk = B32 + size_t(k) * m;
            __m256 vxik = _mm256_set1_ps(xik);
            int c = 0;
            for (; c + 16 <= m; c += 16) {
                _mm256_storeu_ps(Bi + c, _mm256_fmadd_ps(vxik, _mm256_loadu_ps(Bk + c), _mm256_loadu_ps(Bi + c)));
                _mm256_storeu_ps(Bi + c + 8, _mm256_fmadd_ps(vxik, _mm256_loadu_ps(Bk + c + 8), _mm256_loadu_ps(Bi + c + 8)));
            }
            for (; c + 8 <= m; c += 8)
                _mm256_storeu_ps(Bi + c, _mm256_fmadd_ps(vxik, _mm256_loadu_ps(Bk + c), _mm256_loadu_ps(Bi + c)));
            for (; c < m; ++c) Bi[c] += xik * Bk[c];
        }
        ops += int64_t(1 + 2 * (khi - i)) * m;
    }
    flops += ops;
}

inline void strmm_XT_A_X_banded(int n, const float *X32, const int *x32_hi, const int *x32_col_lo, float *A32, int64_t &flops) noexcept {
    int a_lo[512], a_hi[512], ax_hi[512];
    const bool use_band = (n <= 512);
    if (use_band) {
        for (int r = 0; r < n; ++r) {
            const float *ar = A32 + size_t(r) * n;
            int l = 0, h = n - 1;
            while (l < n && std::fabs(ar[l]) <= 1e-8f) ++l;
            while (h >= l && std::fabs(ar[h]) <= 1e-8f) --h;
            a_lo[r] = l; a_hi[r] = h;
            int hi_x = r;
            for (int k = l; k <= h; ++k) if (x32_hi[k] > hi_x) hi_x = x32_hi[k];
            ax_hi[r] = hi_x;
        }
    }
    int64_t ops = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float *A0 = A32 + size_t(i + 0) * n, *A1 = A32 + size_t(i + 1) * n;
        float *A2 = A32 + size_t(i + 2) * n, *A3 = A32 + size_t(i + 3) * n;
        int k_lo = 0, k_hi = n - 1;
        if (use_band) {
            k_lo = std::min({a_lo[i], a_lo[i + 1], a_lo[i + 2], a_lo[i + 3]});
            k_hi = std::max({a_hi[i], a_hi[i + 1], a_hi[i + 2], a_hi[i + 3]});
            int grp_hi = std::max({ax_hi[i], ax_hi[i + 1], ax_hi[i + 2], ax_hi[i + 3]});
            ax_hi[i] = ax_hi[i + 1] = ax_hi[i + 2] = ax_hi[i + 3] = grp_hi;
        }
        if (k_lo <= k_hi) {
            for (int k = k_hi; k >= k_lo; --k) {
                const float a0k = A0[k], a1k = A1[k], a2k = A2[k], a3k = A3[k];
                const float *Xk = X32 + size_t(k) * n;
                __m256 va0 = _mm256_set1_ps(a0k), va1 = _mm256_set1_ps(a1k);
                __m256 va2 = _mm256_set1_ps(a2k), va3 = _mm256_set1_ps(a3k);
                const int jend = x32_hi[k] + 1;
                int j = k + 1;
                for (; j + 8 <= jend; j += 8) {
                    __m256 xk = _mm256_loadu_ps(Xk + j);
                    _mm256_storeu_ps(A0 + j, _mm256_fmadd_ps(va0, xk, _mm256_loadu_ps(A0 + j)));
                    _mm256_storeu_ps(A1 + j, _mm256_fmadd_ps(va1, xk, _mm256_loadu_ps(A1 + j)));
                    _mm256_storeu_ps(A2 + j, _mm256_fmadd_ps(va2, xk, _mm256_loadu_ps(A2 + j)));
                    _mm256_storeu_ps(A3 + j, _mm256_fmadd_ps(va3, xk, _mm256_loadu_ps(A3 + j)));
                }
                for (; j < jend; ++j) {
                    float xkj = Xk[j];
                    A0[j] += a0k * xkj; A1[j] += a1k * xkj; A2[j] += a2k * xkj; A3[j] += a3k * xkj;
                }
                float xkk = Xk[k];
                A0[k] = a0k * xkk; A1[k] = a1k * xkk; A2[k] = a2k * xkk; A3[k] = a3k * xkk;
                ops += 4LL * (1 + 2 * (x32_hi[k] - k));
            }
        }
    }
    for (; i < n; ++i) {
        float *Ai = A32 + size_t(i) * n;
        int k_lo = use_band ? a_lo[i] : 0, k_hi = use_band ? a_hi[i] : (n - 1);
        for (int k = k_hi; k >= k_lo; --k) {
            const float aik = Ai[k];
            const float *Xk = X32 + size_t(k) * n;
            __m256 vaik = _mm256_set1_ps(aik);
            const int jend = x32_hi[k] + 1;
            int j = k + 1;
            for (; j + 8 <= jend; j += 8)
                _mm256_storeu_ps(Ai + j, _mm256_fmadd_ps(vaik, _mm256_loadu_ps(Xk + j), _mm256_loadu_ps(Ai + j)));
            for (; j < jend; ++j) Ai[j] += aik * Xk[j];
            Ai[k] = aik * Xk[k];
            ops += int64_t(1 + 2 * (x32_hi[k] - k));
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        float *Ar = A32 + size_t(r) * n;
        const float xrr = X32[size_t(r) * n + r];
        __m256 vxrr = _mm256_set1_ps(xrr);
        const int r_end = use_band ? (std::max(r, ax_hi[r]) + 1) : n;
        int j = r;
        for (; j + 16 <= r_end; j += 16) {
            _mm256_storeu_ps(Ar + j, _mm256_mul_ps(_mm256_loadu_ps(Ar + j), vxrr));
            _mm256_storeu_ps(Ar + j + 8, _mm256_mul_ps(_mm256_loadu_ps(Ar + j + 8), vxrr));
        }
        for (; j + 8 <= r_end; j += 8) _mm256_storeu_ps(Ar + j, _mm256_mul_ps(_mm256_loadu_ps(Ar + j), vxrr));
        for (; j < r_end; ++j) Ar[j] *= xrr;
        if (r_end < n) std::memset(Ar + r_end, 0, size_t(n - r_end) * sizeof(float));
        ops += int64_t(r_end - r);
        const int klo = x32_col_lo[r];
        for (int k = klo; k < r; ++k) {
            const int cend = use_band ? (ax_hi[k] + 1) : n;
            if (cend <= r) continue;
            const float xkr = X32[size_t(k) * n + r];
            const float *Ak = A32 + size_t(k) * n;
            __m256 vxkr = _mm256_set1_ps(xkr);
            int c = r;
            for (; c + 16 <= cend; c += 16) {
                _mm256_storeu_ps(Ar + c, _mm256_fmadd_ps(vxkr, _mm256_loadu_ps(Ak + c), _mm256_loadu_ps(Ar + c)));
                _mm256_storeu_ps(Ar + c + 8, _mm256_fmadd_ps(vxkr, _mm256_loadu_ps(Ak + c + 8), _mm256_loadu_ps(Ar + c + 8)));
            }
            for (; c + 8 <= cend; c += 8)
                _mm256_storeu_ps(Ar + c, _mm256_fmadd_ps(vxkr, _mm256_loadu_ps(Ak + c), _mm256_loadu_ps(Ar + c)));
            for (; c < cend; ++c) Ar[c] += xkr * Ak[c];
            ops += 2LL * (cend - r);
        }
    }
    for (int r = 1; r < n; ++r)
        for (int c = 0; c < r; ++c) A32[size_t(r) * n + c] = A32[size_t(c) * n + r];
    flops += ops;
}

inline int small_dgesv(int dim, double *A, double *b) noexcept {
    for (int k = 0; k < dim; ++k) {
        int piv = k;
        double mx = std::fabs(A[k * dim + k]);
        for (int i = k + 1; i < dim; ++i) {
            double v = std::fabs(A[i * dim + k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (mx <= 1e-18) return -1;
        if (piv != k) {
            for (int j = k; j < dim; ++j) std::swap(A[k * dim + j], A[piv * dim + j]);
            std::swap(b[k], b[piv]);
        }
        const double inv_p = 1.0 / A[k * dim + k];
        for (int i = k + 1; i < dim; ++i) {
            const double f = A[i * dim + k] * inv_p;
            for (int j = k + 1; j < dim; ++j) A[i * dim + j] -= f * A[k * dim + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = dim - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < dim; ++j) s -= A[i * dim + j] * b[j];
        b[i] = s / A[i * dim + i];
    }
    return 0;
}

IFCI_COLD inline bool orth_cols_from_gram(const BlasLapackAPI &, int n, int m, double *C, double *S_mm, int64_t &flops) noexcept {
    if (m <= 0) return true;
    int info = dpotrf_upper_row(m, S_mm);
    flops += int64_t(m) * m * m / 3;
    if (info == 0) {
        double min_d = S_mm[0];
        for (int i = 1; i < m; ++i) min_d = std::min(min_d, S_mm[size_t(i) * m + i]);
        if (min_d > 1e-6) {
            for (int i = 0; i < n; ++i) {
                double *Ci = C + size_t(i) * m;
                for (int k = 0; k < m; ++k) {
                    const double *Uk = S_mm + size_t(k) * m;
                    const double cik = Ci[k] / Uk[k];
                    Ci[k] = cik;
                    __m256d vc = _mm256_set1_pd(cik);
                    int j = k + 1;
                    for (; j + 4 <= m; j += 4)
                        _mm256_storeu_pd(Ci + j, _mm256_fnmadd_pd(vc, _mm256_loadu_pd(Uk + j), _mm256_loadu_pd(Ci + j)));
                    for (; j < m; ++j) Ci[j] -= cik * Uk[j];
                }
            }
            flops += int64_t(n) * m * m;
            return true;
        }
    }
    return false;
}

IFCI_COLD inline bool orth_cols_chol(const BlasLapackAPI &api, int n, int m, double *C, double *S_mm, int64_t &flops) noexcept {
    if (m <= 0) return true;
    dgemm_tn(api, m, m, n, 1.0, C, C, 0.0, S_mm, flops);
    return orth_cols_from_gram(api, n, m, C, S_mm, flops);
}

IFCI_NOINLINE inline bool orth_cols_from_gram_f32(const BlasLapackAPI &, int n, int m, float *C32, float *S_mm32, int64_t &flops) noexcept {
    if (m <= 0) return true;
    int info = spotrf_upper_row(m, S_mm32);
    flops += int64_t(m) * m * m / 3;
    if (info == 0) {
        float min_d = S_mm32[0];
        for (int i = 1; i < m; ++i) min_d = std::min(min_d, S_mm32[size_t(i) * m + i]);
        if (min_d > 1e-4f) {
            float inv_d_buf[512];
            int u_hi_buf[512];
            if (m <= 512) {
                for (int k = 0; k < m; ++k) {
                    inv_d_buf[k] = 1.0f / S_mm32[size_t(k) * m + k];
                    const float *Uk = S_mm32 + size_t(k) * m;
                    int h = m - 1;
                    while (h > k && std::fabs(Uk[h]) <= 1e-8f) --h;
                    u_hi_buf[k] = h;
                }
            }
            int i = 0;
            if (m <= 512) {
                for (; i + 4 <= n; i += 4) {
                    float *C0 = C32 + size_t(i + 0) * m, *C1 = C32 + size_t(i + 1) * m;
                    float *C2 = C32 + size_t(i + 2) * m, *C3 = C32 + size_t(i + 3) * m;
                    for (int k = 0; k < m; ++k) {
                        const float id = inv_d_buf[k];
                        const float c0 = C0[k] * id, c1 = C1[k] * id, c2 = C2[k] * id, c3 = C3[k] * id;
                        C0[k] = c0; C1[k] = c1; C2[k] = c2; C3[k] = c3;
                        const int hi = u_hi_buf[k];
                        if (hi <= k || (std::fabs(c0) <= 1e-8f && std::fabs(c1) <= 1e-8f &&
                                        std::fabs(c2) <= 1e-8f && std::fabs(c3) <= 1e-8f)) continue;
                        const float *Uk = S_mm32 + size_t(k) * m;
                        const __m256 v0 = _mm256_set1_ps(c0), v1 = _mm256_set1_ps(c1);
                        const __m256 v2 = _mm256_set1_ps(c2), v3 = _mm256_set1_ps(c3);
                        int j = k + 1;
                        for (; j + 8 <= hi + 1; j += 8) {
                            __m256 u = _mm256_loadu_ps(Uk + j);
                            _mm256_storeu_ps(C0 + j, _mm256_fnmadd_ps(v0, u, _mm256_loadu_ps(C0 + j)));
                            _mm256_storeu_ps(C1 + j, _mm256_fnmadd_ps(v1, u, _mm256_loadu_ps(C1 + j)));
                            _mm256_storeu_ps(C2 + j, _mm256_fnmadd_ps(v2, u, _mm256_loadu_ps(C2 + j)));
                            _mm256_storeu_ps(C3 + j, _mm256_fnmadd_ps(v3, u, _mm256_loadu_ps(C3 + j)));
                        }
                        for (; j <= hi; ++j) {
                            float u = Uk[j];
                            C0[j] -= c0 * u; C1[j] -= c1 * u; C2[j] -= c2 * u; C3[j] -= c3 * u;
                        }
                    }
                }
            }
            for (; i < n; ++i) {
                float *Ci = C32 + size_t(i) * m;
                for (int k = 0; k < m; ++k) {
                    const float *Uk = S_mm32 + size_t(k) * m;
                    const float cik = (m <= 512) ? (Ci[k] * inv_d_buf[k]) : (Ci[k] / Uk[k]);
                    Ci[k] = cik;
                    const int hi = (m <= 512) ? u_hi_buf[k] : (m - 1);
                    if (hi <= k || std::fabs(cik) <= 1e-8f) continue;
                    __m256 vc = _mm256_set1_ps(cik);
                    int j = k + 1;
                    for (; j + 8 <= hi + 1; j += 8)
                        _mm256_storeu_ps(Ci + j, _mm256_fnmadd_ps(vc, _mm256_loadu_ps(Uk + j), _mm256_loadu_ps(Ci + j)));
                    for (; j <= hi; ++j) Ci[j] -= cik * Uk[j];
                }
            }
            flops += int64_t(n) * m * m;
            return true;
        }
    }
    return false;
}

inline bool orth_cols_chol_f32(const BlasLapackAPI &api, int n, int m, float *C32, float *S_mm32, int64_t &flops) noexcept {
    if (m <= 0) return true;
    sgemm_tn_sym(api, m, n, 1.0f, C32, C32, S_mm32, flops);
    return orth_cols_from_gram_f32(api, n, m, C32, S_mm32, flops);
}

inline void jacobi_eigh_small(int m, double *A, double *w, double *U, int64_t &flops) noexcept {
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            U[i * m + j] = (i == j ? 1.0 : 0.0);
    if (m <= 1) {
        if (m == 1) w[0] = A[0];
        return;
    }
    if (m == 2) {
        double a00 = A[0], a01 = A[1], a11 = A[3];
        double diff = 0.5 * (a11 - a00), avg = 0.5 * (a00 + a11);
        double r = std::hypot(diff, a01);
        w[0] = avg - r; w[1] = avg + r;
        if (std::fabs(a01) <= 1e-15) {
            if (a00 <= a11) { U[0]=1; U[1]=0; U[2]=0; U[3]=1; }
            else { U[0]=0; U[1]=1; U[2]=1; U[3]=0; }
        } else {
            double vx = a11 - w[0], vy = -a01;
            if (std::fabs(a00 - w[0]) > std::fabs(vx)) { vx = -a01; vy = a00 - w[0]; }
            double invn = 1.0 / std::hypot(vx, vy);
            vx *= invn; vy *= invn;
            U[0] = vx; U[1] = -vy;
            U[2] = vy; U[3] = vx;
        }
        flops += 20;
        return;
    }
    for (int sw = 0; sw < 28; ++sw) {
        double off = 0.0;
        for (int p = 0; p < m; ++p)
            for (int q = p + 1; q < m; ++q)
                off = std::max(off, std::fabs(A[p * m + q]));
        if (off < 1e-14) break;
        for (int p = 0; p < m; ++p) {
            for (int q = p + 1; q < m; ++q) {
                double apq = A[p * m + q];
                if (std::fabs(apq) < 1e-15) continue;
                double tau = (A[q * m + q] - A[p * m + p]) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                    : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                double app = A[p * m + p], aqq = A[q * m + q];
                A[p * m + p] = app - t * apq;
                A[q * m + q] = aqq + t * apq;
                A[p * m + q] = A[q * m + p] = 0.0;
                for (int r = 0; r < m; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * m + p], arq = A[r * m + q];
                    A[r * m + p] = A[p * m + r] = c * arp - s * arq;
                    A[r * m + q] = A[q * m + r] = s * arp + c * arq;
                }
                for (int r = 0; r < m; ++r) {
                    double urp = U[r * m + p], urq = U[r * m + q];
                    U[r * m + p] = c * urp - s * urq;
                    U[r * m + q] = s * urp + c * urq;
                }
                flops += 12LL * m + 16LL;
            }
        }
    }
    for (int i = 0; i < m; ++i) w[i] = A[i * m + i];
    for (int i = 0; i < m - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < m; ++j) if (w[j] < w[best]) best = j;
        if (best != i) {
            std::swap(w[i], w[best]);
            for (int r = 0; r < m; ++r) std::swap(U[r * m + i], U[r * m + best]);
        }
    }
}

inline void lanczos_extremes_f32(
    int m, const float *A, float &emin_out, float &emax_out, ScratchArena &arena, int64_t &flops, int max_steps = 6
) noexcept {
    if (m <= 1) {
        emin_out = emax_out = (m == 1 ? A[0] : 0.0f);
        return;
    }
    ArenaScope sc(arena);
    int kmax = std::min(m, max_steps);
    float *Q = arena.alloc<float>(size_t(kmax + 1) * m);
    double *T = arena.alloc_zero<double>(size_t(kmax) * kmax);
    double *U = arena.alloc<double>(size_t(kmax) * kmax);
    double *w = arena.alloc<double>(kmax);
    float *z = arena.alloc<float>(m);

    double nrm = 0.0;
    for (int i = 0; i < m; ++i) {
        float v = float(1.0 + 0.37 * std::sin(1.23 * i + 0.41));
        Q[i] = v;
        nrm += double(v) * double(v);
    }
    float inv_nrm = 1.0f / float(std::sqrt(nrm));
    for (int i = 0; i < m; ++i) Q[i] *= inv_nrm;

    int steps = 0;
    for (int k = 0; k < kmax; ++k) {
        const float *qk = Q + size_t(k) * m;
        for (int i = 0; i < m; ++i) {
            const float *row = A + size_t(i) * m;
            __m256 vacc = _mm256_setzero_ps(); int j = 0;
            for (; j + 8 <= m; j += 8) vacc = _mm256_fmadd_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(qk + j), vacc);
            float acc = hsum_ps(vacc);
            for (; j < m; ++j) acc += row[j] * qk[j];
            z[i] = acc;
        }
        double alpha = 0.0;
        for (int i = 0; i < m; ++i) alpha += double(qk[i]) * double(z[i]);
        T[k * kmax + k] = alpha;
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j <= k; ++j) {
                const float *qj = Q + size_t(j) * m;
                float dot = 0.0f;
                for (int i = 0; i < m; ++i) dot += qj[i] * z[i];
                for (int i = 0; i < m; ++i) z[i] -= dot * qj[i];
            }
        }
        flops += 2LL * m * m + 4LL * (k + 1) * m;
        ++steps;
        if (k + 1 == kmax) break;
        double beta = 0.0;
        for (int i = 0; i < m; ++i) beta += double(z[i]) * double(z[i]);
        beta = std::sqrt(beta);
        if (beta < 1e-6) break;
        T[k * kmax + (k + 1)] = beta;
        T[(k + 1) * kmax + k] = beta;
        float inv_b = 1.0f / float(beta);
        float *qnext = Q + size_t(k + 1) * m;
        for (int i = 0; i < m; ++i) qnext[i] = z[i] * inv_b;
    }
    if (steps < kmax) {
        double *Ts = arena.alloc_zero<double>(size_t(steps) * steps);
        for (int i = 0; i < steps; ++i)
            for (int j = 0; j < steps; ++j) Ts[i * steps + j] = T[i * kmax + j];
        jacobi_eigh_small(steps, Ts, w, U, flops);
    } else {
        jacobi_eigh_small(steps, T, w, U, flops);
    }
    emin_out = float(w[0]);
    emax_out = float(w[steps - 1]);
}

inline bool lanczos_fiedler(
    int m, const float *J_mm, int *order_out, ScratchArena &arena, int64_t &flops
) noexcept {
    ArenaScope sc(arena);
    float *L32 = arena.alloc<float>(size_t(m) * m);
    double mean_d = 0.0;
    for (int i = 0; i < m; ++i) {
        double rsum = 0.0;
        for (int j = 0; j < m; ++j) {
            if (i != j) {
                float w = std::max(0.0f, J_mm[i * m + j]);
                rsum += double(w);
                L32[i * m + j] = -w;
            }
        }
        L32[i * m + i] = float(rsum);
        mean_d += rsum;
    }
    mean_d /= m;

    int kmax = std::min(m - 1, 14);
    float *Q32 = arena.alloc<float>(size_t(kmax + 1) * m);
    double *T = arena.alloc_zero<double>(size_t(kmax) * kmax);
    double *U = arena.alloc<double>(size_t(kmax) * kmax);
    double *ew = arena.alloc<double>(kmax);
    float *z32 = arena.alloc<float>(m);
    float *fvec32 = arena.alloc<float>(m);

    float mean_df = float(mean_d);
    double sum_v = 0.0;
    for (int i = 0; i < m; ++i) {
        float val = L32[i * m + i] - mean_df;
        Q32[i] = val;
        sum_v += double(val) * double(val);
    }
    if (sum_v < 1e-12) return false;
    float avg = 0.0f;
    for (int i = 0; i < m; ++i) avg += Q32[i];
    avg /= float(m);
    float nrm = 0.0f;
    for (int i = 0; i < m; ++i) { Q32[i] -= avg; nrm += Q32[i] * Q32[i]; }
    if (nrm < 1e-12f) return false;
    float inv_nrm = 1.0f / std::sqrt(nrm);
    for (int i = 0; i < m; ++i) Q32[i] *= inv_nrm;

    int steps = 0;
    for (int k = 0; k < kmax; ++k) {
        const float *qk = Q32 + size_t(k) * m;
        for (int i = 0; i < m; ++i) {
            const float *row = L32 + size_t(i) * m;
            __m256 vacc = _mm256_setzero_ps(); int j = 0;
            for (; j + 8 <= m; j += 8) vacc = _mm256_fmadd_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(qk + j), vacc);
            float acc = hsum_ps(vacc);
            for (; j < m; ++j) acc += row[j] * qk[j];
            z32[i] = acc;
        }
        double alpha = 0.0;
        for (int i = 0; i < m; ++i) alpha += double(qk[i]) * double(z32[i]);
        T[k * kmax + k] = alpha;
        for (int pass = 0; pass < 2; ++pass) {
            float c1 = 0.0f;
            for (int i = 0; i < m; ++i) c1 += z32[i];
            c1 /= float(m);
            for (int i = 0; i < m; ++i) z32[i] -= c1;
            for (int j = 0; j <= k; ++j) {
                const float *qj = Q32 + size_t(j) * m;
                float dot = 0.0f;
                for (int i = 0; i < m; ++i) dot += qj[i] * z32[i];
                for (int i = 0; i < m; ++i) z32[i] -= dot * qj[i];
            }
        }
        flops += 2LL * m * m + 4LL * (k + 1) * m;
        ++steps;
        if (k + 1 == kmax) break;
        double beta = 0.0;
        for (int i = 0; i < m; ++i) beta += double(z32[i]) * double(z32[i]);
        beta = std::sqrt(beta);
        if (beta < 1e-12) break;
        T[k * kmax + (k + 1)] = beta;
        T[(k + 1) * kmax + k] = beta;
        float inv_b = 1.0f / float(beta);
        float *qnext = Q32 + size_t(k + 1) * m;
        for (int i = 0; i < m; ++i) qnext[i] = z32[i] * inv_b;
    }

    double *Ts = arena.alloc_zero<double>(size_t(steps) * steps);
    for (int i = 0; i < steps; ++i)
        for (int j = 0; j < steps; ++j) Ts[i * steps + j] = T[i * kmax + j];
    jacobi_eigh_small(steps, Ts, ew, U, flops);

    double lam1 = ew[0];
    std::memset(fvec32, 0, size_t(m) * sizeof(float));
    for (int j = 0; j < steps; ++j) {
        float c = float(U[j * steps + 0]);
        const float *qj = Q32 + size_t(j) * m;
        for (int i = 0; i < m; ++i) fvec32[i] += c * qj[i];
    }
    double res2 = 0.0;
    float lam1f = float(lam1);
    for (int i = 0; i < m; ++i) {
        const float *row = L32 + size_t(i) * m;
        __m256 vacc = _mm256_setzero_ps(); int j = 0;
        for (; j + 8 <= m; j += 8) vacc = _mm256_fmadd_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(fvec32 + j), vacc);
        float acc = hsum_ps(vacc);
        for (; j < m; ++j) acc += row[j] * fvec32[j];
        double d = double(acc - lam1f * fvec32[i]);
        res2 += d * d;
    }
    flops += 2LL * m * m + 2LL * steps * m;
    if (std::sqrt(res2) >= 1e-4) return false;

    for (int i = 0; i < m; ++i) order_out[i] = i;
    if (lam1 > 1e-10) {
        int imax = 0;
        for (int i = 1; i < m; ++i) if (std::fabs(fvec32[i]) > std::fabs(fvec32[imax])) imax = i;
        if (fvec32[imax] < 0.0f) for (int i = 0; i < m; ++i) fvec32[i] = -fvec32[i];
        std::stable_sort(order_out, order_out + m, [&](int a, int b) { return fvec32[a] < fvec32[b]; });
    }
    return true;
}

// --- Stage 3: Pivoted Cholesky Projector + AO/MO ER Localization ---

IFCI_COLD inline void pivoted_chol_projector(
    const BlasLapackAPI &api, int n, int target_rank, const double *P, double *Q, ScratchArena &arena, int64_t &flops
) noexcept {
    ArenaScope sc(arena);
    double *diag = arena.alloc<double>(n);
    double *col = arena.alloc<double>(n);
    double *Qt = arena.alloc_zero<double>(size_t(target_rank) * n);
    double *S_mm = arena.alloc<double>(size_t(target_rank) * target_rank);
    for (int i = 0; i < n; ++i) diag[i] = P[i * n + i];
    std::memset(Q, 0, size_t(n) * target_rank * sizeof(double));
    int r = 0;
    for (; r < target_rank; ++r) {
        int piv = 0;
        double best = diag[0];
        for (int i = 1; i < n; ++i) {
            if (diag[i] > best) { best = diag[i]; piv = i; }
        }
        if (best <= 1e-12) break;
        const double *p_row = P + size_t(piv) * n;
        for (int i = 0; i < n; ++i) col[i] = p_row[i];
        for (int k = 0; k < r; ++k) {
            const double *qk = Qt + size_t(k) * n;
            double qpk = qk[piv];
            for (int i = 0; i < n; ++i) col[i] -= qk[i] * qpk;
            flops += 2LL * n;
        }
        double inv_s = 1.0 / std::sqrt(best);
        double *qr = Qt + size_t(r) * n;
        for (int i = 0; i < n; ++i) {
            double v = col[i] * inv_s;
            qr[i] = v;
            diag[i] -= v * v;
        }
        flops += 3LL * n + 2LL;
        diag[piv] = 0.0;
    }
    for (int i = 0; i < n; ++i) {
        double *qi = Q + size_t(i) * target_rank;
        for (int k = 0; k < r; ++k) qi[k] = Qt[size_t(k) * n + i];
    }
    if (r == target_rank) orth_cols_chol(api, n, target_rank, Q, S_mm, flops);
}

IFCI_NOINLINE inline bool pivoted_chol_projector_f32_out(
    const BlasLapackAPI &api, int n, int target_rank, const float *P32, float *Q32, ScratchArena &arena, int64_t &flops, bool do_orth = true
) noexcept {
    ArenaScope sc(arena);
    float *diag = arena.alloc<float>(n);
    float *col = arena.alloc<float>(n);
    float *Qt32 = arena.alloc<float>(size_t(target_rank) * n);
    float *S_mm32 = do_orth ? arena.alloc<float>(size_t(target_rank) * target_rank) : nullptr;
    int q_lo[512], q_hi[512], act[512];
    const bool use_band = (target_rank <= 512);
    for (int i = 0; i < n; ++i) diag[i] = P32[i * n + i];
    int r = 0;
    for (; r < target_rank; ++r) {
        int piv = 0;
        float best = diag[0];
        for (int i = 1; i < n; ++i) {
            if (diag[i] > best) { best = diag[i]; piv = i; }
        }
        if (best <= 1e-6f) break;
        std::memcpy(col, P32 + size_t(piv) * n, size_t(n) * sizeof(float));
        if (use_band) {
            int n_act = 0;
            for (int k = 0; k < r; ++k) {
                if (std::fabs(Qt32[size_t(k) * n + piv]) > 1e-7f && q_lo[k] <= q_hi[k]) act[n_act++] = k;
            }
            int a = 0;
            for (; a + 4 <= n_act; a += 4) {
                int k0 = act[a+0], k1 = act[a+1], k2 = act[a+2], k3 = act[a+3];
                const float *qk0 = Qt32 + size_t(k0) * n, *qk1 = Qt32 + size_t(k1) * n;
                const float *qk2 = Qt32 + size_t(k2) * n, *qk3 = Qt32 + size_t(k3) * n;
                const float q0 = qk0[piv], q1 = qk1[piv], q2 = qk2[piv], q3 = qk3[piv];
                int lo = std::min({q_lo[k0], q_lo[k1], q_lo[k2], q_lo[k3]});
                int hi = std::max({q_hi[k0], q_hi[k1], q_hi[k2], q_hi[k3]});
                const __m256 vq0 = _mm256_set1_ps(q0), vq1 = _mm256_set1_ps(q1);
                const __m256 vq2 = _mm256_set1_ps(q2), vq3 = _mm256_set1_ps(q3);
                int i = lo;
                for (; i + 8 <= hi + 1; i += 8) {
                    __m256 c = _mm256_loadu_ps(col + i);
                    c = _mm256_fnmadd_ps(vq0, _mm256_loadu_ps(qk0 + i), c);
                    c = _mm256_fnmadd_ps(vq1, _mm256_loadu_ps(qk1 + i), c);
                    c = _mm256_fnmadd_ps(vq2, _mm256_loadu_ps(qk2 + i), c);
                    c = _mm256_fnmadd_ps(vq3, _mm256_loadu_ps(qk3 + i), c);
                    _mm256_storeu_ps(col + i, c);
                }
                for (; i <= hi; ++i) col[i] -= qk0[i] * q0 + qk1[i] * q1 + qk2[i] * q2 + qk3[i] * q3;
                flops += 8LL * (hi - lo + 1);
            }
            for (; a < n_act; ++a) {
                int k = act[a];
                const float *qk = Qt32 + size_t(k) * n;
                const float qpk = qk[piv];
                int lo = q_lo[k], hi = q_hi[k];
                __m256 vq = _mm256_set1_ps(qpk);
                int i = lo;
                for (; i + 8 <= hi + 1; i += 8)
                    _mm256_storeu_ps(col + i, _mm256_fnmadd_ps(vq, _mm256_loadu_ps(qk + i), _mm256_loadu_ps(col + i)));
                for (; i <= hi; ++i) col[i] -= qk[i] * qpk;
                flops += 2LL * (hi - lo + 1);
            }
        } else {
            int k = 0;
            for (; k + 4 <= r; k += 4) {
                const float *qk0 = Qt32 + size_t(k + 0) * n, *qk1 = Qt32 + size_t(k + 1) * n;
                const float *qk2 = Qt32 + size_t(k + 2) * n, *qk3 = Qt32 + size_t(k + 3) * n;
                const float q0 = qk0[piv], q1 = qk1[piv], q2 = qk2[piv], q3 = qk3[piv];
                if (std::fabs(q0) <= 1e-7f && std::fabs(q1) <= 1e-7f && std::fabs(q2) <= 1e-7f && std::fabs(q3) <= 1e-7f) continue;
                const __m256 vq0 = _mm256_set1_ps(q0), vq1 = _mm256_set1_ps(q1);
                const __m256 vq2 = _mm256_set1_ps(q2), vq3 = _mm256_set1_ps(q3);
                int i = 0;
                for (; i + 8 <= n; i += 8) {
                    __m256 c = _mm256_loadu_ps(col + i);
                    c = _mm256_fnmadd_ps(vq0, _mm256_loadu_ps(qk0 + i), c);
                    c = _mm256_fnmadd_ps(vq1, _mm256_loadu_ps(qk1 + i), c);
                    c = _mm256_fnmadd_ps(vq2, _mm256_loadu_ps(qk2 + i), c);
                    c = _mm256_fnmadd_ps(vq3, _mm256_loadu_ps(qk3 + i), c);
                    _mm256_storeu_ps(col + i, c);
                }
                for (; i < n; ++i) col[i] -= qk0[i] * q0 + qk1[i] * q1 + qk2[i] * q2 + qk3[i] * q3;
                flops += 8LL * n;
            }
            for (; k < r; ++k) {
                const float *qk = Qt32 + size_t(k) * n;
                const float qpk = qk[piv];
                if (std::fabs(qpk) <= 1e-7f) continue;
                __m256 vq = _mm256_set1_ps(qpk);
                int i = 0;
                for (; i + 8 <= n; i += 8)
                    _mm256_storeu_ps(col + i, _mm256_fnmadd_ps(vq, _mm256_loadu_ps(qk + i), _mm256_loadu_ps(col + i)));
                for (; i < n; ++i) col[i] -= qk[i] * qpk;
                flops += 2LL * n;
            }
        }
        float inv_s = 1.0f / std::sqrt(best);
        float *qr = Qt32 + size_t(r) * n;
        __m256 vinv = _mm256_set1_ps(inv_s);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(col + i), vinv);
            _mm256_storeu_ps(qr + i, v);
            _mm256_storeu_ps(diag + i, _mm256_fnmadd_ps(v, v, _mm256_loadu_ps(diag + i)));
        }
        for (; i < n; ++i) {
            float v = col[i] * inv_s;
            qr[i] = v;
            diag[i] -= v * v;
        }
        if (use_band) {
            int l = 0, h = n - 1;
            while (l < n && std::fabs(qr[l]) <= 1e-7f) ++l;
            while (h >= l && std::fabs(qr[h]) <= 1e-7f) --h;
            q_lo[r] = l; q_hi[r] = h;
        }
        flops += 3LL * n + 2LL;
        diag[piv] = 0.0f;
    }
    if (r < target_rank) std::memset(Q32, 0, size_t(n) * target_rank * sizeof(float));
    for (int i = 0; i < n; ++i) {
        float *qi = Q32 + size_t(i) * target_rank;
        for (int k = 0; k < r; ++k) qi[k] = Qt32[size_t(k) * n + i];
    }
    bool ok = (r == target_rank);
    if (do_orth && ok) ok = orth_cols_chol_f32(api, n, target_rank, Q32, S_mm32, flops);
    return ok;
}

IFCI_NOINLINE inline void ao_er_localize(
    const BlasLapackAPI &api, int n, int m, int k_sig,
    const int *ii, const int *jj, const int *sum_lo, const int *sum_hi,
    const int *atom_k_lo, const int *atom_k_hi,
    const float *mult32, const float *v_sig32,
    float *C32_ao_col, float *rho_out, float *Vp_out,
    int max_iter, double gtol, float cp_cut, double dobj_tol,
    float *U_acc_out, bool &has_rot_out, ScratchArena &arena, int64_t &flops,
    int *iter_info_out = nullptr, int *p_klo_out = nullptr, int *p_khi_out = nullptr,
    bool *direct_c_out = nullptr, double theta_tol = 0.0
) noexcept {
    ArenaScope sc(arena);
    float *C32 = arena.alloc<float>(size_t(m) * n);
    for (int u = 0; u < n; ++u)
        for (int p = 0; p < m; ++p)
            C32[p * n + u] = C32_ao_col[u * m + p];

    int *ak_lo = arena.alloc<int>(m), *ak_hi = arena.alloc<int>(m);
    int *ak_lo_try = arena.alloc<int>(m), *ak_hi_try = arena.alloc<int>(m);
    int *p_klo = arena.alloc<int>(m), *p_khi = arena.alloc<int>(m);
    int *p_klo_try = arena.alloc<int>(m), *p_khi_try = arena.alloc<int>(m);

    auto compute_rho_vp_32 = [&](const float *C32_in, float *rho_b, float *Vp_b, int *lo_out, int *hi_out, int *pklo_b, int *pkhi_b) -> double {
        constexpr int B_LOC = 6;
        double obj = 0.0;
        for (int p0 = 0; p0 < m; p0 += B_LOC) {
            int p1 = std::min(m, p0 + B_LOC);
            int blk_klo = k_sig, blk_khi = 0;
            int blk_alo = k_sig, blk_ahi = 0;
            for (int p = p0; p < p1; ++p) {
                const float *cp = C32_in + p * n;
                int lo_p = n, hi_p = -1;
                for (int u = 0; u < n; ++u) {
                    if (std::fabs(cp[u]) >= cp_cut) { lo_p = std::min(lo_p, u); hi_p = std::max(hi_p, u); }
                }
                if (lo_p > hi_p) {
                    lo_out[p] = k_sig; hi_out[p] = 0;
                    pklo_b[p] = k_sig; pkhi_b[p] = 0;
                    continue;
                }
                int a0 = k_sig, a1 = 0;
                for (int u = lo_p; u <= hi_p; ++u) {
                    a0 = std::min(a0, atom_k_lo[u]);
                    a1 = std::max(a1, atom_k_hi[u]);
                }
                lo_out[p] = a0; hi_out[p] = a1;
                int klo = sum_lo[std::max(0, 2 * lo_p)], khi = sum_hi[std::min(2 * n - 1, 2 * hi_p)];
                pklo_b[p] = klo; pkhi_b[p] = khi;
                if (klo < blk_klo) blk_klo = klo;
                if (khi > blk_khi) blk_khi = khi;
                if (a0 < blk_alo) blk_alo = a0;
                if (a1 > blk_ahi) blk_ahi = a1;
            }
            if (blk_klo < blk_khi && blk_alo < blk_ahi && k_sig > 0) {
                for (int p = p0; p < p1; ++p) {
                    const float *cp = C32_in + p * n;
                    float *rp = rho_b + size_t(p) * k_sig;
                    int klo = pklo_b[p], khi = pkhi_b[p];
                    if (klo >= khi) {
                        std::memset(rp + blk_klo, 0, size_t(blk_khi - blk_klo) * sizeof(float));
                    } else {
                        if (klo > blk_klo) std::memset(rp + blk_klo, 0, size_t(klo - blk_klo) * sizeof(float));
                        for (int a = klo; a < khi; ++a) rp[a] = mult32[a] * cp[ii[a]] * cp[jj[a]];
                        if (blk_khi > khi) std::memset(rp + khi, 0, size_t(blk_khi - khi) * sizeof(float));
                        flops += 2LL * (khi - klo);
                    }
                }
                sgemm_nn_ld(api, p1 - p0, blk_ahi - blk_alo, blk_khi - blk_klo,
                            1.0f, rho_b + size_t(p0) * k_sig + blk_klo, k_sig,
                            v_sig32 + size_t(blk_klo) * k_sig + blk_alo, k_sig,
                            0.0f, Vp_b + size_t(p0) * k_sig + blk_alo, k_sig, flops);
                for (int p = p0; p < p1; ++p) {
                    const float *rp = rho_b + size_t(p) * k_sig;
                    const float *vp = Vp_b + size_t(p) * k_sig;
                    __m256 acc = _mm256_setzero_ps();
                    int a = pklo_b[p], ahi = pkhi_b[p];
                    for (; a + 8 <= ahi; a += 8)
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(rp + a), _mm256_loadu_ps(vp + a), acc);
                    float sp = hsum_ps(acc);
                    for (; a < ahi; ++a) sp += rp[a] * vp[a];
                    obj += double(sp);
                    flops += 2LL * (ahi - pklo_b[p]);
                }
            }
        }
        return obj;
    };

    has_rot_out = false;
    double cur_obj = compute_rho_vp_32(C32, rho_out, Vp_out, ak_lo, ak_hi, p_klo, p_khi);
    if (m <= 1) {
        if (iter_info_out) { iter_info_out[0] = 0; iter_info_out[1] = 0; }
        if (p_klo_out && p_khi_out) {
            std::memcpy(p_klo_out, p_klo, size_t(m) * sizeof(int));
            std::memcpy(p_khi_out, p_khi, size_t(m) * sizeof(int));
        }
        return;
    }

    float *W32 = arena.alloc<float>(size_t(m) * n);
    float *G32 = arena.alloc<float>(size_t(m) * m);
    float *K_cur = arena.alloc<float>(size_t(m) * m);
    float *C32_try = W32;
    float *K_prev = nullptr, *K2 = nullptr, *Step_prev = nullptr;
    float *U_step = nullptr, *U_orth = G32, *U_tmp = nullptr, *S_mm32 = nullptr;

    float alpha = 1.0f;
    bool has_prev = false;
    bool done_early = false;
    double last_kmax = 1e30, last_max_theta = 1e30;
    int bb_iters = 0, jac_sweeps = 0;
    float max_step_dev = 0.0f;

    int *aklo_c = ak_lo, *aklo_n = ak_lo_try;
    int *akhi_c = ak_hi, *akhi_n = ak_hi_try;
    int *pklo_c = p_klo, *pklo_n = p_klo_try;
    int *pkhi_c = p_khi, *pkhi_n = p_khi_try;

    auto ensure_bb_bufs = [&]() {
        if (K_prev) return;
        K_prev = arena.alloc<float>(size_t(m) * m);
        K2 = arena.alloc<float>(size_t(m) * m);
        Step_prev = arena.alloc<float>(size_t(m) * m);
        U_step = arena.alloc<float>(size_t(m) * m);
        S_mm32 = arena.alloc<float>(size_t(m) * m);
        U_tmp = S_mm32;
        std::memset(U_acc_out, 0, size_t(m) * m * sizeof(float));
        for (int i = 0; i < m; ++i) U_acc_out[i * m + i] = 1.0f;
    };

    for (int it = 0; it < max_iter; ++it) {
        ++bb_iters;
        std::memset(W32, 0, size_t(m) * n * sizeof(float));
        for (int p = 0; p < m; ++p) {
            const float *cp = C32 + p * n;
            const float *vp = Vp_out + size_t(p) * k_sig;
            float *wp = W32 + p * n;
            int a0 = aklo_c[p], a1 = akhi_c[p];
            for (int a = a0; a < a1; ++a) {
                float va = vp[a];
                int u = ii[a], v = jj[a];
                wp[u] += va * cp[v];
                if (u != v) wp[v] += va * cp[u];
            }
            flops += 4LL * (a1 - a0);
        }
        sgemm_nt(api, m, m, n, 1.0f, C32, W32, 0.0f, G32, flops);
        double kmax = 0.0, max_theta = 0.0;
        for (int i = 0; i < m; ++i) {
            float gii = G32[i * m + i];
            K_cur[i * m + i] = 0.0f;
            for (int j = i + 1; j < m; ++j) {
                float gval = G32[i * m + j] - G32[j * m + i];
                kmax = std::max(kmax, double(std::fabs(gval)));
                float denom = std::max(0.5f, gii + G32[j * m + j]);
                float kval = gval / denom;
                max_theta = std::max(max_theta, double(std::fabs(kval)));
                K_cur[i * m + j] = kval;
                K_cur[j * m + i] = -kval;
            }
        }
        last_kmax = kmax;
        last_max_theta = max_theta;
        if (kmax < gtol || (theta_tol > 0.0 && max_theta < theta_tol)) break;
        ensure_bb_bufs();

        if (has_prev) {
            double num = 0.0, den = 0.0;
            for (int i = 0; i < m * m; ++i) {
                double sp = double(Step_prev[i]), dk = double(K_cur[i] - K_prev[i]);
                num += sp * sp; den -= sp * dk;
            }
            flops += 5LL * m * m;
            if (den > 1e-12) alpha = float(std::clamp(num / den, 0.05, 5.0));
        }

        sgemm_tn_sym(api, m, m, -1.0f, K_cur, K_cur, K2, flops);
        done_early = false;
        bool accepted = false;
        for (int ls = 0; ls < 4; ++ls) {
            float h2 = 0.5f * alpha * alpha;
            for (int i = 0; i < m * m; ++i) U_step[i] = alpha * K_cur[i] + h2 * K2[i];
            for (int i = 0; i < m; ++i) U_step[i * m + i] += 1.0f;
            sgemm_tn_sym(api, m, m, 1.0f, U_step, U_step, S_mm32, flops);
            float max_dev = 0.0f;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < m; ++j) {
                    float d = std::fabs(S_mm32[i * m + j] - (i == j ? 1.0f : 0.0f));
                    if (d > max_dev) max_dev = d;
                }
            }
            if (max_dev >= 0.25f) { alpha *= 0.4f; continue; }
            if (max_dev > max_step_dev) max_step_dev = max_dev;
            if (max_dev < 1.0e-5f) {
                std::memcpy(U_orth, U_step, size_t(m) * m * sizeof(float));
            } else {
                for (int i = 0; i < m * m; ++i) S_mm32[i] *= -0.5f;
                for (int i = 0; i < m; ++i) S_mm32[i * m + i] += 1.5f;
                sgemm_nn(api, m, m, m, 1.0f, U_step, S_mm32, 0.0f, U_orth, flops);
            }

            sgemm_tn(api, m, n, m, 1.0f, U_orth, C32, 0.0f, C32_try, flops);
            double try_obj = compute_rho_vp_32(C32_try, rho_out, Vp_out, aklo_n, akhi_n, pklo_n, pkhi_n);
            if (try_obj >= cur_obj - 1e-12) {
                accepted = true;
                double dobj = try_obj - cur_obj;
                for (int i = 0; i < m * m; ++i) { Step_prev[i] = alpha * K_cur[i]; K_prev[i] = K_cur[i]; }
                if (!has_prev) {
                    std::memcpy(U_acc_out, U_orth, size_t(m) * m * sizeof(float));
                } else {
                    sgemm_nn(api, m, m, m, 1.0f, U_acc_out, U_orth, 0.0f, U_tmp, flops);
                    std::memcpy(U_acc_out, U_tmp, size_t(m) * m * sizeof(float));
                }
                std::memcpy(C32, C32_try, size_t(m) * n * sizeof(float));
                has_prev = true;
                std::swap(aklo_c, aklo_n);
                std::swap(akhi_c, akhi_n);
                std::swap(pklo_c, pklo_n);
                std::swap(pkhi_c, pkhi_n);
                cur_obj = try_obj;
                alpha = std::min(alpha * 1.3f, 5.0f);
                if (dobj <= dobj_tol * std::max(1.0, std::fabs(cur_obj))) done_early = true;
                break;
            }
            alpha *= 0.4f;
        }
        if (!accepted) {
            compute_rho_vp_32(C32, rho_out, Vp_out, aklo_c, akhi_c, pklo_c, pkhi_c);
        }
        if (done_early || alpha < 1e-4f) break;
    }

    // Jacobi refinement only if BB stopped far from stationarity (e.g., dense rotated saddle).
    if ((!done_early || bb_iters >= 4) && last_kmax >= 2.0e-2 && !(theta_tol > 0.0 && last_max_theta < theta_tol)) {
        ensure_bb_bufs();
        // Materialize full Vp_out[0..m, 0..k_sig) and zero unused rho_out gaps before Jacobi reads [0..k_sig).
        for (int p = 0; p < m; ++p) {
            float *rp = rho_out + size_t(p) * k_sig;
            int klo = pklo_c[p], khi = pkhi_c[p];
            if (klo >= khi) {
                std::memset(rp, 0, size_t(k_sig) * sizeof(float));
            } else {
                if (klo > 0) std::memset(rp, 0, size_t(klo) * sizeof(float));
                if (khi < k_sig) std::memset(rp + khi, 0, size_t(k_sig - khi) * sizeof(float));
            }
        }
        constexpr int B_FULL = 8;
        for (int p0 = 0; p0 < m; p0 += B_FULL) {
            int p1 = std::min(m, p0 + B_FULL);
            int bk0 = k_sig, bk1 = 0;
            for (int q = p0; q < p1; ++q) {
                if (pklo_c[q] < pkhi_c[q]) { bk0 = std::min(bk0, pklo_c[q]); bk1 = std::max(bk1, pkhi_c[q]); }
            }
            if (bk0 < bk1) {
                sgemm_nn_ld(api, p1 - p0, k_sig, bk1 - bk0,
                            1.0f, rho_out + size_t(p0) * k_sig + bk0, k_sig,
                            v_sig32 + size_t(bk0) * k_sig, k_sig,
                            0.0f, Vp_out + size_t(p0) * k_sig, k_sig, flops);
            } else {
                std::memset(Vp_out + size_t(p0) * k_sig, 0, size_t(p1 - p0) * k_sig * sizeof(float));
            }
        }
        float *rho_pq = arena.alloc<float>(k_sig);
        float *Vp_pq = arena.alloc<float>(k_sig);
        for (int sw = 0; sw < 12; ++sw) {
            ++jac_sweeps;
            double max_th = 0.0;
            for (int p = 0; p < m; ++p) {
                for (int q = p + 1; q < m; ++q) {
                    const float *cp = C32 + size_t(p) * n;
                    const float *cq = C32 + size_t(q) * n;
                    const float *vpp = Vp_out + size_t(p) * k_sig;
                    const float *rq_r = rho_out + size_t(q) * k_sig;
                    const float *rp = rho_out + size_t(p) * k_sig;
                    const float *vqq = Vp_out + size_t(q) * k_sig;
                    double jpp = 0.0, jqq = 0.0, jpq = 0.0, pp_pq = 0.0, qq_pq = 0.0;
                    for (int a = 0; a < k_sig; ++a) {
                        jpp += double(rp[a]) * double(vpp[a]);
                        jqq += double(rq_r[a]) * double(vqq[a]);
                        jpq += double(rp[a]) * double(vqq[a]);
                        float rpq_a = mult32[a] * 0.5f * (cp[ii[a]] * cq[jj[a]] + cp[jj[a]] * cq[ii[a]]);
                        rho_pq[a] = rpq_a;
                        pp_pq += double(rpq_a) * double(vpp[a]);
                        qq_pq += double(rpq_a) * double(vqq[a]);
                    }
                    sgemv_n(api, k_sig, k_sig, 1.0f, v_sig32, rho_pq, 0.0f, Vp_pq, flops);
                    double kpq = 0.0;
                    for (int a = 0; a < k_sig; ++a) kpq += double(rho_pq[a]) * double(Vp_pq[a]);
                    flops += 14LL * k_sig;
                    double A_er = kpq - 0.25 * (jpp + jqq - 2.0 * jpq);
                    double B_er = pp_pq - qq_pq;
                    if (std::fabs(B_er) < 1e-12 && A_er <= 0.0) continue;
                    double theta = 0.25 * std::atan2(B_er, -A_er);
                    if (std::fabs(theta) < 1e-5) continue;
                    max_th = std::max(max_th, std::fabs(theta));
                    float c = float(std::cos(theta)), s = float(std::sin(theta));
                    float *cp_m = C32 + size_t(p) * n, *cq_m = C32 + size_t(q) * n;
                    for (int u = 0; u < n; ++u) {
                        float t1 = cp_m[u], t2 = cq_m[u];
                        cp_m[u] = c * t1 + s * t2; cq_m[u] = -s * t1 + c * t2;
                    }
                    for (int r = 0; r < m; ++r) {
                        float t1 = U_acc_out[r * m + p], t2 = U_acc_out[r * m + q];
                        U_acc_out[r * m + p] = c * t1 + s * t2; U_acc_out[r * m + q] = -s * t1 + c * t2;
                    }
                    float c2 = c * c, s2 = s * s, cs2 = 2.0f * c * s;
                    float *rp_m = rho_out + size_t(p) * k_sig, *rq_m = rho_out + size_t(q) * k_sig;
                    float *vpp_m = Vp_out + size_t(p) * k_sig, *vqq_m = Vp_out + size_t(q) * k_sig;
                    for (int a = 0; a < k_sig; ++a) {
                        float rp0 = rp_m[a], rq0 = rq_m[a], rpq0 = rho_pq[a];
                        rp_m[a] = c2 * rp0 + s2 * rq0 + cs2 * rpq0;
                        rq_m[a] = s2 * rp0 + c2 * rq0 - cs2 * rpq0;
                        float vp0 = vpp_m[a], vq0 = vqq_m[a], vpq0 = Vp_pq[a];
                        vpp_m[a] = c2 * vp0 + s2 * vq0 + cs2 * vpq0;
                        vqq_m[a] = s2 * vp0 + c2 * vq0 - cs2 * vpq0;
                    }
                    has_prev = true;
                }
            }
            if (max_th < gtol) break;
        }
    }
    has_rot_out = has_prev;
    bool direct_c = (direct_c_out != nullptr && has_prev && bb_iters <= 3 && jac_sweeps == 0 && max_step_dev < 0.005f);
    if (direct_c) {
        for (int u = 0; u < n; ++u)
            for (int p = 0; p < m; ++p)
                C32_ao_col[u * m + p] = C32[p * n + u];
    }
    if (direct_c_out) *direct_c_out = direct_c;
    if (iter_info_out) { iter_info_out[0] = bb_iters; iter_info_out[1] = jac_sweeps; }
    if (p_klo_out && p_khi_out) {
        if (jac_sweeps > 0) {
            for (int p = 0; p < m; ++p) { p_klo_out[p] = 0; p_khi_out[p] = k_sig; }
        } else {
            std::memcpy(p_klo_out, pklo_c, size_t(m) * sizeof(int));
            std::memcpy(p_khi_out, pkhi_c, size_t(m) * sizeof(int));
        }
    }
}

IFCI_COLD inline void mo_er_localize_dense(
    int rank, int k, double *L_rk_k, double *U_out, int max_iter, double tol, int64_t &flops
) noexcept {
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j)
            U_out[i * k + j] = (i == j ? 1.0 : 0.0);
    if (k <= 1) return;
    int kr = k * rank;
    for (int it = 0; it < max_iter; ++it) {
        double max_rot = 0.0;
        for (int p = 0; p < k; ++p) {
            for (int q = p + 1; q < k; ++q) {
                const double *lpp = L_rk_k + (size_t(p) * k + p) * rank;
                const double *lqq = L_rk_k + (size_t(q) * k + q) * rank;
                const double *lpq = L_rk_k + (size_t(p) * k + q) * rank;
                double dd = 0.0, pq2 = 0.0, dlpq = 0.0;
                for (int r = 0; r < rank; ++r) {
                    double d = lpp[r] - lqq[r], pq = lpq[r];
                    dd += d * d; pq2 += pq * pq; dlpq += d * pq;
                }
                flops += 7LL * rank;
                double A = pq2 - 0.25 * dd, B = dlpq;
                if (std::fabs(B) < 1e-14 && A <= 0.0) continue;
                double theta = 0.25 * std::atan2(B, -A);
                if (std::fabs(theta) < 1e-6) continue;
                if (std::fabs(theta) > max_rot) max_rot = std::fabs(theta);
                double c = std::cos(theta), s = std::sin(theta);
                for (int idx = 0; idx < k; ++idx) {
                    double t1 = U_out[idx * k + p], t2 = U_out[idx * k + q];
                    U_out[idx * k + p] = c * t1 + s * t2;
                    U_out[idx * k + q] = -s * t1 + c * t2;
                }
                for (int idx = 0; idx < k; ++idx) {
                    double *lp = L_rk_k + (size_t(idx) * k + p) * rank;
                    double *lq = L_rk_k + (size_t(idx) * k + q) * rank;
                    for (int r = 0; r < rank; ++r) {
                        double t1 = lp[r], t2 = lq[r];
                        lp[r] = c * t1 + s * t2; lq[r] = -s * t1 + c * t2;
                    }
                }
                double *lp = L_rk_k + size_t(p) * kr, *lq = L_rk_k + size_t(q) * kr;
                for (int r = 0; r < kr; ++r) {
                    double t1 = lp[r], t2 = lq[r];
                    lp[r] = c * t1 + s * t2; lq[r] = -s * t1 + c * t2;
                }
                flops += 6LL * (k + k * rank + kr);
            }
        }
        if (max_rot < tol) break;
    }
}

// --- Stage 5: L1-Resident pq-Grouped FCI + SIMD8 4-Index Transform ---

struct FciLink {
    uint8_t pq;
    uint8_t dst;
    int8_t sgn;
};

struct PqLink {
    uint8_t src;
    uint8_t dst;
    int8_t sgn;
};

constexpr int popcount_u32(unsigned x) noexcept {
    int c = 0;
    while (x) { x &= (x - 1); ++c; }
    return c;
}

template <int NW, int NO>
struct FciTables {
    static constexpr int N_PAIR = NW * (NW + 1) / 2;
    static constexpr int N_STR = (NO == 1 ? NW : (NO == 2 ? NW * (NW - 1) / 2 : NW * (NW - 1) * (NW - 2) / 6));
    static constexpr int N_TRI = N_STR * (N_STR + 1) / 2;
    static constexpr int N_LINK = NO * (NW - NO + 1);

    uint8_t occs[N_STR][NO]{};
    uint8_t masks[N_STR]{};
    FciLink links[N_STR][N_LINK]{};
    uint8_t pq_cnt[N_PAIR]{};
    PqLink pq_links[N_PAIR][N_STR * 2]{};
    int8_t pair_map[NW][NW]{};

    constexpr FciTables() noexcept {
        int map_arr[1 << NW]{};
        for (int i = 0; i < (1 << NW); ++i) map_arr[i] = -1;
        int cnt = 0;
        for (int mask = 0; mask < (1 << NW); ++mask) {
            if (popcount_u32(unsigned(mask)) == NO) {
                masks[cnt] = uint8_t(mask);
                map_arr[mask] = cnt;
                int p = 0;
                for (int b = 0; b < NW; ++b) if (mask & (1 << b)) occs[cnt][p++] = uint8_t(b);
                ++cnt;
            }
        }
        for (int p = 0; p < NW; ++p)
            for (int q = 0; q < NW; ++q)
                pair_map[p][q] = int8_t((p >= q ? p * (p + 1) / 2 + q : q * (q + 1) / 2 + p));
        for (int pq = 0; pq < N_PAIR; ++pq) pq_cnt[pq] = 0;
        for (int I = 0; I < N_STR; ++I) {
            int mask = masks[I];
            int lidx = 0;
            for (int p = 0; p < NW; ++p) {
                for (int q = 0; q < NW; ++q) {
                    if (!(mask & (1 << q))) continue;
                    if (p != q && (mask & (1 << p))) continue;
                    int new_mask = (mask ^ (1 << q)) | (1 << p);
                    int dst = map_arr[new_mask];
                    int lo = std::min(p, q), hi = std::max(p, q);
                    int between = mask & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1));
                    int8_t sgn = (p == q || (popcount_u32(unsigned(between)) & 1) == 0) ? int8_t(1) : int8_t(-1);
                    uint8_t pq = uint8_t(pair_map[p][q]);
                    links[I][lidx++] = {pq, uint8_t(dst), sgn};
                    pq_links[pq][pq_cnt[pq]++] = {uint8_t(I), uint8_t(dst), sgn};
                }
            }
        }
    }
};

IFCI_COLD inline void transform_4idx_64(
    const BlasLapackAPI &api, int d0, int d1, int d2, int d3,
    const double *U0, const double *U1, const double *U2, const double *U3,
    const double *in, double *out, double *buf_a, double *buf_b, int64_t &flops
) noexcept {
    int n123 = d1 * d2 * d3;
    dgemm_tn(api, d0, n123, d0, 1.0, U0, in, 0.0, buf_a, flops);
    for (int i0 = 0; i0 < d0; ++i0)
        for (int i1 = 0; i1 < d1; ++i1)
            for (int r = 0; r < d2 * d3; ++r)
                buf_b[((i1 * d0 + i0) * d2 * d3) + r] = buf_a[((i0 * d1 + i1) * d2 * d3) + r];
    int n023 = d0 * d2 * d3;
    dgemm_tn(api, d1, n023, d1, 1.0, U1, buf_b, 0.0, buf_a, flops);
    for (int i1 = 0; i1 < d1; ++i1)
        for (int i0 = 0; i0 < d0; ++i0)
            for (int i2 = 0; i2 < d2; ++i2)
                for (int i3 = 0; i3 < d3; ++i3)
                    buf_b[((i2 * d0 + i0) * d1 + i1) * d3 + i3] = buf_a[((i1 * d0 + i0) * d2 + i2) * d3 + i3];
    int n013 = d0 * d1 * d3;
    dgemm_tn(api, d2, n013, d2, 1.0, U2, buf_b, 0.0, buf_a, flops);
    for (int i2 = 0; i2 < d2; ++i2)
        for (int i0 = 0; i0 < d0; ++i0)
            for (int i1 = 0; i1 < d1; ++i1)
                for (int i3 = 0; i3 < d3; ++i3)
                    buf_b[((i3 * d0 + i0) * d1 + i1) * d2 + i2] = buf_a[((i2 * d0 + i0) * d1 + i1) * d3 + i3];
    int n012 = d0 * d1 * d2;
    dgemm_tn(api, d3, n012, d3, 1.0, U3, buf_b, 0.0, buf_a, flops);
    for (int i3 = 0; i3 < d3; ++i3)
        for (int i0 = 0; i0 < d0; ++i0)
            for (int i1 = 0; i1 < d1; ++i1)
                for (int i2 = 0; i2 < d2; ++i2)
                    out[((i0 * d1 + i1) * d2 + i2) * d3 + i3] = buf_a[((i3 * d0 + i0) * d1 + i1) * d2 + i2];
}

// Batched AVX2 fp32 4-index transform over 8 windows simultaneously.
// U* layouts: U[row * D + col] packed at *8 + lane. in/out: ((i0*D + i1)*D + i2)*D + i3 at *8 + lane.
template <int D>
inline void transform_4idx_simd8(
    const float *U0_8, const float *U1_8, const float *U2_8, const float *U3_8,
    const float *in_8, float *out_8, float *buf_a_8, float *buf_b_8, int n_win, int64_t &flops
) noexcept {
    constexpr int D2 = D * D, D3 = D2 * D;
    // Step 0: contract i0 -> p0
    for (int p0 = 0; p0 < D; ++p0) {
        for (int r = 0; r < D3; ++r) {
            __m256 acc = _mm256_setzero_ps();
            for (int i0 = 0; i0 < D; ++i0) {
                __m256 u = _mm256_load_ps(U0_8 + (i0 * D + p0) * 8);
                __m256 v = _mm256_load_ps(in_8 + (i0 * D3 + r) * 8);
                acc = _mm256_fmadd_ps(u, v, acc);
            }
            _mm256_store_ps(buf_a_8 + (p0 * D3 + r) * 8, acc);
        }
    }
    // Step 1: contract i1 -> p1
    for (int p0 = 0; p0 < D; ++p0) {
        for (int p1 = 0; p1 < D; ++p1) {
            for (int r = 0; r < D2; ++r) {
                __m256 acc = _mm256_setzero_ps();
                for (int i1 = 0; i1 < D; ++i1) {
                    __m256 u = _mm256_load_ps(U1_8 + (i1 * D + p1) * 8);
                    __m256 v = _mm256_load_ps(buf_a_8 + ((p0 * D + i1) * D2 + r) * 8);
                    acc = _mm256_fmadd_ps(u, v, acc);
                }
                _mm256_store_ps(buf_b_8 + ((p0 * D + p1) * D2 + r) * 8, acc);
            }
        }
    }
    // Step 2: contract i2 -> p2
    for (int r01 = 0; r01 < D2; ++r01) {
        for (int p2 = 0; p2 < D; ++p2) {
            for (int i3 = 0; i3 < D; ++i3) {
                __m256 acc = _mm256_setzero_ps();
                for (int i2 = 0; i2 < D; ++i2) {
                    __m256 u = _mm256_load_ps(U2_8 + (i2 * D + p2) * 8);
                    __m256 v = _mm256_load_ps(buf_b_8 + ((r01 * D + i2) * D + i3) * 8);
                    acc = _mm256_fmadd_ps(u, v, acc);
                }
                _mm256_store_ps(buf_a_8 + ((r01 * D + p2) * D + i3) * 8, acc);
            }
        }
    }
    // Step 3: contract i3 -> p3
    for (int r012 = 0; r012 < D3; ++r012) {
        for (int p3 = 0; p3 < D; ++p3) {
            __m256 acc = _mm256_setzero_ps();
            for (int i3 = 0; i3 < D; ++i3) {
                __m256 u = _mm256_load_ps(U3_8 + (i3 * D + p3) * 8);
                __m256 v = _mm256_load_ps(buf_a_8 + (r012 * D + i3) * 8);
                acc = _mm256_fmadd_ps(u, v, acc);
            }
            _mm256_store_ps(out_8 + (r012 * D + p3) * 8, acc);
        }
    }
    flops += int64_t(n_win) * 8LL * D3 * D2;
}

template <int NW, int NO>
IFCI_COLD inline double solve_window_fci_exact_single(
    const BlasLapackAPI &api, const double *F_oo, const double *F_vv, const double *g_loc,
    ScratchArena &arena, int64_t &flops
) noexcept {
    constexpr int NV = NW - NO;
    ArenaScope sc(arena);
    static constexpr FciTables<NW, NO> tbl{};
    constexpr int N_STR = FciTables<NW, NO>::N_STR;
    constexpr int N_TRI = FciTables<NW, NO>::N_TRI;
    constexpr int N_PAIR = FciTables<NW, NO>::N_PAIR;
    constexpr int N_LINK = FciTables<NW, NO>::N_LINK;
    constexpr int DIM = N_STR * N_STR;

    double Foo_w[NO * NO], Fvv_w[NV * NV], Uo[NO * NO], Uv[NV * NV], eo[NO], ev[NV];
    std::memcpy(Foo_w, F_oo, sizeof(Foo_w));
    std::memcpy(Fvv_w, F_vv, sizeof(Fvv_w));
    jacobi_eigh_small(NO, Foo_w, eo, Uo, flops);
    jacobi_eigh_small(NV, Fvv_w, ev, Uv, flops);

    double Uw[NW * NW] = {0};
    for (int i = 0; i < NO; ++i)
        for (int j = 0; j < NO; ++j) Uw[i * NW + j] = Uo[i * NO + j];
    for (int a = 0; a < NV; ++a)
        for (int b = 0; b < NV; ++b) Uw[(NO + a) * NW + (NO + b)] = Uv[a * NV + b];

    constexpr int NW4 = NW * NW * NW * NW;
    double g[NW4], t1[NW4], t2[NW4];
    transform_4idx_64(api, NW, NW, NW, NW, Uw, Uw, Uw, Uw, g_loc, g, t1, t2, flops);

    auto g_at = [&](int p, int q, int r, int s) { return g[((p * NW + q) * NW + r) * NW + s]; };

    double h1_eff[NW * NW];
    for (int p = 0; p < NW; ++p) {
        for (int q = 0; q < NW; ++q) {
            double f_pq = (p == q ? (p < NO ? eo[p] : ev[p - NO]) : 0.0);
            double jk = 0.0;
            for (int i = 0; i < NO; ++i) jk += 2.0 * g_at(p, q, i, i) - g_at(p, i, i, q);
            h1_eff[p * NW + q] = f_pq - jk;
        }
    }
    double e_ref_act = 0.0;
    for (int i = 0; i < NO; ++i) {
        e_ref_act += 2.0 * h1_eff[i * NW + i];
        for (int j = 0; j < NO; ++j) e_ref_act += 2.0 * g_at(i, i, j, j) - g_at(i, j, j, i);
    }

    double inv_ne = 1.0 / (2.0 * NO);
    double f1e[NW * NW], jdiag[NW * NW], kdiag[NW * NW];
    for (int j = 0; j < NW; ++j) {
        for (int k = 0; k < NW; ++k) {
            double acc = 0.0;
            for (int i = 0; i < NW; ++i) acc += g_at(j, i, i, k);
            f1e[j * NW + k] = (h1_eff[j * NW + k] - 0.5 * acc) * inv_ne;
            jdiag[j * NW + k] = g_at(j, j, k, k);
            kdiag[j * NW + k] = g_at(j, k, k, j);
        }
    }
    double h2e_s4[N_PAIR * N_PAIR];
    for (int i = 0; i < NW; ++i) {
        for (int j = 0; j <= i; ++j) {
            int pq = i * (i + 1) / 2 + j;
            for (int k = 0; k < NW; ++k) {
                for (int l = 0; l <= k; ++l) {
                    int rs = k * (k + 1) / 2 + l;
                    double acc = g_at(i, j, k, l);
                    if (i == j) acc += f1e[k * NW + l];
                    if (k == l) acc += f1e[i * NW + j];
                    h2e_s4[pq * N_PAIR + rs] = 0.5 * acc;
                }
            }
        }
    }
    double ea_arr[N_STR];
    for (int I = 0; I < N_STR; ++I) {
        double h1_sum = 0.0, e_a = 0.0;
        for (int p = 0; p < NO; ++p) {
            int k = tbl.occs[I][p];
            h1_sum += h1_eff[k * NW + k];
            for (int q = 0; q < NO; ++q) {
                int l = tbl.occs[I][q];
                e_a += 0.5 * (jdiag[k * NW + l] - kdiag[k * NW + l]);
            }
        }
        ea_arr[I] = h1_sum + e_a;
    }
    double hdiag[DIM];
    for (int I = 0; I < N_STR; ++I) {
        for (int J = I; J < N_STR; ++J) {
            double eab = 0.0;
            for (int p = 0; p < NO; ++p) {
                int k = tbl.occs[I][p];
                for (int q = 0; q < NO; ++q) eab += jdiag[k * NW + tbl.occs[J][q]];
            }
            hdiag[I * N_STR + J] = hdiag[J * N_STR + I] = (ea_arr[I] + ea_arr[J] + eab) - e_ref_act;
        }
    }

    constexpr int MAX_IT = 24;
    double *basis = arena.alloc_zero<double>(MAX_IT * DIM);
    double *hv = arena.alloc<double>(MAX_IT * DIM);
    double *b_buf = arena.alloc<double>(N_PAIR * DIM);
    double *hb_buf = arena.alloc<double>(N_PAIR * DIM);
    double H_sub[MAX_IT * MAX_IT] = {0}, S_sub[MAX_IT * MAX_IT], evals[MAX_IT], U_sub[MAX_IT * MAX_IT];
    double ritz[DIM], h_ritz[DIM], tvec[DIM];

    basis[0] = 1.0;
    for (int i = 0; i < NO; ++i) {
        int m_i = tbl.masks[0] ^ (1 << i);
        double sgn_i = ((NO - 1 - i) & 1) ? -1.0 : 1.0;
        for (int a = 0; a < NV; ++a) {
            int ma = m_i | (1 << (NO + a));
            int Ia = 0;
            for (int s = 0; s < N_STR; ++s) if (tbl.masks[s] == ma) { Ia = s; break; }
            for (int j = 0; j < NO; ++j) {
                int m_j = tbl.masks[0] ^ (1 << j);
                double sgn_j = ((NO - 1 - j) & 1) ? -1.0 : 1.0;
                for (int b = 0; b < NV; ++b) {
                    int mb = m_j | (1 << (NO + b));
                    int Jb = 0;
                    for (int s = 0; s < N_STR; ++s) if (tbl.masks[s] == mb) { Jb = s; break; }
                    double denom = eo[i] + eo[j] - ev[a] - ev[b];
                    if (denom < -1e-6) basis[Ia * N_STR + Jb] += sgn_i * sgn_j * g_at(i, NO + a, j, NO + b) / denom;
                }
            }
        }
    }
    for (int I = 0; I < N_STR; ++I)
        for (int J = I + 1; J < N_STR; ++J)
            basis[I * N_STR + J] = basis[J * N_STR + I] = 0.5 * (basis[I * N_STR + J] + basis[J * N_STR + I]);
    double nrm0 = 0.0;
    for (int q = 0; q < DIM; ++q) nrm0 += basis[q] * basis[q];
    nrm0 = 1.0 / std::sqrt(nrm0);
    for (int q = 0; q < DIM; ++q) basis[q] *= nrm0;

    double e0 = 0.0;
    for (int k = 0; k < MAX_IT; ++k) {
        const double *cv = basis + k * DIM;
        double *out = hv + k * DIM;
        std::memset(b_buf, 0, N_PAIR * DIM * sizeof(double));
        for (int I = 0; I < N_STR; ++I) {
            const double *src = cv + I * N_STR;
            for (int lk = 0; lk < N_LINK; ++lk) {
                const auto &e_lk = tbl.links[I][lk];
                double *dst = b_buf + (size_t(e_lk.pq) * N_STR + e_lk.dst) * N_STR;
                double sgn = double(e_lk.sgn);
                for (int K = 0; K < N_STR; ++K) dst[K] += sgn * src[K];
            }
        }
        for (int pq = 0; pq < N_PAIR; ++pq) {
            const double *src = b_buf + pq * DIM;
            double *dst = hb_buf + pq * N_TRI;
            int idx = 0;
            for (int I = 0; I < N_STR; ++I) {
                dst[idx++] = 2.0 * src[I * N_STR + I];
                for (int K = I + 1; K < N_STR; ++K) dst[idx++] = src[I * N_STR + K] + src[K * N_STR + I];
            }
        }
        dgemm_nn(api, N_PAIR, N_TRI, N_PAIR, 1.0, h2e_s4, hb_buf, 0.0, b_buf, flops);
        for (int pq = 0; pq < N_PAIR; ++pq) {
            const double *src = b_buf + pq * N_TRI;
            double *dst = hb_buf + pq * DIM;
            int idx = 0;
            for (int I = 0; I < N_STR; ++I) {
                dst[I * N_STR + I] = src[idx++];
                for (int K = I + 1; K < N_STR; ++K) {
                    double v = src[idx++];
                    dst[I * N_STR + K] = dst[K * N_STR + I] = v;
                }
            }
        }
        std::memset(out, 0, DIM * sizeof(double));
        for (int I = 0; I < N_STR; ++I) {
            double *dst = out + I * N_STR;
            for (int lk = 0; lk < N_LINK; ++lk) {
                const auto &e_lk = tbl.links[I][lk];
                const double *src = hb_buf + (size_t(e_lk.pq) * N_STR + e_lk.dst) * N_STR;
                double sgn = double(e_lk.sgn);
                for (int K = 0; K < N_STR; ++K) dst[K] += sgn * src[K];
            }
        }
        for (int I = 0; I < N_STR; ++I) {
            out[I * N_STR + I] = 2.0 * out[I * N_STR + I] - e_ref_act * cv[I * N_STR + I];
            for (int K = I + 1; K < N_STR; ++K) {
                double v = (out[I * N_STR + K] + out[K * N_STR + I]) - e_ref_act * cv[I * N_STR + K];
                out[I * N_STR + K] = out[K * N_STR + I] = v;
            }
        }
        flops += 4LL * N_STR * N_LINK * N_STR;

        for (int j = 0; j <= k; ++j) {
            double acc = 0.0;
            for (int q = 0; q < DIM; ++q) acc += basis[j * DIM + q] * out[q];
            H_sub[j * MAX_IT + k] = H_sub[k * MAX_IT + j] = acc;
        }
        int sub_n = k + 1;
        for (int i = 0; i < sub_n; ++i)
            for (int j = 0; j < sub_n; ++j) S_sub[i * sub_n + j] = H_sub[i * MAX_IT + j];
        jacobi_eigh_small(sub_n, S_sub, evals, U_sub, flops);
        e0 = evals[0];
        std::memset(ritz, 0, DIM * sizeof(double));
        std::memset(h_ritz, 0, DIM * sizeof(double));
        for (int j = 0; j < sub_n; ++j) {
            double c_j = U_sub[j * sub_n + 0];
            for (int q = 0; q < DIM; ++q) {
                ritz[q] += c_j * basis[j * DIM + q];
                h_ritz[q] += c_j * hv[j * DIM + q];
            }
        }
        if (k == MAX_IT - 1) break;
        double rnrm = 0.0;
        for (int q = 0; q < DIM; ++q) {
            double tv = h_ritz[q] - e0 * ritz[q];
            rnrm += tv * tv;
            tvec[q] = tv;
        }
        if (std::sqrt(rnrm) < 1e-10) break;
        for (int q = 0; q < DIM; ++q) {
            double den = hdiag[q] - e0;
            if (std::fabs(den) < 0.05) den = 0.05;
            tvec[q] = -tvec[q] / den;
        }
        for (int I = 0; I < N_STR; ++I)
            for (int J = I + 1; J < N_STR; ++J)
                tvec[I * N_STR + J] = tvec[J * N_STR + I] = 0.5 * (tvec[I * N_STR + J] + tvec[J * N_STR + I]);
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < sub_n; ++j) {
                double acc = 0.0;
                for (int q = 0; q < DIM; ++q) acc += basis[j * DIM + q] * tvec[q];
                for (int q = 0; q < DIM; ++q) tvec[q] -= acc * basis[j * DIM + q];
            }
        }
        double tnrm = 0.0;
        for (int q = 0; q < DIM; ++q) tnrm += tvec[q] * tvec[q];
        tnrm = std::sqrt(tnrm);
        if (tnrm < 1e-13) break;
        double inv_t = 1.0 / tnrm;
        for (int q = 0; q < DIM; ++q) basis[sub_n * DIM + q] = tvec[q] * inv_t;
    }
    return e0;
}

// L1-resident SIMD8 NO^4 4-index transform (zero heap allocation)
template <int NO>
IFCI_NOINLINE inline void transform_4idx_block_simd8(
    const float U0[NO][NO][8], const float U1[NO][NO][8],
    const float U2[NO][NO][8], const float U3[NO][NO][8],
    int n_win, const float *const *in_ptrs, float out[NO * NO * NO * NO][8],
    int64_t &flops
) noexcept {
    constexpr int N2 = NO * NO, N3 = NO * N2, N4 = N2 * N2;
    alignas(32) float buf_a[N4][8], buf_b[N4][8];
    for (int w = 0; w < n_win; ++w) {
        const float *src = in_ptrs[w];
        for (int q = 0; q < N4; ++q) buf_b[q][w] = src[q];
    }
    for (int w = n_win; w < 8; ++w) {
        for (int q = 0; q < N4; ++q) buf_b[q][w] = 0.0f;
    }
    for (int p0 = 0; p0 < NO; ++p0) {
        __m256 u0 = _mm256_load_ps(U0[0][p0]);
        for (int r = 0; r < N3; ++r)
            _mm256_store_ps(buf_a[p0 * N3 + r], _mm256_mul_ps(u0, _mm256_load_ps(buf_b[r])));
        for (int i0 = 1; i0 < NO; ++i0) {
            __m256 ui = _mm256_load_ps(U0[i0][p0]);
            for (int r = 0; r < N3; ++r)
                _mm256_store_ps(buf_a[p0 * N3 + r], _mm256_fmadd_ps(ui, _mm256_load_ps(buf_b[i0 * N3 + r]), _mm256_load_ps(buf_a[p0 * N3 + r])));
        }
    }
    for (int p0 = 0; p0 < NO; ++p0) {
        for (int p1 = 0; p1 < NO; ++p1) {
            int d_off = (p0 * NO + p1) * N2;
            __m256 u0 = _mm256_load_ps(U1[0][p1]);
            for (int r = 0; r < N2; ++r)
                _mm256_store_ps(buf_b[d_off + r], _mm256_mul_ps(u0, _mm256_load_ps(buf_a[(p0 * NO) * N2 + r])));
            for (int i1 = 1; i1 < NO; ++i1) {
                __m256 ui = _mm256_load_ps(U1[i1][p1]);
                for (int r = 0; r < N2; ++r)
                    _mm256_store_ps(buf_b[d_off + r], _mm256_fmadd_ps(ui, _mm256_load_ps(buf_a[(p0 * NO + i1) * N2 + r]), _mm256_load_ps(buf_b[d_off + r])));
            }
        }
    }
    for (int p01 = 0; p01 < N2; ++p01) {
        for (int p2 = 0; p2 < NO; ++p2) {
            int d_off = (p01 * NO + p2) * NO;
            __m256 u0 = _mm256_load_ps(U2[0][p2]);
            for (int i3 = 0; i3 < NO; ++i3)
                _mm256_store_ps(buf_a[d_off + i3], _mm256_mul_ps(u0, _mm256_load_ps(buf_b[(p01 * NO) * NO + i3])));
            for (int i2 = 1; i2 < NO; ++i2) {
                __m256 ui = _mm256_load_ps(U2[i2][p2]);
                for (int i3 = 0; i3 < NO; ++i3)
                    _mm256_store_ps(buf_a[d_off + i3], _mm256_fmadd_ps(ui, _mm256_load_ps(buf_b[(p01 * NO + i2) * NO + i3]), _mm256_load_ps(buf_a[d_off + i3])));
            }
        }
    }
    for (int p012 = 0; p012 < N3; ++p012) {
        for (int p3 = 0; p3 < NO; ++p3) {
            __m256 acc = _mm256_mul_ps(_mm256_load_ps(U3[0][p3]), _mm256_load_ps(buf_a[p012 * NO]));
            for (int i3 = 1; i3 < NO; ++i3)
                acc = _mm256_fmadd_ps(_mm256_load_ps(U3[i3][p3]), _mm256_load_ps(buf_a[p012 * NO + i3]), acc);
            _mm256_store_ps(out[p012 * NO + p3], acc);
        }
    }
    flops += int64_t(n_win) * 8LL * N4 * NO;
}

// L1-resident SIMD8 closed-shell CCSD(T) (NO active occ & NO active vir pairs, zero heap allocation).
inline __m256 fast_rcp_ps(__m256 x) noexcept {
    __m256 r = _mm256_rcp_ps(x);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, _mm256_set1_ps(2.0f)));
}

template <int NO>
__attribute__((noinline, optimize("O2"))) inline void solve_window_ccsdt_simd8(
    int n_win,
    const double *const *F_oo_p,
    const double *const *F_vv_p,
    const float *const *g_o4_p,
    const float *const *g_v4_p,
    const float *const *g_ovov_p,
    const float *const *g_oovv_p,
    const float *const *g_ovoo_p,
    const float *const *g_ovvv_p,
    double *emp2_out,
    double *eccsdt_out,
    int64_t &flops,
    int *iters_out = nullptr,
    double cc_tol = 3e-4
) noexcept {
    if (n_win <= 0) return;
    constexpr int N2 = NO * NO;
    constexpr int N3 = NO * N2;
    constexpr int N4 = N2 * N2;
    constexpr int VEC_SZ = N2 + N4;
    constexpr int MAX_DIIS = 3;

    alignas(32) float g_oooo[N4][8], g_vvvv[N4][8], g_ovov[N4][8];
    alignas(32) float g_oovv[N4][8], g_ovoo[N4][8], g_ovvv[N4][8];
    alignas(32) float T1[N2][8], T1_new[N2][8], T2[N4][8], T2_new[N4][8];
    alignas(32) float eo32[NO][8], ev32[NO][8];
    alignas(32) float Uo8[NO][NO][8] = {{{0}}}, Uv8[NO][NO][8] = {{{0}}};
    double eo_w[8][NO], ev_w[8][NO];
    auto idx4 = [](int p, int q, int r, int s) constexpr { return ((p * NO + q) * NO + r) * NO + s; };

    for (int w = 0; w < n_win; ++w) {
        double F_copy[N2], Uo[N2], Uv[N2];
        std::memcpy(F_copy, F_oo_p[w], N2 * sizeof(double));
        jacobi_eigh_small(NO, F_copy, eo_w[w], Uo, flops);
        std::memcpy(F_copy, F_vv_p[w], N2 * sizeof(double));
        jacobi_eigh_small(NO, F_copy, ev_w[w], Uv, flops);
        for (int i = 0; i < NO; ++i) {
            eo32[i][w] = float(eo_w[w][i]);
            ev32[i][w] = float(ev_w[w][i]);
            for (int p = 0; p < NO; ++p) {
                Uo8[p][i][w] = float(Uo[p * NO + i]);
                Uv8[p][i][w] = float(Uv[p * NO + i]);
            }
        }
    }
    transform_4idx_block_simd8<NO>(Uo8, Uo8, Uo8, Uo8, n_win, g_o4_p, g_oooo, flops);
    transform_4idx_block_simd8<NO>(Uv8, Uv8, Uv8, Uv8, n_win, g_v4_p, g_vvvv, flops);
    transform_4idx_block_simd8<NO>(Uo8, Uo8, Uv8, Uv8, n_win, g_oovv_p, g_oovv, flops);
    transform_4idx_block_simd8<NO>(Uo8, Uv8, Uo8, Uo8, n_win, g_ovoo_p, g_ovoo, flops);
    transform_4idx_block_simd8<NO>(Uo8, Uv8, Uv8, Uv8, n_win, g_ovvv_p, g_ovvv, flops);
    transform_4idx_block_simd8<NO>(Uo8, Uv8, Uo8, Uv8, n_win, g_ovov_p, g_ovov, flops);

    for (int w = 0; w < n_win; ++w) {
        double e_mp2 = 0.0;
        for (int i = 0; i < NO; ++i) {
            for (int j = 0; j < NO; ++j) {
                for (int a = 0; a < NO; ++a) {
                    for (int b = 0; b < NO; ++b) {
                        double v = double(g_ovov[idx4(i, a, j, b)][w]);
                        double vex = double(g_ovov[idx4(i, b, j, a)][w]);
                        double t = v / (eo_w[w][i] + eo_w[w][j] - ev_w[w][a] - ev_w[w][b]);
                        T2[idx4(i, j, a, b)][w] = float(t);
                        e_mp2 += t * (2.0 * v - vex);
                    }
                }
            }
        }
        emp2_out[w] = e_mp2;
    }
    flops += int64_t(n_win) * 8LL * N4;

    for (int w = n_win; w < 8; ++w) {
        for (int i = 0; i < NO; ++i) {
            eo_w[w][i] = eo_w[0][i]; ev_w[w][i] = ev_w[0][i];
            eo32[i][w] = eo32[i][0]; ev32[i][w] = ev32[i][0];
        }
        for (int i = 0; i < N4; ++i) {
            g_oooo[i][w] = g_oooo[i][0]; g_vvvv[i][w] = g_vvvv[i][0]; g_ovov[i][w] = g_ovov[i][0];
            g_oovv[i][w] = g_oovv[i][0]; g_ovoo[i][w] = g_ovoo[i][0]; g_ovvv[i][w] = g_ovvv[i][0];
            T2[i][w] = T2[i][0];
        }
    }
    std::memset(T1, 0, sizeof(T1));

    alignas(32) float foo[N2][8], fvv[N2][8], fov[N2][8], ft_ij[N2][8], ft_ab[N2][8];
    alignas(32) float tau[N4][8], tau_v[N4][8], theta_t2[N4][8];
    alignas(32) float woooo[N4][8], wVOov[N4][8], wVooV[N4][8], tmp_t1[N4][8];
    alignas(32) float diis_t[8][MAX_DIIS * VEC_SZ], diis_r[8][MAX_DIIS * VEC_SZ];

    double B_gram[8][16] = {{0}};
    int n_diis[8] = {0}, head_d[8] = {0};
    bool lane_done[8];
    for (int w = 0; w < 8; ++w) lane_done[w] = (w >= n_win);

    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_two = _mm256_set1_ps(2.0f);

    int exec_iters = 0;
    int t1_nonzero_iters = 0;
    for (int it = 0; it < 16; ++it) {
        ++exec_iters;
        if (it > 0) ++t1_nonzero_iters;
        std::memset(foo, 0, sizeof(foo));
        std::memset(fvv, 0, sizeof(fvv));
        std::memset(fov, 0, sizeof(fov));
        std::memset(T1_new, 0, sizeof(T1_new));

        if (it == 0) {
            for (int i = 0; i < NO; ++i) {
                for (int j = 0; j < NO; ++j) {
                    for (int a = 0; a < NO; ++a) {
                        for (int b = 0; b < NO; ++b) {
                            int p_ijab = idx4(i, j, a, b), p_jiab = idx4(j, i, a, b);
                            __m256 t2ij = _mm256_load_ps(T2[p_ijab]);
                            __m256 t2ji = _mm256_load_ps(T2[p_jiab]);
                            _mm256_store_ps(tau[p_ijab], t2ij);
                            _mm256_store_ps(tau_v[p_ijab], _mm256_mul_ps(v_half, t2ij));
                            _mm256_store_ps(theta_t2[p_ijab], _mm256_fmsub_ps(v_two, t2ij, t2ji));
                        }
                    }
                }
            }
        } else {
            for (int i = 0; i < NO; ++i) {
                for (int j = 0; j < NO; ++j) {
                    for (int a = 0; a < NO; ++a) {
                        for (int b = 0; b < NO; ++b) {
                            int p_ijab = idx4(i, j, a, b), p_jiab = idx4(j, i, a, b);
                            int ia = i * NO + a, jb = j * NO + b;
                            __m256 t2ij = _mm256_load_ps(T2[p_ijab]);
                            __m256 t2ji = _mm256_load_ps(T2[p_jiab]);
                            __m256 t11 = _mm256_mul_ps(_mm256_load_ps(T1[ia]), _mm256_load_ps(T1[jb]));
                            _mm256_store_ps(tau[p_ijab], _mm256_add_ps(t2ij, t11));
                            _mm256_store_ps(tau_v[p_ijab], _mm256_fmadd_ps(v_half, t2ij, t11));
                            _mm256_store_ps(theta_t2[p_ijab], _mm256_fmsub_ps(v_two, t2ij, t2ji));
                        }
                    }
                }
            }
            for (int i = 0; i < NO; ++i) {
                for (int a = 0; a < NO; ++a) {
                    for (int k = 0; k < NO; ++k) {
                        for (int j = 0; j < NO; ++j) {
                            int dst = idx4(i, a, k, j);
                            __m256 tv = _mm256_setzero_ps();
                            for (int d = 0; d < NO; ++d) {
                                tv = _mm256_fmadd_ps(_mm256_load_ps(T1[i * NO + d]), _mm256_load_ps(g_oovv[idx4(k, j, a, d)]), tv);
                                tv = _mm256_fmadd_ps(_mm256_load_ps(g_ovov[idx4(i, a, k, d)]), _mm256_load_ps(T1[j * NO + d]), tv);
                            }
                            _mm256_store_ps(tmp_t1[dst], tv);
                        }
                    }
                }
            }
        }
        for (int i = 0; i < NO; ++i) {
            for (int a = 0; a < NO; ++a) {
                int ia = i * NO + a;
                __m256 t1v = _mm256_setzero_ps(), fv = _mm256_setzero_ps();
                for (int j = 0; j < NO; ++j) {
                    for (int b = 0; b < NO; ++b) {
                        if (it > 0) {
                            int jb = j * NO + b, p_iajb = idx4(i, a, j, b), p_jiab = idx4(j, i, a, b), p_jaib = idx4(j, a, i, b);
                            __m256 t1jb = _mm256_load_ps(T1[jb]);
                            __m256 two_ov = _mm256_mul_ps(v_two, _mm256_load_ps(g_ovov[p_iajb]));
                            t1v = _mm256_fmadd_ps(t1jb, _mm256_sub_ps(two_ov, _mm256_load_ps(g_oovv[p_jiab])), t1v);
                            fv = _mm256_fmadd_ps(t1jb, _mm256_sub_ps(two_ov, _mm256_load_ps(g_ovov[p_jaib])), fv);
                        }
                        for (int c = 0; c < NO; ++c) {
                            t1v = _mm256_fmadd_ps(_mm256_load_ps(theta_t2[idx4(i, j, b, c)]),
                                                  _mm256_load_ps(g_ovvv[idx4(j, c, b, a)]), t1v);
                        }
                    }
                }
                _mm256_store_ps(T1_new[ia], t1v);
                if (it > 0) _mm256_store_ps(fov[ia], fv);
            }
        }
        for (int i = 0; i < NO; ++i) {
            for (int j = 0; j < NO; ++j) {
                int ij = i * NO + j;
                __m256 dfoo = _mm256_setzero_ps(), dfvv = _mm256_setzero_ps();
                if (it == 0) {
                    for (int k = 0; k < NO; ++k) {
                        for (int c = 0; c < NO; ++c) {
                            for (int b = 0; b < NO; ++b) {
                                dfoo = _mm256_fmadd_ps(_mm256_load_ps(g_ovov[idx4(i, c, k, b)]), _mm256_load_ps(theta_t2[idx4(j, k, c, b)]), dfoo);
                                dfvv = _mm256_fnmadd_ps(_mm256_load_ps(theta_t2[idx4(b, k, c, i)]), _mm256_load_ps(g_ovov[idx4(b, c, k, j)]), dfvv);
                            }
                        }
                    }
                } else {
                    for (int k = 0; k < NO; ++k) {
                        for (int c = 0; c < NO; ++c) {
                            int kc = k * NO + c;
                            __m256 t1kc = _mm256_load_ps(T1[kc]);
                            __m256 oo_val = _mm256_fmsub_ps(v_two, _mm256_load_ps(g_ovoo[idx4(k, c, j, i)]), _mm256_load_ps(g_ovoo[idx4(i, c, j, k)]));
                            __m256 vv_val = _mm256_fmsub_ps(v_two, _mm256_load_ps(g_ovvv[idx4(k, c, i, j)]), _mm256_load_ps(g_ovvv[idx4(k, j, c, i)]));
                            dfoo = _mm256_fmadd_ps(t1kc, oo_val, dfoo);
                            dfvv = _mm256_fmadd_ps(t1kc, vv_val, dfvv);
                            for (int b = 0; b < NO; ++b) {
                                __m256 t1jc = _mm256_load_ps(T1[j * NO + c]), t1kb = _mm256_load_ps(T1[k * NO + b]), t1jb = _mm256_load_ps(T1[j * NO + b]);
                                __m256 t1bc = _mm256_load_ps(T1[b * NO + c]), t1ki = _mm256_load_ps(T1[k * NO + i]), t1bi = _mm256_load_ps(T1[b * NO + i]);
                                __m256 a_o = _mm256_fmadd_ps(v_two, _mm256_load_ps(T2[idx4(j, k, c, b)]), _mm256_mul_ps(t1jc, t1kb));
                                __m256 b_o = _mm256_fmadd_ps(v_half, _mm256_mul_ps(t1kc, t1jb), _mm256_load_ps(T2[idx4(k, j, c, b)]));
                                __m256 th_o = _mm256_sub_ps(a_o, b_o);

                                __m256 a_v = _mm256_fmadd_ps(v_two, _mm256_load_ps(T2[idx4(b, k, c, i)]), _mm256_mul_ps(t1bc, t1ki));
                                __m256 b_v = _mm256_fmadd_ps(v_half, _mm256_mul_ps(t1kc, t1bi), _mm256_load_ps(T2[idx4(k, b, c, i)]));
                                __m256 th_v = _mm256_sub_ps(a_v, b_v);

                                dfoo = _mm256_fmadd_ps(_mm256_load_ps(g_ovov[idx4(i, c, k, b)]), th_o, dfoo);
                                dfvv = _mm256_fnmadd_ps(th_v, _mm256_load_ps(g_ovov[idx4(b, c, k, j)]), dfvv);
                            }
                        }
                    }
                }
                _mm256_store_ps(foo[ij], dfoo);
                _mm256_store_ps(fvv[ij], dfvv);
            }
        }
        for (int i = 0; i < NO; ++i) {
            for (int j = 0; j < NO; ++j) {
                for (int k = 0; k < NO; ++k) {
                    for (int l = 0; l < NO; ++l) {
                        int p = idx4(i, j, k, l), p_ikjl = idx4(i, k, j, l);
                        __m256 wo = _mm256_load_ps(g_oooo[p_ikjl]);
                        __m256 wv1 = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_load_ps(g_oovv[p]));
                        __m256 wv2 = _mm256_load_ps(g_ovov[p_ikjl]);
                        for (int c = 0; c < NO; ++c) {
                            __m256 t1jc = (it > 0) ? _mm256_load_ps(T1[j * NO + c]) : _mm256_setzero_ps();
                            if (it > 0) {
                                __m256 t1ic = _mm256_load_ps(T1[i * NO + c]);
                                __m256 t1cl = _mm256_load_ps(T1[c * NO + l]);
                                wo = _mm256_fmadd_ps(t1ic, _mm256_load_ps(g_ovoo[idx4(k, c, l, j)]), wo);
                                wo = _mm256_fmadd_ps(t1jc, _mm256_load_ps(g_ovoo[idx4(l, c, k, i)]), wo);
                                wv1 = _mm256_fnmadd_ps(t1jc, _mm256_load_ps(g_ovvv[idx4(i, c, k, l)]), wv1);
                                wv1 = _mm256_fmadd_ps(t1cl, _mm256_load_ps(g_ovoo[idx4(c, k, i, j)]), wv1);
                                wv2 = _mm256_fmadd_ps(_mm256_load_ps(g_ovvv[idx4(i, k, l, c)]), t1jc, wv2);
                                wv2 = _mm256_fnmadd_ps(_mm256_load_ps(g_ovoo[idx4(i, k, j, c)]), t1cl, wv2);
                            }
                            for (int d = 0; d < NO; ++d) {
                                wo = _mm256_fmadd_ps(_mm256_load_ps(tau[idx4(i, j, c, d)]), _mm256_load_ps(g_ovov[idx4(k, c, l, d)]), wo);
                                wv1 = _mm256_fmadd_ps(_mm256_load_ps(g_ovov[idx4(d, k, i, c)]), _mm256_load_ps(tau_v[idx4(j, d, c, l)]), wv1);
                                __m256 vL = _mm256_fnmadd_ps(v_half, _mm256_load_ps(g_ovov[idx4(d, k, i, c)]), _mm256_load_ps(g_ovov[idx4(i, k, d, c)]));
                                __m256 tvo = (it == 0)
                                    ? _mm256_load_ps(theta_t2[idx4(j, d, l, c)])
                                    : _mm256_fnmadd_ps(v_two, _mm256_mul_ps(_mm256_load_ps(T1[d * NO + l]), t1jc),
                                                       _mm256_fmsub_ps(v_two, _mm256_load_ps(T2[idx4(j, d, l, c)]), _mm256_load_ps(T2[idx4(d, j, l, c)])));
                                wv2 = _mm256_fmadd_ps(_mm256_mul_ps(v_half, vL), tvo, wv2);
                            }
                        }
                        _mm256_store_ps(woooo[p], wo);
                        _mm256_store_ps(wVooV[p], wv1);
                        _mm256_store_ps(wVOov[p], _mm256_fmadd_ps(v_half, wv1, wv2));
                    }
                }
            }
        }
        if (it > 0) {
            for (int i = 0; i < NO; ++i) {
                for (int j = 0; j < NO; ++j) {
                    for (int b = 0; b < NO; ++b) {
                        for (int k = 0; k < NO; ++k) {
                            int dst = idx4(i, j, b, k);
                            __m256 acc = _mm256_setzero_ps();
                            for (int c = 0; c < NO; ++c)
                                for (int d = 0; d < NO; ++d)
                                    acc = _mm256_fmadd_ps(_mm256_load_ps(tau[idx4(i, j, c, d)]),
                                                          _mm256_load_ps(g_ovvv[idx4(k, c, d, b)]), acc);
                            _mm256_store_ps(tau_v[dst], acc);
                        }
                    }
                }
            }
        }
        for (int i = 0; i < NO; ++i) {
            for (int j = 0; j < NO; ++j) {
                int ij = i * NO + j;
                __m256 sij = _mm256_load_ps(foo[ij]);
                __m256 sab = _mm256_load_ps(fvv[ij]);
                if (it > 0) {
                    for (int c = 0; c < NO; ++c) {
                        sij = _mm256_fmadd_ps(v_half, _mm256_mul_ps(_mm256_load_ps(T1[j * NO + c]), _mm256_load_ps(fov[i * NO + c])), sij);
                        sab = _mm256_fnmadd_ps(v_half, _mm256_mul_ps(_mm256_load_ps(T1[c * NO + i]), _mm256_load_ps(fov[c * NO + j])), sab);
                    }
                }
                _mm256_store_ps(ft_ij[ij], sij);
                _mm256_store_ps(ft_ab[ij], sab);
            }
            for (int a = 0; a < NO; ++a) {
                int ia = i * NO + a;
                __m256 t1v = _mm256_load_ps(fov[ia]);
                for (int b = 0; b < NO; ++b) {
                    if (it > 0) {
                        t1v = _mm256_fmadd_ps(_mm256_load_ps(T1[i * NO + b]), _mm256_load_ps(fvv[a * NO + b]), t1v);
                        t1v = _mm256_fnmadd_ps(_mm256_load_ps(T1[b * NO + a]), _mm256_load_ps(foo[b * NO + i]), t1v);
                    }
                    for (int j = 0; j < NO; ++j) {
                        if (it > 0) t1v = _mm256_fmadd_ps(_mm256_load_ps(fov[j * NO + b]), _mm256_load_ps(theta_t2[idx4(j, i, b, a)]), t1v);
                        for (int k = 0; k < NO; ++k) {
                            t1v = _mm256_fnmadd_ps(_mm256_load_ps(g_ovoo[idx4(j, b, k, i)]), _mm256_load_ps(theta_t2[idx4(j, k, b, a)]), t1v);
                        }
                    }
                }
                __m256 denom = _mm256_sub_ps(_mm256_load_ps(eo32[i]), _mm256_load_ps(ev32[a]));
                _mm256_store_ps(T1_new[ia], _mm256_div_ps(_mm256_add_ps(_mm256_load_ps(T1_new[ia]), t1v), denom));
            }
        }
        for (int i = 0; i < NO; ++i) {
            for (int j = 0; j < NO; ++j) {
                for (int a = 0; a < NO; ++a) {
                    for (int b = 0; b < NO; ++b) {
                        int p1 = idx4(i, j, a, b), p2 = idx4(j, i, b, a), p_iajb = idx4(i, a, j, b);
                        __m256 t2v = _mm256_mul_ps(v_half, _mm256_load_ps(g_ovov[p_iajb]));
                        __m256 s_sym = _mm256_setzero_ps();
                        __m256 s_half = _mm256_setzero_ps();
                        for (int c = 0; c < NO; ++c) {
                            if (it > 0) {
                                __m256 t1cb = _mm256_load_ps(T1[c * NO + b]);
                                t2v = _mm256_fmadd_ps(_mm256_load_ps(g_ovvv[idx4(i, a, b, c)]), _mm256_load_ps(T1[j * NO + c]), t2v);
                                t2v = _mm256_fnmadd_ps(_mm256_load_ps(g_ovoo[idx4(i, a, j, c)]), t1cb, t2v);
                                t2v = _mm256_fnmadd_ps(t1cb, _mm256_load_ps(tmp_t1[idx4(i, a, c, j)]), t2v);
                                t2v = _mm256_fnmadd_ps(_mm256_load_ps(T1[c * NO + a]), _mm256_load_ps(tau_v[idx4(i, j, b, c)]), t2v);
                            }
                            t2v = _mm256_fmadd_ps(_mm256_load_ps(T2[idx4(i, j, a, c)]), _mm256_load_ps(ft_ab[b * NO + c]), t2v);
                            t2v = _mm256_fnmadd_ps(_mm256_load_ps(ft_ij[c * NO + i]), _mm256_load_ps(T2[idx4(c, j, a, b)]), t2v);
                            for (int d = 0; d < NO; ++d) {
                                int q2 = idx4(i, j, c, d), q5 = idx4(d, j, c, b);
                                __m256 wvoov_q5 = _mm256_load_ps(wVooV[q5]);
                                if (p1 <= p2) {
                                    __m256 tau_q2 = _mm256_load_ps(tau[q2]);
                                    s_sym = _mm256_fmadd_ps(_mm256_load_ps(g_vvvv[idx4(a, c, b, d)]), tau_q2, s_sym);
                                    s_sym = _mm256_fmadd_ps(_mm256_load_ps(woooo[q2]), _mm256_load_ps(tau[idx4(c, d, a, b)]), s_sym);
                                }
                                t2v = _mm256_fmadd_ps(_mm256_load_ps(theta_t2[idx4(d, i, c, a)]), _mm256_load_ps(wVOov[q5]), t2v);
                                t2v = _mm256_fmadd_ps(_mm256_load_ps(T2[idx4(j, d, c, a)]), _mm256_load_ps(wVooV[idx4(d, i, c, b)]), t2v);
                                s_half = _mm256_fmadd_ps(_mm256_load_ps(T2[idx4(i, d, c, a)]), wvoov_q5, s_half);
                            }
                        }
                        if (p1 < p2) t2v = _mm256_add_ps(t2v, s_sym);
                        else if (p1 == p2) t2v = _mm256_fmadd_ps(v_half, s_sym, t2v);
                        t2v = _mm256_fmadd_ps(v_half, s_half, t2v);
                        _mm256_store_ps(T2_new[p1], t2v);
                    }
                }
            }
        }

        double res2[8] = {0};
        for (int q = 0; q < N2; ++q) {
            for (int w = 0; w < n_win; ++w) {
                double d = double(T1_new[q][w] - T1[q][w]);
                res2[w] += d * d;
            }
        }
        for (int i = 0; i < NO; ++i) {
            for (int j = i; j < NO; ++j) {
                __m256 eij = _mm256_add_ps(_mm256_load_ps(eo32[i]), _mm256_load_ps(eo32[j]));
                for (int a = 0; a < NO; ++a) {
                    __m256 eija = _mm256_sub_ps(eij, _mm256_load_ps(ev32[a]));
                    int b0 = (i == j) ? a : 0;
                    for (int b = b0; b < NO; ++b) {
                        int p1 = idx4(i, j, a, b), p2 = idx4(j, i, b, a);
                        __m256 den = _mm256_sub_ps(eija, _mm256_load_ps(ev32[b]));
                        __m256 sym = _mm256_div_ps(_mm256_add_ps(_mm256_load_ps(T2_new[p1]), _mm256_load_ps(T2_new[p2])), den);
                        __m256 diff = _mm256_sub_ps(sym, _mm256_load_ps(T2[p1]));
                        _mm256_store_ps(T2_new[p1], sym);
                        if (p1 != p2) _mm256_store_ps(T2_new[p2], sym);
                        alignas(32) float df[8];
                        _mm256_store_ps(df, diff);
                        double wt = (i == j && a == b) ? 1.0 : 2.0;
                        for (int w = 0; w < n_win; ++w) res2[w] += wt * double(df[w]) * double(df[w]);
                    }
                }
            }
        }

        bool all_done = true;
        for (int w = 0; w < n_win; ++w) {
            if (lane_done[w]) continue;
            double rn = std::sqrt(res2[w]);
            if (rn < cc_tol) {
                for (int q = 0; q < N2; ++q) T1[q][w] = T1_new[q][w];
                for (int q = 0; q < N4; ++q) T2[q][w] = T2_new[q][w];
                lane_done[w] = true;
                continue;
            }
            int slot;
            if (n_diis[w] < MAX_DIIS) slot = n_diis[w]++;
            else { slot = head_d[w]; head_d[w] = (head_d[w] + 1) % MAX_DIIS; }
            float *dt = diis_t[w] + slot * VEC_SZ, *dr = diis_r[w] + slot * VEC_SZ;
            for (int q = 0; q < N2; ++q) { dt[q] = T1_new[q][w]; dr[q] = T1_new[q][w] - T1[q][w]; }
            for (int q = 0; q < N4; ++q) { dt[N2 + q] = T2_new[q][w]; dr[N2 + q] = T2_new[q][w] - T2[q][w]; }
            for (int p = 0; p < n_diis[w]; ++p) {
                const float *rp = diis_r[w] + p * VEC_SZ;
                double acc = 0.0;
                for (int q = 0; q < VEC_SZ; ++q) acc += double(dr[q]) * double(rp[q]);
                B_gram[w][slot * MAX_DIIS + p] = B_gram[w][p * MAX_DIIS + slot] = acc;
            }
            bool diis_ok = false;
            if (it >= 1 && n_diis[w] >= 2) {
                int dim = n_diis[w] + 1;
                double A_d[25] = {0}, b_d[5] = {0};
                for (int p = 0; p < n_diis[w]; ++p) {
                    for (int q = 0; q < n_diis[w]; ++q) A_d[p * dim + q] = B_gram[w][p * MAX_DIIS + q];
                    A_d[p * dim + n_diis[w]] = A_d[n_diis[w] * dim + p] = -1.0;
                }
                b_d[n_diis[w]] = -1.0;
                if (small_dgesv(dim, A_d, b_d) == 0) {
                    for (int q = 0; q < N2; ++q) T1[q][w] = 0.0f;
                    for (int q = 0; q < N4; ++q) T2[q][w] = 0.0f;
                    for (int p = 0; p < n_diis[w]; ++p) {
                        float c = float(b_d[p]);
                        const float *tp = diis_t[w] + p * VEC_SZ;
                        for (int q = 0; q < N2; ++q) T1[q][w] += c * tp[q];
                        for (int q = 0; q < N4; ++q) T2[q][w] += c * tp[N2 + q];
                    }
                    diis_ok = true;
                }
            }
            if (!diis_ok) {
                for (int q = 0; q < N2; ++q) T1[q][w] = T1_new[q][w];
                for (int q = 0; q < N4; ++q) T2[q][w] = T2_new[q][w];
            }
            if (diis_ok && rn < 8.0e-3) {
                lane_done[w] = true;
                continue;
            }
            all_done = false;
        }
        if (all_done) break;
    }
    flops += int64_t(n_win) * (int64_t(exec_iters - t1_nonzero_iters) * (24LL * N4 * N2 + 12LL * N4 * NO + 18LL * N4)
                                       + int64_t(t1_nonzero_iters) * (42LL * N4 * N2 + 28LL * N4 * NO + 30LL * N4));

    double e_cc[8] = {0}, e_t[8] = {0};
    for (int i = 0; i < NO; ++i) {
        for (int j = 0; j < NO; ++j) {
            for (int a = 0; a < NO; ++a) {
                for (int b = 0; b < NO; ++b) {
                    int p1 = idx4(i, j, a, b), p2 = idx4(i, j, b, a), p_ov = idx4(i, a, j, b);
                    int ia = i * NO + a, jb = j * NO + b, ib = i * NO + b, ja = j * NO + a;
                    for (int w = 0; w < n_win; ++w) {
                        double tijab = double(T2[p1][w]) + double(T1[ia][w]) * double(T1[jb][w]);
                        double tijba = double(T2[p2][w]) + double(T1[ib][w]) * double(T1[ja][w]);
                        e_cc[w] += (2.0 * tijab - tijba) * double(g_ovov[p_ov][w]);
                    }
                }
            }
        }
    }

    for (int w = n_win; w < 8; ++w) {
        for (int i = 0; i < NO; ++i) {
            eo32[i][w] = 0.0f;
            ev32[i][w] = 1.0f;
        }
    }
    alignas(32) float W[N3][8], V[N3][8];
    const __m256 c4 = _mm256_set1_ps(4.0f), c2 = _mm256_set1_ps(2.0f);
    int n_triples = 0, n_perms = 0;
    for (int i = 0; i < NO; ++i) {
        for (int j = i; j < NO; ++j) {
            for (int k = j; k < NO; ++k) {
                if (i == j && j == k) continue;
                ++n_triples;
                std::memset(W, 0, sizeof(W));
                const int i_arr[6] = {i, i, j, j, k, k};
                const int j_arr[6] = {j, k, i, k, i, j};
                const int k_arr[6] = {k, j, k, i, j, i};
                const int s0_arr[6] = {N2, N2, NO, 1, NO, 1};
                const int s1_arr[6] = {NO, 1, N2, N2, 1, NO};
                const int s2_arr[6] = {1, NO, 1, NO, N2, N2};
                int pm_list[6], np = 0;
                if (i == j) { pm_list[0] = 0; pm_list[1] = 1; pm_list[2] = 4; np = 3; }
                else if (j == k) { pm_list[0] = 0; pm_list[1] = 2; pm_list[2] = 3; np = 3; }
                else { for (int q = 0; q < 6; ++q) pm_list[q] = q; np = 6; }
                n_perms += np;
                for (int pi = 0; pi < np; ++pi) {
                    int pm = pm_list[pi];
                    int i1 = i_arr[pm], j1 = j_arr[pm], k1 = k_arr[pm];
                    int s0 = s0_arr[pm], s1 = s1_arr[pm], s2 = s2_arr[pm];
                    for (int a = 0; a < NO; ++a) {
                        for (int b = 0; b < NO; ++b) {
                            for (int c = 0; c < NO; ++c) {
                                int wp = a * s0 + b * s1 + c * s2;
                                __m256 wacc = _mm256_load_ps(W[wp]);
                                #pragma GCC unroll 3
                                for (int d = 0; d < NO; ++d) {
                                    wacc = _mm256_fmadd_ps(_mm256_load_ps(T2[idx4(i1, j1, a, d)]), _mm256_load_ps(g_ovvv[idx4(k1, c, b, d)]), wacc);
                                    wacc = _mm256_fnmadd_ps(_mm256_load_ps(T2[idx4(i1, d, a, b)]), _mm256_load_ps(g_ovoo[idx4(k1, c, j1, d)]), wacc);
                                }
                                _mm256_store_ps(W[wp], wacc);
                            }
                        }
                    }
                }
                if (i == j) {
                    for (int a = 0; a < NO; ++a)
                        for (int b = 0; b < NO; ++b)
                            for (int c = 0; c < NO; ++c)
                                _mm256_store_ps(V[a * N2 + b * NO + c], _mm256_add_ps(_mm256_load_ps(W[a * N2 + b * NO + c]), _mm256_load_ps(W[b * N2 + a * NO + c])));
                    std::memcpy(W, V, sizeof(W));
                } else if (j == k) {
                    for (int a = 0; a < NO; ++a)
                        for (int b = 0; b < NO; ++b)
                            for (int c = 0; c < NO; ++c)
                                _mm256_store_ps(V[a * N2 + b * NO + c], _mm256_add_ps(_mm256_load_ps(W[a * N2 + b * NO + c]), _mm256_load_ps(W[a * N2 + c * NO + b])));
                    std::memcpy(W, V, sizeof(W));
                }
                for (int a = 0; a < NO; ++a) {
                    __m256 t1ia = _mm256_load_ps(T1[i * NO + a]);
                    for (int b = 0; b < NO; ++b) {
                        __m256 t1jb = _mm256_load_ps(T1[j * NO + b]);
                        for (int c = 0; c < NO; ++c) {
                            int abc = a * N2 + b * NO + c;
                            __m256 vv = _mm256_load_ps(W[abc]);
                            vv = _mm256_fmadd_ps(t1ia, _mm256_load_ps(g_ovov[idx4(j, b, k, c)]), vv);
                            vv = _mm256_fmadd_ps(t1jb, _mm256_load_ps(g_ovov[idx4(i, a, k, c)]), vv);
                            vv = _mm256_fmadd_ps(_mm256_load_ps(T1[k * NO + c]), _mm256_load_ps(g_ovov[idx4(i, a, j, b)]), vv);
                            _mm256_store_ps(V[abc], vv);
                        }
                    }
                }
                __m256 et_v = _mm256_setzero_ps();
                __m256 eijk = _mm256_add_ps(_mm256_add_ps(_mm256_load_ps(eo32[i]), _mm256_load_ps(eo32[j])), _mm256_load_ps(eo32[k]));
                for (int a = 0; a < NO; ++a) {
                    __m256 eijka = _mm256_sub_ps(eijk, _mm256_load_ps(ev32[a]));
                    for (int b = 0; b < NO; ++b) {
                        __m256 eijkab = _mm256_sub_ps(eijka, _mm256_load_ps(ev32[b]));
                        for (int c = 0; c < NO; ++c) {
                            int p_abc = a * N2 + b * NO + c;
                            int p_bca = b * N2 + c * NO + a, p_cab = c * N2 + a * NO + b;
                            int p_acb = a * N2 + c * NO + b, p_bac = b * N2 + a * NO + c, p_cba = c * N2 + b * NO + a;
                            __m256 s1 = _mm256_add_ps(_mm256_load_ps(W[p_bca]), _mm256_load_ps(W[p_cab]));
                            __m256 s2 = _mm256_add_ps(_mm256_add_ps(_mm256_load_ps(W[p_acb]), _mm256_load_ps(W[p_bac])), _mm256_load_ps(W[p_cba]));
                            __m256 z = _mm256_fnmadd_ps(c2, s2, _mm256_fmadd_ps(c4, _mm256_load_ps(W[p_abc]), s1));
                            __m256 d3 = _mm256_sub_ps(eijkab, _mm256_load_ps(ev32[c]));
                            et_v = _mm256_fmadd_ps(_mm256_mul_ps(z, _mm256_load_ps(V[p_abc])), fast_rcp_ps(d3), et_v);
                        }
                    }
                }
                alignas(32) float et_buf[8];
                _mm256_store_ps(et_buf, et_v);
                double wt = (i == j || j == k) ? 1.0 : 2.0;
                for (int w = 0; w < n_win; ++w) e_t[w] += wt * double(et_buf[w]);
            }
        }
    }
    flops += int64_t(n_win) * (10LL * N4 + int64_t(n_perms) * 4LL * N4 + int64_t(n_triples) * 18LL * N3);
    for (int w = 0; w < n_win; ++w) eccsdt_out[w] = e_cc[w] + e_t[w];
    if (iters_out) *iters_out += exec_iters;
}

template <int KW>
IFCI_NOINLINE inline double solve_window_mp2_simd8(
    int n_win,
    const double *const *F_oo_p,
    const double *const *F_vv_p,
    const float *const *g_ovov_p,
    int64_t &flops
) noexcept {
    constexpr int KW2 = KW * KW;
    constexpr int KW4 = KW2 * KW2;
    alignas(32) float Uo_8[KW2 * 8], Uv_8[KW2 * 8];
    alignas(32) float g_loc_8[KW4 * 8], g_can_8[KW4 * 8], buf_a_8[KW4 * 8];
    alignas(32) float eo32[KW][8], ev32[KW][8];
    std::memset(Uo_8, 0, sizeof(Uo_8));
    std::memset(Uv_8, 0, sizeof(Uv_8));

    for (int w = 0; w < n_win; ++w) {
        double Foo_w[KW2], Fvv_w[KW2], Uo[KW2], Uv[KW2], eo_w[KW], ev_w[KW];
        std::memcpy(Foo_w, F_oo_p[w], KW2 * sizeof(double));
        std::memcpy(Fvv_w, F_vv_p[w], KW2 * sizeof(double));
        jacobi_eigh_small(KW, Foo_w, eo_w, Uo, flops);
        jacobi_eigh_small(KW, Fvv_w, ev_w, Uv, flops);
        for (int i = 0; i < KW; ++i) {
            eo32[i][w] = float(eo_w[i]);
            ev32[i][w] = float(ev_w[i]);
        }
        for (int q = 0; q < KW2; ++q) {
            Uo_8[q * 8 + w] = float(Uo[q]);
            Uv_8[q * 8 + w] = float(Uv[q]);
        }
        const float *gin = g_ovov_p[w];
        for (int q = 0; q < KW4; ++q) g_loc_8[q * 8 + w] = gin[q];
    }
    for (int w = n_win; w < 8; ++w) {
        for (int i = 0; i < KW; ++i) { eo32[i][w] = -1.0f; ev32[i][w] = 1.0f; }
        for (int q = 0; q < KW4; ++q) g_loc_8[q * 8 + w] = 0.0f;
    }

    transform_4idx_simd8<KW>(Uo_8, Uv_8, Uo_8, Uv_8, g_loc_8, g_can_8, buf_a_8, g_can_8, n_win, flops);

    __m256 e_acc = _mm256_setzero_ps();
    const __m256 vtwo = _mm256_set1_ps(2.0f);
    for (int i = 0; i < KW; ++i) {
        const __m256 ei = _mm256_load_ps(eo32[i]);
        for (int j = i; j < KW; ++j) {
            const __m256 vwt = _mm256_set1_ps(i == j ? 1.0f : 2.0f);
            const __m256 veij = _mm256_add_ps(ei, _mm256_load_ps(eo32[j]));
            for (int a = 0; a < KW; ++a) {
                const __m256 veja = _mm256_sub_ps(veij, _mm256_load_ps(ev32[a]));
                for (int b = 0; b < KW; ++b) {
                    const __m256 den = _mm256_sub_ps(veja, _mm256_load_ps(ev32[b]));
                    const __m256 g1 = _mm256_load_ps(g_can_8 + ((i * KW + a) * KW2 + (j * KW + b)) * 8);
                    const __m256 g2 = _mm256_load_ps(g_can_8 + ((i * KW + b) * KW2 + (j * KW + a)) * 8);
                    e_acc = _mm256_fmadd_ps(_mm256_mul_ps(vwt, _mm256_mul_ps(g1, fast_rcp_ps(den))), _mm256_fmsub_ps(vtwo, g1, g2), e_acc);
                }
            }
        }
    }
    flops += int64_t(n_win) * 6LL * (KW * (KW + 1) / 2) * KW2;
    alignas(32) float res[8];
    _mm256_store_ps(res, e_acc);
    double sum = 0.0;
    for (int w = 0; w < n_win; ++w) sum += double(res[w]);
    return sum;
}

// --- Full C++20 Single-Entrypoint Uniform Solver (Zero size branching, Zero warmup) ---

IFCI_NOINLINE inline double ifci_solve_core(
    const BlasLapackAPI &api,
    int n, int ne,
    const double *S_in, const double *H_in, const double *V_in,
    int64_t &flops_out, double *stage_ms_out = nullptr
) noexcept {
    auto clk_now = [&]() { return stage_ms_out ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}; };
    auto t0 = clk_now();

    int64_t flops = 0;
    const int occ = ne / 2;
    const int vir = n - occ;
    const int m = std::min(occ, vir);
    const int nn = n * n;
    const int max_pairs = n * (n + 1) / 2;

    ScratchArena arena;

    // === Stage 1: Schwarz screening + spatial pair ordering ===
    int *ii = arena.alloc<int>(max_pairs);
    int *jj = arena.alloc<int>(max_pairs);
    int k_sig = 0;
    {
        ArenaScope sc1(arena);
        double *d_all = arena.alloc<double>(max_pairs);
        double max_d0 = 0.0, max_d1 = 0.0, max_d2 = 0.0, max_d3 = 0.0;
        int idx = 0;
        const size_t n2 = size_t(n) * n, n3 = n2 * n, step = n2 + 1;
        for (int i = 0; i < n; ++i) {
            const double *__restrict__ base = V_in + size_t(i) * n3 + size_t(i) * n;
            int j = 0;
            for (; j + 8 <= i + 1; j += 8) {
                const double *p0 = base + size_t(j) * step;
                double v0 = p0[0 * step], v1 = p0[1 * step], v2 = p0[2 * step], v3 = p0[3 * step];
                double v4 = p0[4 * step], v5 = p0[5 * step], v6 = p0[6 * step], v7 = p0[7 * step];
                d_all[idx + 0] = v0; d_all[idx + 1] = v1; d_all[idx + 2] = v2; d_all[idx + 3] = v3;
                d_all[idx + 4] = v4; d_all[idx + 5] = v5; d_all[idx + 6] = v6; d_all[idx + 7] = v7;
                idx += 8;
                max_d0 = std::max(max_d0, std::max(v0, v4));
                max_d1 = std::max(max_d1, std::max(v1, v5));
                max_d2 = std::max(max_d2, std::max(v2, v6));
                max_d3 = std::max(max_d3, std::max(v3, v7));
            }
            for (; j <= i; ++j) {
                double val = base[size_t(j) * step];
                d_all[idx++] = val;
                if (val > max_d0) max_d0 = val;
            }
        }
        double max_d = std::max({max_d0, max_d1, max_d2, max_d3});
        flops += max_pairs;

        const double pair_thresh = 1e-12;
        int *cnt_s = arena.alloc_zero<int>(2 * n + 1);
        idx = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                if (d_all[idx++] * max_d > pair_thresh) {
                    ++k_sig;
                    cnt_s[i + j + 1]++;
                }
            }
        }
        flops += max_pairs;
        for (int s = 1; s <= 2 * n; ++s) cnt_s[s] += cnt_s[s - 1];
        idx = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                if (d_all[idx++] * max_d > pair_thresh) {
                    int dst = cnt_s[i + j]++;
                    ii[dst] = i;
                    jj[dst] = j;
                }
            }
        }
    }

    int *sum_lo = arena.alloc<int>(2 * n);
    int *sum_hi = arena.alloc<int>(2 * n);
    {
        int cur = 0;
        for (int s = 0; s < 2 * n; ++s) {
            while (cur < k_sig && (ii[cur] + jj[cur]) < s) ++cur;
            sum_lo[s] = cur;
        }
        cur = 0;
        for (int s = 0; s < 2 * n; ++s) {
            while (cur < k_sig && (ii[cur] + jj[cur]) <= s) ++cur;
            sum_hi[s] = cur;
        }
    }

    const bool sparse_mode = (k_sig <= 10 * n);
    double *v_sig64 = nullptr;
    float *v_sig32 = nullptr;
    double *chol = nullptr;
    int rank = 0;

    int *u_off = arena.alloc<int>(n + 1);
    int *u_cnt = arena.alloc_zero<int>(n);
    int *dir_v = arena.alloc<int>(2 * k_sig);
    int *dir_k = arena.alloc<int>(2 * k_sig);
    int *nbr_lo = arena.alloc<int>(n);
    int *nbr_hi = arena.alloc<int>(n);

    for (int a = 0; a < k_sig; ++a) {
        u_cnt[ii[a]]++;
        if (ii[a] != jj[a]) u_cnt[jj[a]]++;
    }
    u_off[0] = 0;
    for (int u = 0; u < n; ++u) { u_off[u + 1] = u_off[u] + u_cnt[u]; u_cnt[u] = 0; }
    for (int a = 0; a < k_sig; ++a) {
        int u = ii[a], v = jj[a];
        int p = u_off[u] + u_cnt[u]++; dir_v[p] = v; dir_k[p] = a;
        if (u != v) { p = u_off[v] + u_cnt[v]++; dir_v[p] = u; dir_k[p] = a; }
    }
    for (int u = 0; u < n; ++u) {
        int p0 = u_off[u], p1 = u_off[u + 1];
        for (int p = p0 + 1; p < p1; ++p) {
            int kv = dir_v[p], kk = dir_k[p];
            int q = p - 1;
            while (q >= p0 && dir_v[q] > kv) {
                dir_v[q + 1] = dir_v[q]; dir_k[q + 1] = dir_k[q]; --q;
            }
            dir_v[q + 1] = kv; dir_k[q + 1] = kk;
        }
        int lo_v = n, hi_v = -1;
        for (int p = p0; p < p1; ++p) {
            lo_v = std::min(lo_v, dir_v[p]); hi_v = std::max(hi_v, dir_v[p]);
        }
        nbr_lo[u] = lo_v; nbr_hi[u] = hi_v;
    }
    (void)u_off[n];
    int *atom_k_lo = arena.alloc<int>(n);
    int *atom_k_hi = arena.alloc<int>(n);
    for (int u = 0; u < n; ++u) { atom_k_lo[u] = k_sig; atom_k_hi[u] = 0; }
    for (int a = 0; a < k_sig; ++a) {
        int u = ii[a], v = jj[a];
        if (a < atom_k_lo[u]) atom_k_lo[u] = a;
        if (a + 1 > atom_k_hi[u]) atom_k_hi[u] = a + 1;
        if (a < atom_k_lo[v]) atom_k_lo[v] = a;
        if (a + 1 > atom_k_hi[v]) atom_k_hi[v] = a + 1;
    }

    if (sparse_mode) [[likely]] {
        size_t n2 = size_t(n) * n, n3 = n2 * n;
        size_t kk = size_t(k_sig) * k_sig;
        v_sig32 = arena.alloc<float>(kk);
        ArenaScope sc_off1(arena);
        int *off_ij = arena.alloc<int>(k_sig);
        for (int b = 0; b < k_sig; ++b) off_ij[b] = ii[b] * n + jj[b];
        for (int a = 0; a < k_sig; ++a) {
            const double *__restrict__ v_slice = V_in + size_t(ii[a]) * n3 + size_t(jj[a]) * n2;
            float *__restrict__ row32 = v_sig32 + size_t(a) * k_sig;
            int b = a;
            for (; b + 8 <= k_sig; b += 8) {
                double d0 = v_slice[off_ij[b + 0]], d1 = v_slice[off_ij[b + 1]];
                double d2 = v_slice[off_ij[b + 2]], d3 = v_slice[off_ij[b + 3]];
                double d4 = v_slice[off_ij[b + 4]], d5 = v_slice[off_ij[b + 5]];
                double d6 = v_slice[off_ij[b + 6]], d7 = v_slice[off_ij[b + 7]];
                row32[b + 0] = float(d0); row32[b + 1] = float(d1);
                row32[b + 2] = float(d2); row32[b + 3] = float(d3);
                row32[b + 4] = float(d4); row32[b + 5] = float(d5);
                row32[b + 6] = float(d6); row32[b + 7] = float(d7);
            }
            for (; b < k_sig; ++b) row32[b] = float(v_slice[off_ij[b]]);
        }
        constexpr int BS = 16;
        for (int r0 = 0; r0 < k_sig; r0 += BS) {
            int r1 = std::min(k_sig, r0 + BS);
            for (int c0 = r0; c0 < k_sig; c0 += BS) {
                int c1 = std::min(k_sig, c0 + BS);
                if (c0 == r0) {
                    for (int r = r0; r < r1; ++r)
                        for (int c = r0; c < r; ++c)
                            v_sig32[size_t(r) * k_sig + c] = v_sig32[size_t(c) * k_sig + r];
                } else {
                    for (int r = r0; r < r1; ++r)
                        for (int c = c0; c < c1; ++c)
                            v_sig32[size_t(c) * k_sig + r] = v_sig32[size_t(r) * k_sig + c];
                }
            }
        }
    } else {
        size_t n2 = size_t(n) * n, n3 = n2 * n;
        int limit = std::min(k_sig, 4 * n);
        double *diag = arena.alloc<double>(k_sig);
        for (int a = 0; a < k_sig; ++a) diag[a] = V_in[ii[a] * n3 + jj[a] * n2 + ii[a] * n + jj[a]];
        chol = arena.alloc<double>(size_t(limit) * k_sig);
        double *col = arena.alloc<double>(k_sig);
        for (int r = 0; r < limit; ++r) {
            int piv = 0; double best = diag[0];
            for (int j = 1; j < k_sig; ++j) if (diag[j] > best) { best = diag[j]; piv = j; }
            if (best <= 1e-12) break;
            double inv_s = 1.0 / std::sqrt(best);
            int ip = ii[piv], jp = jj[piv];
            for (int j = 0; j < k_sig; ++j) col[j] = V_in[ii[j] * n3 + jj[j] * n2 + ip * n + jp];
            for (int q = 0; q < r; ++q) {
                const double *cr = chol + size_t(q) * k_sig;
                const double s = cr[piv];
                __m256d vs = _mm256_set1_pd(s);
                int j = 0;
                for (; j + 4 <= k_sig; j += 4)
                    _mm256_storeu_pd(col + j, _mm256_fnmadd_pd(vs, _mm256_loadu_pd(cr + j), _mm256_loadu_pd(col + j)));
                for (; j < k_sig; ++j) col[j] -= s * cr[j];
            }
            if (r > 0) flops += 2LL * r * k_sig;
            for (int j = 0; j < k_sig; ++j) {
                double dv = col[j] * inv_s; chol[size_t(r) * k_sig + j] = dv; diag[j] -= dv * dv;
            }
            flops += 3LL * k_sig;
            diag[piv] = 0.0; ++rank;
        }
    }

    // === Stage 2: Uniform SP2 Initial Guess + Residual-Guided fp32->fp64 DIIS/Sylvester RHF ===
    auto t1 = clk_now();
    if (stage_ms_out) stage_ms_out[0] = std::chrono::duration<double, std::milli>(t1 - t0).count();

    double *F_oo_m = arena.alloc<double>(size_t(m) * m);
    double *F_vv_m = arena.alloc<double>(size_t(m) * m);
    float *Co_mt32 = arena.alloc<float>(size_t(m) * n);
    float *Cv_mt32 = arena.alloc<float>(size_t(m) * n);
    ScratchArena::Mark mark_s23 = arena.mark();

    float *C_ao_occ32 = arena.alloc<float>(size_t(n) * occ);
    float *Cv32_out = arena.alloc<float>(size_t(n) * vir);
    float *Foo32_out = arena.alloc<float>(size_t(occ) * occ);
    float *Fvv32_out = arena.alloc<float>(size_t(vir) * vir);
    ScratchArena::Mark mark_s2_dead = arena.mark();
    float *X32 = arena.alloc<float>(nn);
    float *F32_out = arena.alloc<float>(nn);
    float *Co32_out = arena.alloc<float>(size_t(n) * occ);
    float *T1_32 = nullptr;
    bool has_Foo_out = false;

    double *X = nullptr, *T1 = nullptr, *F_orth = nullptr, *F = nullptr;
    double *D = nullptr, *J_mat = nullptr, *K_mat = nullptr;
    double *Co = nullptr, *Cv = nullptr, *C_ao_occ = nullptr, *eps = nullptr;
    double *Co_tmp = nullptr, *Cv_tmp = nullptr, *S_oo = nullptr, *S_vv = nullptr;
    double *work_n = nullptr;
    int *iwork_n = nullptr;
    int lwork_n = 1 + 6 * n + 2 * nn, liwork_n = 3 + 5 * n;
    auto ensure_work_n = [&]() {
        if (!work_n) {
            work_n = arena.alloc<double>(lwork_n);
            iwork_n = arena.alloc<int>(liwork_n);
        }
    };
    bool has_fp64_bufs = false;
    auto ensure_fp64_bufs = [&]() {
        if (has_fp64_bufs) return;
        X = arena.alloc<double>(nn);
        T1 = arena.alloc<double>(nn);
        F_orth = arena.alloc<double>(nn);
        F = arena.alloc<double>(nn);
        D = arena.alloc<double>(nn);
        J_mat = arena.alloc<double>(nn);
        K_mat = arena.alloc<double>(nn);
        Co = arena.alloc<double>(size_t(n) * occ);
        Cv = arena.alloc<double>(size_t(n) * vir);
        C_ao_occ = arena.alloc<double>(size_t(n) * occ);
        eps = arena.alloc<double>(n);
        Co_tmp = arena.alloc<double>(size_t(n) * occ);
        Cv_tmp = arena.alloc<double>(size_t(n) * vir);
        S_oo = arena.alloc<double>(size_t(occ) * occ);
        S_vv = arena.alloc<double>(size_t(vir) * vir);
        has_fp64_bufs = true;
    };

    bool use_tri_X = false, has_X64 = false, s2_freed = false;
    int *x32_hi = arena.alloc<int>(n);
    int *x32_col_lo = arena.alloc<int>(n);
    auto build_x32_bands = [&]() {
        for (int k = 0; k < n; ++k) {
            int hi = n - 1;
            while (hi > k && std::fabs(X32[size_t(k) * n + hi]) <= 1e-7f) --hi;
            x32_hi[k] = hi;
        }
        for (int i = 0; i < n; ++i) {
            int lo = 0;
            while (lo < i && std::fabs(X32[size_t(lo) * n + i]) <= 1e-7f) ++lo;
            x32_col_lo[i] = lo;
        }
    };
    {
        for (int i = 0; i < nn; ++i) X32[i] = float(S_in[i]);
        int info = spotrf_upper_row(n, X32);
        flops += int64_t(n) * n * n / 3;
        if (info == 0) {
            float min_d = X32[0];
            for (int i = 1; i < n; ++i) min_d = std::min(min_d, X32[i * n + i]);
            if (min_d > 1e-4f) {
                info = strtri_upper_row(n, X32, arena);
                flops += int64_t(n) * n * n / 3;
                if (info == 0) {
                    for (int i = 1; i < n; ++i) for (int j = 0; j < i; ++j) X32[i * n + j] = 0.0f;
                    build_x32_bands();
                    use_tri_X = true;
                }
            }
        }
    }

    auto ensure_X64 = [&]() IFCI_COLD {
        ensure_fp64_bufs();
        if (has_X64) return;
        bool tri_ok = false;
        std::memcpy(X, S_in, size_t(nn) * sizeof(double));
        int info = dpotrf_upper_row(n, X);
        flops += int64_t(n) * n * n / 3;
        if (info == 0) {
            double min_d = X[0];
            for (int i = 1; i < n; ++i) min_d = std::min(min_d, X[i * n + i]);
            if (min_d > 1e-6) {
                info = dtrtri_upper_row(n, X, arena);
                flops += int64_t(n) * n * n / 3;
                if (info == 0) {
                    for (int i = 1; i < n; ++i) for (int j = 0; j < i; ++j) X[i * n + j] = 0.0;
                    tri_ok = true;
                }
            }
        }
        if (!tri_ok) {
            ensure_work_n();
            std::memcpy(T1, S_in, size_t(nn) * sizeof(double));
            dsyevd_row(api, n, T1, eps, work_n, lwork_n, iwork_n, liwork_n, flops);
            for (int j = 0; j < n; ++j) {
                double inv_sq = 1.0 / std::sqrt(std::max(eps[j], 1e-12));
                for (int i = 0; i < n; ++i) X[i * n + j] = T1[j * n + i] * inv_sq;
            }
        }
        use_tri_X = tri_ok;
        has_X64 = true;
        if (!s2_freed) {
            for (int i = 0; i < nn; ++i) X32[i] = float(X[i]);
            if (use_tri_X) build_x32_bands();
        }
    };
    if (!use_tri_X) ensure_X64();

    auto transform_to_orth = [&](const double *A, double *A_orth) {
        if (use_tri_X) {
            std::memcpy(A_orth, A, size_t(nn) * sizeof(double));
            dtrmm_XT_A_X(api, n, X, A_orth, flops);
        } else {
            dgemm_tn(api, n, n, n, 1.0, X, A, 0.0, T1, flops);
            dgemm_nn(api, n, n, n, 1.0, T1, X, 0.0, A_orth, flops);
        }
    };
    auto transform_C_to_ao = [&](int ncols, const double *C_orth, double *C_ao) {
        if (use_tri_X) {
            std::memcpy(C_ao, C_orth, size_t(n) * ncols * sizeof(double));
            dtrmm_X_left(api, n, ncols, X, C_ao, flops);
        } else {
            dgemm_nn(api, n, ncols, n, 1.0, X, C_orth, 0.0, C_ao, flops);
        }
    };
    auto transform_to_orth_f32 = [&](const float *A32, float *A_orth32) {
        if (use_tri_X) {
            if (A_orth32 != A32) std::memcpy(A_orth32, A32, size_t(nn) * sizeof(float));
            strmm_XT_A_X_banded(n, X32, x32_hi, x32_col_lo, A_orth32, flops);
        } else {
            sgemm_tn(api, n, n, n, 1.0f, X32, A32, 0.0f, T1_32, flops);
            sgemm_nn(api, n, n, n, 1.0f, T1_32, X32, 0.0f, A_orth32, flops);
        }
    };
    auto transform_C_to_ao_f32 = [&](int ncols, const float *C_orth32, float *C_ao32) {
        if (use_tri_X) {
            std::memcpy(C_ao32, C_orth32, size_t(n) * ncols * sizeof(float));
            strmm_X_left_banded(n, ncols, X32, x32_hi, C_ao32, flops);
        } else {
            sgemm_nn(api, n, ncols, n, 1.0f, X32, C_orth32, 0.0f, C_ao32, flops);
        }
    };

    double energy = 0.0, prev_e32 = 0.0, prev_res32 = 1e30;
    int scf_cycles = 0, scf_cyc32 = 0, scf_cyc64 = 0, n_fb = 0;
    double ms_jk = 0.0, ms_rest = 0.0, ms_ph1 = 0.0, ms_ph2 = 0.0;
    int gap_fb = 0;
    bool fp32_converged = false;
    bool sp2_ok = false;
    int64_t f_scf0 = flops;

    auto ensure_v_sig64 = [&](double *&buf_out) IFCI_COLD {
        if (!sparse_mode || buf_out != nullptr) return;
        size_t n2 = size_t(n) * n, n3 = n2 * n;
        size_t kk = size_t(k_sig) * k_sig;
        buf_out = arena.alloc<double>(kk);
        ArenaScope sc_off(arena);
        int *off_ij = arena.alloc<int>(k_sig);
        for (int b = 0; b < k_sig; ++b) off_ij[b] = ii[b] * n + jj[b];
        for (int a = 0; a < k_sig; ++a) {
            const double *v_slice = V_in + ii[a] * n3 + jj[a] * n2;
            double *row64 = buf_out + size_t(a) * k_sig;
            for (int b = a; b < k_sig; ++b) row64[b] = v_slice[off_ij[b]];
        }
        constexpr int BS = 16;
        for (int r0 = 0; r0 < k_sig; r0 += BS) {
            int r1 = std::min(k_sig, r0 + BS);
            for (int c0 = r0; c0 < k_sig; c0 += BS) {
                int c1 = std::min(k_sig, c0 + BS);
                if (c0 == r0) {
                    for (int r = r0; r < r1; ++r)
                        for (int c = r0; c < r; ++c)
                            buf_out[size_t(r) * k_sig + c] = buf_out[size_t(c) * k_sig + r];
                } else {
                    for (int r = r0; r < r1; ++r)
                        for (int c = c0; c < c1; ++c)
                            buf_out[size_t(c) * k_sig + r] = buf_out[size_t(r) * k_sig + c];
                }
            }
        }
    };

    bool gap_ok_fp32 = true;
    int nn_up = std::max(1, n * (n - 1) / 2);
    double B_gram[64] = {0}, A_diis[81] = {0}, b_diis[9] = {0};
    const double sqrt_n = std::sqrt(double(n));

    {
    ArenaScope sc_ph1_scope(arena);
    float *Co32_tmp = arena.alloc<float>(size_t(n) * occ);
    float *Cv32_tmp = arena.alloc<float>(size_t(n) * vir);
    T1_32 = arena.alloc<float>(nn);
    float *S_oo32 = arena.alloc<float>(size_t(occ) * occ);
    float *S_vv32 = arena.alloc<float>(size_t(vir) * vir);
    float *H32 = arena.alloc<float>(nn);
    for (int i = 0; i < nn; ++i) H32[i] = float(H_in[i]);
    float *D32 = arena.alloc<float>(nn);
    float *F32 = F32_out;
    float *J32 = F32_out;
    float *K32 = T1_32;
    float *F_orth32 = use_tri_X ? F32_out : arena.alloc<float>(nn);
    float *Co32_s = Co32_out;
    float *Cv32_s = Cv32_out;
    float *Foo32 = Foo32_out;
    float *Fvv32 = Fvv32_out;
    float *Fov32 = arena.alloc<float>(size_t(occ) * vir);
    const size_t n_ov = size_t(vir) * occ;
    float *Theta_vo32 = arena.alloc<float>(n_ov);
    float *AP_vo32 = arena.alloc<float>(n_ov);
    float *R_vo32 = D32;
    float *Z_vo32 = D32 + n_ov;
    float *P_vo32 = D32 + 2 * n_ov;
    float *invD_vo32 = D32 + 3 * n_ov;
    float *T32_no = arena.alloc<float>(size_t(n) * occ);
    float *T32_nv = Cv32_tmp;

    // Uniform SP2 Initial Guess (ALL sizes, fallback to dsyevd_row if SP2 check fails)
    auto t_s_init0 = clk_now();
    {
        ArenaScope sc_sp2(arena);
        transform_to_orth_f32(H32, F_orth32);
        float *M32 = D32;
        float *M2_32 = K32;
        float emin_f = 0.0f, emax_f = 0.0f;
        lanczos_extremes_f32(n, F_orth32, emin_f, emax_f, arena, flops, 4);
        float pad_f = 0.02f * (emax_f - emin_f) + 1e-5f;
        emin_f -= pad_f; emax_f += pad_f;
        float inv_span = 1.0f / (emax_f - emin_f);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                M32[i * n + j] = ((i == j ? emax_f : 0.0f) - F_orth32[i * n + j]) * inv_span;
        for (int it = 0; it < 28; ++it) {
            double tr = 0.0;
            for (int i = 0; i < n; ++i) tr += double(M32[size_t(i) * n + i]);
            if (std::fabs(tr - occ) < 0.42) {
                __m256 vsq0 = _mm256_setzero_ps(), vsq1 = _mm256_setzero_ps();
                int q = 0;
                for (; q + 16 <= nn; q += 16) {
                    __m256 a0 = _mm256_loadu_ps(M32 + q);
                    __m256 a1 = _mm256_loadu_ps(M32 + q + 8);
                    vsq0 = _mm256_fmadd_ps(a0, a0, vsq0);
                    vsq1 = _mm256_fmadd_ps(a1, a1, vsq1);
                }
                double tr2 = double(hsum_ps(_mm256_add_ps(vsq0, vsq1)));
                for (; q < nn; ++q) tr2 += double(M32[q]) * double(M32[q]);
                flops += 2LL * nn;
                if (std::fabs(tr - tr2) < 2.2) break;
            }
            ssyrk_sym_nn(api, n, M32, M2_32, flops);
            if (tr < occ) for (int i = 0; i < nn; ++i) M32[i] = 2.0f * M32[i] - M2_32[i];
            else std::swap(M32, M2_32);
        }
        double tr_p = 0.0;
        for (int i = 0; i < n; ++i) tr_p += double(M32[i * n + i]);
        sp2_ok = false;
        if (std::fabs(tr_p - occ) < 0.45) {
            if (pivoted_chol_projector_f32_out(api, n, occ, M32, Co32_s, arena, flops, true)) {
                for (int i = 0; i < nn; ++i) M32[i] = -M32[i];
                for (int i = 0; i < n; ++i) M32[size_t(i) * n + i] += 1.0f;
                if (pivoted_chol_projector_f32_out(api, n, vir, M32, Cv32_s, arena, flops, false)) {
                    sgemm_tn(api, occ, vir, n, 1.0f, Co32_s, Cv32_s, 0.0f, Fov32, flops);
                    sgemm_nn(api, n, vir, occ, -1.0f, Co32_s, Fov32, 1.0f, Cv32_s, flops);
                    if (orth_cols_chol_f32(api, n, vir, Cv32_s, S_vv32, flops)) sp2_ok = true;
                }
            }
        }

        if (!sp2_ok) {
            float *eps32 = arena.alloc<float>(n);
            int lwl = 1 + 6 * n + 2 * nn, liwl = 3 + 5 * n;
            float *wl = arena.alloc<float>(lwl);
            int *iwl = arena.alloc<int>(liwl);
            std::memcpy(M32, F_orth32, size_t(nn) * sizeof(float));
            ssyevd_row(api, n, M32, eps32, wl, lwl, iwl, liwl, flops);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < occ; ++j) Co32_s[i * occ + j] = M32[j * n + i];
                for (int j = 0; j < vir; ++j) Cv32_s[i * vir + j] = M32[(occ + j) * n + i];
            }
        }
    }
    if (stage_ms_out) stage_ms_out[10] = std::chrono::duration<double, std::milli>(clk_now() - t_s_init0).count();

    float *d_pack32 = arena.alloc<float>(k_sig);
    float *j_pack32 = arena.alloc<float>(k_sig);
    int *d_lo = arena.alloc<int>(n), *d_hi = arena.alloc<int>(n);
    int *v_lo_w = arena.alloc<int>(n), *v_hi_w = arena.alloc<int>(n);
    float *chol32 = sparse_mode ? nullptr : arena.alloc<float>(size_t(std::max(1, rank)) * k_sig);
    if (!sparse_mode) {
        for (size_t q = 0; q < size_t(rank) * k_sig; ++q) chol32[q] = float(chol[q]);
    }
    float *chol_d32 = sparse_mode ? nullptr : arena.alloc<float>(std::max(1, rank));
    float *W_occ_flat32 = sparse_mode ? nullptr : arena.alloc<float>(size_t(n) * rank * occ);
    auto compute_jk_sparse_f32 = [&](const float *D_f, float *J_f, float *K_f, float d_cut) {
        std::memset(J_f, 0, size_t(nn) * sizeof(float));
        std::memset(K_f, 0, size_t(nn) * sizeof(float));
        for (int a = 0; a < k_sig; ++a) {
            int u = ii[a], v = jj[a];
            d_pack32[a] = (u == v ? D_f[u * n + u] : 2.0f * D_f[u * n + v]);
        }
        if (k_sig > 0) {
            sgemv_n(api, k_sig, k_sig, 1.0f, v_sig32, d_pack32, 0.0f, j_pack32, flops);
            for (int a = 0; a < k_sig; ++a) {
                float jv = j_pack32[a]; int u = ii[a], v = jj[a];
                J_f[u * n + v] = jv; J_f[v * n + u] = jv;
            }
        }
        for (int w = 0; w < n; ++w) {
            const float *dw = D_f + w * n;
            int lo_w = 0, hi_w = n - 1;
            while (lo_w < n && std::fabs(dw[lo_w]) <= d_cut) ++lo_w;
            while (hi_w >= lo_w && std::fabs(dw[hi_w]) <= d_cut) --hi_w;
            d_lo[w] = lo_w; d_hi[w] = hi_w;
        }
        for (int w = 0; w < n; ++w) {
            int wlo = d_lo[w], whi = d_hi[w];
            if (wlo > whi) { v_lo_w[w] = n; v_hi_w[w] = -1; continue; }
            int vl = 0;
            while (vl < n && (u_off[vl] == u_off[vl + 1] || nbr_hi[vl] < wlo)) ++vl;
            int vh = n - 1;
            while (vh >= vl && (u_off[vh] == u_off[vh + 1] || nbr_lo[vh] > whi)) --vh;
            v_lo_w[w] = vl; v_hi_w[w] = vh;
        }
        for (int u = 0; u < n; ++u) {
            int p0 = u_off[u], p1 = u_off[u + 1];
            if (p0 == p1) continue;
            float *__restrict__ ku = K_f + size_t(u) * n;
            int v_max_u = u;
            int a = p0;
            for (; a + 4 <= p1; a += 4) {
                int w0 = dir_v[a+0], w1 = dir_v[a+1], w2 = dir_v[a+2], w3 = dir_v[a+3];
                int v0 = std::max(u, std::min(std::min(v_lo_w[w0], v_lo_w[w1]), std::min(v_lo_w[w2], v_lo_w[w3])));
                int v1 = std::max(std::max(v_hi_w[w0], v_hi_w[w1]), std::max(v_hi_w[w2], v_hi_w[w3]));
                if (v0 > v1) continue;
                if (v1 > v_max_u) v_max_u = v1;
                int lo_min = std::min(std::min(d_lo[w0], d_lo[w1]), std::min(d_lo[w2], d_lo[w3]));
                int hi_max = std::max(std::max(d_hi[w0], d_hi[w1]), std::max(d_hi[w2], d_hi[w3]));
                const float *__restrict__ vr0 = v_sig32 + size_t(dir_k[a+0]) * k_sig;
                const float *__restrict__ vr1 = v_sig32 + size_t(dir_k[a+1]) * k_sig;
                const float *__restrict__ vr2 = v_sig32 + size_t(dir_k[a+2]) * k_sig;
                const float *__restrict__ vr3 = v_sig32 + size_t(dir_k[a+3]) * k_sig;
                const float *__restrict__ dr0 = D_f + size_t(w0) * n;
                const float *__restrict__ dr1 = D_f + size_t(w1) * n;
                const float *__restrict__ dr2 = D_f + size_t(w2) * n;
                const float *__restrict__ dr3 = D_f + size_t(w3) * n;
                for (int v = v0; v <= v1; ++v) {
                    int q0 = u_off[v], q1 = u_off[v + 1];
                    if (q0 == q1 || nbr_hi[v] < lo_min || nbr_lo[v] > hi_max) continue;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    for (int b = q0; b < q1; ++b) {
                        int kb = dir_k[b], xb = dir_v[b];
                        s0 += vr0[kb] * dr0[xb];
                        s1 += vr1[kb] * dr1[xb];
                        s2 += vr2[kb] * dr2[xb];
                        s3 += vr3[kb] * dr3[xb];
                    }
                    ku[v] += (s0 + s1) + (s2 + s3);
                    flops += 8LL * (q1 - q0) + 4LL;
                }
            }
            for (; a < p1; ++a) {
                int w = dir_v[a];
                int v0 = std::max(u, v_lo_w[w]), v1 = v_hi_w[w];
                if (v0 > v1) continue;
                if (v1 > v_max_u) v_max_u = v1;
                int w_lo = d_lo[w], w_hi = d_hi[w];
                const float *__restrict__ vrow = v_sig32 + size_t(dir_k[a]) * k_sig;
                const float *__restrict__ drow = D_f + size_t(w) * n;
                for (int v = v0; v <= v1; ++v) {
                    int q0 = u_off[v], q1 = u_off[v + 1];
                    if (q0 == q1 || nbr_hi[v] < w_lo || nbr_lo[v] > w_hi) continue;
                    float s_row = 0.0f;
                    for (int b = q0; b < q1; ++b) s_row += vrow[dir_k[b]] * drow[dir_v[b]];
                    ku[v] += s_row;
                    flops += 2LL * (q1 - q0) + 1LL;
                }
            }
            ku[u] *= 0.5f;
            for (int v = u + 1; v <= v_max_u; ++v) {
                float val = 0.5f * ku[v];
                ku[v] = val;
                K_f[size_t(v) * n + u] = val;
            }
        }
    };

    // Move compute_jk_sparse_f64 outside sc_ph1_scope: uses local arrays inside Phase 2!
    auto t_ph1_0 = clk_now();
    {
        ArenaScope sc_ph1(arena);
        float *F_hist32[4] = {nullptr, nullptr, nullptr, nullptr};
        float *E_hist32[4] = {nullptr, nullptr, nullptr, nullptr};
        int n_diis32 = 0, head32 = 0;
        auto record_diis_err = [&](int slot, const float *Tno_in, const float *Co_in) {
            for (int i = 0; i < n; ++i) {
                const float *src = Co_in + size_t(i) * occ;
                for (int j = 0; j < occ; ++j) Co32_tmp[size_t(j) * n + i] = src[j];
            }
            sgemm_nn(api, n, n, occ, 2.0f, Tno_in, Co32_tmp, 0.0f, T1_32, flops);
            if (!E_hist32[slot]) E_hist32[slot] = arena.alloc<float>(nn_up);
            float *es = E_hist32[slot];
            int idx_e = 0;
            for (int i = 0; i < n; ++i) {
                const float *ri = T1_32 + i * n;
                for (int j = i + 1; j < n; ++j) es[idx_e++] = ri[j] - T1_32[j * n + i];
            }
            for (int i = 0; i < n_diis32; ++i) {
                const float *ei = E_hist32[i];
                __m256 vacc = _mm256_setzero_ps();
                int q = 0;
                for (; q + 8 <= nn_up; q += 8)
                    vacc = _mm256_fmadd_ps(_mm256_loadu_ps(es + q), _mm256_loadu_ps(ei + q), vacc);
                float acc = hsum_ps(vacc);
                for (; q < nn_up; ++q) acc += es[q] * ei[q];
                B_gram[slot * 8 + i] = B_gram[i * 8 + slot] = double(acc);
            }
            flops += 2LL * n_diis32 * nn_up;
        };
        for (int cyc = 0; cyc < 8; ++cyc) {
            transform_C_to_ao_f32(occ, Co32_s, C_ao_occ32);
            for (int i = 0; i < n; ++i) {
                const float *src = C_ao_occ32 + size_t(i) * occ;
                for (int j = 0; j < occ; ++j) Co32_tmp[size_t(j) * n + i] = src[j];
            }
            sgemm_tn_sym(api, n, occ, 2.0f, Co32_tmp, Co32_tmp, D32, flops);
            auto tj1 = clk_now();
            if (sparse_mode) {
                float d_cut_k = (cyc == 0) ? 8.0e-3f : (prev_res32 > 0.1 * sqrt_n ? 4.5e-3f : (prev_res32 > 1e-2 * sqrt_n ? 1.5e-3f : 4.0e-4f));
                compute_jk_sparse_f32(D32, J32, K32, d_cut_k);
            } else {
                for (int a = 0; a < k_sig; ++a) {
                    int u = ii[a], v = jj[a];
                    d_pack32[a] = (u == v ? D32[u * n + u] : 2.0f * D32[u * n + v]);
                }
                std::memset(J32, 0, size_t(nn) * sizeof(float));
                for (int r = 0; r < rank; ++r) {
                    float acc = 0.0f; const float *cr = chol32 + size_t(r) * k_sig;
                    for (int a = 0; a < k_sig; ++a) acc += cr[a] * d_pack32[a];
                    chol_d32[r] = acc;
                }
                for (int a = 0; a < k_sig; ++a) {
                    float acc = 0.0f;
                    for (int r = 0; r < rank; ++r) acc += chol32[size_t(r) * k_sig + a] * chol_d32[r];
                    j_pack32[a] = acc;
                }
                flops += 4LL * rank * k_sig;
                for (int a = 0; a < k_sig; ++a) {
                    float jv = j_pack32[a]; int u = ii[a], v = jj[a];
                    J32[u * n + v] = J32[v * n + u] = jv;
                }
                std::memset(W_occ_flat32, 0, size_t(n) * rank * occ * sizeof(float));
                for (int u = 0; u < n; ++u) {
                    for (int a = u_off[u]; a < u_off[u + 1]; ++a) {
                        int v = dir_v[a], q = dir_k[a];
                        const float *cv = C_ao_occ32 + v * occ;
                        for (int r = 0; r < rank; ++r) {
                            float val = chol32[size_t(r) * k_sig + q];
                            float *dst = W_occ_flat32 + (size_t(u) * rank + r) * occ;
                            for (int i = 0; i < occ; ++i) dst[i] += val * cv[i];
                        }
                        flops += 2LL * rank * occ;
                    }
                }
                ssyrk_aaT(api, n, rank * occ, 1.0f, W_occ_flat32, 0.0f, K32, flops);
            }
            auto tj2 = clk_now();
            if (stage_ms_out) ms_jk += std::chrono::duration<double, std::milli>(tj2 - tj1).count();
            auto tr0 = tj2;

            ++scf_cycles; ++scf_cyc32;
            __m256d ve0 = _mm256_setzero_pd(), ve1 = _mm256_setzero_pd();
            int iq = 0;
            for (; iq + 8 <= nn; iq += 8) {
                __m256 vh = _mm256_loadu_ps(H32 + iq);
                __m256 vf = _mm256_sub_ps(_mm256_add_ps(vh, _mm256_loadu_ps(J32 + iq)), _mm256_loadu_ps(K32 + iq));
                _mm256_storeu_ps(F32 + iq, vf);
                __m256 vd = _mm256_loadu_ps(D32 + iq);
                __m256 vhf = _mm256_add_ps(vh, vf);
                ve0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(vd)), _mm256_cvtps_pd(_mm256_castps256_ps128(vhf)), ve0);
                ve1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(vd, 1)), _mm256_cvtps_pd(_mm256_extractf128_ps(vhf, 1)), ve1);
            }
            double e_acc = hsum_pd(_mm256_add_pd(ve0, ve1));
            for (; iq < nn; ++iq) {
                float fi = H32[iq] + J32[iq] - K32[iq];
                F32[iq] = fi;
                e_acc += double(D32[iq]) * double(H32[iq] + fi);
            }
            energy = 0.5 * e_acc;
            flops += 4LL * nn;

            transform_to_orth_f32(F32, F_orth32);
            sgemm_banded_A_nn_zero(n, occ, n, F_orth32, Co32_s, T32_no, flops, 1e-5f);
            sgemm_tn(api, occ, vir, n, 1.0f, T32_no, Cv32_s, 0.0f, Fov32, flops);
            double fov_sq = 0.0;
            for (int i = 0; i < occ * vir; ++i) fov_sq += double(Fov32[i]) * double(Fov32[i]);
            double res_norm = 2.0 * std::sqrt(2.0 * fov_sq);
            if (cyc >= 1 && res_norm < 7.0e-3 * sqrt_n && std::fabs(energy - prev_e32) < 5.0e-4 * double(n)) {
                fp32_converged = true;
                prev_e32 = energy;
                if (stage_ms_out) ms_rest += std::chrono::duration<double, std::milli>(clk_now() - tr0).count();
                break;
            }
            if (cyc > 0 && res_norm > 4.0 * prev_res32) {
                prev_e32 = energy;
                if (stage_ms_out) ms_rest += std::chrono::duration<double, std::milli>(clk_now() - tr0).count();
                break;
            }

            bool did_diis32 = false;
            if (cyc >= 2) {
                int slot;
                if (n_diis32 < 4) slot = n_diis32++;
                else { slot = head32; head32 = (head32 + 1) & 3; }
                if (!F_hist32[slot]) F_hist32[slot] = arena.alloc<float>(nn);
                std::memcpy(F_hist32[slot], F_orth32, size_t(nn) * sizeof(float));
                record_diis_err(slot, T32_no, Co32_s);
                if (n_diis32 >= 2) {
                    int dim = n_diis32 + 1;
                    std::memset(A_diis, 0, size_t(dim) * dim * sizeof(double));
                    for (int i = 0; i < n_diis32; ++i) {
                        for (int j = 0; j < n_diis32; ++j) A_diis[i * dim + j] = B_gram[i * 8 + j];
                        A_diis[i * dim + n_diis32] = A_diis[n_diis32 * dim + i] = -1.0; b_diis[i] = 0.0;
                    }
                    b_diis[n_diis32] = -1.0;
                    int info = small_dgesv(dim, A_diis, b_diis);
                    if (info == 0) {
                        std::memset(T1_32, 0, size_t(nn) * sizeof(float));
                        for (int i = 0; i < n_diis32; ++i) {
                            float c = float(b_diis[i]); const float *fi = F_hist32[i];
                            for (int q = 0; q < nn; ++q) T1_32[q] += c * fi[q];
                        }
                        flops += 2LL * n_diis32 * nn;
                        did_diis32 = true;
                    }
                }
            }
            const float *F_eff32 = did_diis32 ? T1_32 : F_orth32;
            if (did_diis32) {
                sgemm_banded_A_nn_zero(n, occ, n, T1_32, Co32_s, T32_no, flops, 1e-5f);
                sgemm_tn(api, occ, vir, n, 1.0f, T32_no, Cv32_s, 0.0f, Fov32, flops);
            }
            if (cyc <= 1) {
                sgemm_tn_sym(api, occ, n, 1.0f, Co32_s, T32_no, Foo32, flops);
                sgemm_banded_A_nn_zero(n, vir, n, F_eff32, Cv32_s, T32_nv, flops, 1e-5f);
                sgemm_tn_sym(api, vir, n, 1.0f, Cv32_s, T32_nv, Fvv32, flops);
            }

            double max_eo = double(Foo32[0]), min_ev = double(Fvv32[0]);
            for (int i = 1; i < occ; ++i) max_eo = std::max(max_eo, double(Foo32[i * occ + i]));
            for (int a = 1; a < vir; ++a) min_ev = std::min(min_ev, double(Fvv32[a * vir + a]));
            bool did_sylv32 = false;
            if (min_ev - max_eo > 0.05) {
                {
                    ArenaScope sc_sylv(arena);
                    float *do_diag = arena.alloc<float>(occ);
                    for (int i = 0; i < occ; ++i) do_diag[i] = Foo32[size_t(i) * occ + i];
                    const __m256 vmin = _mm256_set1_ps(0.05f), vtwo = _mm256_set1_ps(2.0f);
                    for (int a = 0; a < vir; ++a) {
                        const float fa = Fvv32[size_t(a) * vir + a];
                        const __m256 vfa = _mm256_set1_ps(fa);
                        float *id_row = invD_vo32 + size_t(a) * occ;
                        float *th_row = Theta_vo32 + size_t(a) * occ;
                        int i = 0;
                        for (; i + 8 <= occ; i += 8) {
                            __m256 vd = _mm256_max_ps(_mm256_sub_ps(vfa, _mm256_loadu_ps(do_diag + i)), vmin);
                            __m256 vr = _mm256_rcp_ps(vd);
                            vr = _mm256_mul_ps(vr, _mm256_fnmadd_ps(vd, vr, vtwo));
                            _mm256_storeu_ps(id_row + i, vr);
                        }
                        for (; i < occ; ++i) id_row[i] = 1.0f / std::max(fa - do_diag[i], 0.05f);
                        for (int ii0 = 0; ii0 < occ; ++ii0) th_row[ii0] = -Fov32[size_t(ii0) * vir + a] * id_row[ii0];
                    }
                }
                sgemm_nn(api, vir, occ, vir, 1.0f, Fvv32, Theta_vo32, 0.0f, AP_vo32, flops);
                sgemm_nn(api, vir, occ, occ, -1.0f, Theta_vo32, Foo32, 1.0f, AP_vo32, flops);
                float rz = 0.0f;
                for (int a = 0; a < vir; ++a) {
                    for (int i = 0; i < occ; ++i) {
                        int q = a * occ + i;
                        float r = -Fov32[i * vir + a] - AP_vo32[q];
                        float z = r * invD_vo32[q];
                        R_vo32[q] = r; Z_vo32[q] = z; P_vo32[q] = z;
                        rz += r * z;
                    }
                }
                int cgit_max = 2;
                for (int cgit = 0; cgit < cgit_max; ++cgit) {
                    if (rz < 1e-11f) break;
                    sgemm_nn(api, vir, occ, vir, 1.0f, Fvv32, P_vo32, 0.0f, AP_vo32, flops);
                    sgemm_nn(api, vir, occ, occ, -1.0f, P_vo32, Foo32, 1.0f, AP_vo32, flops);
                    const int nov_i = int(n_ov);
                    __m256 vpAp = _mm256_setzero_ps();
                    int q = 0;
                    for (; q + 8 <= nov_i; q += 8)
                        vpAp = _mm256_fmadd_ps(_mm256_loadu_ps(P_vo32 + q), _mm256_loadu_ps(AP_vo32 + q), vpAp);
                    float pAp = hsum_ps(vpAp);
                    for (; q < nov_i; ++q) pAp += P_vo32[q] * AP_vo32[q];
                    if (pAp <= 1e-13f) break;
                    float alpha_cg = rz / pAp;
                    __m256 va = _mm256_set1_ps(alpha_cg), vrz = _mm256_setzero_ps();
                    q = 0;
                    for (; q + 8 <= nov_i; q += 8) {
                        __m256 vp = _mm256_loadu_ps(P_vo32 + q);
                        _mm256_storeu_ps(Theta_vo32 + q, _mm256_fmadd_ps(va, vp, _mm256_loadu_ps(Theta_vo32 + q)));
                        __m256 vr = _mm256_fnmadd_ps(va, _mm256_loadu_ps(AP_vo32 + q), _mm256_loadu_ps(R_vo32 + q));
                        _mm256_storeu_ps(R_vo32 + q, vr);
                        __m256 vz = _mm256_mul_ps(vr, _mm256_loadu_ps(invD_vo32 + q));
                        _mm256_storeu_ps(Z_vo32 + q, vz);
                        vrz = _mm256_fmadd_ps(vr, vz, vrz);
                    }
                    float rz_new = hsum_ps(vrz);
                    for (; q < nov_i; ++q) {
                        Theta_vo32[q] += alpha_cg * P_vo32[q];
                        float r = R_vo32[q] - alpha_cg * AP_vo32[q]; R_vo32[q] = r;
                        float z = r * invD_vo32[q]; Z_vo32[q] = z; rz_new += r * z;
                    }
                    float beta_cg = rz_new / rz;
                    __m256 vb = _mm256_set1_ps(beta_cg);
                    q = 0;
                    for (; q + 8 <= nov_i; q += 8)
                        _mm256_storeu_ps(P_vo32 + q, _mm256_fmadd_ps(vb, _mm256_loadu_ps(P_vo32 + q), _mm256_loadu_ps(Z_vo32 + q)));
                    for (; q < nov_i; ++q) P_vo32[q] = Z_vo32[q] + beta_cg * P_vo32[q];
                    rz = rz_new;
                    flops += 8LL * vir * occ;
                }
                const int nov_i = int(n_ov);
                const __m256 vsign = _mm256_set1_ps(-0.0f);
                __m256 vmax = _mm256_setzero_ps();
                int qm = 0;
                for (; qm + 8 <= nov_i; qm += 8)
                    vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(vsign, _mm256_loadu_ps(Theta_vo32 + qm)));
                alignas(32) float mb[8]; _mm256_store_ps(mb, vmax);
                float max_thf = std::max({std::max(mb[0], mb[1]), std::max(mb[2], mb[3]), std::max(mb[4], mb[5]), std::max(mb[6], mb[7])});
                for (; qm < nov_i; ++qm) max_thf = std::max(max_thf, std::fabs(Theta_vo32[qm]));
                if (max_thf > 1.5f) {
                    float sc = 1.5f / max_thf;
                    for (int q = 0; q < vir * occ; ++q) Theta_vo32[q] *= sc;
                }
                std::memcpy(Co32_tmp, Co32_s, size_t(n) * occ * sizeof(float));
                sgemm_nn(api, n, occ, vir, 1.0f, Cv32_s, Theta_vo32, 1.0f, Co32_tmp, flops);
                sgemm_tn_sym(api, occ, vir, 1.0f, Theta_vo32, Theta_vo32, S_oo32, flops);
                for (int i = 0; i < occ; ++i) S_oo32[i * occ + i] += 1.0f;
                if (orth_cols_from_gram_f32(api, n, occ, Co32_tmp, S_oo32, flops)) {
                    std::memcpy(Cv32_tmp, Cv32_s, size_t(n) * vir * sizeof(float));
                    for (int a = 0; a < vir; ++a) {
                        const float *src = Theta_vo32 + size_t(a) * occ;
                        for (int i = 0; i < occ; ++i) AP_vo32[size_t(i) * vir + a] = src[i];
                    }
                    sgemm_nn(api, n, vir, occ, -1.0f, Co32_s, AP_vo32, 1.0f, Cv32_tmp, flops);
                    sgemm_tn_sym(api, vir, occ, 1.0f, AP_vo32, AP_vo32, S_vv32, flops);
                    for (int i = 0; i < vir; ++i) S_vv32[i * vir + i] += 1.0f;
                    if (orth_cols_from_gram_f32(api, n, vir, Cv32_tmp, S_vv32, flops)) {
                        std::memcpy(Co32_s, Co32_tmp, size_t(n) * occ * sizeof(float));
                        std::memcpy(Cv32_s, Cv32_tmp, size_t(n) * vir * sizeof(float));
                        did_sylv32 = true;
                    }
                }
            }
            if (!did_sylv32) {
                if (stage_ms_out) ms_rest += std::chrono::duration<double, std::milli>(clk_now() - tr0).count();
                prev_e32 = energy;
                break;
            }
            prev_e32 = energy; prev_res32 = res_norm;
            if (stage_ms_out) ms_rest += std::chrono::duration<double, std::milli>(clk_now() - tr0).count();
        }
    }
    if (stage_ms_out) ms_ph1 = std::chrono::duration<double, std::milli>(clk_now() - t_ph1_0).count();

    if (fp32_converged && sparse_mode) {
        // Verify positive HOMO-LUMO gap on converged fp32 Fock BEFORE closing sc_ph1_scope (T32_no = F_orth32 * Co32_out)
        sgemm_tn_sym(api, occ, n, 1.0f, Co32_out, T32_no, Foo32, flops);
        sgemm_banded_A_nn_zero(n, vir, n, F_orth32, Cv32_out, T32_nv, flops, 1e-5f);
        sgemm_tn_sym(api, vir, n, 1.0f, Cv32_out, T32_nv, Fvv32, flops);
        has_Foo_out = true;
        double max_o_ub = -1e300, min_v_lb = 1e300;
        for (int i = 0; i < occ; ++i) {
            double r = 0.0;
            for (int j = 0; j < occ; ++j) if (j != i) r += std::fabs(double(Foo32[i * occ + j]));
            max_o_ub = std::max(max_o_ub, double(Foo32[i * occ + i]) + r);
        }
        for (int a = 0; a < vir; ++a) {
            double r = 0.0;
            for (int b = 0; b < vir; ++b) if (b != a) r += std::fabs(double(Fvv32[a * vir + b]));
            min_v_lb = std::min(min_v_lb, double(Fvv32[a * vir + a]) - r);
        }
        if (min_v_lb - max_o_ub <= 0.0) {
            bool chol_ok = false;
            ArenaScope sc_gap(arena);
            float *Mo = arena.alloc<float>(size_t(occ) * occ);
            float *Mv = arena.alloc<float>(size_t(vir) * vir);
            auto try_mid = [&](float mid) -> bool {
                for (int i = 0; i < occ; ++i)
                    for (int j = 0; j < occ; ++j) Mo[i * occ + j] = (i == j ? mid : 0.0f) - Foo32[i * occ + j];
                int info_o = spotrf_upper_row(occ, Mo);
                flops += int64_t(occ) * occ * occ / 3;
                if (info_o != 0) return false;
                for (int a = 0; a < vir; ++a)
                    for (int b = 0; b < vir; ++b) Mv[a * vir + b] = Fvv32[a * vir + b] - (a == b ? mid : 0.0f);
                int info_v = spotrf_upper_row(vir, Mv);
                flops += int64_t(vir) * vir * vir / 3;
                return (info_v == 0);
            };
            if (try_mid(0.5f * float(max_o_ub + min_v_lb))) chol_ok = true;
            if (!chol_ok) {
                float emin_o = 0.0f, emax_o = 0.0f, emin_v = 0.0f, emax_v = 0.0f;
                lanczos_extremes_f32(occ, Foo32, emin_o, emax_o, arena, flops, 6);
                lanczos_extremes_f32(vir, Fvv32, emin_v, emax_v, arena, flops, 6);
                if (emin_v > emax_o && try_mid(0.5f * (emax_o + emin_v))) chol_ok = true;
            }
            if (!chol_ok) gap_ok_fp32 = false;
        }
    }
    } // end sc_ph1_scope (safely closed BEFORE Phase 2 ensure_X64!)

    auto t_ph2_0 = clk_now();
    if (!gap_ok_fp32) [[unlikely]] {
        auto run_gap_fb = [&]() IFCI_COLD -> bool {
            ensure_fp64_bufs();
            ensure_X64();
            ensure_work_n();
            ArenaScope sc_gap_fb(arena);
            gap_fb = 1;
            for (int q = 0; q < n * occ; ++q) Co[q] = double(Co32_out[q]);
            for (int q = 0; q < n * vir; ++q) Cv[q] = double(Cv32_out[q]);
            if (use_tri_X) {
                for (int q = 0; q < nn; ++q) F_orth[q] = double(F32_out[q]);
            } else {
                for (int q = 0; q < nn; ++q) F[q] = double(F32_out[q]);
                transform_to_orth(F, F_orth);
            }
            double *T_no_g = arena.alloc<double>(size_t(n) * occ), *T_nv_g = arena.alloc<double>(size_t(n) * vir);
            double *Foo_c = arena.alloc<double>(size_t(occ) * occ), *Fvv_c = arena.alloc<double>(size_t(vir) * vir);
            dgemm_nn(api, n, occ, n, 1.0, F_orth, Co, 0.0, T_no_g, flops);
            dgemm_tn(api, occ, occ, n, 1.0, Co, T_no_g, 0.0, Foo_c, flops);
            dgemm_nn(api, n, vir, n, 1.0, F_orth, Cv, 0.0, T_nv_g, flops);
            dgemm_tn(api, vir, vir, n, 1.0, Cv, T_nv_g, 0.0, Fvv_c, flops);
            double *eo_c = arena.alloc<double>(occ), *ev_c = arena.alloc<double>(vir);
            dsyevd_row(api, occ, Foo_c, eo_c, work_n, lwork_n, iwork_n, liwork_n, flops);
            dsyevd_row(api, vir, Fvv_c, ev_c, work_n, lwork_n, iwork_n, liwork_n, flops);
            if (ev_c[0] - eo_c[occ - 1] <= 0.0) return false;
            return true;
        };
        if (!run_gap_fb()) return std::numeric_limits<double>::quiet_NaN();
    }

    // Phase 2: Exact fp64 polishing (skipped ONLY if residual-guided fp32 RHF converged cleanly in sparse mode)
    if (!fp32_converged || !sparse_mode) [[unlikely]] {
    auto run_ph2 = [&]() IFCI_COLD -> bool {
    ensure_X64();
    ArenaScope sc_ph2_all(arena);
    double *d_pack = arena.alloc<double>(k_sig);
    double *j_pack = arena.alloc<double>(k_sig);
    int *d_lo = arena.alloc<int>(n), *d_hi = arena.alloc<int>(n);
    int *u_dlo = arena.alloc<int>(n), *u_dhi = arena.alloc<int>(n);
    double *chol_d = sparse_mode ? nullptr : arena.alloc<double>(std::max(1, rank));
    double *W_occ_flat = sparse_mode ? nullptr : arena.alloc<double>(size_t(n) * rank * occ);
    auto compute_jk_sparse_f64 = [&](const double *D_in, double *J_out, double *K_out) IFCI_COLD {
        std::memset(J_out, 0, size_t(nn) * sizeof(double));
        std::memset(K_out, 0, size_t(nn) * sizeof(double));
        for (int a = 0; a < k_sig; ++a) {
            int u = ii[a], v = jj[a];
            d_pack[a] = (u == v ? D_in[u * n + u] : 2.0 * D_in[u * n + v]);
        }
        if (k_sig > 0) {
            size_t n2 = size_t(n) * n, n3 = n2 * n;
            ArenaScope sc_j(arena);
            int *off_ij = arena.alloc<int>(k_sig);
            for (int b = 0; b < k_sig; ++b) off_ij[b] = ii[b] * n + jj[b];
            std::memset(j_pack, 0, size_t(k_sig) * sizeof(double));
            for (int a = 0; a < k_sig; ++a) {
                double dp_a = d_pack[a];
                const double *__restrict__ v_slice = V_in + size_t(ii[a]) * n3 + size_t(jj[a]) * n2;
                double acc = v_slice[off_ij[a]] * dp_a;
                if (std::fabs(dp_a) > 1e-11) {
                    for (int b = a + 1; b < k_sig; ++b) {
                        double vab = v_slice[off_ij[b]];
                        acc += vab * d_pack[b];
                        j_pack[b] += vab * dp_a;
                    }
                } else {
                    for (int b = a + 1; b < k_sig; ++b) {
                        if (std::fabs(d_pack[b]) > 1e-11) acc += v_slice[off_ij[b]] * d_pack[b];
                    }
                }
                j_pack[a] += acc;
            }
            flops += 2LL * k_sig * k_sig;
            for (int a = 0; a < k_sig; ++a) {
                double jv = j_pack[a]; int u = ii[a], v = jj[a];
                J_out[u * n + v] = jv; J_out[v * n + u] = jv;
            }
        }
        for (int w = 0; w < n; ++w) {
            const double *dw = D_in + w * n;
            int lo_w = 0, hi_w = n - 1;
            while (lo_w < n && std::fabs(dw[lo_w]) <= 1e-8) ++lo_w;
            while (hi_w >= lo_w && std::fabs(dw[hi_w]) <= 1e-8) --hi_w;
            d_lo[w] = lo_w; d_hi[w] = hi_w;
        }
        for (int u = 0; u < n; ++u) {
            int lo_u = n, hi_u = -1;
            for (int p = u_off[u]; p < u_off[u + 1]; ++p) {
                int w = dir_v[p];
                if (d_lo[w] <= d_hi[w]) {
                    lo_u = std::min(lo_u, d_lo[w]);
                    hi_u = std::max(hi_u, d_hi[w]);
                }
            }
            u_dlo[u] = lo_u; u_dhi[u] = hi_u;
        }
        size_t n2 = size_t(n) * n, n3 = n2 * n;
        for (int u = 0; u < n; ++u) {
            int p0 = u_off[u], p1 = u_off[u + 1];
            if (p0 == p1 || u_dlo[u] > u_dhi[u]) continue;
            double *__restrict__ ku = K_out + u * n;
            const double *__restrict__ u_slice = V_in + size_t(u) * n3;
            for (int a = p0; a < p1; ++a) {
                int w = dir_v[a];
                int w_lo = d_lo[w], w_hi = d_hi[w];
                if (w_lo > w_hi) continue;
                const double *__restrict__ uw_slice = u_slice + size_t(w) * n2;
                const double *__restrict__ drow = D_in + w * n;
                for (int v = u; v < n; ++v) {
                    int q0 = u_off[v], q1 = u_off[v + 1];
                    if (q0 == q1 || nbr_hi[v] < w_lo || nbr_lo[v] > w_hi) continue;
                    const double *__restrict__ v_row = uw_slice + size_t(v) * n;
                    double s_row = 0.0;
                    for (int b = q0; b < q1; ++b) {
                        int x = dir_v[b];
                        s_row += v_row[x] * drow[x];
                    }
                    ku[v] += s_row;
                    flops += 2LL * (q1 - q0) + 1LL;
                }
            }
            ku[u] *= 0.5;
            for (int v = u + 1; v < n; ++v) {
                double val = 0.5 * ku[v];
                ku[v] = val;
                K_out[v * n + u] = val;
            }
        }
    };
    double *Foo = arena.alloc<double>(size_t(occ) * occ);
    double *Fvv = arena.alloc<double>(size_t(vir) * vir);
    double *T_no = arena.alloc<double>(size_t(n) * occ);
    double *T_nv = arena.alloc<double>(size_t(n) * vir);

    for (int q = 0; q < n * occ; ++q) Co[q] = double(Co32_out[q]);
    for (int q = 0; q < n * vir; ++q) Cv[q] = double(Cv32_out[q]);
    orth_cols_chol(api, n, occ, Co, S_oo, flops);
    {
        ArenaScope sc_ph2(arena);
        double *Fov = arena.alloc<double>(size_t(occ) * vir);
        dgemm_tn(api, occ, vir, n, 1.0, Co, Cv, 0.0, Fov, flops);
        dgemm_nn(api, n, vir, occ, -1.0, Co, Fov, 1.0, Cv, flops);
        orth_cols_chol(api, n, vir, Cv, S_vv, flops);

        double *Theta_vo = arena.alloc<double>(size_t(vir) * occ);
        double *R_vo = arena.alloc<double>(size_t(vir) * occ);
        double *Z_vo = arena.alloc<double>(size_t(vir) * occ);
        double *P_vo = arena.alloc<double>(size_t(vir) * occ);
        double *AP_vo = arena.alloc<double>(size_t(vir) * occ);
        double *invD_vo = arena.alloc<double>(size_t(vir) * occ);
        double *F_hist = nullptr, *E_hist = nullptr;

        double prev_e = prev_e32, prev_res = 1e30;
        int n_diis = 0, head_d = 0;
        for (int cyc = 0; cyc < 50; ++cyc) {
            transform_C_to_ao(occ, Co, C_ao_occ);
            dsyrk_aaT(api, n, occ, 2.0, C_ao_occ, 0.0, D, flops);
            auto tj1 = clk_now();
            if (sparse_mode) {
                compute_jk_sparse_f64(D, J_mat, K_mat);
            } else {
                for (int a = 0; a < k_sig; ++a) {
                    int u = ii[a], v = jj[a];
                    d_pack[a] = (u == v ? D[u * n + u] : 2.0 * D[u * n + v]);
                }
                std::memset(J_mat, 0, size_t(nn) * sizeof(double));
                for (int r = 0; r < rank; ++r) {
                    double acc = 0.0; const double *cr = chol + size_t(r) * k_sig;
                    for (int a = 0; a < k_sig; ++a) acc += cr[a] * d_pack[a];
                    chol_d[r] = acc;
                }
                for (int a = 0; a < k_sig; ++a) {
                    double acc = 0.0;
                    for (int r = 0; r < rank; ++r) acc += chol[size_t(r) * k_sig + a] * chol_d[r];
                    j_pack[a] = acc;
                }
                flops += 4LL * rank * k_sig;
                for (int a = 0; a < k_sig; ++a) {
                    double jv = j_pack[a]; int u = ii[a], v = jj[a];
                    J_mat[u * n + v] = J_mat[v * n + u] = jv;
                }
                std::memset(W_occ_flat, 0, size_t(n) * rank * occ * sizeof(double));
                for (int u = 0; u < n; ++u) {
                    for (int a = u_off[u]; a < u_off[u + 1]; ++a) {
                        int v = dir_v[a], q = dir_k[a];
                        const double *cv = C_ao_occ + v * occ;
                        for (int r = 0; r < rank; ++r) {
                            double val = chol[size_t(r) * k_sig + q];
                            double *dst = W_occ_flat + (size_t(u) * rank + r) * occ;
                            for (int i = 0; i < occ; ++i) dst[i] += val * cv[i];
                        }
                        flops += 2LL * rank * occ;
                    }
                }
                dsyrk_aaT(api, n, rank * occ, 1.0, W_occ_flat, 0.0, K_mat, flops);
            }
            auto tj2 = clk_now();
            if (stage_ms_out) ms_jk += std::chrono::duration<double, std::milli>(tj2 - tj1).count();
            auto tr0 = tj2;

            ++scf_cycles; ++scf_cyc64;
            for (int i = 0; i < nn; ++i) F[i] = H_in[i] + J_mat[i] - K_mat[i];
            energy = 0.0;
            for (int i = 0; i < nn; ++i) energy += D[i] * (H_in[i] + F[i]);
            energy *= 0.5;
            flops += 4LL * nn;

            transform_to_orth(F, F_orth);
            dgemm_nn(api, n, occ, n, 1.0, F_orth, Co, 0.0, T_no, flops);
            dgemm_tn(api, occ, vir, n, 1.0, T_no, Cv, 0.0, Fov, flops);
            double fov_sq = 0.0;
            for (int i = 0; i < occ * vir; ++i) fov_sq += Fov[i] * Fov[i];
            double res_norm = 2.0 * std::sqrt(2.0 * fov_sq);
            double de = std::fabs(energy - prev_e);
            if ((cyc == 0 && res_norm < 3.0e-4 * sqrt_n) || (cyc > 0 && res_norm < 5.0e-4 * sqrt_n && de < 1e-6 * double(n))) {
                if (stage_ms_out) ms_rest += std::chrono::duration<double, std::milli>(clk_now() - tr0).count();
                break;
            }

            dgemm_nt(api, n, n, occ, 2.0, T_no, Co, 0.0, T1, flops);
            if (!F_hist) {
                F_hist = arena.alloc<double>(size_t(6) * nn);
                E_hist = arena.alloc<double>(size_t(6) * nn_up);
            }
            int slot;
            if (n_diis < 6) slot = n_diis++;
            else { slot = head_d; head_d = (head_d + 1) % 6; }
            std::memcpy(F_hist + size_t(slot) * nn, F_orth, size_t(nn) * sizeof(double));
            double *es = E_hist + size_t(slot) * nn_up;
            int idx_e = 0;
            for (int i = 0; i < n; ++i) {
                const double *ri = T1 + i * n;
                for (int j = i + 1; j < n; ++j) es[idx_e++] = ri[j] - T1[j * n + i];
            }
            for (int i = 0; i < n_diis; ++i) {
                const double *ei = E_hist + size_t(i) * nn_up;
                double acc = 0.0; for (int q = 0; q < nn_up; ++q) acc += es[q] * ei[q];
                B_gram[slot * 8 + i] = B_gram[i * 8 + slot] = acc;
            }
            flops += 2LL * n_diis * nn_up;
            std::memcpy(T1, F_orth, size_t(nn) * sizeof(double));
            bool did_diis = false;
            if (cyc > 0 && n_diis >= 2) {
                int dim = n_diis + 1;
                std::memset(A_diis, 0, size_t(dim) * dim * sizeof(double));
                for (int i = 0; i < n_diis; ++i) {
                    for (int j = 0; j < n_diis; ++j) A_diis[i * dim + j] = B_gram[i * 8 + j];
                    A_diis[i * dim + n_diis] = A_diis[n_diis * dim + i] = -1.0; b_diis[i] = 0.0;
                }
                b_diis[n_diis] = -1.0;
                int info = small_dgesv(dim, A_diis, b_diis);
                if (info == 0) {
                    std::memset(T1, 0, size_t(nn) * sizeof(double));
                    for (int i = 0; i < n_diis; ++i) {
                        double c = b_diis[i]; const double *fi = F_hist + size_t(i) * nn;
                        for (int q = 0; q < nn; ++q) T1[q] += c * fi[q];
                    }
                    flops += 2LL * n_diis * nn;
                    did_diis = true;
                }
            }
            if (did_diis) {
                dgemm_nn(api, n, occ, n, 1.0, T1, Co, 0.0, T_no, flops);
                dgemm_tn(api, occ, vir, n, 1.0, T_no, Cv, 0.0, Fov, flops);
            }
            dgemm_tn(api, occ, occ, n, 1.0, Co, T_no, 0.0, Foo, flops);
            dgemm_nn(api, n, vir, n, 1.0, T1, Cv, 0.0, T_nv, flops);
            dgemm_tn(api, vir, vir, n, 1.0, Cv, T_nv, 0.0, Fvv, flops);

            double max_eo = Foo[0], min_ev = Fvv[0];
            for (int i = 1; i < occ; ++i) max_eo = std::max(max_eo, Foo[i * occ + i]);
            for (int a = 1; a < vir; ++a) min_ev = std::min(min_ev, Fvv[a * vir + a]);

            bool did_sylvester = false;
            if (min_ev - max_eo > 0.05 && res_norm <= 4.0 * prev_res) {
                for (int a = 0; a < vir; ++a) {
                    for (int i = 0; i < occ; ++i) {
                        double d = std::max(Fvv[a * vir + a] - Foo[i * occ + i], 0.05);
                        invD_vo[a * occ + i] = 1.0 / d;
                        Theta_vo[a * occ + i] = -Fov[i * vir + a] / d;
                    }
                }
                dgemm_nn(api, vir, occ, vir, 1.0, Fvv, Theta_vo, 0.0, AP_vo, flops);
                dgemm_nn(api, vir, occ, occ, -1.0, Theta_vo, Foo, 1.0, AP_vo, flops);
                double rz = 0.0;
                for (int a = 0; a < vir; ++a) {
                    for (int i = 0; i < occ; ++i) {
                        int q = a * occ + i;
                        double r = -Fov[i * vir + a] - AP_vo[q];
                        double z = r * invD_vo[q];
                        R_vo[q] = r; Z_vo[q] = z; P_vo[q] = z;
                        rz += r * z;
                    }
                }
                for (int cgit = 0; cgit < 4; ++cgit) {
                    if (rz < 1e-16) break;
                    dgemm_nn(api, vir, occ, vir, 1.0, Fvv, P_vo, 0.0, AP_vo, flops);
                    dgemm_nn(api, vir, occ, occ, -1.0, P_vo, Foo, 1.0, AP_vo, flops);
                    double pAp = 0.0;
                    for (int q = 0; q < vir * occ; ++q) pAp += P_vo[q] * AP_vo[q];
                    if (pAp <= 1e-20) break;
                    double alpha_cg = rz / pAp, rz_new = 0.0;
                    for (int q = 0; q < vir * occ; ++q) {
                        Theta_vo[q] += alpha_cg * P_vo[q];
                        double r = R_vo[q] - alpha_cg * AP_vo[q]; R_vo[q] = r;
                        double z = r * invD_vo[q]; Z_vo[q] = z; rz_new += r * z;
                    }
                    double beta_cg = rz_new / rz;
                    for (int q = 0; q < vir * occ; ++q) P_vo[q] = Z_vo[q] + beta_cg * P_vo[q];
                    rz = rz_new;
                    flops += 8LL * vir * occ;
                }
                double max_th = 0.0;
                for (int q = 0; q < vir * occ; ++q) max_th = std::max(max_th, std::fabs(Theta_vo[q]));
                if (max_th > 1.5) {
                    double sc = 1.5 / max_th;
                    for (int q = 0; q < vir * occ; ++q) Theta_vo[q] *= sc;
                }
                std::memcpy(Co_tmp, Co, size_t(n) * occ * sizeof(double));
                dgemm_nn(api, n, occ, vir, 1.0, Cv, Theta_vo, 1.0, Co_tmp, flops);
                std::memset(S_oo, 0, size_t(occ) * occ * sizeof(double));
                for (int i = 0; i < occ; ++i) S_oo[i * occ + i] = 1.0;
                dgemm_tn(api, occ, occ, vir, 1.0, Theta_vo, Theta_vo, 1.0, S_oo, flops);
                if (orth_cols_from_gram(api, n, occ, Co_tmp, S_oo, flops)) {
                    std::memcpy(Cv_tmp, Cv, size_t(n) * vir * sizeof(double));
                    dgemm_nt(api, n, vir, occ, -1.0, Co, Theta_vo, 1.0, Cv_tmp, flops);
                    std::memset(S_vv, 0, size_t(vir) * vir * sizeof(double));
                    for (int i = 0; i < vir; ++i) S_vv[i * vir + i] = 1.0;
                    dsyrk_aaT(api, vir, occ, 1.0, Theta_vo, 1.0, S_vv, flops);
                    if (orth_cols_from_gram(api, n, vir, Cv_tmp, S_vv, flops)) {
                        std::memcpy(Co, Co_tmp, size_t(n) * occ * sizeof(double));
                        std::memcpy(Cv, Cv_tmp, size_t(n) * vir * sizeof(double));
                        did_sylvester = true;
                    }
                }
            }
            if (!did_sylvester) {
                ensure_work_n();
                ++n_fb;
                dsyevd_row(api, n, T1, eps, work_n, lwork_n, iwork_n, liwork_n, flops);
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < occ; ++j) Co[i * occ + j] = T1[j * n + i];
                    for (int j = 0; j < vir; ++j) Cv[i * vir + j] = T1[(occ + j) * n + i];
                }
            }
            prev_e = energy; prev_res = res_norm;
            if (stage_ms_out) ms_rest += std::chrono::duration<double, std::milli>(clk_now() - tr0).count();
        }
    }

    // Verify positive HOMO-LUMO gap using Gershgorin -> fast Cholesky midpoint proof -> dsyevd fallback
    {
        dgemm_nn(api, n, occ, n, 1.0, F_orth, Co, 0.0, T_no, flops);
        dgemm_tn(api, occ, occ, n, 1.0, Co, T_no, 0.0, Foo, flops);
        dgemm_nn(api, n, vir, n, 1.0, F_orth, Cv, 0.0, T_nv, flops);
        dgemm_tn(api, vir, vir, n, 1.0, Cv, T_nv, 0.0, Fvv, flops);
        double max_o_ub = -1e300, min_v_lb = 1e300;
        double max_eo = Foo[0], min_ev = Fvv[0];
        for (int i = 0; i < occ; ++i) {
            max_eo = std::max(max_eo, Foo[i * occ + i]);
            double r = 0.0;
            for (int j = 0; j < occ; ++j) if (j != i) r += std::fabs(Foo[i * occ + j]);
            max_o_ub = std::max(max_o_ub, Foo[i * occ + i] + r);
        }
        for (int a = 0; a < vir; ++a) {
            min_ev = std::min(min_ev, Fvv[a * vir + a]);
            double r = 0.0;
            for (int b = 0; b < vir; ++b) if (b != a) r += std::fabs(Fvv[a * vir + b]);
            min_v_lb = std::min(min_v_lb, Fvv[a * vir + a] - r);
        }
        if (min_v_lb - max_o_ub <= 0.0) {
            bool chol_ok = false;
            ArenaScope sc_gap(arena);
            float *Foo32_g = arena.alloc<float>(size_t(occ) * occ);
            float *Fvv32_g = arena.alloc<float>(size_t(vir) * vir);
            for (int i = 0; i < occ * occ; ++i) Foo32_g[i] = float(Foo[i]);
            for (int a = 0; a < vir * vir; ++a) Fvv32_g[a] = float(Fvv[a]);
            float emin_o = 0.0f, emax_o = 0.0f, emin_v = 0.0f, emax_v = 0.0f;
            lanczos_extremes_f32(occ, Foo32_g, emin_o, emax_o, arena, flops, 6);
            lanczos_extremes_f32(vir, Fvv32_g, emin_v, emax_v, arena, flops, 6);
            if (emin_v > emax_o) {
                double mid = 0.5 * (double(emax_o) + double(emin_v));
                double *Mo = arena.alloc<double>(size_t(occ) * occ);
                double *Mv = arena.alloc<double>(size_t(vir) * vir);
                for (int i = 0; i < occ; ++i)
                    for (int j = 0; j < occ; ++j) Mo[i * occ + j] = (i == j ? mid : 0.0) - Foo[i * occ + j];
                for (int a = 0; a < vir; ++a)
                    for (int b = 0; b < vir; ++b) Mv[a * vir + b] = Fvv[a * vir + b] - (a == b ? mid : 0.0);
                int info_o = dpotrf_upper_row(occ, Mo);
                int info_v = dpotrf_upper_row(vir, Mv);
                flops += (int64_t(occ) * occ * occ + int64_t(vir) * vir * vir) / 3;
                if (info_o == 0 && info_v == 0) chol_ok = true;
            }
            if (!chol_ok) {
                ensure_work_n();
                gap_fb = 1;
                double *eo_c = arena.alloc<double>(occ), *ev_c = arena.alloc<double>(vir);
                dsyevd_row(api, occ, Foo, eo_c, work_n, lwork_n, iwork_n, liwork_n, flops);
                dsyevd_row(api, vir, Fvv, ev_c, work_n, lwork_n, iwork_n, liwork_n, flops);
                if (ev_c[0] - eo_c[occ - 1] <= 0.0) return false;
            }
        }
    }
    for (int i = 0; i < nn; ++i) F32_out[i] = float(F[i]);
    return true;
    };
    if (!run_ph2()) return std::numeric_limits<double>::quiet_NaN();
    }
    if (stage_ms_out) ms_ph2 = std::chrono::duration<double, std::milli>(clk_now() - t_ph2_0).count();

    // === Stage 3: Uniform ER Localization + Lanczos Fiedler + Pairing ===
    auto t2 = clk_now();
    if (stage_ms_out) {
        stage_ms_out[1] = std::chrono::duration<double, std::milli>(t2 - t1).count();
        stage_ms_out[11] = ms_jk;
        stage_ms_out[12] = ms_rest;
        stage_ms_out[13] = double(flops - f_scf0);
        stage_ms_out[24] = ms_ph1;
        stage_ms_out[25] = ms_ph2;
        stage_ms_out[26] = double(scf_cyc32);
        stage_ms_out[27] = double(scf_cyc64);
        stage_ms_out[28] = double(gap_fb);
    }
    int64_t f_loc0 = flops;

    float *Co_er32 = nullptr;
    float *Cv_er32 = nullptr;
    float *F_oo_er32 = nullptr, *F_vv_er32 = nullptr;
    auto t_loc_chol0 = clk_now();
    if (sparse_mode && fp32_converged && sp2_ok && has_Foo_out) [[likely]] {
        Co_er32 = C_ao_occ32;
        Cv_er32 = Cv32_out;
        F_oo_er32 = Foo32_out;
        F_vv_er32 = Fvv32_out;
        {
            ArenaScope sc_ao(arena);
            float *C_tmp_loc = arena.alloc<float>(size_t(n) * vir);
            transform_C_to_ao_f32(vir, Cv_er32, C_tmp_loc);
            std::memcpy(Cv_er32, C_tmp_loc, size_t(n) * vir * sizeof(float));
        }
        arena.restore(mark_s2_dead);
        s2_freed = true;
        if (stage_ms_out) stage_ms_out[29] = std::chrono::duration<double, std::milli>(clk_now() - t_loc_chol0).count();
    }
    double *Co_er = (!fp32_converged || !sparse_mode) ? arena.alloc<double>(size_t(n) * occ) : nullptr;
    double *Cv_er = (!fp32_converged || !sparse_mode) ? arena.alloc<double>(size_t(n) * vir) : nullptr;
    if (!sparse_mode || !fp32_converged) {
        Co_er32 = arena.alloc<float>(size_t(n) * occ);
        Cv_er32 = arena.alloc<float>(size_t(n) * vir);
    }
    float *J_mm = arena.alloc<float>(size_t(m) * m);
    float *J_ov = arena.alloc<float>(size_t(occ) * vir);
    double *eo_er = arena.alloc<double>(occ);
    double *ev_er = arena.alloc<double>(vir);

    if (sparse_mode && fp32_converged) [[likely]] {
        if (!s2_freed) {
            if (sp2_ok) {
                Co_er32 = C_ao_occ32;
                Cv_er32 = Cv32_out;
            } else {
                Co_er32 = arena.alloc<float>(size_t(n) * occ);
                Cv_er32 = arena.alloc<float>(size_t(n) * vir);
                ArenaScope sc_pc(arena);
                float *T1_32_loc = arena.alloc<float>(nn);
                ssyrk_aaT(api, n, occ, 1.0f, Co32_out, 0.0f, T1_32_loc, flops);
                if (!pivoted_chol_projector_f32_out(api, n, occ, T1_32_loc, Co_er32, arena, flops, true))
                    std::memcpy(Co_er32, Co32_out, size_t(n) * occ * sizeof(float));
                ssyrk_aaT(api, n, vir, 1.0f, Cv32_out, 0.0f, T1_32_loc, flops);
                if (!pivoted_chol_projector_f32_out(api, n, vir, T1_32_loc, Cv_er32, arena, flops, true))
                    std::memcpy(Cv_er32, Cv32_out, size_t(n) * vir * sizeof(float));
            }
            if (stage_ms_out) stage_ms_out[29] = std::chrono::duration<double, std::milli>(clk_now() - t_loc_chol0).count();

            if (sp2_ok && has_Foo_out) {
                F_oo_er32 = Foo32_out;
                F_vv_er32 = Fvv32_out;
            } else {
                F_oo_er32 = arena.alloc<float>(size_t(occ) * occ);
                F_vv_er32 = arena.alloc<float>(size_t(vir) * vir);
            }
        }

        ArenaScope sc_loc_tmp(arena);
        float *U_chol_o = (!sp2_ok && has_Foo_out) ? arena.alloc<float>(size_t(occ) * occ) : nullptr;
        float *U_chol_v = (!sp2_ok && has_Foo_out) ? arena.alloc<float>(size_t(vir) * vir) : nullptr;
        int *ord_o = (sp2_ok && has_Foo_out) ? arena.alloc<int>(occ) : nullptr;
        int *ord_v = (sp2_ok && has_Foo_out) ? arena.alloc<int>(vir) : nullptr;
        if (!sp2_ok && has_Foo_out) {
            sgemm_tn(api, occ, occ, n, 1.0f, Co32_out, Co_er32, 0.0f, U_chol_o, flops);
            sgemm_tn(api, vir, vir, n, 1.0f, Cv32_out, Cv_er32, 0.0f, U_chol_v, flops);
        }

        if (!s2_freed) {
            ArenaScope sc_ao(arena);
            float *C_tmp_loc = arena.alloc<float>(size_t(n) * std::max(occ, vir));
            if (!sp2_ok) {
                transform_C_to_ao_f32(occ, Co_er32, C_tmp_loc);
                std::memcpy(Co_er32, C_tmp_loc, size_t(n) * occ * sizeof(float));
            }
            transform_C_to_ao_f32(vir, Cv_er32, C_tmp_loc);
            std::memcpy(Cv_er32, C_tmp_loc, size_t(n) * vir * sizeof(float));
        }

        {
            auto sort_cols_center_f32 = [&](int ncols, float *C_f, float *U_c, int *ord_out) {
                ArenaScope sc_sort(arena);
                int *ord = arena.alloc<int>(ncols);
                double *cen = arena.alloc<double>(ncols);
                float *buf_f = arena.alloc<float>(size_t(n) * ncols);
                for (int p = 0; p < ncols; ++p) { ord[p] = p; cen[p] = 0.0; }
                for (int u = 0; u < n; ++u) {
                    const float *cu = C_f + size_t(u) * ncols;
                    double wu = double(u);
                    for (int p = 0; p < ncols; ++p) cen[p] += wu * double(cu[p]) * double(cu[p]);
                }
                std::sort(ord, ord + ncols, [&](int a, int b) { return cen[a] < cen[b]; });
                if (ord_out) std::memcpy(ord_out, ord, size_t(ncols) * sizeof(int));
                for (int u = 0; u < n; ++u) {
                    const float *sf = C_f + size_t(u) * ncols;
                    float *df = buf_f + size_t(u) * ncols;
                    for (int p = 0; p < ncols; ++p) df[p] = sf[ord[p]];
                }
                std::memcpy(C_f, buf_f, size_t(n) * ncols * sizeof(float));
                if (U_c) {
                    float *ub = arena.alloc<float>(size_t(ncols) * ncols);
                    for (int r = 0; r < ncols; ++r) {
                        const float *sr = U_c + size_t(r) * ncols;
                        float *dr = ub + size_t(r) * ncols;
                        for (int p = 0; p < ncols; ++p) dr[p] = sr[ord[p]];
                    }
                    std::memcpy(U_c, ub, size_t(ncols) * ncols * sizeof(float));
                }
            };
            sort_cols_center_f32(occ, Co_er32, U_chol_o, ord_o);
            sort_cols_center_f32(vir, Cv_er32, U_chol_v, ord_v);
        }

        float *mult32 = arena.alloc<float>(k_sig);
        for (int a = 0; a < k_sig; ++a) mult32[a] = (ii[a] == jj[a] ? 1.0f : 2.0f);
        float *rho_o = arena.alloc<float>(size_t(occ) * k_sig);
        float *rho_v = arena.alloc<float>(size_t(vir) * k_sig);
        float *Vp_keep = arena.alloc<float>(size_t(std::max(occ, vir)) * k_sig);
        int *pklo_o = arena.alloc<int>(occ), *pkhi_o = arena.alloc<int>(occ);
        int *pklo_v = arena.alloc<int>(vir), *pkhi_v = arena.alloc<int>(vir);

        float *U_loc_o32 = arena.alloc<float>(size_t(occ) * occ);
        float *U_loc_v32 = arena.alloc<float>(size_t(vir) * vir);
        bool rot_o = false, rot_v = false, dir_o = false, dir_v = false;
        int er_info_o[2] = {0, 0}, er_info_v[2] = {0, 0};
        ao_er_localize(api, n, occ, k_sig, ii, jj, sum_lo, sum_hi, atom_k_lo, atom_k_hi, mult32, v_sig32,
                       Co_er32, rho_o, Vp_keep, 12, 1.0e-2, 1.5e-2f, 1.0e-2, U_loc_o32, rot_o, arena, flops, er_info_o, pklo_o, pkhi_o, &dir_o, 0.0);
        ao_er_localize(api, n, vir, k_sig, ii, jj, sum_lo, sum_hi, atom_k_lo, atom_k_hi, mult32, v_sig32,
                       Cv_er32, rho_v, Vp_keep, 12, 1.0e-2, 1.5e-2f, 1.0e-2, U_loc_v32, rot_v, arena, flops, er_info_v, pklo_v, pkhi_v, &dir_v, 0.0);
        if (stage_ms_out) {
            stage_ms_out[16] = double(er_info_o[0]); stage_ms_out[17] = double(er_info_o[1]);
            stage_ms_out[18] = double(er_info_v[0]); stage_ms_out[19] = double(er_info_v[1]);
        }

        if ((rot_o && !dir_o) || (rot_v && !dir_v)) {
            ArenaScope sc_rot(arena);
            int mx = std::max(occ, vir);
            float *S_loc = arena.alloc<float>(size_t(mx) * mx);
            float *C_tmp_loc = arena.alloc<float>(size_t(n) * mx);
            if (rot_o && !dir_o) {
                orth_cols_chol_f32(api, occ, occ, U_loc_o32, S_loc, flops);
                sgemm_nn(api, n, occ, occ, 1.0f, Co_er32, U_loc_o32, 0.0f, C_tmp_loc, flops);
                std::memcpy(Co_er32, C_tmp_loc, size_t(n) * occ * sizeof(float));
            }
            if (rot_v && !dir_v) {
                orth_cols_chol_f32(api, vir, vir, U_loc_v32, S_loc, flops);
                sgemm_nn(api, n, vir, vir, 1.0f, Cv_er32, U_loc_v32, 0.0f, C_tmp_loc, flops);
                std::memcpy(Cv_er32, C_tmp_loc, size_t(n) * vir * sizeof(float));
            }
        }

        auto build_full_vp = [&](int ncols, const int *pklo, const int *pkhi, float *rho_b, float *Vp_b) {
            constexpr int B_LOC = 6;
            for (int p0 = 0; p0 < ncols; p0 += B_LOC) {
                int p1 = std::min(ncols, p0 + B_LOC);
                int bk0 = k_sig, bk1 = 0;
                for (int q = p0; q < p1; ++q) {
                    if (pklo[q] < pkhi[q]) { bk0 = std::min(bk0, pklo[q]); bk1 = std::max(bk1, pkhi[q]); }
                }
                if (bk0 < bk1) {
                    for (int q = p0; q < p1; ++q) {
                        float *rq = rho_b + size_t(q) * k_sig;
                        int lo = pklo[q], hi = pkhi[q];
                        if (lo >= hi) {
                            std::memset(rq + bk0, 0, size_t(bk1 - bk0) * sizeof(float));
                        } else {
                            if (lo > bk0) std::memset(rq + bk0, 0, size_t(lo - bk0) * sizeof(float));
                            if (bk1 > hi) std::memset(rq + hi, 0, size_t(bk1 - hi) * sizeof(float));
                        }
                    }
                    sgemm_nn_ld(api, p1 - p0, k_sig, bk1 - bk0,
                                1.0f, rho_b + size_t(p0) * k_sig + bk0, k_sig,
                                v_sig32 + size_t(bk0) * k_sig, k_sig,
                                0.0f, Vp_b + size_t(p0) * k_sig, k_sig, flops);
                } else {
                    std::memset(Vp_b + size_t(p0) * k_sig, 0, size_t(p1 - p0) * k_sig * sizeof(float));
                }
            }
        };
        auto dot_band_f32 = [&](const float *a, const float *b, int lo, int hi) -> float {
            __m256 acc = _mm256_setzero_ps();
            int q = lo;
            for (; q + 8 <= hi; q += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + q), _mm256_loadu_ps(b + q), acc);
            float s = hsum_ps(acc);
            for (; q < hi; ++q) s += a[q] * b[q];
            return s;
        };
        if (occ <= vir) {
            build_full_vp(occ, pklo_o, pkhi_o, rho_o, Vp_keep);
            auto dot4 = [&](const float *a, const float *b0, const float *b1, const float *b2, const float *b3, int lo, int hi, float &s0, float &s1, float &s2, float &s3) {
                __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps(),a2=_mm256_setzero_ps(),a3=_mm256_setzero_ps();
                int q = lo;
                for (; q + 8 <= hi; q += 8) {
                    __m256 va = _mm256_loadu_ps(a + q);
                    a0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0 + q), a0);
                    a1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1 + q), a1);
                    a2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2 + q), a2);
                    a3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3 + q), a3);
                }
                float tmp4[4]; _mm_storeu_ps(tmp4, hsum4_ps(a0, a1, a2, a3));
                s0 = tmp4[0]; s1 = tmp4[1]; s2 = tmp4[2]; s3 = tmp4[3];
                for (; q < hi; ++q) { float va = a[q]; s0 += va*b0[q]; s1 += va*b1[q]; s2 += va*b2[q]; s3 += va*b3[q]; }
            };
            for (int i = 0; i < occ; ++i) {
                int lo = pklo_o[i], hi = pkhi_o[i];
                const float *ri = rho_o + size_t(i) * k_sig;
                if (lo >= hi) { for (int j = i; j < occ; ++j) J_mm[size_t(i)*occ+j] = J_mm[size_t(j)*occ+i] = 0.0f; continue; }
                int j = i;
                for (; j + 4 <= occ; j += 4) {
                    float s0, s1, s2, s3;
                    dot4(ri, Vp_keep+size_t(j)*k_sig, Vp_keep+size_t(j+1)*k_sig, Vp_keep+size_t(j+2)*k_sig, Vp_keep+size_t(j+3)*k_sig, lo, hi, s0, s1, s2, s3);
                    J_mm[size_t(i)*occ+j+0] = J_mm[size_t(j+0)*occ+i] = s0;
                    J_mm[size_t(i)*occ+j+1] = J_mm[size_t(j+1)*occ+i] = s1;
                    J_mm[size_t(i)*occ+j+2] = J_mm[size_t(j+2)*occ+i] = s2;
                    J_mm[size_t(i)*occ+j+3] = J_mm[size_t(j+3)*occ+i] = s3;
                }
                for (; j < occ; ++j) J_mm[size_t(i)*occ+j] = J_mm[size_t(j)*occ+i] = dot_band_f32(ri, Vp_keep+size_t(j)*k_sig, lo, hi);
                flops += 2LL * (occ - i) * (hi - lo);
            }
            for (int a = 0; a < vir; ++a) {
                int lo = pklo_v[a], hi = pkhi_v[a];
                const float *ra = rho_v + size_t(a) * k_sig;
                if (lo >= hi) { for (int i = 0; i < occ; ++i) J_ov[size_t(i)*vir+a] = 0.0f; continue; }
                int i = 0;
                for (; i + 4 <= occ; i += 4) {
                    float s0, s1, s2, s3;
                    dot4(ra, Vp_keep+size_t(i)*k_sig, Vp_keep+size_t(i+1)*k_sig, Vp_keep+size_t(i+2)*k_sig, Vp_keep+size_t(i+3)*k_sig, lo, hi, s0, s1, s2, s3);
                    J_ov[size_t(i+0)*vir+a] = s0; J_ov[size_t(i+1)*vir+a] = s1;
                    J_ov[size_t(i+2)*vir+a] = s2; J_ov[size_t(i+3)*vir+a] = s3;
                }
                for (; i < occ; ++i) J_ov[size_t(i)*vir+a] = dot_band_f32(ra, Vp_keep+size_t(i)*k_sig, lo, hi);
                flops += 2LL * occ * (hi - lo);
            }
        } else {
            build_full_vp(vir, pklo_v, pkhi_v, rho_v, Vp_keep);
            for (int a = 0; a < vir; ++a) {
                int lo = pklo_v[a], hi = pkhi_v[a];
                const float *ra = rho_v + size_t(a) * k_sig;
                for (int b = a; b < vir; ++b) {
                    float v = (lo < hi) ? dot_band_f32(ra, Vp_keep + size_t(b) * k_sig, lo, hi) : 0.0f;
                    J_mm[size_t(a) * vir + b] = J_mm[size_t(b) * vir + a] = v;
                }
                if (lo < hi) flops += 2LL * (vir - a) * (hi - lo);
            }
            for (int i = 0; i < occ; ++i) {
                int lo = pklo_o[i], hi = pkhi_o[i];
                const float *ri = rho_o + size_t(i) * k_sig;
                for (int a = 0; a < vir; ++a)
                    J_ov[size_t(i) * vir + a] = (lo < hi) ? dot_band_f32(ri, Vp_keep + size_t(a) * k_sig, lo, hi) : 0.0f;
                if (lo < hi) flops += 2LL * vir * (hi - lo);
            }
        }

        if (has_Foo_out && sp2_ok) {
            float *Foo_p = arena.alloc<float>(size_t(occ) * occ);
            for (int i = 0; i < occ; ++i) {
                const float *src = Foo32_out + size_t(ord_o[i]) * occ;
                float *dst = Foo_p + size_t(i) * occ;
                for (int j = 0; j < occ; ++j) dst[j] = src[ord_o[j]];
            }
            if (rot_o) {
                float *T_oo = arena.alloc<float>(size_t(occ) * occ);
                sgemm_nn(api, occ, occ, occ, 1.0f, Foo_p, U_loc_o32, 0.0f, T_oo, flops);
                sgemm_tn_sym(api, occ, occ, 1.0f, U_loc_o32, T_oo, F_oo_er32, flops);
            } else {
                std::memcpy(F_oo_er32, Foo_p, size_t(occ) * occ * sizeof(float));
            }

            float *Fvv_p = arena.alloc<float>(size_t(vir) * vir);
            for (int a = 0; a < vir; ++a) {
                const float *src = Fvv32_out + size_t(ord_v[a]) * vir;
                float *dst = Fvv_p + size_t(a) * vir;
                for (int b = 0; b < vir; ++b) dst[b] = src[ord_v[b]];
            }
            if (rot_v) {
                float *T_vv = arena.alloc<float>(size_t(vir) * vir);
                sgemm_nn(api, vir, vir, vir, 1.0f, Fvv_p, U_loc_v32, 0.0f, T_vv, flops);
                sgemm_tn_sym(api, vir, vir, 1.0f, U_loc_v32, T_vv, F_vv_er32, flops);
            } else {
                std::memcpy(F_vv_er32, Fvv_p, size_t(vir) * vir * sizeof(float));
            }
        } else if (has_Foo_out) {
            float *T_oo = arena.alloc<float>(size_t(occ) * occ);
            if (rot_o) {
                sgemm_nn(api, occ, occ, occ, 1.0f, U_chol_o, U_loc_o32, 0.0f, T_oo, flops);
                std::memcpy(U_chol_o, T_oo, size_t(occ) * occ * sizeof(float));
            }
            sgemm_nn(api, occ, occ, occ, 1.0f, Foo32_out, U_chol_o, 0.0f, T_oo, flops);
            sgemm_tn(api, occ, occ, occ, 1.0f, U_chol_o, T_oo, 0.0f, F_oo_er32, flops);

            float *T_vv = arena.alloc<float>(size_t(vir) * vir);
            if (rot_v) {
                sgemm_nn(api, vir, vir, vir, 1.0f, U_chol_v, U_loc_v32, 0.0f, T_vv, flops);
                std::memcpy(U_chol_v, T_vv, size_t(vir) * vir * sizeof(float));
            }
            sgemm_nn(api, vir, vir, vir, 1.0f, Fvv32_out, U_chol_v, 0.0f, T_vv, flops);
            sgemm_tn(api, vir, vir, vir, 1.0f, U_chol_v, T_vv, 0.0f, F_vv_er32, flops);
        } else {
            ArenaScope sc_f32_er(arena);
            float *C_tmp_loc = arena.alloc<float>(size_t(n) * std::max(occ, vir));
            sgemm_nn(api, n, occ, n, 1.0f, F32_out, Co_er32, 0.0f, C_tmp_loc, flops);
            sgemm_tn(api, occ, occ, n, 1.0f, Co_er32, C_tmp_loc, 0.0f, F_oo_er32, flops);
            sgemm_nn(api, n, vir, n, 1.0f, F32_out, Cv_er32, 0.0f, C_tmp_loc, flops);
            sgemm_tn(api, vir, vir, n, 1.0f, Cv_er32, C_tmp_loc, 0.0f, F_vv_er32, flops);
        }
        for (int i = 0; i < occ; ++i) eo_er[i] = double(F_oo_er32[size_t(i) * occ + i]);
        for (int a = 0; a < vir; ++a) ev_er[a] = double(F_vv_er32[size_t(a) * vir + a]);
    } else [[unlikely]] {
    auto run_s3_fp64 = [&]() IFCI_COLD {
    dsyrk_aaT(api, n, occ, 1.0, Co, 0.0, T1, flops);
    pivoted_chol_projector(api, n, occ, T1, Co_er, arena, flops);
    dsyrk_aaT(api, n, vir, 1.0, Cv, 0.0, T1, flops);
    pivoted_chol_projector(api, n, vir, T1, Cv_er, arena, flops);
    if (stage_ms_out) stage_ms_out[29] = std::chrono::duration<double, std::milli>(clk_now() - t_loc_chol0).count();

    if (sparse_mode) {
        ArenaScope sc_loc_tmp(arena);
        transform_C_to_ao(occ, Co_er, Co_tmp);
        std::memcpy(Co_er, Co_tmp, size_t(n) * occ * sizeof(double));
        transform_C_to_ao(vir, Cv_er, Cv_tmp);
        std::memcpy(Cv_er, Cv_tmp, size_t(n) * vir * sizeof(double));

        float *Co_er_a32 = arena.alloc<float>(size_t(n) * occ);
        float *Cv_er_a32 = arena.alloc<float>(size_t(n) * vir);
        for (int q = 0; q < n * occ; ++q) Co_er_a32[q] = float(Co_er[q]);
        for (int q = 0; q < n * vir; ++q) Cv_er_a32[q] = float(Cv_er[q]);

        {
            auto sort_cols_center = [&](int ncols, double *C_d, float *C_f, double *buf_d) {
                ArenaScope sc_sort(arena);
                int *ord = arena.alloc<int>(ncols);
                double *cen = arena.alloc<double>(ncols);
                float *buf_f = arena.alloc<float>(size_t(n) * ncols);
                for (int p = 0; p < ncols; ++p) { ord[p] = p; cen[p] = 0.0; }
                for (int u = 0; u < n; ++u) {
                    const float *cu = C_f + size_t(u) * ncols;
                    double wu = double(u);
                    for (int p = 0; p < ncols; ++p) cen[p] += wu * double(cu[p]) * double(cu[p]);
                }
                std::sort(ord, ord + ncols, [&](int a, int b) { return cen[a] < cen[b]; });
                for (int u = 0; u < n; ++u) {
                    const double *sd = C_d + size_t(u) * ncols;
                    double *dd = buf_d + size_t(u) * ncols;
                    const float *sf = C_f + size_t(u) * ncols;
                    float *df = buf_f + size_t(u) * ncols;
                    for (int p = 0; p < ncols; ++p) { dd[p] = sd[ord[p]]; df[p] = sf[ord[p]]; }
                }
                std::memcpy(C_d, buf_d, size_t(n) * ncols * sizeof(double));
                std::memcpy(C_f, buf_f, size_t(n) * ncols * sizeof(float));
            };
            sort_cols_center(occ, Co_er, Co_er_a32, Co_tmp);
            sort_cols_center(vir, Cv_er, Cv_er_a32, Cv_tmp);
        }

        float *mult32 = arena.alloc<float>(k_sig);
        for (int a = 0; a < k_sig; ++a) mult32[a] = (ii[a] == jj[a] ? 1.0f : 2.0f);
        float *rho_o = arena.alloc<float>(size_t(occ) * k_sig);
        float *Vp_o = arena.alloc<float>(size_t(occ) * k_sig);
        float *rho_v = arena.alloc<float>(size_t(vir) * k_sig);
        float *Vp_v = arena.alloc<float>(size_t(vir) * k_sig);

        float *U_loc_o32 = arena.alloc<float>(size_t(occ) * occ);
        float *U_loc_v32 = arena.alloc<float>(size_t(vir) * vir);
        bool rot_o = false, rot_v = false;
        int er_info_o[2] = {0, 0}, er_info_v[2] = {0, 0};
        ao_er_localize(api, n, occ, k_sig, ii, jj, sum_lo, sum_hi, atom_k_lo, atom_k_hi, mult32, v_sig32,
                       Co_er_a32, rho_o, Vp_o, 16, 4.0e-3, 3.0e-3f, 2.0e-5, U_loc_o32, rot_o, arena, flops, er_info_o);
        ao_er_localize(api, n, vir, k_sig, ii, jj, sum_lo, sum_hi, atom_k_lo, atom_k_hi, mult32, v_sig32,
                       Cv_er_a32, rho_v, Vp_v, 16, 4.0e-3, 3.0e-3f, 2.0e-5, U_loc_v32, rot_v, arena, flops, er_info_v);
        if (stage_ms_out) {
            stage_ms_out[16] = double(er_info_o[0]); stage_ms_out[17] = double(er_info_o[1]);
            stage_ms_out[18] = double(er_info_v[0]); stage_ms_out[19] = double(er_info_v[1]);
        }

        if (rot_o) {
            double *U64 = arena.alloc<double>(size_t(occ) * occ);
            for (int i = 0; i < occ * occ; ++i) U64[i] = double(U_loc_o32[i]);
            orth_cols_chol(api, occ, occ, U64, S_oo, flops);
            dgemm_nn(api, n, occ, occ, 1.0, Co_er, U64, 0.0, Co_tmp, flops);
            std::memcpy(Co_er, Co_tmp, size_t(n) * occ * sizeof(double));
        }
        if (rot_v) {
            double *U64 = arena.alloc<double>(size_t(vir) * vir);
            for (int i = 0; i < vir * vir; ++i) U64[i] = double(U_loc_v32[i]);
            orth_cols_chol(api, vir, vir, U64, S_vv, flops);
            dgemm_nn(api, n, vir, vir, 1.0, Cv_er, U64, 0.0, Cv_tmp, flops);
            std::memcpy(Cv_er, Cv_tmp, size_t(n) * vir * sizeof(double));
        }

        auto build_full_vp = [&](int ncols, const float *rho_b, float *Vp_b) {
            constexpr int B_LOC = 8;
            for (int p0 = 0; p0 < ncols; p0 += B_LOC) {
                int p1 = std::min(ncols, p0 + B_LOC);
                int bk0 = k_sig, bk1 = 0;
                for (int q = p0; q < p1; ++q) {
                    const float *rq = rho_b + size_t(q) * k_sig;
                    int lo = 0, hi = k_sig - 1;
                    while (lo < k_sig && rq[lo] == 0.0f) ++lo;
                    while (hi >= lo && rq[hi] == 0.0f) --hi;
                    if (lo <= hi) { bk0 = std::min(bk0, lo); bk1 = std::max(bk1, hi + 1); }
                }
                if (bk0 < bk1) {
                    sgemm_nn_ld(api, p1 - p0, k_sig, bk1 - bk0,
                                1.0f, rho_b + size_t(p0) * k_sig + bk0, k_sig,
                                v_sig32 + size_t(bk0) * k_sig, k_sig,
                                0.0f, Vp_b + size_t(p0) * k_sig, k_sig, flops);
                } else {
                    std::memset(Vp_b + size_t(p0) * k_sig, 0, size_t(p1 - p0) * k_sig * sizeof(float));
                }
            }
        };
        float *J32_loc = arena.alloc<float>(size_t(std::max(occ, vir)) * std::max(occ, vir));
        if (occ <= vir) {
            build_full_vp(occ, rho_o, Vp_o);
            sgemm_nt(api, occ, occ, k_sig, 1.0f, rho_o, Vp_o, 0.0f, J32_loc, flops);
            std::memcpy(J_mm, J32_loc, size_t(occ) * occ * sizeof(float));
            sgemm_nt(api, occ, vir, k_sig, 1.0f, Vp_o, rho_v, 0.0f, J_ov, flops);
        } else {
            build_full_vp(vir, rho_v, Vp_v);
            sgemm_nt(api, vir, vir, k_sig, 1.0f, rho_v, Vp_v, 0.0f, J32_loc, flops);
            std::memcpy(J_mm, J32_loc, size_t(vir) * vir * sizeof(float));
            sgemm_nt(api, occ, vir, k_sig, 1.0f, rho_o, Vp_v, 0.0f, J_ov, flops);
        }
    } else {
        ArenaScope sc_loc_tmp(arena);
        transform_C_to_ao(occ, Co_er, Co_tmp);
        std::memcpy(Co_er, Co_tmp, size_t(n) * occ * sizeof(double));
        transform_C_to_ao(vir, Cv_er, Cv_tmp);
        std::memcpy(Cv_er, Cv_tmp, size_t(n) * vir * sizeof(double));
        double *Wo = arena.alloc<double>(size_t(n) * occ), *Wv = arena.alloc<double>(size_t(n) * vir);
        double *L_oo_rk = arena.alloc<double>(size_t(occ) * occ * rank);
        double *L_vv_rk = arena.alloc<double>(size_t(vir) * vir * rank);
        for (int r = 0; r < rank; ++r) {
            std::memset(Wo, 0, size_t(n) * occ * sizeof(double));
            std::memset(Wv, 0, size_t(n) * vir * sizeof(double));
            for (int a = 0; a < k_sig; ++a) {
                int u = ii[a], v = jj[a]; double val = chol[size_t(r) * k_sig + a];
                for (int i = 0; i < occ; ++i) Wo[u * occ + i] += val * Co_er[v * occ + i];
                for (int b = 0; b < vir; ++b) Wv[u * vir + b] += val * Cv_er[v * vir + b];
                if (u != v) {
                    for (int i = 0; i < occ; ++i) Wo[v * occ + i] += val * Co_er[u * occ + i];
                    for (int b = 0; b < vir; ++b) Wv[v * vir + b] += val * Cv_er[u * vir + b];
                }
            }
            flops += 4LL * k_sig * (occ + vir);
            dgemm_tn(api, occ, occ, n, 1.0, Co_er, Wo, 0.0, L_oo_rk + size_t(r) * occ * occ, flops);
            dgemm_tn(api, vir, vir, n, 1.0, Cv_er, Wv, 0.0, L_vv_rk + size_t(r) * vir * vir, flops);
        }
        double *L_oo_rl = arena.alloc<double>(size_t(occ) * occ * rank);
        double *L_vv_rl = arena.alloc<double>(size_t(vir) * vir * rank);
        for (int i = 0; i < occ; ++i) for (int j = 0; j < occ; ++j) for (int r = 0; r < rank; ++r)
            L_oo_rl[(size_t(i) * occ + j) * rank + r] = L_oo_rk[(size_t(r) * occ + i) * occ + j];
        for (int a = 0; a < vir; ++a) for (int b = 0; b < vir; ++b) for (int r = 0; r < rank; ++r)
            L_vv_rl[(size_t(a) * vir + b) * rank + r] = L_vv_rk[(size_t(r) * vir + a) * vir + b];

        double *Uo_loc = arena.alloc<double>(size_t(occ) * occ), *Uv_loc = arena.alloc<double>(size_t(vir) * vir);
        mo_er_localize_dense(rank, occ, L_oo_rl, Uo_loc, 24, 2e-5, flops);
        mo_er_localize_dense(rank, vir, L_vv_rl, Uv_loc, 24, 2e-5, flops);
        dgemm_nn(api, n, occ, occ, 1.0, Co_er, Uo_loc, 0.0, Co_tmp, flops); std::memcpy(Co_er, Co_tmp, size_t(n) * occ * sizeof(double));
        dgemm_nn(api, n, vir, vir, 1.0, Cv_er, Uv_loc, 0.0, Cv_tmp, flops); std::memcpy(Cv_er, Cv_tmp, size_t(n) * vir * sizeof(double));

        double *d_o = arena.alloc<double>(size_t(occ) * rank), *d_v = arena.alloc<double>(size_t(vir) * rank);
        for (int i = 0; i < occ; ++i) std::memcpy(d_o + i * rank, L_oo_rl + (size_t(i) * occ + i) * rank, rank * sizeof(double));
        for (int a = 0; a < vir; ++a) std::memcpy(d_v + a * rank, L_vv_rl + (size_t(a) * vir + a) * rank, rank * sizeof(double));
        if (occ <= vir) {
            for (int i = 0; i < occ; ++i) for (int j = 0; j < occ; ++j) {
                const double *lij = L_oo_rl + (size_t(i) * occ + j) * rank;
                double acc = 0.0; for (int r = 0; r < rank; ++r) acc += lij[r] * lij[r];
                J_mm[i * m + j] = float(acc);
            }
            flops += 2LL * occ * occ * rank;
        } else {
            for (int a = 0; a < vir; ++a) for (int b = 0; b < vir; ++b) {
                const double *lab = L_vv_rl + (size_t(a) * vir + b) * rank;
                double acc = 0.0; for (int r = 0; r < rank; ++r) acc += lab[r] * lab[r];
                J_mm[a * m + b] = float(acc);
            }
            flops += 2LL * vir * vir * rank;
        }
        double *J_ov64 = arena.alloc<double>(size_t(occ) * vir);
        dgemm_nt(api, occ, vir, rank, 1.0, d_o, d_v, 0.0, J_ov64, flops);
        for (int i = 0; i < occ * vir; ++i) J_ov[i] = float(J_ov64[i]);
    }

    {
        ArenaScope sc_fe(arena);
        float *F32_fe = arena.alloc<float>(nn);
        float *C32_fe = arena.alloc<float>(size_t(n) * std::max(occ, vir));
        float *FC_fe = arena.alloc<float>(size_t(n) * std::max(occ, vir));
        for (int i = 0; i < nn; ++i) F32_fe[i] = float(F[i]);
        for (int i = 0; i < n * occ; ++i) C32_fe[i] = float(Co_er[i]);
        sgemm_nn(api, n, occ, n, 1.0f, F32_fe, C32_fe, 0.0f, FC_fe, flops);
        for (int i = 0; i < occ; ++i) {
            double s = 0.0; for (int u = 0; u < n; ++u) s += double(C32_fe[u * occ + i]) * double(FC_fe[u * occ + i]);
            eo_er[i] = s;
        }
        for (int i = 0; i < n * vir; ++i) C32_fe[i] = float(Cv_er[i]);
        sgemm_nn(api, n, vir, n, 1.0f, F32_fe, C32_fe, 0.0f, FC_fe, flops);
        for (int a = 0; a < vir; ++a) {
            double s = 0.0; for (int u = 0; u < n; ++u) s += double(C32_fe[u * vir + a]) * double(FC_fe[u * vir + a]);
            ev_er[a] = s;
        }
        flops += 2LL * n * (occ + vir);
    }
    };
    run_s3_fp64();
    }

    // Uniform Lanczos Fiedler ordering (fallback dsyevd_row ONLY if Lanczos residual >= 1e-4)
    int *order = arena.alloc<int>(m);
    if (m <= 2) {
        for (int i = 0; i < m; ++i) order[i] = i;
    } else if (!lanczos_fiedler(m, J_mm, order, arena, flops)) {
        float *lap32 = arena.alloc<float>(size_t(m) * m);
        float *ev_l = arena.alloc<float>(m);
        int lwl = 1 + 6 * m + 2 * m * m, liwl = 3 + 5 * m;
        float *wl = arena.alloc<float>(lwl); int *iwl = arena.alloc<int>(liwl);
        for (int i = 0; i < m; ++i) {
            double rsum = 0.0;
            for (int j = 0; j < m; ++j) if (i != j) {
                double w = std::max(0.0, double(J_mm[i * m + j]));
                rsum += w; lap32[i * m + j] = float(-w);
            }
            lap32[i * m + i] = float(rsum);
        }
        ssyevd_row(api, m, lap32, ev_l, wl, lwl, iwl, liwl, flops);
        for (int i = 0; i < m; ++i) order[i] = i;
        if (ev_l[1] > 1e-10f) {
            float *vec = lap32 + m; int imax = 0;
            for (int i = 1; i < m; ++i) if (std::fabs(vec[i]) > std::fabs(vec[imax])) imax = i;
            if (vec[imax] < 0.0f) for (int i = 0; i < m; ++i) vec[i] = -vec[i];
            std::stable_sort(order, order + m, [&](int a, int b) { return vec[a] < vec[b]; });
        }
    }

    int *o_ord = arena.alloc<int>(occ), *v_ord = arena.alloc<int>(vir);
    if (occ <= vir) {
        for (int i = 0; i < occ; ++i) o_ord[i] = order[i];
        uint8_t *used = arena.alloc_zero<uint8_t>(vir);
        for (int i = 0; i < occ; ++i) {
            int oi = o_ord[i], best_a = -1; double best_s = -1e300;
            for (int a = 0; a < vir; ++a) if (!used[a]) {
                double sc = double(J_ov[oi * vir + a]) / std::max(0.1, ev_er[a] - eo_er[oi]);
                if (sc > best_s) { best_s = sc; best_a = a; }
            }
            used[best_a] = 1; v_ord[i] = best_a;
        }
        int pos = occ; for (int a = 0; a < vir; ++a) if (!used[a]) v_ord[pos++] = a;
    } else {
        for (int a = 0; a < vir; ++a) v_ord[a] = order[a];
        uint8_t *used = arena.alloc_zero<uint8_t>(occ);
        for (int a = 0; a < vir; ++a) {
            int va = v_ord[a], best_i = -1; double best_s = -1e300;
            for (int i = 0; i < occ; ++i) if (!used[i]) {
                double sc = double(J_ov[i * vir + va]) / std::max(0.1, ev_er[va] - eo_er[i]);
                if (sc > best_s) { best_s = sc; best_i = i; }
            }
            used[best_i] = 1; o_ord[a] = best_i;
        }
        int pos = vir; for (int i = 0; i < occ; ++i) if (!used[i]) o_ord[pos++] = i;
    }

    auto t3 = clk_now();
    if (stage_ms_out) {
        stage_ms_out[2] = std::chrono::duration<double, std::milli>(t3 - t2).count();
        stage_ms_out[14] = double(flops - f_loc0);
    }
    int64_t f_cc0 = flops;

    // === Stage 4 & 5: Windowed Incremental Exact FCI(3) + Banded MP2(kw) ===
    auto polish_exact_small = [&]() IFCI_COLD {
        if (Co_er != nullptr) return;
        ensure_X64();
        Co_er = arena.alloc<double>(size_t(n) * occ);
        Cv_er = arena.alloc<double>(size_t(n) * vir);
        double *U_sm = arena.alloc<double>(nn);
        double *D_new = arena.alloc<double>(nn);
        double *F_prev = arena.alloc<double>(nn);
        double *DS_sm = arena.alloc<double>(nn);
        double *FDS_sm = arena.alloc<double>(nn);
        double *err_orth = arena.alloc<double>(nn);
        double *F_hist64 = arena.alloc<double>(size_t(4) * nn);
        double *E_hist64 = arena.alloc<double>(size_t(4) * nn_up);
        double B_sm[16] = {0}, A_sm[25] = {0}, b_sm[5] = {0};
        int n_d = 0, head_d = 0;
        for (int q = 0; q < n * occ; ++q) Co_er[q] = double(Co_er32[q]);
        dgemm_nn(api, n, occ, n, 1.0, S_in, Co_er, 0.0, C_ao_occ, flops);
        dgemm_tn(api, occ, occ, n, 1.0, Co_er, C_ao_occ, 0.0, S_oo, flops);
        orth_cols_from_gram(api, n, occ, Co_er, S_oo, flops);
        dsyrk_aaT(api, n, occ, 2.0, Co_er, 0.0, D, flops);
        size_t n2 = size_t(n) * n, n3 = n2 * n;
        auto build_fock_from_D = [&]() {
            for (int u = 0; u < n; ++u)
                for (int v = 0; v < n; ++v) {
                    double jv = 0.0, kv = 0.0;
                    for (int l = 0; l < n; ++l)
                        for (int s = 0; s < n; ++s) {
                            double dls = D[l * n + s];
                            jv += V_in[u * n3 + v * n2 + l * n + s] * dls;
                            kv += V_in[u * n3 + l * n2 + v * n + s] * dls;
                        }
                    J_mat[u * n + v] = jv;
                    K_mat[u * n + v] = 0.5 * kv;
                }
            for (int i = 0; i < nn; ++i) F[i] = H_in[i] + J_mat[i] - K_mat[i];
            energy = 0.0;
            for (int i = 0; i < nn; ++i) energy += D[i] * (H_in[i] + F[i]);
            energy *= 0.5;
            flops += 4LL * nn * nn + 3LL * nn;
        };
        double diff_prev = 1e30;
        for (int it = 0; it < 32; ++it) {
            build_fock_from_D();
            transform_to_orth(F, F_orth);
            dgemm_nn(api, n, n, n, 1.0, D, S_in, 0.0, DS_sm, flops);
            dgemm_nn(api, n, n, n, 1.0, F, DS_sm, 0.0, FDS_sm, flops);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    DS_sm[i * n + j] = FDS_sm[i * n + j] - FDS_sm[j * n + i];
            transform_to_orth(DS_sm, err_orth);
            int slot = (n_d < 4) ? n_d++ : head_d;
            if (n_d == 4 && slot == head_d) head_d = (head_d + 1) & 3;
            std::memcpy(F_hist64 + size_t(slot) * nn, F_orth, size_t(nn) * sizeof(double));
            double *es = E_hist64 + size_t(slot) * nn_up;
            int idx_e = 0;
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j) es[idx_e++] = err_orth[i * n + j];
            for (int i = 0; i < n_d; ++i) {
                const double *ei = E_hist64 + size_t(i) * nn_up;
                double acc = 0.0;
                for (int q = 0; q < nn_up; ++q) acc += es[q] * ei[q];
                B_sm[slot * 4 + i] = B_sm[i * 4 + slot] = acc;
            }
            bool did_diis = false;
            if (it >= 1 && n_d >= 2) {
                int dim = n_d + 1;
                std::memset(A_sm, 0, size_t(dim) * dim * sizeof(double));
                for (int i = 0; i < n_d; ++i) {
                    for (int j = 0; j < n_d; ++j) A_sm[i * dim + j] = B_sm[i * 4 + j];
                    A_sm[i * dim + n_d] = A_sm[n_d * dim + i] = -1.0; b_sm[i] = 0.0;
                }
                b_sm[n_d] = -1.0;
                if (small_dgesv(dim, A_sm, b_sm) == 0) {
                    std::memset(T1, 0, size_t(nn) * sizeof(double));
                    for (int i = 0; i < n_d; ++i) {
                        const double *fi = F_hist64 + size_t(i) * nn;
                        for (int q = 0; q < nn; ++q) T1[q] += b_sm[i] * fi[q];
                    }
                    did_diis = true;
                }
            }
            if (!did_diis) {
                if (it == 0) std::memcpy(T1, F_orth, size_t(nn) * sizeof(double));
                else for (int q = 0; q < nn; ++q) T1[q] = 0.5 * F_orth[q] + 0.5 * F_prev[q];
            }
            std::memcpy(F_prev, F_orth, size_t(nn) * sizeof(double));
            jacobi_eigh_small(n, T1, eps, U_sm, flops);
            for (int j = 0; j < occ; ++j)
                for (int i = 0; i < n; ++i) C_ao_occ[i * occ + j] = U_sm[i * n + j];
            transform_C_to_ao(occ, C_ao_occ, Co_tmp);
            dsyrk_aaT(api, n, occ, 2.0, Co_tmp, 0.0, D_new, flops);
            double diff = 0.0;
            for (int i = 0; i < nn; ++i) {
                double d = D_new[i] - D[i];
                diff += d * d;
            }
            std::memcpy(Co_er, Co_tmp, size_t(n) * occ * sizeof(double));
            if (!did_diis && it > 0 && diff > diff_prev) {
                for (int i = 0; i < nn; ++i) D[i] = 0.5 * D[i] + 0.5 * D_new[i];
            } else {
                std::memcpy(D, D_new, size_t(nn) * sizeof(double));
            }
            diff_prev = diff;
            if (diff < 1e-22) break;
        }
        for (int j = 0; j < vir; ++j)
            for (int i = 0; i < n; ++i) Cv_tmp[i * vir + j] = U_sm[i * n + (occ + j)];
        transform_C_to_ao(vir, Cv_tmp, Cv_er);
        for (int i = 0; i < occ; ++i) o_ord[i] = i;
        for (int a = 0; a < vir; ++a) v_ord[a] = a;
        dsyrk_aaT(api, n, occ, 2.0, Co_er, 0.0, D, flops);
        build_fock_from_D();
    };

    if (occ <= 3 && vir <= 3) [[unlikely]] {
        auto run_sm1 = [&]() IFCI_COLD -> double {
        polish_exact_small();
        double *Co_m = arena.alloc<double>(size_t(n) * occ), *Cv_m = arena.alloc<double>(size_t(n) * vir);
        for (int u = 0; u < n; ++u) {
            for (int i = 0; i < occ; ++i) Co_m[u * occ + i] = Co_er[u * occ + o_ord[i]];
            for (int a = 0; a < vir; ++a) Cv_m[u * vir + a] = Cv_er[u * vir + v_ord[a]];
        }
        double *F_oo_d = arena.alloc<double>(occ * occ), *F_vv_d = arena.alloc<double>(vir * vir);
        double *F_Co = arena.alloc<double>(size_t(n) * occ), *F_Cv = arena.alloc<double>(size_t(n) * vir);
        dgemm_nn(api, n, occ, n, 1.0, F, Co_m, 0.0, F_Co, flops);
        dgemm_tn(api, occ, occ, n, 1.0, Co_m, F_Co, 0.0, F_oo_d, flops);
        dgemm_nn(api, n, vir, n, 1.0, F, Cv_m, 0.0, F_Cv, flops);
        dgemm_tn(api, vir, vir, n, 1.0, Cv_m, F_Cv, 0.0, F_vv_d, flops);

        int nw = n;
        double *C_w = arena.alloc<double>(size_t(n) * nw);
        for (int u = 0; u < n; ++u) {
            for (int i = 0; i < occ; ++i) C_w[u * nw + i] = Co_m[u * occ + i];
            for (int a = 0; a < vir; ++a) C_w[u * nw + occ + a] = Cv_m[u * vir + a];
        }
        int npair_w = nw * (nw + 1) / 2;
        double *X_w = arena.alloc<double>(size_t(npair_w) * k_sig);
        for (int p = 0; p < nw; ++p) {
            for (int q = 0; q <= p; ++q) {
                int pq = p * (p + 1) / 2 + q;
                double *xrow = X_w + size_t(pq) * k_sig;
                for (int a = 0; a < k_sig; ++a) {
                    int u = ii[a], v = jj[a];
                    double val = C_w[u * nw + p] * C_w[v * nw + q];
                    if (u != v) val += C_w[v * nw + p] * C_w[u * nw + q];
                    xrow[a] = val;
                }
            }
        }
        double *G_w = arena.alloc<double>(size_t(npair_w) * npair_w);
        if (sparse_mode) {
            ensure_v_sig64(v_sig64);
            double *Y_w = arena.alloc<double>(size_t(npair_w) * k_sig);
            dgemm_nn(api, npair_w, k_sig, k_sig, 1.0, X_w, v_sig64, 0.0, Y_w, flops);
            dgemm_nt(api, npair_w, npair_w, k_sig, 1.0, X_w, Y_w, 0.0, G_w, flops);
        } else {
            double *B_w = arena.alloc<double>(size_t(npair_w) * rank);
            dgemm_nt(api, npair_w, rank, k_sig, 1.0, X_w, chol, 0.0, B_w, flops);
            dgemm_nt(api, npair_w, npair_w, rank, 1.0, B_w, B_w, 0.0, G_w, flops);
        }
        double *g_loc = arena.alloc<double>(nw * nw * nw * nw);
        for (int p = 0; p < nw; ++p)
            for (int q = 0; q < nw; ++q) {
                int pq = (p >= q ? p * (p + 1) / 2 + q : q * (q + 1) / 2 + p);
                for (int r = 0; r < nw; ++r)
                    for (int s = 0; s < nw; ++s) {
                        int rs = (r >= s ? r * (r + 1) / 2 + s : s * (s + 1) / 2 + r);
                        g_loc[((p * nw + q) * nw + r) * nw + s] = G_w[pq * npair_w + rs];
                    }
            }
        double ec = 0.0;
        if (nw == 4 && occ == 2) ec = solve_window_fci_exact_single<4, 2>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 4 && occ == 1) ec = solve_window_fci_exact_single<4, 1>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 4 && occ == 3) ec = solve_window_fci_exact_single<4, 3>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 6 && occ == 3) ec = solve_window_fci_exact_single<6, 3>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 6 && occ == 2) ec = solve_window_fci_exact_single<6, 2>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 6 && occ == 1) ec = solve_window_fci_exact_single<6, 1>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 5 && occ == 2) ec = solve_window_fci_exact_single<5, 2>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 5 && occ == 3) ec = solve_window_fci_exact_single<5, 3>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 5 && occ == 1) ec = solve_window_fci_exact_single<5, 1>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 3 && occ == 1) ec = solve_window_fci_exact_single<3, 1>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 3 && occ == 2) ec = solve_window_fci_exact_single<3, 2>(api, F_oo_d, F_vv_d, g_loc, arena, flops);
        else if (nw == 2 && occ == 1) ec = solve_window_fci_exact_single<2, 1>(api, F_oo_d, F_vv_d, g_loc, arena, flops);

        flops_out = flops;
        return energy + ec;
        };
        return run_sm1();
    }

    if (m <= 3) [[unlikely]] {
        auto run_sm2 = [&]() IFCI_COLD -> double {
        polish_exact_small();
        double *Co_m = arena.alloc<double>(size_t(n) * occ), *Cv_m = arena.alloc<double>(size_t(n) * vir);
        for (int u = 0; u < n; ++u) {
            for (int i = 0; i < occ; ++i) Co_m[u * occ + i] = Co_er[u * occ + o_ord[i]];
            for (int a = 0; a < vir; ++a) Cv_m[u * vir + a] = Cv_er[u * vir + v_ord[a]];
        }
        double *F_oo_d = arena.alloc<double>(occ * occ), *F_vv_d = arena.alloc<double>(vir * vir);
        double *F_Co = arena.alloc<double>(size_t(n) * occ), *F_Cv = arena.alloc<double>(size_t(n) * vir);
        dgemm_nn(api, n, occ, n, 1.0, F, Co_m, 0.0, F_Co, flops);
        dgemm_tn(api, occ, occ, n, 1.0, Co_m, F_Co, 0.0, F_oo_d, flops);
        dgemm_nn(api, n, vir, n, 1.0, F, Cv_m, 0.0, F_Cv, flops);
        dgemm_tn(api, vir, vir, n, 1.0, Cv_m, F_Cv, 0.0, F_vv_d, flops);

        double *Uo_full = arena.alloc<double>(occ * occ), *Uv_full = arena.alloc<double>(vir * vir);
        double *eo_full = arena.alloc<double>(occ), *ev_full = arena.alloc<double>(vir);
        double *Foo_cp = arena.alloc<double>(occ * occ), *Fvv_cp = arena.alloc<double>(vir * vir);
        std::memcpy(Foo_cp, F_oo_d, occ * occ * sizeof(double));
        std::memcpy(Fvv_cp, F_vv_d, vir * vir * sizeof(double));
        jacobi_eigh_small(occ, Foo_cp, eo_full, Uo_full, flops);
        jacobi_eigh_small(vir, Fvv_cp, ev_full, Uv_full, flops);
        double *Co_can = arena.alloc<double>(size_t(n) * occ), *Cv_can = arena.alloc<double>(size_t(n) * vir);
        dgemm_nn(api, n, occ, occ, 1.0, Co_m, Uo_full, 0.0, Co_can, flops);
        dgemm_nn(api, n, vir, vir, 1.0, Cv_m, Uv_full, 0.0, Cv_can, flops);

        int nov = occ * vir;
        double *X_ov = arena.alloc<double>(size_t(nov) * k_sig);
        for (int i = 0; i < occ; ++i)
            for (int a = 0; a < vir; ++a) {
                double *xrow = X_ov + size_t(i * vir + a) * k_sig;
                for (int q = 0; q < k_sig; ++q) {
                    int u = ii[q], v = jj[q];
                    double val = Co_can[u * occ + i] * Cv_can[v * vir + a];
                    if (u != v) val += Co_can[v * occ + i] * Cv_can[u * vir + a];
                    xrow[q] = val;
                }
            }
        double *g_ovov = arena.alloc<double>(size_t(nov) * nov);
        if (sparse_mode) {
            ensure_v_sig64(v_sig64);
            double *Y_ov = arena.alloc<double>(size_t(nov) * k_sig);
            dgemm_nn(api, nov, k_sig, k_sig, 1.0, X_ov, v_sig64, 0.0, Y_ov, flops);
            dgemm_nt(api, nov, nov, k_sig, 1.0, X_ov, Y_ov, 0.0, g_ovov, flops);
        } else {
            double *B_ov = arena.alloc<double>(size_t(nov) * rank);
            dgemm_nt(api, nov, rank, k_sig, 1.0, X_ov, chol, 0.0, B_ov, flops);
            dgemm_nt(api, nov, nov, rank, 1.0, B_ov, B_ov, 0.0, g_ovov, flops);
        }
        double e_mp2_full = 0.0;
        for (int i = 0; i < occ; ++i)
            for (int a = 0; a < vir; ++a)
                for (int j = 0; j < occ; ++j)
                    for (int b = 0; b < vir; ++b) {
                        double g1 = g_ovov[(i * vir + a) * nov + (j * vir + b)];
                        double g2 = g_ovov[(i * vir + b) * nov + (j * vir + a)];
                        e_mp2_full += (g1 / (eo_full[i] + eo_full[j] - ev_full[a] - ev_full[b])) * (2.0 * g1 - g2);
                    }

        int nw = 2 * m, npair_w = nw * (nw + 1) / 2;
        double *C_w = arena.alloc<double>(size_t(n) * nw);
        for (int u = 0; u < n; ++u) {
            for (int i = 0; i < m; ++i) C_w[u * nw + i] = Co_m[u * occ + i];
            for (int a = 0; a < m; ++a) C_w[u * nw + m + a] = Cv_m[u * vir + a];
        }
        double *F_oom = arena.alloc<double>(m * m), *F_vvm = arena.alloc<double>(m * m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) {
                F_oom[i * m + j] = F_oo_d[i * occ + j];
                F_vvm[i * m + j] = F_vv_d[i * vir + j];
            }
        double *X_w = arena.alloc<double>(size_t(npair_w) * k_sig);
        for (int p = 0; p < nw; ++p)
            for (int q = 0; q <= p; ++q) {
                int pq = p * (p + 1) / 2 + q;
                double *xrow = X_w + size_t(pq) * k_sig;
                for (int a = 0; a < k_sig; ++a) {
                    int u = ii[a], v = jj[a];
                    double val = C_w[u * nw + p] * C_w[v * nw + q];
                    if (u != v) val += C_w[v * nw + p] * C_w[u * nw + q];
                    xrow[a] = val;
                }
            }
        double *G_w = arena.alloc<double>(size_t(npair_w) * npair_w);
        if (sparse_mode) {
            ensure_v_sig64(v_sig64);
            double *Y_w = arena.alloc<double>(size_t(npair_w) * k_sig);
            dgemm_nn(api, npair_w, k_sig, k_sig, 1.0, X_w, v_sig64, 0.0, Y_w, flops);
            dgemm_nt(api, npair_w, npair_w, k_sig, 1.0, X_w, Y_w, 0.0, G_w, flops);
        } else {
            double *B_w = arena.alloc<double>(size_t(npair_w) * rank);
            dgemm_nt(api, npair_w, rank, k_sig, 1.0, X_w, chol, 0.0, B_w, flops);
            dgemm_nt(api, npair_w, npair_w, rank, 1.0, B_w, B_w, 0.0, G_w, flops);
        }
        double *g_loc = arena.alloc<double>(nw * nw * nw * nw);
        for (int p = 0; p < nw; ++p)
            for (int q = 0; q < nw; ++q) {
                int pq = (p >= q ? p * (p + 1) / 2 + q : q * (q + 1) / 2 + p);
                for (int r = 0; r < nw; ++r)
                    for (int s = 0; s < nw; ++s) {
                        int rs = (r >= s ? r * (r + 1) / 2 + s : s * (s + 1) / 2 + r);
                        g_loc[((p * nw + q) * nw + r) * nw + s] = G_w[pq * npair_w + rs];
                    }
            }
        double Foom_cp[9], Fvvm_cp[9], Uom[9], Uvm[9], eom[3], evm[3];
        std::memcpy(Foom_cp, F_oom, m * m * sizeof(double));
        std::memcpy(Fvvm_cp, F_vvm, m * m * sizeof(double));
        jacobi_eigh_small(m, Foom_cp, eom, Uom, flops);
        jacobi_eigh_small(m, Fvvm_cp, evm, Uvm, flops);
        double Uw[36] = {0}, g_can[1296], t1w[1296], t2w[1296];
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) {
                Uw[i * nw + j] = Uom[i * m + j];
                Uw[(m + i) * nw + (m + j)] = Uvm[i * m + j];
            }
        transform_4idx_64(api, nw, nw, nw, nw, Uw, Uw, Uw, Uw, g_loc, g_can, t1w, t2w, flops);
        double e_mp2_mm = 0.0;
        for (int i = 0; i < m; ++i)
            for (int a = 0; a < m; ++a)
                for (int j = 0; j < m; ++j)
                    for (int b = 0; b < m; ++b) {
                        double g1 = g_can[((i * nw + m + a) * nw + j) * nw + m + b];
                        double g2 = g_can[((i * nw + m + b) * nw + j) * nw + m + a];
                        e_mp2_mm += (g1 / (eom[i] + eom[j] - evm[a] - evm[b])) * (2.0 * g1 - g2);
                    }
        double ec_fci_mm = 0.0;
        if (m == 1) ec_fci_mm = solve_window_fci_exact_single<2, 1>(api, F_oom, F_vvm, g_loc, arena, flops);
        else if (m == 2) ec_fci_mm = solve_window_fci_exact_single<4, 2>(api, F_oom, F_vvm, g_loc, arena, flops);
        else if (m == 3) ec_fci_mm = solve_window_fci_exact_single<6, 3>(api, F_oom, F_vvm, g_loc, arena, flops);

        flops_out = flops;
        return energy + e_mp2_full + (ec_fci_mm - e_mp2_mm);
        };
        return run_sm2();
    }

    constexpr int kw_mp2 = 4;
    const int ov_half = kw_mp2 - 1;
    const int ov_span = 2 * ov_half + 1;

    if (Co_er != nullptr) {
        ArenaScope sc_m64(arena);
        double *Co_m = arena.alloc<double>(size_t(n) * m);
        double *Cv_m = arena.alloc<double>(size_t(n) * m);
        for (int u = 0; u < n; ++u) {
            for (int i = 0; i < m; ++i) {
                Co_m[u * m + i] = Co_er[u * occ + o_ord[i]];
                Cv_m[u * m + i] = Cv_er[u * vir + v_ord[i]];
            }
        }
        double *T_nm = arena.alloc<double>(size_t(n) * m);
        dgemm_nn(api, n, m, n, 1.0, F, Co_m, 0.0, T_nm, flops);
        dgemm_tn(api, m, m, n, 1.0, Co_m, T_nm, 0.0, F_oo_m, flops);
        dgemm_nn(api, n, m, n, 1.0, F, Cv_m, 0.0, T_nm, flops);
        dgemm_tn(api, m, m, n, 1.0, Cv_m, T_nm, 0.0, F_vv_m, flops);
        for (int u = 0; u < n; ++u) {
            for (int q = 0; q < m; ++q) {
                Co_mt32[q * n + u] = float(Co_m[u * m + q]);
                Cv_mt32[q * n + u] = float(Cv_m[u * m + q]);
            }
        }
    } else {
        for (int u = 0; u < n; ++u) {
            for (int q = 0; q < m; ++q) {
                Co_mt32[q * n + u] = Co_er32[u * occ + o_ord[q]];
                Cv_mt32[q * n + u] = Cv_er32[u * vir + v_ord[q]];
            }
        }
        if (F_oo_er32 != nullptr && F_vv_er32 != nullptr) {
            for (int i = 0; i < m; ++i) {
                int oi = o_ord[i], vi = v_ord[i];
                for (int j = 0; j < m; ++j) {
                    F_oo_m[size_t(i) * m + j] = double(F_oo_er32[size_t(oi) * occ + o_ord[j]]);
                    F_vv_m[size_t(i) * m + j] = double(F_vv_er32[size_t(vi) * vir + v_ord[j]]);
                }
            }
        } else {
            ArenaScope sc_m32(arena);
            float *T32_mn = arena.alloc<float>(size_t(m) * n);
            float *F32_mm = arena.alloc<float>(size_t(m) * m);
            sgemm_nn(api, m, n, n, 1.0f, Co_mt32, F32_out, 0.0f, T32_mn, flops);
            sgemm_nt(api, m, m, n, 1.0f, Co_mt32, T32_mn, 0.0f, F32_mm, flops);
            for (int i = 0; i < m * m; ++i) F_oo_m[i] = double(F32_mm[i]);
            sgemm_nn(api, m, n, n, 1.0f, Cv_mt32, F32_out, 0.0f, T32_mn, flops);
            sgemm_nt(api, m, m, n, 1.0f, Cv_mt32, T32_mn, 0.0f, F32_mm, flops);
            for (int i = 0; i < m * m; ++i) F_vv_m[i] = double(F32_mm[i]);
        }
    }

    if (sparse_mode && Co_er == nullptr) arena.restore(mark_s23);

    struct PairDef { uint8_t type; uint16_t p, q, site; int slot; };
    int max_p = 3 * m + 3 * m + ov_span * m;
    PairDef *pairs = arena.alloc<PairDef>(max_p);
    int *oo_idx = arena.alloc<int>(m * 3);
    int *vv_idx = arena.alloc<int>(m * 3);
    int *ov_idx = arena.alloc<int>(m * ov_span);
    int n_pairs = 0;
    for (int s = 0; s < m; ++s) {
        for (int d = 0; d <= 2 && s + d < m; ++d)
            pairs[n_pairs++] = {0, uint16_t(s), uint16_t(s + d), uint16_t(s), s * 3 + d};
        for (int d = 0; d <= 2 && s + d < m; ++d)
            pairs[n_pairs++] = {1, uint16_t(s), uint16_t(s + d), uint16_t(s), s * 3 + d};
    }
    const int n_oovv_pairs = n_pairs;
    for (int s = 0; s < m; ++s) {
        pairs[n_pairs++] = {2, uint16_t(s), uint16_t(s), uint16_t(s), s * ov_span + ov_half};
        for (int d = 1; d <= ov_half && s + d < m; ++d) {
            pairs[n_pairs++] = {2, uint16_t(s), uint16_t(s + d), uint16_t(s), s * ov_span + ov_half + d};
            pairs[n_pairs++] = {2, uint16_t(s + d), uint16_t(s), uint16_t(s), (s + d) * ov_span + ov_half - d};
        }
    }
    for (int mu = 0; mu < n_pairs; ++mu) {
        if (pairs[mu].type == 0) oo_idx[pairs[mu].slot] = mu;
        else if (pairs[mu].type == 1) vv_idx[pairs[mu].slot] = mu;
        else ov_idx[pairs[mu].slot] = mu;
    }
    auto get_oo_pair = [&](int i, int j) { return i <= j ? oo_idx[i * 3 + (j - i)] : oo_idx[j * 3 + (i - j)]; };
    auto get_vv_pair = [&](int a, int b) { return a <= b ? vv_idx[a * 3 + (b - a)] : vv_idx[b * 3 + (a - b)]; };
    auto get_ov_pair = [&](int i, int a) { return ov_idx[i * ov_span + (a - i + ov_half)]; };

    int pair_stride = sparse_mode ? k_sig : rank;
    float *X_compact = nullptr;
    float *Y_compact = nullptr;
    size_t *x_off = arena.alloc<size_t>(n_pairs);
    size_t *y_off = arena.alloc<size_t>(n_pairs);
    int *p_lo = arena.alloc<int>(n_pairs);
    int *p_hi = arena.alloc<int>(n_pairs);
    int *y_lo = arena.alloc<int>(n_pairs);
    int *y_hi = arena.alloc<int>(n_pairs);

    int *mo_o_lo = arena.alloc<int>(m), *mo_o_hi = arena.alloc<int>(m);
    int *mo_v_lo = arena.alloc<int>(m), *mo_v_hi = arena.alloc<int>(m);
    constexpr float mo_cut = 1.0e-2f;
    for (int q = 0; q < m; ++q) {
        const float *coq = Co_mt32 + q * n, *cvq = Cv_mt32 + q * n;
        int lo_o = n, hi_o = -1, lo_v = n, hi_v = -1;
        for (int u = 0; u < n; ++u) {
            if (std::fabs(coq[u]) >= mo_cut) { lo_o = std::min(lo_o, u); hi_o = std::max(hi_o, u); }
            if (std::fabs(cvq[u]) >= mo_cut) { lo_v = std::min(lo_v, u); hi_v = std::max(hi_v, u); }
        }
        mo_o_lo[q] = lo_o; mo_o_hi[q] = hi_o;
        mo_v_lo[q] = lo_v; mo_v_hi[q] = hi_v;
    }

    if (sparse_mode) {
        float *diag_sc = arena.alloc<float>(k_sig);
        int max_ao_diff = 0;
        for (int a = 0; a < k_sig; ++a) {
            diag_sc[a] = (ii[a] == jj[a] ? 0.5f : 1.0f);
            max_ao_diff = std::max(max_ao_diff, ii[a] - jj[a]);
        }
        int *site_klo3 = arena.alloc<int>(m), *site_khi3 = arena.alloc<int>(m);
        int *site_klo4 = arena.alloc<int>(m), *site_khi4 = arena.alloc<int>(m);
        for (int s = 0; s < m; ++s) { site_klo3[s] = site_klo4[s] = k_sig; site_khi3[s] = site_khi4[s] = 0; }

        size_t total_x = 0;
        for (int mu = 0; mu < n_pairs; ++mu) {
            const auto &pd = pairs[mu];
            int lo1 = (pd.type == 1 ? mo_v_lo[pd.p] : mo_o_lo[pd.p]);
            int hi1 = (pd.type == 1 ? mo_v_hi[pd.p] : mo_o_hi[pd.p]);
            int lo2 = (pd.type == 0 ? mo_o_lo[pd.q] : mo_v_lo[pd.q]);
            int hi2 = (pd.type == 0 ? mo_o_hi[pd.q] : mo_v_hi[pd.q]);
            int klo = k_sig, khi = 0;
            int u_lo = std::max(lo1, lo2 - max_ao_diff), u_hi = std::min(hi1, hi2 + max_ao_diff);
            int v_lo = std::max(lo2, lo1 - max_ao_diff), v_hi = std::min(hi2, hi1 + max_ao_diff);
            if (lo1 <= hi1 && lo2 <= hi2 && u_lo <= u_hi && v_lo <= v_hi) {
                int s_lo = std::max(lo1 + lo2, 2 * std::max(lo1, lo2) - max_ao_diff);
                int s_hi = std::min(hi1 + hi2, 2 * std::min(hi1, hi2) + max_ao_diff);
                klo = sum_lo[std::clamp(s_lo, 0, 2 * n - 1)];
                khi = sum_hi[std::clamp(s_hi, 0, 2 * n - 1)];
            }
            p_lo[mu] = klo; p_hi[mu] = khi;
            x_off[mu] = total_x;
            if (klo < khi) total_x += size_t(khi - klo);
        }

        X_compact = arena.alloc<float>(std::max(size_t(1), total_x));
        for (int mu = 0; mu < n_pairs; ++mu) {
            int klo = p_lo[mu], khi = p_hi[mu];
            if (klo >= khi) continue;
            const auto &pd = pairs[mu];
            float *__restrict__ xrow = X_compact + x_off[mu] - klo;
            const float *__restrict__ c1 = (pd.type == 1 ? Cv_mt32 : Co_mt32) + pd.p * n;
            const float *__restrict__ c2 = (pd.type == 0 ? Co_mt32 : Cv_mt32) + pd.q * n;
            for (int a = klo; a < khi; ++a) {
                int u = ii[a], v = jj[a];
                xrow[a] = diag_sc[a] * (c1[u] * c2[v] + c1[v] * c2[u]);
            }
            flops += 4LL * (khi - klo);
            int tlo = klo, thi = khi - 1;
            while (tlo <= thi && std::fabs(xrow[tlo]) <= 1e-5f) ++tlo;
            while (thi >= tlo && std::fabs(xrow[thi]) <= 1e-5f) --thi;
            if (tlo <= thi) {
                p_lo[mu] = tlo; p_hi[mu] = thi + 1;
                x_off[mu] += size_t(tlo - klo);
                int st = int(pd.site);
                int pd_dist = std::abs(int(pd.p) - int(pd.q));
                if (pd_dist <= 2) {
                    if (tlo < site_klo3[st]) site_klo3[st] = tlo;
                    if (thi + 1 > site_khi3[st]) site_khi3[st] = thi + 1;
                }
                if (tlo < site_klo4[st]) site_klo4[st] = tlo;
                if (thi + 1 > site_khi4[st]) site_khi4[st] = thi + 1;
            } else {
                p_lo[mu] = k_sig; p_hi[mu] = 0;
            }
        }

        const int g_bp[2] = {6, 12};
        size_t total_y = 0, max_xblk = 1;
        const int g_beg[2] = {0, n_oovv_pairs};
        const int g_end[2] = {n_oovv_pairs, n_pairs};
        const int g_half[2] = {2, kw_mp2 - 1};
        for (int g = 0; g < 2; ++g) {
            const int *sklo = (g == 0 ? site_klo3 : site_klo4);
            const int *skhi = (g == 0 ? site_khi3 : site_khi4);
            int bp = g_bp[g];
            for (int r0 = g_beg[g]; r0 < g_end[g]; r0 += bp) {
                int r1 = std::min(g_end[g], r0 + bp);
                int c_lo = k_sig, c_hi = 0, s_min = m, s_max = -1;
                for (int mu = r0; mu < r1; ++mu) {
                    if (p_lo[mu] < c_lo) c_lo = p_lo[mu];
                    if (p_hi[mu] > c_hi) c_hi = p_hi[mu];
                    int st = int(pairs[mu].site);
                    s_min = std::min(s_min, st); s_max = std::max(s_max, st);
                }
                int w_s0 = std::max(0, s_min - g_half[g]);
                int w_s1 = std::min(m - 1, s_max + g_half[g]);
                int n_lo = k_sig, n_hi = 0;
                for (int st = w_s0; st <= w_s1; ++st) {
                    if (sklo[st] < n_lo) n_lo = sklo[st];
                    if (skhi[st] > n_hi) n_hi = skhi[st];
                }
                if (c_lo < c_hi && n_lo < n_hi) {
                    size_t ldy = size_t(n_hi - n_lo);
                    max_xblk = std::max(max_xblk, size_t(r1 - r0) * size_t(c_hi - c_lo));
                    for (int mu = r0; mu < r1; ++mu) {
                        y_lo[mu] = n_lo; y_hi[mu] = n_hi;
                        y_off[mu] = total_y + size_t(mu - r0) * ldy;
                    }
                    total_y += size_t(r1 - r0) * ldy;
                } else {
                    for (int mu = r0; mu < r1; ++mu) { y_lo[mu] = 0; y_hi[mu] = 0; y_off[mu] = 0; }
                }
            }
        }

        Y_compact = arena.alloc<float>(std::max(size_t(1), total_y));
        float *X_blk = arena.alloc<float>(max_xblk);
        for (int g = 0; g < 2; ++g) {
            int bp = g_bp[g];
            for (int r0 = g_beg[g]; r0 < g_end[g]; r0 += bp) {
                int r1 = std::min(g_end[g], r0 + bp);
                int n_lo = y_lo[r0], n_hi = y_hi[r0];
                if (n_lo >= n_hi) continue;
                int c_lo = k_sig, c_hi = 0;
                for (int mu = r0; mu < r1; ++mu) {
                    if (p_lo[mu] < c_lo) c_lo = p_lo[mu];
                    if (p_hi[mu] > c_hi) c_hi = p_hi[mu];
                }
                int ldx = c_hi - c_lo, ldy = n_hi - n_lo;
                std::memset(X_blk, 0, size_t(r1 - r0) * ldx * sizeof(float));
                for (int mu = r0; mu < r1; ++mu) {
                    int plo = p_lo[mu], phi = p_hi[mu];
                    if (plo < phi) {
                        std::memcpy(X_blk + size_t(mu - r0) * ldx + (plo - c_lo),
                                    X_compact + x_off[mu], size_t(phi - plo) * sizeof(float));
                    }
                }
                sgemm_nn_ld(api, r1 - r0, ldy, ldx,
                            1.0f, X_blk, ldx,
                            v_sig32 + size_t(c_lo) * k_sig + n_lo, k_sig,
                            0.0f, Y_compact + y_off[r0], ldy, flops);
            }
        }
    } else {
        X_compact = arena.alloc<float>(size_t(n_pairs) * rank);
        Y_compact = X_compact;
        double *X_pair64 = arena.alloc<double>(size_t(n_pairs) * k_sig);
        double *B_pair = arena.alloc<double>(size_t(n_pairs) * rank);
        for (int mu = 0; mu < n_pairs; ++mu) {
            const auto &pd = pairs[mu];
            double *xrow = X_pair64 + size_t(mu) * k_sig;
            const double *c1 = (pd.type == 1 ? Cv_er : Co_er);
            const double *c2 = (pd.type == 0 ? Co_er : Cv_er);
            int s1 = (pd.type == 1 ? vir : occ);
            int s2 = (pd.type == 0 ? occ : vir);
            int p_idx = (pd.type == 1 ? v_ord[pd.p] : o_ord[pd.p]);
            int q_idx = (pd.type == 0 ? o_ord[pd.q] : v_ord[pd.q]);
            for (int a = 0; a < k_sig; ++a) {
                int u = ii[a], v = jj[a];
                double val = c1[u * s1 + p_idx] * c2[v * s2 + q_idx];
                if (u != v) val += c1[v * s1 + p_idx] * c2[u * s2 + q_idx];
                xrow[a] = val;
            }
            p_lo[mu] = 0; p_hi[mu] = rank;
            y_lo[mu] = 0; y_hi[mu] = rank;
            x_off[mu] = y_off[mu] = size_t(mu) * rank;
        }
        flops += 4LL * n_pairs * k_sig;
        dgemm_nt(api, n_pairs, rank, k_sig, 1.0, X_pair64, chol, 0.0, B_pair, flops);
        for (size_t i = 0; i < size_t(n_pairs) * rank; ++i) X_compact[i] = float(B_pair[i]);
    }

    const int n3w = m - 2;
    const int n4w = std::max(0, m - 3);

    float *govov_3_all = arena.alloc<float>(size_t(n3w) * 81);
    float *Xw_pack = arena.alloc<float>(size_t(21) * pair_stride);
    float *Yw_pack = arena.alloc<float>(size_t(21) * pair_stride);
    alignas(32) float G_21[21 * 21], G_21_prev[21 * 21], G_new11[11 * 21];
    static constexpr int oo_slot3[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    static constexpr int old_cur[10]  = {0, 1, 3, 6, 7, 9, 12, 13, 15, 16};
    static constexpr int old_prev[10] = {3, 4, 5, 9, 10, 11, 16, 17, 19, 20};
    static constexpr int new_cur[11]  = {2, 4, 5, 8, 10, 11, 14, 17, 18, 19, 20};

    auto pack_band = [&](float *dst_row, const float *src_row, int k0, int kw, int vlo, int vhi) {
        int k1 = k0 + kw;
        int cl = std::clamp(vlo, k0, k1), ch = std::clamp(vhi, k0, k1);
        if (cl > k0) std::memset(dst_row, 0, size_t(cl - k0) * sizeof(float));
        if (ch > cl) std::memcpy(dst_row + (cl - k0), src_row + cl, size_t(ch - cl) * sizeof(float));
        if (k1 > ch) std::memset(dst_row + (ch - k0), 0, size_t(k1 - ch) * sizeof(float));
    };

    double bFoo3[8][9], bFvv3[8][9];
    float bgo4_3[8][81], bgv4_3[8][81], bgovov_3[8][81], bgoovv_3[8][81], bgovoo_3[8][81], bgovvv_3[8][81];
    double bFoo2[8][4], bFvv2[8][4];
    float bgo4_2[8][16], bgv4_2[8][16], bgovov_2[8][16], bgoovv_2[8][16], bgovoo_2[8][16], bgovvv_2[8][16];
    int b3_cnt = 0, b3_start = 0, b2_cnt = 0;

    double dE_fci = 0.0;
    double e_mp2_3_overlap = 0.0;
    double t_int_ms = stage_ms_out ? std::chrono::duration<double, std::milli>(clk_now() - t3).count() : 0.0;
    double t_cc_ms = 0.0, t_fci3_ms = 0.0, t_fci2_ms = 0.0, t_mp2_ms = 0.0;
    int fci3_it = 0, fci2_it = 0;

    auto flush_b3 = [&]() {
        if (b3_cnt == 0) return;
        auto x0 = clk_now();
        const double *pFoo[8], *pFvv[8];
        const float *pGo4[8], *pGv4[8], *pGovov[8], *pGoovv[8], *pGovoo[8], *pGovvv[8];
        for (int w = 0; w < b3_cnt; ++w) {
            pFoo[w] = bFoo3[w]; pFvv[w] = bFvv3[w];
            pGo4[w] = bgo4_3[w]; pGv4[w] = bgv4_3[w];
            pGovov[w] = bgovov_3[w]; pGoovv[w] = bgoovv_3[w];
            pGovoo[w] = bgovoo_3[w]; pGovvv[w] = bgovvv_3[w];
        }
        double emp2_3[8], efci_3[8];
        solve_window_ccsdt_simd8<3>(b3_cnt, pFoo, pFvv, pGo4, pGv4, pGovov, pGoovv, pGovoo, pGovvv,
                                    emp2_3, efci_3, flops, &fci3_it);
        for (int w = 0; w < b3_cnt; ++w) {
            int s = b3_start + w;
            dE_fci += (efci_3[w] - emp2_3[w]);
            if (kw_mp2 == 4 && s >= 1 && s <= m - 4) e_mp2_3_overlap += emp2_3[w];
        }
        b3_start += b3_cnt;
        b3_cnt = 0;
        if (stage_ms_out) t_fci3_ms += std::chrono::duration<double, std::milli>(clk_now() - x0).count();
    };

    auto flush_b2 = [&]() {
        if (b2_cnt == 0) return;
        auto x0 = clk_now();
        const double *pFoo[8], *pFvv[8];
        const float *pGo4[8], *pGv4[8], *pGovov[8], *pGoovv[8], *pGovoo[8], *pGovvv[8];
        for (int w = 0; w < b2_cnt; ++w) {
            pFoo[w] = bFoo2[w]; pFvv[w] = bFvv2[w];
            pGo4[w] = bgo4_2[w]; pGv4[w] = bgv4_2[w];
            pGovov[w] = bgovov_2[w]; pGoovv[w] = bgoovv_2[w];
            pGovoo[w] = bgovoo_2[w]; pGovvv[w] = bgovvv_2[w];
        }
        double emp2_2[8], efci_2[8];
        solve_window_ccsdt_simd8<2>(b2_cnt, pFoo, pFvv, pGo4, pGv4, pGovov, pGoovv, pGovoo, pGovvv,
                                    emp2_2, efci_2, flops, &fci2_it);
        for (int w = 0; w < b2_cnt; ++w) dE_fci -= (efci_2[w] - emp2_2[w]);
        b2_cnt = 0;
        if (stage_ms_out) t_fci2_ms += std::chrono::duration<double, std::milli>(clk_now() - x0).count();
    };

    for (int s = 0; s < n3w; ++s) {
        auto ti0 = clk_now();
        double *F_oo3 = bFoo3[b3_cnt], *F_vv3 = bFvv3[b3_cnt];
        float *g_o4_3 = bgo4_3[b3_cnt], *g_v4_3 = bgv4_3[b3_cnt];
        float *g_ovov_3 = bgovov_3[b3_cnt], *g_oovv_3 = bgoovv_3[b3_cnt];
        float *g_ovoo_3 = bgovoo_3[b3_cnt], *g_ovvv_3 = bgovvv_3[b3_cnt];
        int w_pairs[21];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                F_oo3[i * 3 + j] = F_oo_m[size_t(s + i) * m + (s + j)];
                F_vv3[i * 3 + j] = F_vv_m[size_t(s + i) * m + (s + j)];
                if (i <= j) {
                    w_pairs[oo_slot3[i][j]] = get_oo_pair(s + i, s + j);
                    w_pairs[6 + oo_slot3[i][j]] = get_vv_pair(s + i, s + j);
                }
                w_pairs[12 + i * 3 + j] = get_ov_pair(s + i, s + j);
            }
        }
        if (s == 0) {
            int x0 = pair_stride, x1 = 0, y0 = pair_stride, y1 = 0;
            for (int q = 0; q < 21; ++q) {
                int mu = w_pairs[q];
                if (p_lo[mu] < x0) x0 = p_lo[mu];
                if (p_hi[mu] > x1) x1 = p_hi[mu];
                if (y_lo[mu] < y0) y0 = y_lo[mu];
                if (y_hi[mu] > y1) y1 = y_hi[mu];
            }
            int k0 = std::max(x0, y0), k1 = std::min(x1, y1);
            int kw = k1 - k0;
            if (kw > 0) {
                for (int q = 0; q < 21; ++q) {
                    int mu = w_pairs[q];
                    pack_band(Xw_pack + size_t(q) * kw, X_compact + x_off[mu] - p_lo[mu], k0, kw, p_lo[mu], p_hi[mu]);
                    pack_band(Yw_pack + size_t(q) * kw, Y_compact + y_off[mu] - y_lo[mu], k0, kw, y_lo[mu], y_hi[mu]);
                }
                sgemm_nt(api, 21, 21, kw, 1.0f, Xw_pack, Yw_pack, 0.0f, G_21, flops);
            } else {
                std::memset(G_21, 0, sizeof(G_21));
            }
        } else {
            for (int a = 0; a < 10; ++a) {
                int rc = old_cur[a], rp = old_prev[a];
                for (int b = 0; b < 10; ++b) G_21[rc * 21 + old_cur[b]] = G_21_prev[rp * 21 + old_prev[b]];
            }
            int x0 = pair_stride, x1 = 0, y0 = pair_stride, y1 = 0;
            for (int a = 0; a < 11; ++a) {
                int mu = w_pairs[new_cur[a]];
                if (p_lo[mu] < x0) x0 = p_lo[mu];
                if (p_hi[mu] > x1) x1 = p_hi[mu];
            }
            for (int c = 0; c < 21; ++c) {
                int nu = w_pairs[c];
                if (y_lo[nu] < y0) y0 = y_lo[nu];
                if (y_hi[nu] > y1) y1 = y_hi[nu];
            }
            int k0 = std::max(x0, y0), k1 = std::min(x1, y1);
            int kw = k1 - k0;
            if (kw > 0) {
                for (int a = 0; a < 11; ++a) {
                    int mu = w_pairs[new_cur[a]];
                    pack_band(Xw_pack + size_t(a) * kw, X_compact + x_off[mu] - p_lo[mu], k0, kw, p_lo[mu], p_hi[mu]);
                }
                for (int c = 0; c < 21; ++c) {
                    int nu = w_pairs[c];
                    pack_band(Yw_pack + size_t(c) * kw, Y_compact + y_off[nu] - y_lo[nu], k0, kw, y_lo[nu], y_hi[nu]);
                }
                sgemm_nt(api, 11, 21, kw, 1.0f, Xw_pack, Yw_pack, 0.0f, G_new11, flops);
                for (int a = 0; a < 11; ++a) {
                    int r = new_cur[a];
                    for (int c = 0; c < 21; ++c) {
                        float val = G_new11[a * 21 + c];
                        G_21[r * 21 + c] = G_21[c * 21 + r] = val;
                    }
                }
            } else {
                for (int a = 0; a < 11; ++a) {
                    int r = new_cur[a];
                    for (int c = 0; c < 21; ++c) G_21[r * 21 + c] = G_21[c * 21 + r] = 0.0f;
                }
            }
        }

        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j) {
                int s_ij = oo_slot3[i][j], v_ij = 6 + s_ij;
                for (int k = i; k < 3; ++k) {
                    int l0 = (k == i) ? j : k;
                    for (int l = l0; l < 3; ++l) {
                        int s_kl = oo_slot3[k][l], v_kl = 6 + s_kl;
                        float voo = G_21[s_ij * 21 + s_kl];
                        g_o4_3[((i * 3 + j) * 3 + k) * 3 + l] = voo;
                        g_o4_3[((j * 3 + i) * 3 + k) * 3 + l] = voo;
                        g_o4_3[((i * 3 + j) * 3 + l) * 3 + k] = voo;
                        g_o4_3[((j * 3 + i) * 3 + l) * 3 + k] = voo;
                        g_o4_3[((k * 3 + l) * 3 + i) * 3 + j] = voo;
                        g_o4_3[((l * 3 + k) * 3 + i) * 3 + j] = voo;
                        g_o4_3[((k * 3 + l) * 3 + j) * 3 + i] = voo;
                        g_o4_3[((l * 3 + k) * 3 + j) * 3 + i] = voo;

                        float vvv = G_21[v_ij * 21 + v_kl];
                        g_v4_3[((i * 3 + j) * 3 + k) * 3 + l] = vvv;
                        g_v4_3[((j * 3 + i) * 3 + k) * 3 + l] = vvv;
                        g_v4_3[((i * 3 + j) * 3 + l) * 3 + k] = vvv;
                        g_v4_3[((j * 3 + i) * 3 + l) * 3 + k] = vvv;
                        g_v4_3[((k * 3 + l) * 3 + i) * 3 + j] = vvv;
                        g_v4_3[((l * 3 + k) * 3 + i) * 3 + j] = vvv;
                        g_v4_3[((k * 3 + l) * 3 + j) * 3 + i] = vvv;
                        g_v4_3[((l * 3 + k) * 3 + j) * 3 + i] = vvv;
                    }
                }
                for (int a = 0; a < 3; ++a) {
                    for (int b = a; b < 3; ++b) {
                        float voov = G_21[s_ij * 21 + (6 + oo_slot3[a][b])];
                        g_oovv_3[((i * 3 + j) * 3 + a) * 3 + b] = voov;
                        g_oovv_3[((j * 3 + i) * 3 + a) * 3 + b] = voov;
                        g_oovv_3[((i * 3 + j) * 3 + b) * 3 + a] = voov;
                        g_oovv_3[((j * 3 + i) * 3 + b) * 3 + a] = voov;
                    }
                }
            }
        }
        for (int ia = 0; ia < 9; ++ia) {
            const float *row_ia = G_21 + (12 + ia) * 21;
            for (int jb = ia; jb < 9; ++jb) {
                float v = row_ia[12 + jb];
                g_ovov_3[ia * 9 + jb] = g_ovov_3[jb * 9 + ia] = v;
            }
            for (int k = 0; k < 3; ++k) {
                for (int l = k; l < 3; ++l) {
                    float v = row_ia[oo_slot3[k][l]];
                    g_ovoo_3[(ia * 3 + k) * 3 + l] = g_ovoo_3[(ia * 3 + l) * 3 + k] = v;
                }
                for (int c = k; c < 3; ++c) {
                    float v = row_ia[6 + oo_slot3[k][c]];
                    g_ovvv_3[(ia * 3 + k) * 3 + c] = g_ovvv_3[(ia * 3 + c) * 3 + k] = v;
                }
            }
        }
        std::memcpy(govov_3_all + size_t(s) * 81, g_ovov_3, 81 * sizeof(float));

        if (s >= 1) {
            double *F_oo2 = bFoo2[b2_cnt], *F_vv2 = bFvv2[b2_cnt];
            float *g_o4_2 = bgo4_2[b2_cnt], *g_v4_2 = bgv4_2[b2_cnt];
            float *g_ovov_2 = bgovov_2[b2_cnt], *g_oovv_2 = bgoovv_2[b2_cnt];
            float *g_ovoo_2 = bgovoo_2[b2_cnt], *g_ovvv_2 = bgovvv_2[b2_cnt];
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    F_oo2[i * 2 + j] = F_oo3[i * 3 + j];
                    F_vv2[i * 2 + j] = F_vv3[i * 3 + j];
                    for (int a = 0; a < 2; ++a) {
                        for (int b = 0; b < 2; ++b) {
                            int p2 = ((i * 2 + j) * 2 + a) * 2 + b;
                            int p3 = ((i * 3 + j) * 3 + a) * 3 + b;
                            g_o4_2[p2] = g_o4_3[p3]; g_v4_2[p2] = g_v4_3[p3];
                            g_ovov_2[p2] = g_ovov_3[p3]; g_oovv_2[p2] = g_oovv_3[p3];
                            g_ovoo_2[p2] = g_ovoo_3[p3]; g_ovvv_2[p2] = g_ovvv_3[p3];
                        }
                    }
                }
            }
            ++b2_cnt;
        }
        ++b3_cnt;
        std::memcpy(G_21_prev, G_21, sizeof(G_21));
        auto ti1 = clk_now();
        if (stage_ms_out) t_int_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();

        if (b3_cnt == 8) flush_b3();
        if (b2_cnt == 8) flush_b2();
        auto tc1 = clk_now();
        if (stage_ms_out) t_cc_ms += std::chrono::duration<double, std::milli>(tc1 - ti1).count();
    }
    auto tf0 = clk_now();
    flush_b3();
    flush_b2();
    auto tf1 = clk_now();
    if (stage_ms_out) t_cc_ms += std::chrono::duration<double, std::milli>(tf1 - tf0).count();

    // Banded MP2(kw_mp2)
    double e_mp2_band = 0.0;
    {
        auto tm0 = clk_now();
        static constexpr int A4[5] = {0, 1, 2, 4, 8};
        static constexpr int B4[5] = {7, 11, 13, 14, 15};
        static constexpr int D4[2] = {3, 12};
        double bFoo4[8][16], bFvv4[8][16];
        float bgovov4[8][256];
        int b4_cnt = 0;

        auto dot_band_mp2 = [&](const float *a, const float *b, int k0, int k1) -> float {
            __m256 acc = _mm256_setzero_ps();
            int q = k0;
            for (; q + 8 <= k1; q += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + q), _mm256_loadu_ps(b + q), acc);
            float s_dot = hsum_ps(acc);
            for (; q < k1; ++q) s_dot += a[q] * b[q];
            return s_dot;
        };

        auto flush_b4 = [&](double sign_w) {
            if (b4_cnt == 0) return;
            const double *pFoo[8], *pFvv[8];
            const float *pGov[8];
            for (int w = 0; w < b4_cnt; ++w) { pFoo[w] = bFoo4[w]; pFvv[w] = bFvv4[w]; pGov[w] = bgovov4[w]; }
            e_mp2_band += sign_w * solve_window_mp2_simd8<4>(b4_cnt, pFoo, pFvv, pGov, flops);
            b4_cnt = 0;
        };

        for (int s = 0; s < n4w; ++s) {
            double *F_oo4 = bFoo4[b4_cnt], *F_vv4 = bFvv4[b4_cnt];
            float *g4 = bgovov4[b4_cnt];
            int ov4[16];
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    F_oo4[i * 4 + j] = F_oo_m[size_t(s + i) * m + (s + j)];
                    F_vv4[i * 4 + j] = F_vv_m[size_t(s + i) * m + (s + j)];
                    ov4[i * 4 + j] = get_ov_pair(s + i, s + j);
                }
            }
            const float *g3_0 = govov_3_all + size_t(s) * 81;
            const float *g3_1 = govov_3_all + size_t(s + 1) * 81;
            for (int i = 0; i < 3; ++i)
                for (int a = 0; a < 3; ++a)
                    for (int j = 0; j < 3; ++j)
                        for (int b = 0; b < 3; ++b) {
                            g4[(i * 4 + a) * 16 + (j * 4 + b)] = g3_0[(i * 3 + a) * 9 + (j * 3 + b)];
                            g4[((i + 1) * 4 + (a + 1)) * 16 + ((j + 1) * 4 + (b + 1))] = g3_1[(i * 3 + a) * 9 + (j * 3 + b)];
                        }
            for (int ai = 0; ai < 5; ++ai) {
                int u = A4[ai];
                int mu = ov4[u];
                const float *xm = X_compact + x_off[mu] - p_lo[mu];
                int xlo = p_lo[mu], xhi = p_hi[mu];
                for (int bi = 0; bi < 5; ++bi) {
                    int v = B4[bi];
                    int nu = ov4[v];
                    int k0 = std::max(xlo, y_lo[nu]), k1 = std::min(xhi, y_hi[nu]);
                    float val = 0.0f;
                    if (k0 < k1) {
                        val = dot_band_mp2(xm, Y_compact + y_off[nu] - y_lo[nu], k0, k1);
                        flops += 2LL * (k1 - k0);
                    }
                    g4[u * 16 + v] = g4[v * 16 + u] = val;
                }
            }
            for (int di = 0; di < 2; ++di) {
                int u = D4[di];
                int mu = ov4[u];
                const float *xm = X_compact + x_off[mu] - p_lo[mu];
                int xlo = p_lo[mu], xhi = p_hi[mu];
                if (xlo >= xhi) {
                    for (int v = 0; v < 16; ++v) g4[u * 16 + v] = g4[v * 16 + u] = 0.0f;
                    continue;
                }
                for (int v = 0; v < 16; ++v) {
                    int nu = ov4[v];
                    int k0 = std::max(xlo, y_lo[nu]), k1 = std::min(xhi, y_hi[nu]);
                    float val = 0.0f;
                    if (k0 < k1) {
                        val = dot_band_mp2(xm, Y_compact + y_off[nu] - y_lo[nu], k0, k1);
                        flops += 2LL * (k1 - k0);
                    }
                    g4[u * 16 + v] = g4[v * 16 + u] = val;
                }
            }
            ++b4_cnt;
            if (b4_cnt == 8) flush_b4(1.0);
        }
        flush_b4(1.0);
        e_mp2_band -= e_mp2_3_overlap;
        auto tm1 = clk_now();
        if (stage_ms_out) {
            t_mp2_ms = std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            t_cc_ms += t_mp2_ms;
        }
    }

    if (stage_ms_out) {
        stage_ms_out[3] = t_int_ms;
        stage_ms_out[4] = t_cc_ms;
        stage_ms_out[5] = energy;
        stage_ms_out[6] = e_mp2_band;
        stage_ms_out[7] = dE_fci;
        stage_ms_out[8] = double(scf_cycles);
        stage_ms_out[9] = double(n_fb);
        stage_ms_out[15] = double(flops - f_cc0);
        stage_ms_out[20] = t_fci3_ms;
        stage_ms_out[21] = t_fci2_ms;
        stage_ms_out[22] = t_mp2_ms;
        stage_ms_out[23] = double(fci3_it);
    }

    flops_out = flops;
    return energy + e_mp2_band + dE_fci;
}

} // namespace ifci
