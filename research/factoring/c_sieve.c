#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * L1-cache-blocked segmented Quadratic Sieve kernel (uint16 log accumulator).
 *
 * All offsets s1[i], s2[i] must lie in [0, primes[i]).
 * If s2[i] == s1[i] (or s2[i] < 0), prime i only contributes once per period.
 * Returns total number of surviving indices written to out_idx (up to max_out).
 * Returns -1 on allocation failure or invalid inputs.
 */
int siqs_sieve_blocked(
    int32_t sieve_len,
    int32_t block_size,
    int32_t n_primes,
    const int32_t *primes,
    const int32_t *s1,
    const int32_t *s2,
    const uint16_t *logp,
    int32_t num_segments,
    const uint16_t *seg_thresh,
    int32_t *out_idx,
    int32_t max_out
) {
    if (sieve_len <= 0 || block_size <= 0 || num_segments <= 0 || max_out < 0) {
        return -1;
    }
    if (n_primes < 0) {
        return -1;
    }

    uint16_t *buf = (uint16_t *)malloc((size_t)block_size * sizeof(uint16_t));
    int32_t *cur1 = NULL;
    int32_t *cur2 = NULL;
    if (!buf) {
        return -1;
    }
    if (n_primes > 0) {
        cur1 = (int32_t *)malloc((size_t)n_primes * sizeof(int32_t));
        cur2 = (int32_t *)malloc((size_t)n_primes * sizeof(int32_t));
        if (!cur1 || !cur2) {
            free(buf);
            free(cur1);
            free(cur2);
            return -1;
        }
        for (int32_t i = 0; i < n_primes; ++i) {
            int32_t p = primes[i];
            int32_t r1 = s1[i];
            int32_t r2 = s2[i];
            cur1[i] = r1;
            cur2[i] = (r2 >= 0 && r2 != r1) ? r2 : -1;
            (void)p;
        }
    }

    int32_t seg_len = sieve_len / num_segments;
    if (seg_len < 1) {
        seg_len = 1;
    }

    int32_t out_count = 0;
    for (int32_t b_start = 0; b_start < sieve_len; b_start += block_size) {
        int32_t blen = sieve_len - b_start;
        if (blen > block_size) {
            blen = block_size;
        }
        memset(buf, 0, (size_t)blen * sizeof(uint16_t));

        for (int32_t i = 0; i < n_primes; ++i) {
            int32_t p = primes[i];
            uint16_t lp = logp[i];

            int32_t pos = cur1[i];
            while (pos < blen) {
                buf[pos] += lp;
                pos += p;
            }
            cur1[i] = pos - blen;

            int32_t pos2 = cur2[i];
            if (pos2 >= 0) {
                while (pos2 < blen) {
                    buf[pos2] += lp;
                    pos2 += p;
                }
                cur2[i] = pos2 - blen;
            }
        }

        /* Collect survivors per segment boundaries intersecting [b_start, b_start + blen) */
        int32_t offset = 0;
        while (offset < blen) {
            int32_t abs_pos = b_start + offset;
            int32_t seg = abs_pos / seg_len;
            if (seg >= num_segments) {
                seg = num_segments - 1;
            }
            int32_t seg_end = (seg == num_segments - 1) ? sieve_len : (seg + 1) * seg_len;
            int32_t chunk_end = seg_end - b_start;
            if (chunk_end > blen) {
                chunk_end = blen;
            }
            uint16_t thresh = seg_thresh[seg];
            for (int32_t j = offset; j < chunk_end; ++j) {
                if (buf[j] >= thresh) {
                    if (out_count < max_out) {
                        out_idx[out_count++] = b_start + j;
                    }
                }
            }
            offset = chunk_end;
        }
    }

    free(buf);
    free(cur1);
    free(cur2);
    return out_count;
}
