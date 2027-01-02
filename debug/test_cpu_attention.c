/* Compare BLAS self-attention and joint attention with a scalar reference. */
#undef NDEBUG
#include <assert.h>
#include "../iris_transformer_flux.c"

static void check(int heads, int dim, int image, int text) {
    int seq = image + text, hidden = heads * dim;
    size_t count = (size_t)seq * hidden;
    iris_transformer_flux_t *tf = calloc(1, sizeof(*tf));
    assert(tf);
    tf->num_heads = heads;
    tf->head_dim = dim;
    tf->hidden_size = hidden;
    tf->mlp_hidden = 3 * hidden;
    assert(ensure_work_buffers(tf, seq) == 0);
    assert(ensure_attn_scores(tf, image, text) == 0);
    int tile = seq < ATTN_TILE_ROWS ? seq : ATTN_TILE_ROWS;
    assert(tf->attn_scores_alloc == (size_t)tf->attn_workers * tile * seq * sizeof(float));

    float *q = tf->single_q, *k = tf->single_k, *v = tf->single_v;
    float *out = tf->single_attn_out;
    for (size_t i = 0; i < count; i++) {
        q[i] = ((int)(i * 13 % 47) - 23) / 17.f;
        k[i] = ((int)(i * 11 % 31) - 15) / 13.f;
        v[i] = ((int)(i * 7 % 23) - 11) / 9.f;
        out[i] = 100.f;
    }
    if (text) {
        int off = text * hidden;
        joint_attention(out + off, out, q + off, k + off, v + off,
                        q, k, v, image, text, heads, dim, tf);
    } else {
        mha_forward(out, q, k, v, seq, heads, dim, tf);
    }

    for (int r = 0; r < seq; r++) {
        for (int h = 0; h < heads; h++) {
            double sum[dim], norm = 0;
            memset(sum, 0, sizeof(sum));
            int row = r * hidden + h * dim;
            for (int j = 0; j < seq; j++) {
                int key = j * hidden + h * dim;
                double dot = 0;
                for (int d = 0; d < dim; d++) dot += (double)q[row+d] * k[key+d];
                double weight = exp(dot / sqrt(dim));
                norm += weight;
                for (int d = 0; d < dim; d++) sum[d] += weight * v[key+d];
            }
            for (int d = 0; d < dim; d++)
                assert(fabs(out[row+d] - sum[d] / norm) < 1e-5);
        }
    }
    iris_transformer_free_flux(tf);
}

int main(void) {
    check(1, 128, 17, 0);
    check(5, 16, ATTN_TILE_ROWS, 0);
    check(5, 16, ATTN_TILE_ROWS + 1, 0);
    check(5, 16, ATTN_TILE_ROWS + 19, 48);
    check(2, 8, 7, ATTN_TILE_ROWS + 3);
#ifdef IRIS_CPU_AUTO_THREADS
    assert(!iris_cpu_auto_workers);
    int threads = openblas_get_num_threads();
    iris_cpu_auto_workers = threads * 2;
    check(5, 16, ATTN_TILE_ROWS + 1, 0);
    assert(openblas_get_num_threads() == threads);
    check(5, 16, ATTN_TILE_ROWS + 19, 48);
    assert(openblas_get_num_threads() == threads);
#endif
    puts("Tiled CPU self-attention and joint attention passed");
    return 0;
}
