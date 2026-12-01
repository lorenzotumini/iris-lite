/* Write a local INT8 sidecar for FLUX.2 projections. */
#include "iris_safetensors.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    const safetensor_t *tensor;
    const unsigned char *data;
} projection;

static int selected_projection(const char *name, int double_mlp) {
    int block, suffix = 0;
    if (sscanf(name, "single_transformer_blocks.%d.attn.%n", &block, &suffix) == 1 &&
        suffix && block >= 0)
        return strcmp(name + suffix, "to_qkv_mlp_proj.weight") == 0 ||
               strcmp(name + suffix, "to_out.weight") == 0;
    suffix = 0;
    if (!double_mlp ||
        sscanf(name, "transformer_blocks.%d.%n", &block, &suffix) != 1 ||
        !suffix || block < 0) return 0;
    const char *layer = name + suffix;
    return strcmp(layer, "ff.linear_in.weight") == 0 ||
           strcmp(layer, "ff.linear_out.weight") == 0 ||
           strcmp(layer, "ff_context.linear_in.weight") == 0 ||
           strcmp(layer, "ff_context.linear_out.weight") == 0;
}

static float read_bf16(const unsigned char *data) {
    uint16_t half;
    float value;
    memcpy(&half, data, sizeof(half));
    uint32_t bits = (uint32_t)half << 16;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int write_projection(FILE *out, const projection *p) {
    size_t rows = p->tensor->shape[0];
    size_t cols = p->tensor->shape[1];
    int8_t *row = malloc(cols);
    float *scales = malloc(rows * sizeof(float));
    if (!row || !scales) { free(row); free(scales); return 0; }
    int ok = 1;
    for (size_t r = 0; r < rows; r++) {
        const unsigned char *input = p->data + r * cols * sizeof(uint16_t);
        float max_abs = 0.0f;
        for (size_t c = 0; c < cols; c++) {
            float value = read_bf16(input + c * sizeof(uint16_t));
            if (!isfinite(value)) { ok = 0; break; }
            max_abs = fmaxf(max_abs, fabsf(value));
        }
        if (!ok) break;
        float scale = max_abs / 127.0f;
        if (scale == 0.0f) scale = 1.0f;
        scales[r] = scale;
        for (size_t c = 0; c < cols; c++) {
            int q = (int)lrintf(read_bf16(input + c * sizeof(uint16_t)) / scale);
            row[c] = (int8_t)(q < -127 ? -127 : q > 127 ? 127 : q);
        }
        if (fwrite(row, 1, cols, out) != cols) { ok = 0; break; }
    }
    if (ok) ok = fwrite(scales, sizeof(float), rows, out) == rows;
    free(row);
    free(scales);
    return ok;
}

static int write_sidecar(FILE *out, safetensors_file_t **files, int file_count,
                         const projection *weights, size_t count) {
    char *header = NULL;
    size_t size = 0;
    FILE *json = open_memstream(&header, &size);
    if (!json) return 0;
    size_t offset = (size_t)file_count * sizeof(files[0]->file_id);
    fprintf(json, "{\"%s\":{\"dtype\":\"I64\",\"shape\":[%d,%d],\"data_offsets\":[0,%zu]}",
            IRIS_INT8_SOURCE_TENSOR, file_count, SAFETENSORS_FILE_ID_WORDS, offset);
    for (size_t i = 0; i < count; i++) {
        const safetensor_t *t = weights[i].tensor;
        size_t rows = t->shape[0], cols = t->shape[1];
        size_t end = offset + rows * cols;
        fprintf(json, ",\"%s\":{\"dtype\":\"I8\",\"shape\":[%zu,%zu],\"data_offsets\":[%zu,%zu]}"
                      ",\"%s.scale\":{\"dtype\":\"F32\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]}",
                t->name, rows, cols, offset, end,
                t->name, rows, end, end + rows * sizeof(float));
        offset = end + rows * sizeof(float);
    }
    fputc('}', json);
    int ok = !ferror(json);
    if (fclose(json) != 0) ok = 0;
    size_t padding = (8 - size % 8) % 8;
    uint64_t header_size = size + padding;
    if (ok)
        ok = fwrite(&header_size, sizeof(header_size), 1, out) == 1 &&
             fwrite(header, 1, size, out) == size &&
             fwrite("        ", 1, padding, out) == padding;
    free(header);
    for (int i = 0; ok && i < file_count; i++)
        ok = fwrite(files[i]->file_id, sizeof(files[i]->file_id), 1, out) == 1;
    for (size_t i = 0; ok && i < count; i++)
        ok = write_projection(out, &weights[i]);
    return ok;
}

int main(int argc, char **argv) {
    const char *command = argv[0];
    int double_mlp = argc > 1 && strcmp(argv[1], "--double-mlp") == 0;
    if (double_mlp) { argv++; argc--; }
    if (argc < 3) {
        fprintf(stderr, "Usage: %s [--double-mlp] OUTPUT.safetensors TRANSFORMER.safetensors [MORE_SHARDS...]\n",
                command);
        return 2;
    }
    if (access(argv[1], F_OK) == 0) {
        fprintf(stderr, "Output already exists: %s\n", argv[1]);
        return 1;
    }
    int file_count = argc - 2;
    safetensors_file_t **files = calloc((size_t)file_count, sizeof(*files));
    if (!files) return 1;
    projection weights[(SAFETENSORS_MAX_TENSORS - 1) / 2];
    size_t count = 0;
    int ok = 1;
    for (int i = 0; ok && i < file_count; i++) {
        files[i] = safetensors_open(argv[i + 2]);
        if (!files[i]) { ok = 0; break; }
        for (int j = 0; j < files[i]->num_tensors; j++) {
            const safetensor_t *t = &files[i]->tensors[j];
            if (!selected_projection(t->name, double_mlp)) continue;
            const void *data = safetensors_data(files[i], t);
            if (!data || t->dtype != DTYPE_BF16 || t->ndim != 2 ||
                t->shape[0] <= 0 || t->shape[0] > INT_MAX ||
                t->shape[1] <= 0 || t->shape[1] > INT_MAX || t->shape[1] % 4 ||
                t->data_size != (size_t)t->shape[0] * t->shape[1] * sizeof(uint16_t) ||
                count == sizeof(weights) / sizeof(weights[0])) {
                fprintf(stderr, "Unsupported projection: %s\n", t->name);
                ok = 0;
                break;
            }
            weights[count++] = (projection){t, data};
        }
    }
    if (ok && !count) {
        fprintf(stderr, "No matching FLUX.2 projections found.\n");
        ok = 0;
    }
    if (ok) {
        char *temp = malloc(strlen(argv[1]) + sizeof(".tmp.XXXXXX"));
        if (!temp) ok = 0;
        else {
            sprintf(temp, "%s.tmp.XXXXXX", argv[1]);
            int fd = mkstemp(temp);
            FILE *out = fd >= 0 ? fdopen(fd, "wb") : NULL;
            ok = out && write_sidecar(out, files, file_count, weights, count);
            if (out) {
                if (fclose(out) != 0) ok = 0;
            } else if (fd >= 0) close(fd);
            if (ok && link(temp, argv[1]) != 0) {
                perror("publish INT8 sidecar");
                ok = 0;
            }
            if (fd >= 0) unlink(temp);
            free(temp);
            if (!ok) fprintf(stderr, "Could not write sidecar: %s\n", argv[1]);
        }
    }
    for (int i = 0; i < file_count; i++)
        if (files[i]) safetensors_close(files[i]);
    free(files);
    if (ok) printf("Packed %zu INT8 projection matrices in %s\n", count, argv[1]);
    return ok ? 0 : 1;
}
