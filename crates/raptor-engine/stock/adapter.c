// The only code that knows the pinned llama.cpp C struct layouts. The engine
// passes borrowed buffers and owns each opaque session until stock_close.
#include <llama.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
struct session {
    struct llama_model *model;
    struct llama_context *ctx;
    struct llama_batch_ext *batch;
    struct llama_context *head;
    struct llama_batch_ext *draft;
    struct llama_sampler *greedy;
    int width;
    uint32_t rows;
    uint32_t verify_start;
    uint32_t verify_count;
    ggml_backend_dev_t devices[2];
    struct llama_model_tensor_buft_override *rules;
    char (*patterns)[80];
};

static ggml_backend_reg_t vk;
static ggml_backend_reg_t cpu;

// Registration is process-wide. The caller serializes registration and model
// creation. CPU sessions need neither the Vulkan loader nor an installed ICD.
API int stock_init_cpu(const char *cpu_path) {
    if (!cpu_path) return -1;
    cpu = ggml_backend_load(cpu_path);
    if (!cpu || !ggml_backend_reg_dev_count(cpu)) return -1;
    llama_backend_init();
    return 1386502;
}

API int stock_enable_vulkan(const char *vk_path) {
    if (!cpu || !vk_path) return -2;
    if (vk) return 1386502;
    vk = ggml_backend_load(vk_path);
    if (!vk || !ggml_backend_reg_dev_count(vk)) {
        vk = NULL;
        return -2;
    }
    return 1386502;
}

API int stock_init(const char *cpu_path, const char *vk_path) {
    int rc = stock_init_cpu(cpu_path);
    return rc < 0 ? rc : stock_enable_vulkan(vk_path);
}

API const char *stock_device(uint32_t i) {
    if (!vk || i >= ggml_backend_reg_dev_count(vk)) return NULL;
    return ggml_backend_dev_description(ggml_backend_reg_dev_get(vk, i));
}

API void stock_close(struct session *s) {
    if (!s) return;
    if (s->greedy) llama_sampler_free(s->greedy);
    if (s->draft) llama_batch_ext_free(s->draft);
    if (s->head) llama_free(s->head);
    if (s->batch) llama_batch_ext_free(s->batch);
    if (s->ctx) llama_free(s->ctx);
    if (s->model) llama_model_free(s->model);
    free(s->patterns);
    free(s->rules);
    free(s);
}

API struct session *stock_open(const char *path, uint32_t gpu, uint32_t ctx,
        uint32_t batch, int32_t vocab, uint32_t host_layers, int *width, int *error) {
    *error = 1;
    const bool cpu_only = gpu == UINT32_MAX;
    if (!cpu || (cpu_only ? host_layers != 0 : !stock_device(gpu)) ||
            !ctx || ctx > INT32_MAX || !batch || batch > INT32_MAX || vocab <= 0 ||
            host_layers >= llama_max_tensor_buft_overrides()) return NULL;
    struct session *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    if (!cpu_only) s->devices[0] = ggml_backend_reg_dev_get(vk, gpu);
    struct llama_model_params model = llama_model_default_params();
    model.devices = s->devices;
    model.n_gpu_layers = cpu_only ? 0 : -1;
    model.load_mode = LLAMA_LOAD_MODE_MMAP;
    model.lazy_mode = LLAMA_LAZY_MODE_ON;
    model.split_mode = LLAMA_SPLIT_MODE_NONE;
    model.main_gpu = cpu_only ? -1 : 0;
    model.load_mtp = *width != 0;
    if (host_layers) {
        s->rules = calloc(host_layers + 1, sizeof(*s->rules));
        s->patterns = calloc(host_layers, sizeof(*s->patterns));
        if (!s->rules || !s->patterns) goto fail;
        ggml_backend_buffer_type_t host = ggml_backend_dev_buffer_type(ggml_backend_reg_dev_get(cpu, 0));
        for (uint32_t i = 0; i < host_layers; i++) {
            snprintf(s->patterns[i], sizeof(*s->patterns), "^blk\\.%u\\.ffn_.*_exps\\.weight$", i);
            s->rules[i].pattern = s->patterns[i];
            s->rules[i].buft = host;
        }
        model.tensor_buft_overrides = s->rules;
    }
    *error = 2;
    s->model = llama_model_load_from_file(path, model);
    if (!s->model) goto fail;
    *error = 3;
    if (llama_vocab_n_tokens(llama_model_get_vocab(s->model)) != vocab ||
            llama_model_has_encoder(s->model) || !llama_model_has_decoder(s->model)) goto fail;
    struct llama_context_params params = llama_context_default_params();
    params.n_ctx = ctx;
    params.n_batch = batch;
    params.n_ubatch = batch;
    params.n_seq_max = 1;
    if (cpu_only) {
        params.offload_kqv = false;
        params.op_offload = false;
    }
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    const bool mtp = model.load_mtp && llama_model_n_layer_nextn(s->model) == 1;
    params.n_rs_seq = mtp ? 1 : 0;
    *error = 4;
    s->ctx = llama_init_from_model(s->model, params);
    if (!s->ctx || llama_n_ctx_seq(s->ctx) < ctx || llama_n_batch(s->ctx) < batch ||
            !llama_get_memory(s->ctx)) goto fail;
    s->batch = llama_batch_ext_init(s->ctx);
    if (!s->batch) goto fail;
    *width = 0;
    if (mtp) {
        *error = 5;
        if (llama_n_rs_seq(s->ctx) < 1) goto fail;
        params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        params.ctx_other = s->ctx;
        params.n_rs_seq = 0;
        s->head = llama_init_from_model(s->model, params);
        if (!s->head || !llama_get_memory(s->head)) goto fail;
        s->width = llama_model_n_embd_nextn(s->model);
        s->draft = llama_batch_ext_init(s->head);
        s->greedy = llama_sampler_init_greedy();
        if (!s->draft || !s->greedy || s->width <= 0 || s->width > 1048576) goto fail;
        llama_set_embeddings_nextn(s->ctx, true, false);
        *width = s->width;
    }
    *error = 0;
    return s;
fail:
    stock_close(s);
    return NULL;
}

// CPU kernels (including CPU expert work in mixed graphs) can poll a request
// during a submission. Drain before the caller releases the old callback data.
API void stock_control(struct session *s, ggml_abort_callback stop, void *request) {
    llama_synchronize(s->ctx);
    if (s->head) llama_synchronize(s->head);
    llama_set_abort_callback(s->ctx, stop, request);
    if (s->head) llama_set_abort_callback(s->head, stop, request);
}

API void stock_reset(struct session *s) {
    llama_memory_clear(llama_get_memory(s->ctx), false);
    if (s->head) llama_memory_clear(llama_get_memory(s->head), false);
    s->rows = 0;
    s->verify_count = 0;
}

static int evaluate(struct session *s, const uint32_t *tokens, uint32_t n, uint32_t start,
        float *out, uint32_t vocab, float *first, float *const *rows) {
    s->verify_count = 0;
    if (!tokens || !n || n > llama_n_batch(s->ctx) || start + (uint64_t)n > llama_n_ctx_seq(s->ctx)) return -100;
    if ((uint32_t)llama_vocab_n_tokens(llama_model_get_vocab(s->model)) != vocab) return -101;
    if (first && (n != 2 || !s->head)) return -105;
    llama_batch_ext_clear(s->batch);
    for (uint32_t i = 0; i < n; i++) {
        if (tokens[i] >= vocab || (rows && !rows[i])) return -102;
        int32_t row = llama_batch_ext_add_token(s->batch, 0, (llama_token)tokens[i]);
        llama_pos pos = (llama_pos)(start + i);
        if (row < 0 || !llama_batch_ext_set_pos(s->batch, row, &pos) ||
                !llama_batch_ext_set_output_logits(s->batch, row, rows || first || (out && i+1 == n))) return -103;
    }
    int result = llama_process(s->ctx, LLAMA_PROCESS_TYPE_DECODE, s->batch);
    if (result) return result;
    s->rows = n;
    if (rows) {
        for (uint32_t i = 0; i < n; i++) {
            const float *row = llama_get_logits_ith(s->ctx, (int32_t)i);
            if (!row) return -104;
            memcpy(rows[i], row, sizeof(float)*vocab);
        }
        s->verify_start = start;
        s->verify_count = n;
    }
    if (first) {
        const float *row = llama_get_logits_ith(s->ctx, 0);
        if (!row) return -104;
        memcpy(first, row, sizeof(float)*vocab);
    }
    if (out) {
        const float *row = llama_get_logits_ith(s->ctx, -1);
        if (!row) return -104;
        memcpy(out, row, sizeof(float)*vocab);
    }
    return 0;
}

API int stock_decode(struct session *s, const uint32_t *tokens, uint32_t n, uint32_t start,
        float *out, uint32_t vocab, float *first) {
    return evaluate(s, tokens, n, start, out, vocab, first, NULL);
}

// A suffix can be removed losslessly only while all preceding KV rows remain
// resident. Recurrent, hybrid and sliding-window graphs need separate rules.
API int stock_can_verify(struct session *s) {
    return !s->head && !llama_model_is_recurrent(s->model) &&
        !llama_model_is_hybrid(s->model) && llama_model_n_swa(s->model) == 0;
}

API int stock_verify(struct session *s, const uint32_t *tokens, uint32_t n, uint32_t start,
        float *const *rows, uint32_t vocab) {
    if (!rows || n < 2 || !stock_can_verify(s)) return -106;
    return evaluate(s, tokens, n, start, NULL, vocab, NULL, rows);
}

API int stock_trim(struct session *s, uint32_t end) {
    if (end <= s->verify_start || end - s->verify_start >= s->verify_count) return -1;
    s->verify_count = 0;
    s->rows = 0;
    return llama_memory_seq_rm(llama_get_memory(s->ctx), 0, end, -1) ? 0 : -2;
}

// Keep unmasked trunk states for the prompt tail and both verification rows.
// The embedding width can differ from the ordinary token embedding dimension.
API int stock_hidden(struct session *s, float *out, int width, uint32_t n) {
    if (!out || !s->head || width != s->width || !n || n > s->rows) return -1;
    const float *rows = llama_get_embeddings_nextn(s->ctx);
    if (!rows) return -2;
    memcpy(out, rows + (size_t)(s->rows - n)*width, sizeof(float)*width*n);
    return 0;
}

API int stock_rollback(struct session *s, uint32_t end) {
    if (!s->head || s->rows != 2) return -1;
    s->rows = 0;
    return llama_memory_seq_rm(llama_get_memory(s->ctx), 0, end, -1) ? 0 : -2;
}

API int stock_predict(struct session *s, const uint32_t *ids, uint32_t n, uint32_t start,
        const float *states, int width, uint32_t *pick) {
    if (!ids || !states || !s->head || width != s->width || !n || n > llama_n_batch(s->head) ||
            start + (uint64_t)n > llama_n_ctx_seq(s->head)) return -1;
    // A fresh draft stream starts at zero even after a cached target prefix.
    if (start == 0) llama_memory_clear(llama_get_memory(s->head), false);
    llama_batch_ext_clear(s->draft);
    const uint32_t vocab = (uint32_t)llama_vocab_n_tokens(llama_model_get_vocab(s->model));
    for (uint32_t i=0; i<n; i++) {
        if (ids[i] >= vocab) return -1;
        int32_t row = llama_batch_ext_add_token(s->draft, 0, (llama_token)ids[i]);
        llama_pos pos = (llama_pos)(start+i);
        struct llama_embd state = { states + (size_t)i*width, 1, (size_t)width };
        if (row < 0 || !llama_batch_ext_set_embd_state(s->draft, row, state) ||
                !llama_batch_ext_set_pos(s->draft, row, &pos) ||
                !llama_batch_ext_set_output_logits(s->draft, row, pick && i+1 == n)) return -2;
    }
    int rc = llama_process(s->head, LLAMA_PROCESS_TYPE_DECODE, s->draft);
    if (rc) return rc;
    if (pick) {
        llama_token token = llama_sampler_sample(s->greedy, s->head, -1);
        if (token < 0) return -3;
        *pick = (uint32_t)token;
    }
    return 0;
}
