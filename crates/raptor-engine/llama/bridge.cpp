// C boundary for the pinned llama.cpp common API. One context per Raptor
// executor. The only target selection here is the optional greedy reduction.
#include "common.h"
#include "log.h"
#include "llama-ext.h"
#include "speculative.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
thread_local char error[512];

template<class F> int guard(F fn) noexcept {
    try {
        return fn();
    } catch (const std::exception & e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
    } catch (...) {
        std::snprintf(error, sizeof(error), "unknown llama.cpp exception");
    }
    return -1;
}

void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

struct Engine {
    common_params params;
    common_init_result_ptr target;
    common_speculative_init_result_ptr draft;
    common_speculative_ptr spec;
    llama_tokens history;
    std::string device;
    int vocab = 0;
    int output_rows = 0;
    bool begun = false;
    int pending = -1;

    llama_context * ctx() { return target->context(); }

    void position(int pos) {
        require(pos >= 0 && size_t(pos) <= history.size(), "non-contiguous llama.cpp position");
        if (pos == 0) {
            llama_memory_clear(llama_get_memory(ctx()), true);
            if (draft) llama_memory_clear(llama_get_memory(draft->context()), true);
            begun = false;
        } else {
            if (pending >= 0) {
                require(pos >= pending, "invalid DFlash rollback");
                common_speculative_accept(spec.get(), 0, pos - pending);
            }
            if (size_t(pos) < history.size()) {
                require(llama_memory_seq_rm(llama_get_memory(ctx()), 0, pos, -1), "target rollback failed");
                if (draft) require(llama_memory_seq_rm(llama_get_memory(draft->context()), 0, pos, -1), "draft rollback failed");
            }
        }
        pending = -1;
        history.resize(pos);
    }
};
}

API unsigned rll_abi() { return 2; }
API const char * rll_error() { return error; }
API const char * rll_device(Engine * e) { return e->device.c_str(); }
API void rll_close(Engine * e) { delete e; }

// Called only between requests. Return the evaluated history shared by both
// live KV stores. The previous verification may still include rejected rows.
API int rll_history(Engine * e, const uint32_t ** ids) {
    return guard([&]() {
        *ids = nullptr;
        const int n = e->pending >= 0 ? e->pending : int(e->history.size());
        if (n <= 0) return 0;
        auto covers = [n](llama_context * ctx) {
            auto mem = llama_get_memory(ctx);
            return mem && llama_memory_seq_pos_min(mem, 0) == 0 &&
                   llama_memory_seq_pos_max(mem, 0) >= n - 1;
        };
        if (!covers(e->ctx()) || (e->draft && !covers(e->draft->context()))) return 0;
        e->position(n);
        e->begun = false;
        *ids = reinterpret_cast<const uint32_t *>(e->history.data());
        return n;
    });
}

#ifdef RAPTOR_LLAMA_SHORTLIST
API void rll_shortlist(Engine * e, uint32_t limit) {
    if (e->draft) llama_dflash_shortlist(e->draft->context(), limit);
}
#endif

API int rll_open(Engine ** out, const char * model, const char * draft, const char * vendor,
                 const char * pci, int context, int vocab, int depth, uint64_t * bytes) {
    return guard([&]() {
        static std::once_flag once;
        std::call_once(once, [] {
            if (!std::getenv("RAPTOR_LLAMA_VERBOSE")) {
                // common has its own asynchronous logger. Its startup messages
                // must not split Raptor CLI measurement lines on stderr.
                common_log_set_verbosity_thold(LOG_LEVEL_WARN);
                auto log = [](ggml_log_level level, const char * text, void *) {
                    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN)
                        std::fputs(text, stderr);
                };
                llama_log_set(log, nullptr);
                ggml_log_set(log, nullptr);
            }
            llama_backend_init();
        });
        ggml_backend_dev_t selected = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
            const char * name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
            if (std::strcmp(name, vendor) != 0) continue;
            ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(dev, &props);
            if (pci && props.device_id && std::strcmp(pci, props.device_id) != 0) continue;
            require(!selected, "ambiguous GPU selection, specify a single visible GPU");
            selected = dev;
        }
        require(selected, "requested GPU missing from llama.cpp runtime");
        auto e = std::make_unique<Engine>();
        e->device = ggml_backend_dev_description(selected);
        e->vocab = vocab;
        auto & p = e->params;
        p.devices = {selected, nullptr};
        p.model.path = model;
        p.n_gpu_layers = 999;
        p.fit_params = false;
        p.offline = true;
        p.warmup = false;
        p.n_ctx = context;
        p.n_batch = p.n_ubatch = 512;
        p.n_parallel = 1;
        p.cpuparams.n_threads = p.cpuparams_batch.n_threads = 8;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        p.n_outputs_max = p.n_outputs_max_per_seq = depth + 1;
        auto & d = p.speculative.draft;
        if (draft) {
            p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
            d.ctx_paired = true;
            d.mparams.path = draft;
            d.devices = p.devices;
            d.n_gpu_layers = 999;
            d.cpuparams = p.cpuparams;
            d.cpuparams_batch = p.cpuparams_batch;
            d.n_max = depth;
        }
        e->target = common_init_from_params(p);
        require(e->target && e->target->model() && e->ctx(), "llama.cpp target initialization failed");
        auto m = e->target->model();
        require(llama_vocab_n_tokens(llama_model_get_vocab(m)) == vocab, "target vocabulary mismatch");
        require(!llama_model_is_recurrent(m) && !llama_model_is_hybrid(m), "requires a transformer target");
        if (draft) {
            auto dp = common_base_params_to_speculative(p);
            e->draft = common_speculative_init_from_params(dp, m, e->ctx());
            require(e->draft && e->draft->context() && e->draft->model(), "DFlash2 context initialization failed");
            require(llama_model_dflash_variant(e->draft->model()) == LLAMA_DFLASH_VARIANT_DFLASH2 &&
                    llama_model_n_embd(e->draft->model()) == llama_model_n_embd(m), "incompatible DFlash2 checkpoint");
            d.ctx_tgt = e->ctx();
            d.ctx_dft = e->draft->context();
            e->spec.reset(common_speculative_init(p.speculative, 1));
            require(bool(e->spec), "DFlash2 initialization failed");
        }
        auto measure = [&](llama_context * ctx, int offset) {
            for (auto & [type, alloc] : llama_get_memory_breakdown(ctx)) {
                if (ggml_backend_buft_get_device(type) != selected || ggml_backend_buft_is_host(type)) continue;
                bytes[offset]     += alloc.model;
                bytes[offset + 1] += alloc.context;
                bytes[offset + 2] += alloc.compute;
            }
            require(bytes[offset] > 0, "no weights allocated on selected GPU");
        };
        measure(e->ctx(), 0);
        if (draft) measure(e->draft->context(), 3);
        common_log_flush(common_log_main());
        *out = e.release();
        return 0;
    });
}

// Decode a prompt chunk (one output) or a verification block (all outputs).
static int decode(Engine * e, int pos, const uint32_t * ids, int count, int rows, float * logits, uint32_t * picks) {
    return guard([&]() {
        require(count > 0 && count <= 512 && (rows == 1 || rows == count), "bad batch size");
        e->output_rows = 0;
        e->position(pos);
        common_batch batch(e->ctx());
        for (int j = 0; j < count; ++j) {
            require(ids[j] < unsigned(e->vocab), "token outside vocabulary");
            batch.add(ids[j], pos + j, 0, j >= count - rows);
        }
        int status;
#ifdef RAPTOR_LLAMA_DEVICE_GREEDY
        if (picks) {
            status = llama_process_greedy(e->ctx(), batch.get(), picks, count);
        } else
#endif
        {
            status = llama_process(e->ctx(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        }
        require(status == 0, "llama.cpp decode failed");
        if (e->spec) require(common_speculative_process(e->spec.get(), batch), "DFlash2 feature injection failed");
        if (logits) {
            for (int j = 0; j < rows; ++j) {
                const float * src = llama_get_logits_ith(e->ctx(), count - rows + j);
                require(src, "missing target logits");
                std::copy_n(src, e->vocab, logits + size_t(j) * e->vocab);
            }
        }
        e->output_rows = picks ? 0 : rows;
        e->history.insert(e->history.end(), ids, ids + count);
        if (e->spec && rows > 1) e->pending = pos + 1;
        return 0;
    });
}

API int rll_decode(Engine * e, int pos, const uint32_t * ids, int count, int rows, float * logits) {
    return decode(e, pos, ids, count, rows, logits, nullptr);
}

#ifdef RAPTOR_LLAMA_DEVICE_GREEDY
// A bridge linked against stock llama.cpp omits this optional ABI entry.
API int rll_greedy(Engine * e, int pos, const uint32_t * ids, int count, uint32_t * picks) {
    return decode(e, pos, ids, count, count, nullptr, picks);
}
#endif

// Borrow llama.cpp's contiguous output buffer. All rows in a verification
// batch have logits. No pointer survives a subsequent operation on the handle.
API int rll_rows(Engine * e, int rows, float ** out) {
    return guard([&]() {
        require(rows == e->output_rows && rows > 1, "verification row count mismatch");
        *out = llama_get_logits(e->ctx());
        require(*out, "missing verification logits");
        return 0;
    });
}

API int rll_propose(Engine * e, int pos, uint32_t anchor, uint32_t * tokens, int cap) {
    return guard([&]() {
        require(e->spec && cap > 0 && anchor < unsigned(e->vocab), "bad draft request");
        e->position(pos);
        if (!e->begun) {
            common_speculative_begin(e->spec.get(), 0, e->history);
            e->begun = true;
        }
        llama_tokens proposal;
        auto & q = common_speculative_get_draft_params(e->spec.get(), 0);
        q = {true, cap, pos, llama_token(anchor), &e->history, &proposal};
        common_speculative_draft(e->spec.get());
        q = {};
        require(llama_memory_seq_rm(llama_get_memory(e->draft->context()), 0, pos, -1), "draft rewind failed");
        const int n = std::min(cap, int(proposal.size()));
        std::copy_n(proposal.data(), n, tokens);
        return n;
    });
}
