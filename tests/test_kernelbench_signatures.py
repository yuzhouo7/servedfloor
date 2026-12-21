"""Call-signature conformance of the AITER / vLLM entry points that kernelbench calls (no torch, no GPU needed).

The fakes copy the parameter lists of the AITER and vLLM sources the bundled profiles were measured with (aiter
fused_moe.py, mla.py, ops/attention.py, ops/shuffle.py; vllm fused_moe.fused_experts and
config.fp8_w8a8_moe_quant_config).  A call that does not bind to them raises TypeError, as it would on the real package.
"""
import sys
import types
import unittest
from unittest import mock

from servedfloor import kernelbench as K


def _mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def fused_moe(hidden_states, w1, w2, topk_weight, topk_ids, expert_mask=None, activation=None, quant_type=None,
              doweight_stage1=False, w1_scale=None, w2_scale=None, a1_scale=None, a2_scale=None, **kw):
    fused_moe.calls.append((quant_type, w1_scale is not None))


def mla_decode_fwd(q, kv_buffer, o, qo_indptr, kv_indptr, kv_indices, kv_last_page_lens, max_seqlen_q, page_size=1,
                   nhead_kv=1, sm_scale=None, logit_cap=0.0, num_kv_splits=None, q_scale=None, kv_scale=None, **kw):
    mla_decode_fwd.calls.append((
        max_seqlen_q, page_size, nhead_kv, sm_scale,
        q_scale is not None, kv_scale is not None, "work_meta_data" in kw,
    ))


def rocm_fp8_paged_mqa_logits(q_fp8, kv_u8, weights, seq_lens, block_table, schedule_metadata,
                              max_model_len=8192, compress_ratio=1, cache_layout="NORMAL"):
    rocm_fp8_paged_mqa_logits.calls.append((max_model_len, compress_ratio, cache_layout))
    return mock.MagicMock(shape=(2, max_model_len), stride=lambda d: max_model_len if d == 0 else 1)


def top_k_per_row_decode(logits, next_n, seq_lens, out_idx, num_rows, stride0, stride1, k=2048):
    top_k_per_row_decode.calls.append((next_n, k))


def paged_attention_rocm(out, exp_sums, max_logits, tmp_out, query, key_cache, value_cache, num_kv_heads, scale,
                         block_tables, context_lens, block_size, max_context_len, alibi_slopes, kv_cache_dtype,
                         k_scale, v_scale, fp8_out_scale=None, partition_size=256, mtp=1, q_scale=None):
    paged_attention_rocm.calls.append(block_size)


def chunked_prefill_paged_decode(query, key, value, output, kv_cache_dtype, key_cache, value_cache, block_table,
                                 query_start_loc, seq_lens, max_seq_len, max_query_len, k_scale, v_scale,
                                 alibi_slopes=None, sliding_window=None, sm_scale=None, output_scale=None, sinks=None,
                                 is_block_table_ptr=False, use_interleaved_v_cache=False, causal=True):
    # vllm v0.34.0rc1 pre-release: vllm/v1/attention/ops/chunked_prefill_paged_decode.py
    chunked_prefill_paged_decode.calls.append((max_seq_len, max_query_len, causal))


def fused_experts(hidden_states, w1, w2, topk_weights, topk_ids, activation=None, apply_router_weight_on_input=False,
                  global_num_experts=-1, expert_map=None, quant_config=None):
    fused_experts.calls.append(quant_config)


def fp8_w8a8_moe_quant_config(w1_scale, w2_scale, a1_scale=None, a2_scale=None, w1_bias=None, w2_bias=None,
                              per_act_token_quant=False, per_out_ch_quant=False, block_shape=None, **kw):
    return ("cfg", block_shape)


class Quant:
    per_1x128 = "per_1x128"
    per_128x128 = "per_128x128"
    per_token = "per_token"


class Signatures(unittest.TestCase):
    def setUp(self):
        for f in (fused_moe, mla_decode_fwd, paged_attention_rocm, fused_experts,
                  rocm_fp8_paged_mqa_logits, top_k_per_row_decode, chunked_prefill_paged_decode):
            f.calls = []
        aiter = _mod("aiter", QuantType=Quant, paged_attention_rocm=paged_attention_rocm)
        fake = {
            "aiter": aiter,
            "aiter.fused_moe": _mod("aiter.fused_moe", fused_moe=fused_moe),
            "aiter.mla": _mod("aiter.mla", mla_decode_fwd=mla_decode_fwd),
            "aiter.ops": _mod("aiter.ops"),
            "aiter.ops.shuffle": _mod("aiter.ops.shuffle", shuffle_weight=lambda w, layout=(16, 16): w),
            "aiter.ops.topk": _mod("aiter.ops.topk", top_k_per_row_decode=top_k_per_row_decode),
            "vllm": _mod("vllm"), "vllm.model_executor": _mod("vllm.model_executor"),
            "vllm.model_executor.layers": _mod("vllm.model_executor.layers"),
            "vllm.model_executor.layers.fused_moe": _mod(
                "vllm.model_executor.layers.fused_moe", fused_moe=_mod("fm", fused_experts=fused_experts)),
            "vllm.model_executor.layers.fused_moe.config": _mod(
                "vllm.model_executor.layers.fused_moe.config", fp8_w8a8_moe_quant_config=fp8_w8a8_moe_quant_config),
            "vllm.v1": _mod("vllm.v1"),
            "vllm.v1.attention": _mod("vllm.v1.attention"),
            "vllm.v1.attention.ops": _mod("vllm.v1.attention.ops"),
            "vllm.v1.attention.ops.chunked_prefill_paged_decode": _mod(
                "vllm.v1.attention.ops.chunked_prefill_paged_decode",
                chunked_prefill_paged_decode=chunked_prefill_paged_decode),
            "vllm.v1.attention.ops.rocm_aiter_mla_sparse": _mod(
                "vllm.v1.attention.ops.rocm_aiter_mla_sparse", rocm_fp8_paged_mqa_logits=rocm_fp8_paged_mqa_logits),
        }
        p = mock.patch.dict(sys.modules, fake)
        p.start()
        self.addCleanup(p.stop)
        self.b = mock.MagicMock()
        self.b.torch.float32 = "f32"

    def test_aiter_moe(self):
        shape = {"experts": 8, "n": 256, "k": 256, "top_k": 2}
        ids = mock.MagicMock()
        fn = K._aiter_moe(self.b, shape, "fp8", "x", "lg", ids, "w", "w1", "w2", "s1", "s2")
        self.assertEqual(ids.to.call_count, 1)  # converted once, outside the timed lambda
        fn()
        fn()
        self.assertEqual(ids.to.call_count, 1)  # no cast inside the timed loop
        K._aiter_moe(self.b, shape, "bf16", "x", "lg", mock.MagicMock(), "w", "w1", "w2", "s1", "s2")()
        K._aiter_moe(self.b, shape, "fp8", "x", "lg", mock.MagicMock(), "w", "w1", "w2", "s1", "s2",
                     quant_type="per_128x128")()
        self.assertEqual(fused_moe.calls, [("per_1x128", True), ("per_1x128", True), (None, False), ("per_128x128", True)])

    def test_vllm_moe(self):
        shape = {"experts": 8, "n": 256, "k": 256, "top_k": 2}
        for fmt in ("fp8", "bf16"):
            K._vllm_moe(self.b, shape, fmt, "x", "lg", "ids", "w", "w1", "w2", "s1", "s2")()
        self.assertEqual(fused_experts.calls, [("cfg", [128, 128]), None])

    def test_aiter_mla_scale_is_keyword(self):
        shape = {"q_heads": 16, "head_dim": 576, "v_dim": 512}
        K._aiter_mla_fn(self.b, shape, 2, 1, 128)()
        rows, page, nkv, scale, has_qs, has_kvs, has_ps = mla_decode_fwd.calls[0]
        self.assertEqual((rows, page, nkv, has_qs, has_kvs, has_ps), (1, 1, 1, False, False, False))
        self.assertAlmostEqual(scale, 576 ** -0.5)

    def test_aiter_mla_fp8_passes_scales_and_pads_8_heads_to_16(self):
        shape = {"q_heads": 8, "head_dim": 576, "v_dim": 512}
        K._aiter_mla_fp8_fn(self.b, shape, 2, 6, 2048)()
        rows, page, nkv, scale, has_qs, has_kvs, has_ps = mla_decode_fwd.calls[0]
        self.assertEqual((rows, page, nkv, has_qs, has_kvs, has_ps), (6, 1, 1, True, True, False))
        self.assertAlmostEqual(scale, 576 ** -0.5)

    def test_aiter_mla_fp8_precomputes_persistent_metadata_when_available(self):
        shape = {"q_heads": 8, "head_dim": 576, "v_dim": 512}
        meta_calls = []
        aiter_mod = sys.modules["aiter"]
        aiter_mod.get_mla_metadata_info_v1 = lambda *a, **kw: [(64, "i32")] * 6
        aiter_mod.get_mla_metadata_v1 = lambda *a, **kw: meta_calls.append((len(a), kw.get("max_seqlen_qo")))
        try:
            fn = K._aiter_mla_fp8_fn(self.b, shape, 2, 1, 2048)
            self.assertEqual(meta_calls, [(12, 1)])  # computed once, outside the timed lambda
            fn()
            fn()
            self.assertEqual(meta_calls, [(12, 1)])
            self.assertTrue(mla_decode_fwd.calls[0][6])  # work_meta_data passed
        finally:
            delattr(aiter_mod, "get_mla_metadata_info_v1")
            delattr(aiter_mod, "get_mla_metadata_v1")

    def test_aiter_indexer_fp8_initializes_workspace_and_calls_mqa_and_topk(self):
        shape = {"q_heads": 32, "head_dim": 128}
        ws_inits = []
        ws_mod = _mod(
            "vllm.v1.worker.workspace",
            is_workspace_manager_initialized=lambda: bool(ws_inits),
            init_workspace_manager=lambda dev: ws_inits.append(dev),
        )
        with mock.patch.dict(sys.modules, {"vllm.v1.worker": _mod("vllm.v1.worker"), "vllm.v1.worker.workspace": ws_mod}):
            K._aiter_indexer_fp8_fn(self.b, shape, 2, 1, 8192)()
        self.assertEqual(len(ws_inits), 1)
        self.assertEqual(rocm_fp8_paged_mqa_logits.calls, [(8192, 1, "NORMAL")])
        self.assertEqual(top_k_per_row_decode.calls, [(1, 2048)])
        # torch.full gets the 1-D seq_lens shape (batch,)
        full_shapes = [c.args[0] for c in self.b.torch.full.call_args_list]
        self.assertIn((2,), full_shapes)

    def test_bmm_rotates_cold_mall_buffers_on_gpu(self):
        b = mock.MagicMock()
        b.cuda = True
        b.torch.cuda.mem_get_info.return_value = (128 << 30, 192 << 30)
        shape = {"b": 8, "n": 512, "k": 192}  # 1.5 MiB weight
        _, nb = K._bmm_fn(b, shape, 6, "bf16")
        self.assertGreaterEqual(nb, 192)  # >= 288 MiB > 256 MiB MI308X MALL

    def test_vllm_rocm_decode_and_prefill(self):
        shape = {"q_heads": 32, "kv_heads": 8, "head_dim": 128}
        K._vllm_rocm_fn(self.b, shape, 4, 1, 8192)()
        K._vllm_rocm_fn(self.b, shape, 1, 2048, 10240, causal=True)()
        self.assertEqual(chunked_prefill_paged_decode.calls, [(8192, 1, True), (10240, 2048, True)])
        with self.assertRaises(RuntimeError):
            K._vllm_rocm_fn(self.b, shape, 1, 4096, 2048)

    def test_aiter_pa(self):
        shape = {"q_heads": 8, "kv_heads": 1, "head_dim": 128}
        K._aiter_pa_fn(self.b, shape, 2, 1, 1024)()
        self.assertEqual(paged_attention_rocm.calls, [16])


if __name__ == "__main__":
    unittest.main()
