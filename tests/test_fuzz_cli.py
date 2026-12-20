"""Deterministic 120-case CLI fuzz suite: malformed inputs must never leak a Python traceback."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from servedfloor import core

ROOT = Path(__file__).resolve().parents[1]


class CliFuzz(unittest.TestCase):
    def test_120_malformed_inputs_zero_tracebacks(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            files = {
                "empty.json": "",
                "bad.json": "{not json",
                "arr.json": "[]",
                "null.json": "null",
                "num.json": "42",
                "str.json": '"hello"',
                "obj.json": "{}",
                "dev_neg_bw.json": '{"name":"x","hbm_read_gbps":-1,"gemm_peak_tflops":{}}',
                "dev_nan_bw.json": '{"name":"x","hbm_read_gbps":NaN,"gemm_peak_tflops":{}}',
                "dev_inf_bw.json": '{"name":"x","hbm_read_gbps":Infinity,"gemm_peak_tflops":{}}',
                "dev_bool_bw.json": '{"name":"x","hbm_read_gbps":true,"gemm_peak_tflops":{}}',
                "dev_bad_peaks.json": '{"name":"x","hbm_read_gbps":100,"gemm_peak_tflops":[]}',
                "dev_bad_name.json": '{"name":123,"hbm_read_gbps":100,"gemm_peak_tflops":{}}',
                "c_no_layout.json": '{"model":"glm53"}',
                "c_bad_layout.json": '{"model":"glm53","layout":[]}',
                "c_bad_model.json": '{"model":123,"layout":{}}',
                "c_bad_scen.json": '{"model":"glm53","scenario":123,"layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1}}',
                "c_bad_dev.json": '{"model":"glm53","device":123,"layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1}}',
                "c_zero_tp.json": '{"model":"glm53","layout":{"tp":0,"ep":1,"batch":1,"ctx":8,"rows":1}}',
                "c_neg_batch.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":-1,"ctx":8,"rows":1}}',
                "c_zero_ctx.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":0,"rows":1}}',
                "c_bool_rows.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":true}}',
                "c_float_batch.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1.5,"ctx":8,"rows":1}}',
                "c_bad_kvper.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1,"kv_per":"bogus"}}',
                "c_bad_yield.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1,"yield":5}}',
                "c_str_yield.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":6,"yield":"3"}}',
                "c_bad_route_str.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"routing":"x"}',
                "c_bad_route_val.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"routing":{"touch_pairs":"x"}}',
                "c_huge_route.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"routing":{"touch":999999}}',
                "c_neg_route.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"routing":{"rank_touch":-2}}',
                "c_dense_route.json": '{"model":"qwen3-4b","device":"a30","layout":{"tp":1,"ep":1,"batch":1,"ctx":8,"rows":1},"routing":{"touch":4}}',
                "c_bad_mcls.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_classes":"x"}',
                "c_bad_mcls_item.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_classes":[1]}',
                "c_bad_ms_val.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_classes":[{"ms":{"gemm":"x"}}]}',
                "c_neg_ms_val.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_classes":[{"ms":{"gemm":-1}}]}',
                "c_bool_ms_val.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_classes":[{"ms":{"gemm":true}}]}',
                "c_bad_calls_val.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_classes":[{"ms":{"gemm":1},"calls":{"gemm":"x"}}]}',
                "c_bad_cmap.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"class_map":[]}',
                "c_zero_step.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_step_ms":0}',
                "c_str_step.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_step_ms":"5"}',
                "c_pf_bad_new.json": '{"kind":"prefill","model":"glm53","layout":{"tp":8,"ep":1,"new":0}}',
                "c_pf_neg_cached.json": '{"kind":"prefill","model":"glm53","layout":{"tp":8,"ep":1,"new":100,"cached":-1}}',
                "c_pf_neg_ttft.json": '{"kind":"prefill","model":"glm53","layout":{"tp":8,"ep":1,"new":100},"measured_ttft_s":-1}',
                "t_empty.json": '{"kind":"throughput"}',
                "t_bad_cal.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"calibrate_from":123,"cells":[]}',
                "t_bad_cal_item.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"calibrate_from":[1],"cells":[]}',
                "t_bad_cells.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"cells":{}}',
                "t_bad_cell.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"cells":[{}]}',
                "t_bad_cell_c.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"cells":[{"label":"a","concurrency":0,"input":10,"output":10,"yield":1,"output_tok_s":1}]}',
                "t_bad_cell_y.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"cells":[{"label":"a","concurrency":1,"input":10,"output":10,"yield":0,"output_tok_s":1}]}',
                "t_bad_cell_tpot.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"cells":[{"label":"a","concurrency":1,"input":10,"output":10,"yield":1,"output_tok_s":1,"tpot_ms_p50":-1}]}',
                "t_bad_scen.json": '{"kind":"throughput","model":"glm53","scenario":5,"layout":{"tp":8,"ep":1,"rows":1},"cells":[]}',
                "t_missing_calcell.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"calibrate_cells":["nope"],"cells":[]}',
                "raw_bad_shards.json": '{"shards":[]}',
                "raw_bad_tensor.json": '{"shards":{"s":{"t":"bad"}}}',
                "raw_bad_bytes.json": '{"shards":{"s":{"t":["BF16",[1,2],"nope"]}}}',
                "bad.toml": "[unclosed",
                "m_missing.toml": "name = 'x'\n",
                "m_bad_regime.toml": "inventory='inv.json'\nroles={}\n[parallel]\ntp_split=[]\nreplicated=[]\nhidden_size=1\n[layers]\ntarget=1\n[kernels]\nsmall_per_layer={}\n",
                "inv.json": '{"groups":[]}',
                "bad.jsonl": "{broken\n",
                "kern_bad.jsonl": "[]\n",
                "kern_missing.jsonl": '{"kernel":"k"}\n',
                "kern_str_us.jsonl": '{"kernel":"k","us":"abc"}\n',
                "empty.log": "",
                "bad_rules.toml": "rule = 'nope'\n",
                "dev_bad_gt.json": '{"name":"x","hbm_read_gbps":100,"gemm_peak_tflops":{"bf16":"bad"}}',
                "dev_bad_gt2.json": '{"name":"x","hbm_read_gbps":100,"gemm_peak_tflops":{"bf16":{"tflops":"bad"}}}',
                "dev_zero_pk.json": '{"name":"x","hbm_read_gbps":100,"gemm_peak_tflops":{"bf16":{"tflops":0}}}',
                "dev_str_gt.json": '{"name":"x","hbm_read_gbps":100,"gemm_peak_tflops":{"bf16":{"tflops":10}},"gemm_table":[]}',
                "dev_neg_board.json": '{"name":"x","hbm_read_gbps":100,"board_hbm_gbps":-5,"gemm_peak_tflops":{"bf16":{"tflops":10}}}',
                "c_route_arr.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"routing":[]}',
                "c_calls_arr.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_classes":[{"ms":{"gemm":1},"calls":[]}]}',
                "c_cmap_list.json": '{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_classes":[{"ms":{"gemm":1}}],"class_map":{"gemm":[1]}}',
                "c_bad_kind.json": '{"model":"glm53","kind":"bogus","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1}}',
                "t_cal_obj.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"calibrate_from":{},"cells":[]}',
                "t_calcells_obj.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"calibrate_cells":{},"cells":[]}',
                "t_sess_list.json": '{"kind":"throughput","model":"glm53","session":["x"],"layout":{"tp":8,"ep":1,"rows":1},"cells":[]}',
                "t_cal_trav.json": '{"kind":"throughput","model":"glm53","layout":{"tp":8,"ep":1,"rows":1},"calibrate_from":["../x"],"cells":[]}',
                "raw_neg_bytes.json": '{"shards":{"s":{"t":["BF16",[1,2],-1]}}}',
                "raw_bad_shape.json": '{"shards":{"s":{"t":["BF16",["a"],4]}}}',
                "m_no_layers.toml": 'name="x"\ninventory="inv.json"\nroles={}\nhidden_size=1\n[parallel]\ntp_split=[]\nreplicated=[]\n',
                "m_bad_hidden.toml": 'name="x"\ninventory="inv.json"\nroles={}\nhidden_size="no"\n[parallel]\ntp_split=[]\nreplicated=[]\n[layers]\ntarget=1\n',
                "sum_bad_ranks.json": '{"ranks":"bad"}',
                "sum_ok.json": '{"ranks":[{"pid":1,"kernels":1,"class_ms":{"gemm":1.0},"class_calls":{"gemm":1}}]}',
                "win_ok.jsonl": '{"t":0,"steps":0}\n{"t":50,"steps":50}\n',
            }
            for fn, content in files.items():
                (d / fn).write_text(content, encoding="utf-8")
            (d / "bin.json").write_bytes(b"\xff\xfe\x00\x01")
            (d / "bad.gz").write_bytes(b"not a gzip")
            rp_bad = d / "rp_bad"
            rp_bad.mkdir()
            (rp_bad / "r.json").write_text('{"rocprofiler-sdk-tool":"nope"}', encoding="utf-8")
            rp_bad2 = d / "rp_bad2"
            rp_bad2.mkdir()
            (rp_bad2 / "r.json").write_text('{"rocprofiler-sdk-tool":[{"buffer_records":{"kernel_dispatch":"bad"}}]}', encoding="utf-8")
            w_bad_meta = d / "w_bad_meta"
            w_bad_meta.mkdir()
            (w_bad_meta / "a.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
            (w_bad_meta / "model.safetensors.index.json").write_text('{"metadata":"bad"}', encoding="utf-8")
            w_huge_hdr = d / "w_huge_hdr"
            w_huge_hdr.mkdir()
            (w_huge_hdr / "a.safetensors").write_bytes((1 << 60).to_bytes(8, "little") + b"{}")
            empty_dir = d / "empty_dir"
            empty_dir.mkdir()
            no_out = d / "missing_dir" / "out.json"
            p = lambda fn: str(d / fn)  # noqa: E731

            cases: list[list[str]] = [
                # decode numeric & flag boundaries
                ["decode", "--model", "ergo", "--device", "mi308x", "--ar-us", "-5"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--ar-us", "nan"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--ar-us", "inf"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--ar-us", "-inf"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--tp", "0"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--tp", "-1"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--ep", "0"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--batch", "0"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--batch", "-4"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--ctx", "0"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--rows", "0"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--rows", "6", "--yield", "0"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--rows", "6", "--yield", "-1"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--rows", "6", "--yield", "6.1"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--rows", "6", "--yield", "nan"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--rows", "6", "--yield", "inf"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--expert-touch", "0"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--expert-touch", "-1"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--expert-touch", "nan"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--expert-touch", "inf"],
                ["decode", "--model", "glm53", "--device", "mi308x", "--expert-touch", "999999"],
                ["decode", "--model", "glm53", "--device", "mi308x", "--rank-touch", "999999"],
                ["decode", "--model", "glm53", "--device", "mi308x", "--draft-expert-touch", "999999"],
                ["decode", "--model", "glm53", "--device", "mi308x", "--draft-rank-touch", "-1"],
                ["decode", "--model", "qwen3-4b", "--device", "a30", "--expert-touch", "4"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--board", "--stream"],
                ["decode", "--model", "no_such_model", "--device", "mi308x"],
                ["decode", "--model", "ergo", "--device", "no_such_device"],
                ["decode", "--model", p("bad.toml"), "--device", "mi308x"],
                ["decode", "--model", p("m_missing.toml"), "--device", "mi308x"],
                ["decode", "--model", p("m_bad_regime.toml"), "--device", "mi308x"],
                ["decode", "--model", "ergo", "--device", "mi308x", "--json", str(no_out)],
                ["decode", "--model", "ergo", "--device", "mi308x", "--json", str(d)],
                # device JSON fuzzing
                *([["decode", "--model", "ergo", "--device", p(fn)] for fn in (
                    "empty.json", "bad.json", "arr.json", "null.json", "num.json", "str.json", "obj.json",
                    "bin.json", "bad.gz", "dev_neg_bw.json", "dev_nan_bw.json", "dev_inf_bw.json",
                    "dev_bool_bw.json", "dev_bad_peaks.json", "dev_bad_name.json")]),
                # prefill boundaries
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "0"],
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "-8"],
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "1024", "--chunk", "0"],
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "100000000000"],
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "1024", "--cached", "-1"],
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "1024", "--decode-batch", "-1"],
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "1024", "--decode-rows", "0"],
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "1024", "--decode-ctx", "0"],
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "1024", "--ar-us", "-1"],
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "1024", "--ar-us", "nan"],
                ["prefill", "--model", "ergo", "--device", "mi308x", "--new", "1024", "--json", str(no_out)],
                # throughput boundaries
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "0", "--input", "100", "--output", "10"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "0", "--output", "10"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "1"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--cached", "100", "--output", "10"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--cached", "-1", "--output", "10"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--chunk", "0"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--rows", "6"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--rows", "6", "--yield", "0"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--rows", "6", "--yield", "nan"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--rows", "6", "--yield", "3", "--yield-range", "nan", "4"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--rows", "6", "--yield", "3", "--yield-grid", "0"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--bias", "-1"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--bias", "nan"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--bias", "inf"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--decode-ratio", "bad"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--decode-ratio", "0:1"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--decode-ratio", "1:-1"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--prefill-ratio", "-1"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--prefill-ratio", "1"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--bench", "nope"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--bench", "c=abc"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--bench", "c=1,input=10,output=10,yield=1,tok_s=nan"],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--calibrate", p("bad.json")],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--calibrate", p("arr.json")],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--calibrate", p("t_empty.json")],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--json", str(no_out)],
                # check case fuzzing
                *([["check", "--device", "mi308x", p(fn)] for fn in (
                    "empty.json", "bad.json", "arr.json", "null.json", "obj.json", "bin.json", "bad.gz",
                    "c_no_layout.json", "c_bad_layout.json", "c_bad_model.json", "c_bad_scen.json", "c_bad_dev.json",
                    "c_zero_tp.json", "c_neg_batch.json", "c_zero_ctx.json", "c_bool_rows.json", "c_float_batch.json",
                    "c_bad_kvper.json", "c_bad_yield.json", "c_str_yield.json", "c_bad_route_str.json",
                    "c_bad_route_val.json", "c_huge_route.json", "c_neg_route.json", "c_dense_route.json",
                    "c_bad_mcls.json", "c_bad_mcls_item.json", "c_bad_ms_val.json", "c_neg_ms_val.json",
                    "c_bool_ms_val.json", "c_bad_calls_val.json", "c_bad_cmap.json", "c_zero_step.json",
                    "c_str_step.json", "c_pf_bad_new.json", "c_pf_neg_cached.json", "c_pf_neg_ttft.json",
                    "t_empty.json", "t_bad_cal.json", "t_bad_cal_item.json", "t_bad_cells.json", "t_bad_cell.json",
                    "t_bad_cell_c.json", "t_bad_cell_y.json", "t_bad_cell_tpot.json", "t_bad_scen.json",
                    "t_missing_calcell.json")]),
                # other subcommands
                ["validate", "--cases", str(empty_dir)],
                ["validate", "--cases", str(d / "nope")],
                ["validate", "--cases", str(d)],
                ["device", "--records", p("bad.jsonl"), "--name", "x"],
                ["device", "--records", p("kern_bad.jsonl"), "--name", "x"],
                ["device", "--records", str(d / "nope"), "--name", "x"],
                ["device", "--records", str(ROOT / "examples/records-synthetic/records.jsonl"), "--name", "x", "--board-hbm-gbps", "nan"],
                ["inventory", "--raw", p("bad.json"), "--out", p("o.json")],
                ["inventory", "--raw", p("arr.json"), "--out", p("o.json")],
                ["inventory", "--raw", p("raw_bad_shards.json"), "--out", p("o.json")],
                ["inventory", "--raw", p("raw_bad_tensor.json"), "--out", p("o.json")],
                ["inventory", "--raw", p("raw_bad_bytes.json"), "--out", p("o.json")],
                ["inventory", "--weights-dir", str(empty_dir), "--out", p("o.json")],
                ["kernel", "--in", p("bad.jsonl"), "--device", "mi308x"],
                ["kernel", "--in", p("kern_bad.jsonl"), "--device", "mi308x"],
                ["steps", p("empty.log")],
                ["steps", str(d / "nope.log")],
                ["window", "judge", p("bad.jsonl"), "--t0", "0", "--t1", "1"],
                ["window", "judge", str(d / "nope"), "--t0", "0", "--t1", "1"],
                ["rocprof", str(empty_dir)],
                ["rocprof", str(d / "nope")],
                ["rocprof", str(empty_dir), "--rules", p("bad.toml")],
                ["export", "case", p("bad.json"), "--model", "ergo", "--tp", "8", "--batch", "1", "--ctx", "8"],
                ["export", "case", p("arr.json"), "--model", "ergo", "--tp", "8", "--batch", "1", "--ctx", "8"],
                ["diagnose", p("bad.json")],
                ["diagnose", str(d / "nope")],
                ["diff", p("bad.json"), p("bad.json")],
                ["selfcheck", "--device", p("bad.json")],
                ["selfcheck", "--device", p("dev_str_gt.json")],
                ["decode", "--model", "ergo", "--device", p("dev_bad_gt.json")],
                ["decode", "--model", "ergo", "--device", p("dev_bad_gt2.json")],
                ["decode", "--model", "ergo", "--device", p("dev_zero_pk.json")],
                ["decode", "--model", "ergo", "--device", p("dev_str_gt.json")],
                ["decode", "--model", "ergo", "--device", p("dev_neg_board.json"), "--board"],
                ["decode", "--model", p("m_no_layers.toml"), "--device", "mi308x"],
                ["decode", "--model", p("m_bad_hidden.toml"), "--device", "mi308x"],
                ["check", "--device", "mi308x", p("c_route_arr.json")],
                ["check", "--device", "mi308x", p("c_calls_arr.json")],
                ["check", "--device", "mi308x", p("c_cmap_list.json")],
                ["check", "--device", "mi308x", p("c_bad_kind.json")],
                ["check", "--device", "mi308x", p("t_cal_obj.json")],
                ["check", "--device", "mi308x", p("t_calcells_obj.json")],
                ["check", "--device", "mi308x", p("t_sess_list.json")],
                ["check", "--device", "mi308x", p("t_cal_trav.json")],
                ["check", "--trace-census", p("bad.json")],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--decode-ratio", "1:1e308", "--prefill-ratio", "1.0"],
                ["inventory", "--raw", p("raw_neg_bytes.json"), "--out", p("o.json")],
                ["inventory", "--raw", p("raw_bad_shape.json"), "--out", p("o.json")],
                ["inventory", "--weights-dir", str(w_bad_meta), "--out", p("o.json")],
                ["inventory", "--weights-dir", str(w_huge_hdr), "--out", p("o.json")],
                ["rocprof", str(rp_bad)],
                ["rocprof", str(rp_bad2)],
                ["export", "extra", p("sum_bad_ranks.json"), "--what", "x"],
                ["export", "case", p("sum_ok.json"), "--model", "ergo", "--tp", "8", "--batch", "1", "--ctx", "8", "--steps", "nan", "--step-ms", "1"],
                ["window", "sample", "--url", "not-a-url", "--seconds", "0.01", "--out", p("ws.jsonl")],
                ["window", "judge", p("win_ok.jsonl"), "--t0", "10", "--t1", "20", "--window-s", "nan"],
            ]
            self.assertGreaterEqual(len(cases), 120)

            for argv in cases:
                with self.subTest(argv=argv):
                    out, err = io.StringIO(), io.StringIO()
                    try:
                        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                            rc = core.main(argv)
                    except SystemExit as exc:
                        self.assertNotIn("Traceback", str(exc))
                        self.assertNotIn("Traceback", err.getvalue())
                        continue
                    if rc != 0:
                        self.assertNotIn("Traceback", err.getvalue())
                        self.assertNotIn("Traceback", out.getvalue())
                        continue
                    self.fail(f"expected clean non-zero error for {argv!r}, got rc={rc} stdout={out.getvalue()!r} stderr={err.getvalue()!r}")

            # Also verify `kernel` rejects missing/non-numeric required fields with clean non-zero errors (no tracebacks).
            for fn in ("kern_missing.jsonl", "kern_str_us.jsonl"):
                out, err = io.StringIO(), io.StringIO()
                with self.assertRaises(SystemExit) as cm:
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        core.main(["kernel", "--in", p(fn), "--device", "mi308x"])
                self.assertIn("us", str(cm.exception.code))
                self.assertNotIn("Traceback", str(cm.exception.code))
                self.assertNotIn("Traceback", err.getvalue())

            # Subprocess spot-checks covering real CLI exit codes and stderr cleanliness.
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            for argv in (
                ["decode", "--model", "ergo", "--device", "mi308x", "--ar-us", "-5"],
                ["decode", "--model", "glm53", "--device", "mi308x", "--expert-touch", "999999"],
                ["check", "--device", "mi308x", p("c_bad_ms_val.json")],
                ["throughput", "--model", "glm53", "--device", "mi308x", "--concurrency", "1", "--input", "100", "--output", "10", "--bias", "-1"],
            ):
                r = subprocess.run([sys.executable, "-B", "-m", "servedfloor", *argv],
                                   capture_output=True, text=True, encoding="utf-8", cwd=ROOT, env=env)
                self.assertNotEqual(r.returncode, 0, argv)
                self.assertIn("servedfloor:", r.stderr, argv)
                self.assertNotIn("Traceback", r.stderr, argv)

    def test_device_records_and_diagnose_trace_fuzz(self):
        syn = ROOT / "examples" / "records-synthetic"
        base_rec = (syn / "records.jsonl").read_text(encoding="utf-8")

        def assert_clean_error(argv: list[str], label: str) -> None:
            out, err = io.StringIO(), io.StringIO()
            with self.subTest(case=label, argv=argv):
                try:
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        rc = core.main(argv)
                except SystemExit as exc:
                    msg = str(exc)
                    self.assertNotEqual(exc.code, 0, label)
                    self.assertNotIn("Traceback", msg, label)
                    self.assertNotIn("Traceback", err.getvalue(), label)
                    self.assertNotIn("\n", msg, label)
                    self.assertTrue(msg.startswith("servedfloor:"), f"{label}: {msg!r}")
                    return
                self.fail(f"{label}: expected SystemExit, got rc={rc} stdout={out.getvalue()!r} stderr={err.getvalue()!r}")

        bad_records = [
            # Exact reproducers from issue report
            {"type": "attn", "family": "f", "batch": "x", "ctx": 1, "us": 1},
            {"type": "gemm", "family": "bf16", "m": "x", "n": 1, "k": 1, "us": 1},
            {"type": "moe", "family": "f", "experts": None, "pairs": 1, "n": 1, "k": 1, "us": 1},
            # Non-string record type
            {"type": 123},
            {"type": ["gemm"]},
            {"type": None},
            # info (appended after valid info line)
            {"type": "info", "cu": "bad"},
            {"type": "info", "cu": True},
            {"type": "info", "cu": 0},
            {"type": "info", "device": 99},
            {"type": "info", "torch": []},
            {"type": "info", "board_peak_tflops": []},
            {"type": "info", "board_peak_tflops": {"bf16": -1}},
            {"type": "info", "board_peak_tflops": {"bf16": True}},
            {"type": "info", "configs": "bad"},
            {"type": "info", "graph_replay": "yes"},
            # hbm
            {"type": "hbm", "gib": 1, "gbps": 100},
            {"type": "hbm", "op": "bogus", "gib": 1, "gbps": 100},
            {"type": "hbm", "op": "read", "gbps": 100},
            {"type": "hbm", "op": "read", "gib": 0, "gbps": 100},
            {"type": "hbm", "op": "read", "gib": 1, "gbps": 0},
            {"type": "hbm", "op": "read", "gib": 1, "gbps": -5},
            {"type": "hbm", "op": "read", "gib": 1, "gbps": True},
            {"type": "hbm", "op": "read", "gib": 1, "gbps": 100, "via": ["x"]},
            {"type": "hbm", "op": "read", "gib": 1, "gbps": 100, "via": ""},
            {"type": "hbm", "op": "write", "gib": -1, "gbps": 100},
            # gemm
            {"type": "gemm", "family": "", "m": 1, "n": 1, "k": 1, "us": 1, "tflops": 1},
            {"type": "gemm", "family": 7, "m": 1, "n": 1, "k": 1, "us": 1, "tflops": 1},
            {"type": "gemm", "family": "bf16", "m": True, "n": 1, "k": 1, "us": 1, "tflops": 1},
            {"type": "gemm", "family": "bf16", "m": 0, "n": 1, "k": 1, "us": 1, "tflops": 1},
            {"type": "gemm", "family": "bf16", "m": 1.5, "n": 1, "k": 1, "us": 1, "tflops": 1},
            {"type": "gemm", "family": "bf16", "m": 1, "n": 1, "k": 1, "us": -1, "tflops": 1},
            {"type": "gemm", "family": "bf16", "m": 1, "n": 1, "k": 1, "us": True, "tflops": 1},
            {"type": "gemm", "family": "bf16", "m": 1, "n": 1, "k": 1, "us": 1},
            {"type": "gemm", "family": "bf16", "m": 1, "n": 1, "k": 1, "us": 0, "tflops": "bad"},
            {"type": "gemm", "family": "bf16", "m": 1, "n": 1, "k": 1, "us": 1, "tflops": -1},
            # moe
            {"type": "moe", "family": "f", "tokens": 1, "top_k": True, "experts": 8, "n": 1, "k": 1, "distinct": 1, "us": 1},
            {"type": "moe", "family": "f", "tokens": 1, "top_k": 1, "experts": 8, "n": 1, "k": 1, "distinct": 0, "us": 1},
            {"type": "moe", "family": "f", "tokens": 1, "top_k": 1, "experts": 8, "n": 1, "k": 1, "distinct": 1, "us": -1},
            {"type": "moe", "family": "f", "tokens": 1, "top_k": 1, "experts": 8, "n": 1, "k": 1, "distinct": 1, "us": 1, "swiglu_limit": "no"},
            {"type": "moe", "family": "f", "tokens": 1, "top_k": 1, "experts": 8, "n": 1, "k": 1, "distinct": 1, "us": 1, "quant_type": 5},
            # attn
            {"type": "attn", "family": "f", "batch": 1, "rows": 1, "ctx": 1, "q_heads": 1, "kv_heads": 1, "head_dim": 1, "us": -1},
            {"type": "attn", "family": "f", "batch": 1, "rows": 1, "ctx": 1, "q_heads": 1, "kv_heads": 1, "head_dim": 1, "us": 1, "kv_bytes": -1},
            {"type": "attn", "family": "f", "batch": 1, "rows": 1, "ctx": 1, "q_heads": 1, "kv_heads": 1, "head_dim": 1, "us": 1, "flops_per_head_token": True},
            # bmm
            {"type": "bmm", "family": "f", "b": 1, "m": 1, "n": 1, "us": 1},
            {"type": "bmm", "family": "f", "b": -1, "m": 1, "n": 1, "k": 1, "us": 1},
            {"type": "bmm", "family": "f", "b": 1, "m": 1, "n": 1, "k": 1, "us": False},
            # prefill_indexer / prefill_topk / prefill_gather
            {"type": "prefill_indexer", "family": "f", "ctx": 8, "q_heads": 1, "head_dim": 8, "us": 1},
            {"type": "prefill_indexer", "family": "f", "q_rows": 1, "ctx": 8, "q_heads": 1, "head_dim": 8, "us": 1, "max_logits_mb": 0},
            {"type": "prefill_indexer", "family": "f", "q_rows": 1, "ctx": 8, "q_heads": 1, "head_dim": 8, "us": 1, "clean_logits": "yes"},
            {"type": "prefill_topk", "family": "f", "q_rows": 1, "ctx": 8, "us": 1},
            {"type": "prefill_topk", "family": "f", "q_rows": 1, "ctx": 8, "k": 4, "us": 1, "keys_per_q": 0},
            {"type": "prefill_gather", "family": "f", "us": 1},
            {"type": "prefill_gather", "family": "f", "tokens": 8, "block_size": "x", "us": 1},
            {"type": "prefill_gather", "family": "f", "tokens": 8, "block_size": 0, "us": 1},
            # bench_skipped
            {"type": "bench_skipped", "reason": "x"},
            {"type": "bench_skipped", "section": 123},
            {"type": "bench_skipped", "section": "moe", "what": "x", "experts": "bad"},
            {"type": "bench_skipped", "section": "moe", "what": ["x"], "reason": "r"},
            {"type": "bench_skipped", "section": "moe", "family": 1, "reason": "r"},
            {"type": "bench_skipped", "section": "moe", "family": "f", "reason": []},
            # kernel_min / kernel_floor / collective / rccl (even when placed in records.jsonl)
            {"type": "kernel_min"},
            {"type": "kernel_min", "us": -1},
            {"type": "kernel_floor", "us": "bad"},
            {"type": "collective", "op": "allreduce", "ranks": 0, "bytes": 16, "us": 1},
            {"type": "collective", "op": "allreduce", "ranks": 8, "bytes": 0, "us": 1},
            {"type": "collective", "op": "allreduce", "ranks": 8, "bytes": 16, "us": 0},
            {"type": "collective", "op": "allreduce", "ranks": 8, "bytes": 16, "us": 1, "impl": 7},
            {"type": "rccl", "cfg": 8, "op": "allreduce", "ranks": 8, "bytes": 16, "us": 1, "busbw_gbps": 1},
        ]
        bad_raw_lines = [
            '{"type":"gemm","family":"bf16","m":1,"n":1,"k":1,"us":NaN,"tflops":1}',
            '{"type":"gemm","family":"bf16","m":1,"n":1,"k":1,"us":Infinity,"tflops":1}',
            '{"type":"hbm","op":"read","gib":1,"gbps":NaN}',
            '{"type":"info","board_peak_tflops":{"bf16":Infinity}}',
            '{"type":"moe","family":"f","tokens":1,"top_k":1,"experts":1,"n":1,"k":1,"distinct":NaN,"us":1}',
            '{"type":"attn","family":"f","batch":1,"rows":1,"ctx":1,"q_heads":1,"kv_heads":1,"head_dim":1,"us":Infinity}',
            '{"type":"kernel_min","us":NaN}',
        ]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for i, rec in enumerate(bad_records):
                rp = d / f"rec_{i}.jsonl"
                rp.write_text(base_rec + json.dumps(rec) + "\n", encoding="utf-8")
                assert_clean_error(["device", "--records", str(rp), "--name", "x"], f"bad_rec_{i}")
            for i, line in enumerate(bad_raw_lines):
                rp = d / f"raw_{i}.jsonl"
                rp.write_text(base_rec + line + "\n", encoding="utf-8")
                assert_clean_error(["device", "--records", str(rp), "--name", "x"], f"bad_raw_{i}")

            # Extra and RCCL files
            for i, line in enumerate([
                '{"type":"hbm","op":"read","gbps":0}',
                '{"type":"hbm","op":"read","gbps":"bad"}',
                '{"type":"hbm","op":"read","gbps":5000,"what":[]}',
                '{"type":"gemm","family":"bf16","m":-1,"n":1,"k":1,"us":1}',
                '{"type":"gemm","family":"bf16","m":1,"n":1,"k":1,"us":1,"tflops":"bad"}',
                '{"type":"kernel_min","us":true}',
                '{"type":"kernel_floor","us":-0.1}',
                '{"type":"collective","op":"allreduce","ranks":8,"bytes":16,"us":NaN}',
                '{"type":"info","cu":"x"}',
            ]):
                ep = d / f"extra_{i}.jsonl"
                ep.write_text(line + "\n", encoding="utf-8")
                assert_clean_error(
                    ["device", "--records", str(syn / "records.jsonl"), "--extra", str(ep), "--name", "x"],
                    f"bad_extra_{i}",
                )
            for i, line in enumerate([
                '{"cfg":"tp8","op":"allreduce","ranks":8,"bytes":16,"us":1}',
                '{"cfg":1,"op":"allreduce","ranks":8,"bytes":16,"us":1,"busbw_gbps":1}',
                '{"cfg":"tp8","op":"allreduce","ranks":8,"bytes":0,"us":1,"busbw_gbps":1}',
                '{"cfg":"tp8","op":"allreduce","ranks":8,"bytes":16,"us":0,"busbw_gbps":1}',
                '{"cfg":"tp8","op":"allreduce","ranks":8,"bytes":16,"us":1,"busbw_gbps":-1}',
                '{"type":[],"cfg":"tp8","op":"allreduce","ranks":8,"bytes":16,"us":1,"busbw_gbps":1}',
            ]):
                rcp = d / f"rccl_{i}.jsonl"
                rcp.write_text(line + "\n", encoding="utf-8")
                assert_clean_error(
                    ["device", "--records", str(syn / "records.jsonl"), "--rccl", str(rcp), "--name", "x"],
                    f"bad_rccl_{i}",
                )
            # Write-only hbm in records fails cleanly without extra read, succeeds with extra read.
            wo = d / "write_only.jsonl"
            wo.write_text(
                '{"type":"hbm","op":"write","gib":4,"gbps":3000}\n'
                '{"type":"gemm","family":"bf16","m":1,"n":8,"k":8,"us":5,"tflops":1}\n',
                encoding="utf-8",
            )
            assert_clean_error(["device", "--records", str(wo), "--name", "x"], "write_only_no_extra")
            er = d / "extra_read.jsonl"
            er.write_text('{"type":"hbm","op":"read","gbps":4200,"what":"trace"}\n', encoding="utf-8")
            dev = core.build_device(wo, None, None, "x", extra=[er])
            self.assertEqual(dev["hbm_read_gbps"], 4200)
            with self.assertRaises(core.ServedfloorError):
                core._add_kernel_tables({}, [123])  # type: ignore[list-item]

            # Valid gemm with us=0 is skipped from gemm_table without crashing.
            zu = d / "zero_us.jsonl"
            zu.write_text(base_rec + '{"type":"gemm","family":"bf16","m":3,"n":3,"k":3,"us":0,"tflops":0}\n', encoding="utf-8")
            zdev = core.build_device(zu, None, None, "x")
            self.assertFalse(any(r[:3] == [3, 3, 3] for r in zdev["gemm_table"]["bf16"]))

            # diagnose / diff: exact reproducer and mixed malformed event fields must not emit tracebacks.
            repro = d / "repro.pt.trace.json"
            repro.write_text(json.dumps({"traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "k1", "ts": 0, "dur": 100, "pid": 0, "tid": 7, "args": {"stream": 7}},
                {"ph": "X", "cat": "kernel", "name": "k2", "ts": 100, "dur": "bad", "pid": 0, "tid": 7, "args": []},
            ]}), encoding="utf-8")
            mixed = d / "mixed.pt.trace.json"
            mixed.write_text(
                '{"traceEvents": ['
                'null, 42, [],'
                '{"ph":"X","cat":"cuda_runtime","name":123,"args":{"correlation":1}},'
                '{"ph":"X","cat":"cuda_runtime","name":"hipGraphLaunch","args":{"correlation":[1]}},'
                '{"ph":"X","cat":"cuda_runtime","name":"hipGraphLaunch","args":{"correlation":true}},'
                '{"ph":"X","cat":"cuda_runtime","name":"hipGraphLaunch","args":{"correlation":NaN}},'
                '{"ph":"X","cat":"cuda_runtime","name":"hipGraphLaunch","args":"bad"},'
                '{"ph":"X","cat":["kernel"],"name":"bad_cat","ts":0,"dur":10},'
                '{"ph":["X"],"cat":"kernel","name":"bad_ph","ts":0,"dur":10},'
                '{"ph":"X","cat":"kernel","name":null,"ts":0,"dur":10},'
                '{"ph":"X","cat":"kernel","name":["k"],"ts":0,"dur":10},'
                '{"ph":"X","cat":"kernel","ts":0,"dur":10},'
                '{"ph":"X","cat":"kernel","name":"b1","ts":true,"dur":10},'
                '{"ph":"X","cat":"kernel","name":"b2","ts":0,"dur":true},'
                '{"ph":"X","cat":"kernel","name":"b3","ts":NaN,"dur":10},'
                '{"ph":"X","cat":"kernel","name":"b4","ts":0,"dur":Infinity},'
                '{"ph":"X","cat":"kernel","name":"b5","ts":1e308,"dur":1e308},'
                '{"ph":"X","cat":"kernel","name":"b6","ts":0,"dur":-5},'
                '{"ph":"X","cat":"kernel","name":"k_ok","ts":0,"dur":200,"pid":{},"tid":[],"args":[1]}'
                ']}',
                encoding="utf-8",
            )
            pmc_mix = d / "pmc_mix.json"
            pmc_mix.write_text(
                '[null, "row", {"kernel": 123, "VALUUtilization": 50},'
                '{"kernel": ["k"], "VALUUtilization": 50},'
                '{"kernel": "k_ok", "VALUUtilization": true, "L2CacheHit": NaN, "MFMAUtil": Infinity, "SQ_WAVES": [], "valu_pct": 42.5}]',
                encoding="utf-8",
            )
            out_diag = d / "diag.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(core.main(["diagnose", str(repro)]), 0)
                self.assertEqual(core.main(["diagnose", str(mixed), "--pmc", str(pmc_mix), "--json", str(out_diag)]), 0)
                self.assertEqual(core.main(["diff", str(repro), str(mixed)]), 0)
            ddoc = json.loads(out_diag.read_text(encoding="utf-8"))
            self.assertEqual(ddoc["all_kernels_count"], 1)
            self.assertEqual(ddoc["all_kernels"][0]["pmc"], {"valu_pct": 42.5})

            # Trace with only malformed kernels, overflowing span, bad PMC, and bad flags fail cleanly.
            only_bad = d / "only_bad.pt.trace.json"
            only_bad.write_text('{"traceEvents":[{"cat":"kernel","name":"k","ts":0,"dur":"bad"}]}', encoding="utf-8")
            assert_clean_error(["diagnose", str(only_bad)], "diag_only_bad")
            assert_clean_error(["diff", str(repro), str(only_bad)], "diff_only_bad")
            ovf = d / "ovf.pt.trace.json"
            ovf.write_text(
                '{"traceEvents":['
                '{"cat":"cuda_runtime","name":"hipGraphLaunch","args":{"correlation":1}},'
                '{"cat":"kernel","name":"a","ts":-1e308,"dur":10,"args":{"correlation":1}},'
                '{"cat":"kernel","name":"b","ts":1e308,"dur":10,"args":{"correlation":1}}'
                ']}',
                encoding="utf-8",
            )
            assert_clean_error(["diagnose", str(ovf)], "diag_overflow")
            pmc_scalar = d / "pmc_scalar.json"
            pmc_scalar.write_text("42", encoding="utf-8")
            assert_clean_error(["diagnose", str(repro), "--pmc", str(pmc_scalar)], "pmc_scalar")
            pmc_nul = d / "pmc_nul.csv"
            pmc_nul.write_bytes(b"Kernel_Name,VALUUtilization\nk1\x00,10\n")
            assert_clean_error(["diagnose", str(repro), "--pmc", str(pmc_nul)], "pmc_nul_csv")
            pmc_big = d / "pmc_big.csv"
            pmc_big.write_text("Kernel_Name,VALUUtilization\nk1," + "9" * 200_000 + "\n", encoding="utf-8")
            assert_clean_error(["diagnose", str(repro), "--pmc", str(pmc_big)], "pmc_big_csv")
            pmc_csv_mix = d / "pmc_csv_mix.csv"
            pmc_csv_mix.write_text(
                "Kernel_Name,VALUUtilization,L2CacheHit,MFMAUtil,valu_pct\n"
                "k_ok,true,NaN,inf,55.5\n",
                encoding="utf-8",
            )
            pmc_map = d / "pmc_map.json"
            pmc_map.write_text(
                '{"k_ok": {"kernel": [], "valu_pct": 12.0, "SQ_WAVES": ' + "9" * 400 + '}}',
                encoding="utf-8",
            )
            from servedfloor import diagnose as diag_mod
            self.assertEqual(diag_mod.load_pmc_summary(pmc_csv_mix), {"k_ok": {"valu_pct": 55.5}})
            self.assertEqual(diag_mod.load_pmc_summary(pmc_map), {"k_ok": {"valu_pct": 12.0}})
            assert_clean_error(["diagnose", str(repro), "--top", "-1"], "diag_neg_top")
            assert_clean_error(["diagnose", str(repro), "--max-steps", "0"], "diag_zero_steps")
            with self.assertRaises(core.ServedfloorError):
                diag_mod.extract_decode_steps("not-a-list")  # type: ignore[arg-type]

            # Huge digit runs, non-finite configs, E=0 regex skips, non-moe skip field types, and 400/5000-digit ints.
            for label, line in (
                ("bs_huge_digits", json.dumps({"type": "bench_skipped", "section": "moe", "what": "f E=" + "9" * 5000 + " n=1 k=1", "reason": "r"})),
                ("bs_zero", json.dumps({"type": "bench_skipped", "section": "moe", "what": "f E=0 n=1 k=1", "reason": "r"})),
                ("bs_attn_bad", '{"type":"bench_skipped","section":"attention","what":123,"reason":[]}'),
                ("info_nan_cfg", '{"type":"info","device":"d","cu":1,"configs":{"a":NaN}}'),
                ("gemm_m_1e400", '{"type":"gemm","family":"bf16","m":' + "1" + "0" * 400 + ',"n":1,"k":1,"us":1,"tflops":1}'),
                ("coll_b_1e400", '{"type":"collective","op":"allreduce","ranks":8,"bytes":' + "1" + "0" * 400 + ',"us":1}'),
            ):
                rp = d / f"{label}.jsonl"
                rp.write_text(base_rec + line + "\n", encoding="utf-8")
                assert_clean_error(["device", "--records", str(rp), "--name", "x"], label)
            # Only-zero-tflops device builds cleanly and yields clean errors when priced against a model; glm53 on a30 too.
            rz = d / "zero_tf.jsonl"
            rz.write_text(
                '{"type":"hbm","op":"read","gib":1,"gbps":100}\n'
                '{"type":"gemm","family":"bf16","m":1,"n":1,"k":1,"us":0,"tflops":0}\n',
                encoding="utf-8",
            )
            dz = d / "zero_tf.json"
            self.assertEqual(core.main(["device", "--records", str(rz), "--name", "z", "--out", str(dz)]), 0)
            assert_clean_error(["decode", "--model", "qwen3-4b", "--device", str(dz), "--tp", "1"], "zero_tf_decode")
            assert_clean_error(["diagnose", str(repro), "--model", "qwen3-4b", "--device", str(dz), "--tp", "1"], "zero_tf_diag")
            assert_clean_error(["decode", "--model", "glm53", "--device", "a30"], "glm53_on_a30")
            # 400-digit ints (float OverflowError) and 5000-digit ints (int_max_str_digits ValueError) in JSON inputs.
            dev400 = d / "dev400.json"
            dev400.write_text('{"name":"x","hbm_read_gbps":' + "1" + "0" * 400 + ',"gemm_peak_tflops":{}}', encoding="utf-8")
            assert_clean_error(["decode", "--model", "ergo", "--device", str(dev400)], "dev400")
            case400 = d / "case400.json"
            case400.write_text('{"model":"glm53","layout":{"tp":8,"ep":1,"batch":1,"ctx":8,"rows":1},"measured_step_ms":' + "1" + "0" * 400 + "}", encoding="utf-8")
            assert_clean_error(["check", "--device", "mi308x", str(case400)], "case400")
            j5000 = d / "j5000.json"
            j5000.write_text('{"k":' + "9" * 5000 + "}", encoding="utf-8")
            assert_clean_error(["diagnose", str(repro), "--pmc", str(j5000)], "pmc5000")
            with self.assertRaises(core.ServedfloorError):
                core._read_json(j5000, "test")
            with self.assertRaises(core.ServedfloorError):
                core._read_json(Path("a\x00b"), "test")
            with self.assertRaises(core.ServedfloorError):
                core._write_text(Path("a\x00b"), "x", "test")
            # Itanium demangler handles 5000-digit runs (and leading zeros) without ValueError.
            self.assertEqual(diag_mod.normalize_kernel_name("_ZN" + "9" * 5000 + "a"), "_ZN" + "9" * 66 + "...")
            self.assertEqual(diag_mod.normalize_kernel_name("_Z" + "0" * 5000 + "1a"), "a")
            # diff on extreme durations withholds non-finite speedup_pct instead of writing Infinity.
            t_big = d / "big.pt.trace.json"
            t_tiny = d / "tiny.pt.trace.json"
            t_big.write_text('{"traceEvents":[{"cat":"kernel","name":"k","ts":0,"dur":1e307}]}', encoding="utf-8")
            t_tiny.write_text('{"traceEvents":[{"cat":"kernel","name":"k","ts":0,"dur":1.0}]}', encoding="utf-8")
            diff_out = d / "diff_ext.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(core.main(["diff", str(t_big), str(t_tiny), "--json", str(diff_out)]), 0)
            self.assertIsNone(json.loads(diff_out.read_text(encoding="utf-8"))["summary"]["speedup_pct"])
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                noexec = d / "noexec"
                noexec.mkdir()
                (noexec / "r.jsonl").write_text(base_rec, encoding="utf-8")
                noexec.chmod(0o000)
                try:
                    assert_clean_error(["device", "--records", str(noexec / "r.jsonl"), "--name", "x"], "noexec_rec")
                    assert_clean_error(["diagnose", str(noexec)], "noexec_trace_dir")
                finally:
                    noexec.chmod(0o700)
            # Subprocess spot-checks for device/diagnose clean stderr.
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            for argv in (
                ["device", "--records", str(d / "rec_0.jsonl"), "--name", "x"],
                ["diagnose", str(only_bad)],
            ):
                r = subprocess.run([sys.executable, "-B", "-m", "servedfloor", *argv],
                                   capture_output=True, text=True, encoding="utf-8", cwd=ROOT, env=env)
                self.assertNotEqual(r.returncode, 0, argv)
                self.assertTrue(r.stderr.strip().startswith("servedfloor:"), r.stderr)
                self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
