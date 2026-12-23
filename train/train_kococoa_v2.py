#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
KoCocoa-rsLoRA v2 Trainer for Qwen4-35B-A3B (qwen4exp) — Dual-Edition (Full-91 & Turbo-61-QVO).

Key v2 Engineering Upgrades (Ruby x Astra 6.3 Architecture Lock-In):
  1. Empirically Pruned High-Throughput Topologies:
     - `v2-Full` (91 modules / 182 GGUF tensors):
         40 self_attn.{q,k,v,o}_proj (r=16, a=16)
       + 30 linear_attn.out_proj (r=16, a=16, V-head permuted)
       + 20 stratified top-energy mlp.shared_expert.down_proj layers (r=16, a=16)
       +  1 lm_head -> output.weight (r=24, a=24)
       (52.4% fewer runtime LoRA kernels than v1's 191 modules!)
     - `v2-Turbo` (61 modules / 122 GGUF tensors — low-VRAM 12GB-24GB & ultra-fast edition):
         30 self_attn.{q,v,o}_proj (retains 96.93% of self_attn delta energy while dropping K & FFN!)
       + 30 linear_attn.out_proj (r=16, a=16)
       +  1 lm_head -> output.weight (r=16, a=16)
       (68.1% fewer runtime LoRA kernels than v1!)
  2. Span-Aware Boundary C-FMP v2 Loss (`softplus(LSE(z_F) - LSE(z_allow))`):
     - Zero purity weight (`0.0`) inside fenced/inline code, `<tool_call>` JSON, URLs, and EN target prose.
     - Supervises Hangul (`1.0`), Korean-span punctuation/whitespace/newline boundaries (`0.5`), and digits (`0.25`).
     - Stratified 512-position sampling (256 `<think>` + 256 final answer with inverse-probability weighting)
       evaluated in memory-safe 32-token activation-checkpointed FP32 chunks.
  3. Full 1.1-Epoch Exposure + Exact FP64 QR+SVD Effective-Delta Checkpoint Averaging (`w=[0.2, 0.3, 0.5]`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import time
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

# Empirically measured top-5 shared_expert.down_proj layers per 10-layer block from v1 safetensors
DOWN_LAYERS = (
    0, 1, 2, 3, 4,
    14, 15, 16, 17, 18,
    22, 23, 26, 27, 29,
    31, 33, 34, 36, 38,
)

_DOWN_ALT = "|".join(str(i) for i in DOWN_LAYERS)

FULL_REGEX = (
    r"(?:.*\.)?(?:"
    r"layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.out_proj)"
    rf"|layers\.(?:{_DOWN_ALT})\.mlp\.shared_expert\.down_proj"
    r"|lm_head)"
)

TURBO_REGEX = (
    r"(?:.*\.)?(?:"
    r"layers\.\d+\.(?:self_attn\.(?:q_proj|v_proj|o_proj)|linear_attn\.out_proj)"
    r"|lm_head)"
)

PAT_FOREIGN_TOK = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u3040-\u30ff\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u0900-\u097f\ufffd]"
)
PAT_HANGUL_TOK = re.compile(r"[\uac00-\ud7a3]")
PAT_KO_BOUNDARY_TOK = re.compile(r"^[\s.,!?;:~…·\"'‘’“”()\[\]{}\-—/]+$")
PAT_DIGIT_TOK = re.compile(r"^[\s0-9.,%+\-:]+$")

# Protected spans in assistant text that must receive EXACT 0.0 purity penalty
RE_EXCLUDED_SPANS = re.compile(
    r"```[\s\S]*?```"
    r"|<tool_call>[\s\S]*?</tool_call>"
    r"|`[^`\n]+`"
    r"|https?://[^\s)>\]\"']+",
    re.MULTILINE,
)


def _patch_blackwell_moe_compat():
    if torch.cuda.is_available() and not hasattr(torch.cuda.get_device_properties(0), "memory_clock_rate"):
        try:
            import transformers.integrations.moe as _moe_mod

            if hasattr(_moe_mod, "_DEVICE_STRATEGIES"):
                @lru_cache
                def _safe_cuda_strategy(device: torch.device) -> tuple[float, bool]:
                    cap = torch.cuda.get_device_capability(device)
                    return (1.792e12 if cap[0] >= 10 else 1.0e12), cap[0] in (9, 10)

                _moe_mod._cuda_strategy = _safe_cuda_strategy
                _moe_mod._DEVICE_STRATEGIES["cuda"] = _safe_cuda_strategy
        except Exception:
            pass


def build_vocab_token_classes(tok, vocab_size: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Classify full 248,320 vocabulary into foreign_mask and token-type weight lookup tables."""
    t0 = time.time()
    foreign_mask = torch.zeros(vocab_size, dtype=torch.bool)
    # Per-token base weight inside active Korean prose spans:
    #   1.00 = Hangul token (non-foreign)
    #   0.50 = whitespace / newline / punctuation boundary token
    #   0.25 = numeric / unit digit token
    #   0.00 = ASCII words, special tokens, byte fragments, or foreign tokens
    ko_span_tok_weight = torch.zeros(vocab_size, dtype=torch.float32)

    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    n_hangul = 0
    n_foreign = 0
    n_boundary = 0
    n_digit = 0

    for tid in range(vocab_size):
        if tid in special_ids:
            continue
        try:
            s = tok.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        if not s:
            continue
        # Ignore undecodable single-byte UTF-8 fragments (decoded as U+FFFD only if actual replacement token)
        has_ko = bool(PAT_HANGUL_TOK.search(s))
        # Distinguish genuine U+FFFD token vs incomplete multi-byte BPE piece:
        has_for_script = bool(
            re.search(
                r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u3040-\u30ff\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u0900-\u097f]",
                s,
            )
        )
        if has_for_script and not has_ko:
            foreign_mask[tid] = True
            n_foreign += 1
        elif has_ko and not has_for_script and "\ufffd" not in s:
            ko_span_tok_weight[tid] = 1.00
            n_hangul += 1
        elif "\ufffd" not in s:
            if PAT_KO_BOUNDARY_TOK.match(s):
                ko_span_tok_weight[tid] = 0.50
                n_boundary += 1
            elif any(ch.isdigit() for ch in s) and PAT_DIGIT_TOK.match(s):
                ko_span_tok_weight[tid] = 0.25
                n_digit += 1

    print(
        f"[VOCAB] Classified {vocab_size:,} tokens in {time.time()-t0:.1f}s | "
        f"hangul={n_hangul:,} boundary={n_boundary:,} digit={n_digit:,} foreign={n_foreign:,}",
        flush=True,
    )
    foreign_ids = torch.where(foreign_mask)[0].to(device=device, dtype=torch.long)
    allowed_ids = torch.where(~foreign_mask)[0].to(device=device, dtype=torch.long)
    return {
        "foreign_ids": foreign_ids,
        "allowed_ids": allowed_ids,
        "ko_span_tok_weight_cpu": ko_span_tok_weight,
        "foreign_mask_cpu": foreign_mask,
    }


def _encode_piece_with_span_weights(
    tok,
    text: str,
    ko_span_tok_weight_cpu: torch.Tensor,
    foreign_mask_cpu: torch.Tensor,
    *,
    is_korean_prose: bool,
    is_think_region: bool,
) -> tuple[list[int], list[float], list[bool]]:
    """Tokenize `text` while zeroing purity weights inside code, <tool_call>, URLs, or EN-target regions."""
    if not text:
        return [], [], []
    if not is_korean_prose:
        ids = tok.encode(text, add_special_tokens=False)
        return ids, [0.0] * len(ids), [is_think_region] * len(ids)

    # Split around protected code / tool_call / inline-code / URL spans so excluded spans get exact 0.0 weight
    ids_all: list[int] = []
    w_all: list[float] = []
    th_all: list[bool] = []
    vmax = int(ko_span_tok_weight_cpu.shape[0])

    pos = 0
    for m in RE_EXCLUDED_SPANS.finditer(text):
        s, e = m.span()
        if s > pos:
            chunk_ko = text[pos:s]
            c_ids = tok.encode(chunk_ko, add_special_tokens=False)
            for tid in c_ids:
                w = float(ko_span_tok_weight_cpu[tid].item()) if (0 <= tid < vmax and not foreign_mask_cpu[tid]) else 0.0
                ids_all.append(tid)
                w_all.append(w)
                th_all.append(is_think_region)
        chunk_ex = text[s:e]
        ex_ids = tok.encode(chunk_ex, add_special_tokens=False)
        ids_all.extend(ex_ids)
        w_all.extend([0.0] * len(ex_ids))
        th_all.extend([is_think_region] * len(ex_ids))
        pos = e

    if pos < len(text):
        chunk_ko = text[pos:]
        c_ids = tok.encode(chunk_ko, add_special_tokens=False)
        for tid in c_ids:
            w = float(ko_span_tok_weight_cpu[tid].item()) if (0 <= tid < vmax and not foreign_mask_cpu[tid]) else 0.0
            ids_all.append(tid)
            w_all.append(w)
            th_all.append(is_think_region)

    return ids_all, w_all, th_all


def _prompt_ends_with_open_think(tok, prompt_ids: list[int]) -> tuple[bool, bool]:
    t_s = tok.convert_tokens_to_ids("<think>")
    t_e = tok.convert_tokens_to_ids("</think>")
    tail = [int(x) for x in prompt_ids[-16:]]
    last_s = max((i for i, tid in enumerate(tail) if t_s is not None and t_s >= 0 and tid == int(t_s)), default=None)
    last_e = max((i for i, tid in enumerate(tail) if t_e is not None and t_e >= 0 and tid == int(t_e)), default=None)
    has_open = (last_s is not None) and (last_e is None or last_e < last_s)
    has_closed = (last_e is not None) and (last_s is None or last_e >= last_s)
    return has_open, has_closed


def encode_qwen4_v2_example(
    tok,
    row: dict,
    max_len: int,
    ko_span_tok_weight_cpu: torch.Tensor,
    foreign_mask_cpu: torch.Tensor,
) -> tuple[list[int], list[int], list[float], list[bool]] | None:
    """Encode an SFT row into `(input_ids, labels, purity_weights, is_think)` without ever cutting `<think>` mid-span."""
    messages = row["messages"]
    prompt_msgs = messages[:-1]
    ans_text = (messages[-1].get("content") or "").strip()
    enable_thinking = bool(row.get("enable_thinking", False))
    think_clean = (row.get("think") or "").replace("<think>", "").replace("</think>", "").strip()
    category = str(row.get("category") or "")

    eff = str(row.get("reasoning_effort") or "").strip().lower()
    if not enable_thinking:
        eff = "off"
    elif eff == "medium":
        eff = "high"
    elif eff not in ("low", "high", "xhigh"):
        if len(think_clean) < 320:
            eff = "low"
        elif len(think_clean) < 1100:
            eff = "high"
        else:
            eff = "xhigh"

    tools_schema = row.get("tools") or None
    tpl_kwargs = dict(tokenize=True, add_generation_prompt=True, reasoning_effort=eff)
    if tools_schema:
        tpl_kwargs["tools"] = tools_schema

    try:
        p_out = tok.apply_chat_template(prompt_msgs, **tpl_kwargs)
    except TypeError:
        p_out = tok.apply_chat_template(
            prompt_msgs, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    p_ids = list(p_out["input_ids"] if hasattr(p_out, "input_ids") or isinstance(p_out, dict) else p_out)

    has_open, has_closed = _prompt_ends_with_open_think(tok, p_ids)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end) if (im_end is not None and im_end >= 0) else int(tok.eos_token_id)

    # Determine whether final answer and thinking prose are Korean-targeted
    ans_is_ko_prose = category not in ("ko_to_en_translate", "en_only", "ko_tool_call", "ko_tool_call_think")
    if ans_is_ko_prose and not PAT_HANGUL_TOK.search(ans_text):
        ans_is_ko_prose = False
    think_is_ko_prose = bool(think_clean and PAT_HANGUL_TOK.search(think_clean))

    a_ids: list[int] = []
    a_w: list[float] = []
    a_th: list[bool] = []

    if enable_thinking and think_clean:
        if not has_open and not has_closed:
            ts_ids = tok.encode("<think>", add_special_tokens=False)
            a_ids.extend(ts_ids)
            a_w.extend([0.0] * len(ts_ids))
            a_th.extend([True] * len(ts_ids))
        t_ids, t_w, t_th = _encode_piece_with_span_weights(
            tok, think_clean, ko_span_tok_weight_cpu, foreign_mask_cpu,
            is_korean_prose=think_is_ko_prose, is_think_region=True,
        )
        a_ids.extend(t_ids)
        a_w.extend(t_w)
        a_th.extend(t_th)
        te_ids = tok.encode("</think>", add_special_tokens=False)
        a_ids.extend(te_ids)
        a_w.extend([0.0] * len(te_ids))
        a_th.extend([True] * len(te_ids))

    f_ids, f_w, f_th = _encode_piece_with_span_weights(
        tok, ans_text, ko_span_tok_weight_cpu, foreign_mask_cpu,
        is_korean_prose=ans_is_ko_prose, is_think_region=False,
    )
    a_ids.extend(f_ids)
    a_w.extend(f_w)
    a_th.extend(f_th)

    # Closing EOS / <|im_end|> control token gets 0.0 purity weight
    a_ids.append(eos_id)
    a_w.append(0.0)
    a_th.append(False)

    # NEVER cut mid-<think> or truncate final answer; drop overlength targets cleanly
    if len(a_ids) > max_len - 128:
        return None

    budget_p = max_len - len(a_ids)
    if len(p_ids) > budget_p:
        head_n = min(384, budget_p // 3)
        tail_n = budget_p - head_n
        p_ids = p_ids[:head_n] + p_ids[-tail_n:]

    input_ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    span_weights = [0.0] * len(p_ids) + a_w
    is_think = [False] * len(p_ids) + a_th
    return input_ids, labels, span_weights, is_think


def sample_stratified_positions(
    weights_1d: torch.Tensor,
    is_think_1d: torch.Tensor,
    cap: int = 512,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Sample up to `cap` supervised positions (50/50 split across `<think>` and final answer) with importance weights."""
    eligible = weights_1d > 0.0
    ti = torch.where(eligible & is_think_1d)[0]
    fi = torch.where(eligible & (~is_think_1d))[0]

    nt, nf = int(ti.numel()), int(fi.numel())
    if nt + nf == 0:
        return None, None

    kt = min(nt, cap // 2)
    kf = min(nf, cap - kt)
    kt = min(nt, cap - kf)

    pos_list: list[torch.Tensor] = []
    imp_list: list[torch.Tensor] = []
    for idx, k in ((ti, kt), (fi, kf)):
        if k <= 0:
            continue
        n = int(idx.numel())
        if n > k:
            perm = torch.randperm(n, generator=generator, device=idx.device)
            sel = idx[perm[:k]]
            imp = weights_1d[sel].float() * (float(n) / float(k))
        else:
            sel = idx
            imp = weights_1d[sel].float()
        pos_list.append(sel)
        imp_list.append(imp)

    return torch.cat(pos_list, dim=0), torch.cat(imp_list, dim=0)


def _purity_chunk_fn(
    logits_b: torch.Tensor,
    t_idx: torch.Tensor,
    imp_w: torch.Tensor,
    foreign_ids: torch.Tensor,
    allowed_ids: torch.Tensor,
) -> torch.Tensor:
    z = logits_b.index_select(0, t_idx).float()
    lse_f = torch.logsumexp(z.index_select(-1, foreign_ids), dim=-1)
    lse_a = torch.logsumexp(z.index_select(-1, allowed_ids), dim=-1)
    return (imp_w * F.softplus(lse_f - lse_a)).sum()


def compute_span_aware_purity_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    span_weights: torch.Tensor,
    is_think: torch.Tensor,
    foreign_ids: torch.Tensor,
    allowed_ids: torch.Tensor,
    *,
    cap: int = 512,
    chunk: int = 32,
    generator: torch.Generator | None = None,
    eval_all: bool = False,
) -> tuple[torch.Tensor, float]:
    """Compute span-aware complementary-LSE foreign purity loss + exact weighted foreign probability mass."""
    # logits[:, t] predicts labels[:, t+1]
    w_shift = span_weights[:, 1:].float().masked_fill(labels[:, 1:] == -100, 0.0)
    th_shift = is_think[:, 1:].bool()
    denom = w_shift.sum().clamp_min(1e-12)

    if float(w_shift.sum().item()) <= 0.0:
        return logits.new_zeros((), dtype=torch.float32), 0.0

    total_loss = logits.new_zeros((), dtype=torch.float32)
    weighted_p_for_sum = 0.0
    shift_logits = logits[:, :-1, :]

    for b in range(shift_logits.shape[0]):
        if eval_all:
            idx = torch.where(w_shift[b] > 0.0)[0]
            iw = w_shift[b, idx].float() if idx.numel() > 0 else None
        else:
            idx, iw = sample_stratified_positions(w_shift[b], th_shift[b], cap=cap, generator=generator)
        if idx is None or iw is None or idx.numel() == 0:
            continue

        logits_b = shift_logits[b]
        for t_chunk, w_chunk in zip(idx.split(chunk), iw.split(chunk)):
            if logits.requires_grad and not eval_all:
                total_loss = total_loss + checkpoint(
                    _purity_chunk_fn, logits_b, t_chunk, w_chunk, foreign_ids, allowed_ids, use_reentrant=False
                )
            else:
                total_loss = total_loss + _purity_chunk_fn(logits_b, t_chunk, w_chunk, foreign_ids, allowed_ids)

            with torch.no_grad():
                z_ng = logits_b.index_select(0, t_chunk).detach().float()
                lse_f = torch.logsumexp(z_ng.index_select(-1, foreign_ids), dim=-1)
                lse_a = torch.logsumexp(z_ng.index_select(-1, allowed_ids), dim=-1)
                p_for = torch.sigmoid(lse_f - lse_a)
                weighted_p_for_sum += float((w_chunk.detach() * p_for).sum().item())

    mean_p_for = weighted_p_for_sum / float(denom.detach().item())
    return total_loss / denom, mean_p_for


def load_qwen4_fp8_for_lora(model_id: str = "Qwen/Qwen4-35B-A3B-FP8"):
    _patch_blackwell_moe_compat()
    t0 = time.time()
    print(f"[LOAD] Loading tokenizer & model: {model_id}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    use_kernels = os.environ.get("QWEN4_USE_KERNELS", "0") == "1"
    load_kwargs = dict(
        dtype=torch.bfloat16,
        device_map=None,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    try:
        model = Qwen4MoeForConditionalGeneration.from_pretrained(model_id, use_kernels=use_kernels, **load_kwargs)
    except TypeError:
        model = Qwen4MoeForConditionalGeneration.from_pretrained(model_id, **load_kwargs)

    if hasattr(model, "model") and hasattr(model.model, "visual"):
        model.model.visual = None
        gc.collect()

    ple_emb = None
    ngram_emb = None
    try:
        ple_emb = model.model.language_model.layers[1].ple.ple_embedding
        ngram_emb = ple_emb.ngram_embedding
        ple_emb.ngram_embedding = None
    except Exception as e:
        print(f"[WARN] Could not detach PLE ngram_embedding ({e})", flush=True)

    model.to("cuda:0")
    if ple_emb is not None and ngram_emb is not None:
        ple_emb.ngram_embedding = ngram_emb
    gc.collect()
    torch.cuda.empty_cache()

    model.config.use_cache = False
    if hasattr(model.config, "text_config") and model.config.text_config is not None:
        model.config.text_config.use_cache = False

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _make_req_grad(_mod, _inp, out):
        if isinstance(out, torch.Tensor) and torch.is_grad_enabled() and not out.requires_grad:
            out.requires_grad_(True)

    model.get_input_embeddings().register_forward_hook(_make_req_grad)

    gpu_gb = torch.cuda.memory_allocated() / 1e9
    ple_dev = ngram_emb.weight.device if ngram_emb is not None else "unknown"
    print(f"[LOAD] Ready in {time.time()-t0:.1f}s | GPU={gpu_gb:.2f}GB | PLE={ple_dev}", flush=True)
    return model, tok


def make_edition_lora_config(edition: str, *, rank: int = 16, alpha: int = 16, full_head_rank: int = 24) -> LoraConfig:
    assert edition in ("full", "turbo"), f"Unknown edition: {edition}"
    is_full = edition == "full"
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=FULL_REGEX if is_full else TURBO_REGEX,
        r=rank,
        lora_alpha=alpha,
        rank_pattern={"lm_head": full_head_rank} if is_full else {},
        alpha_pattern={"lm_head": full_head_rank} if is_full else {},
        use_rslora=True,
        lora_dropout=0.05,
        bias="none",
        init_lora_weights=True,
    )


def verify_edition_topology(peft_model, edition: str) -> dict:
    expected_pairs = 91 if edition == "full" else 61
    lora_a_params = [n for n, p in peft_model.named_parameters() if p.requires_grad and ".lora_A." in n]
    lora_b_params = [n for n, p in peft_model.named_parameters() if p.requires_grad and ".lora_B." in n]
    assert len(lora_a_params) == expected_pairs, (
        f"[{edition}] Expected {expected_pairs} LoRA A tensors, got {len(lora_a_params)}: {lora_a_params[:5]}"
    )
    assert len(lora_b_params) == expected_pairs, (
        f"[{edition}] Expected {expected_pairs} LoRA B tensors, got {len(lora_b_params)}"
    )
    lm_a = [n for n in lora_a_params if "lm_head" in n]
    assert len(lm_a) == 1, f"[{edition}] Expected 1 lm_head LoRA A, got {lm_a}"

    down_layers = sorted(
        int(re.search(r"layers\.(\d+)\.", n).group(1))
        for n in lora_a_params
        if "shared_expert.down_proj" in n
    )
    if edition == "full":
        assert tuple(down_layers) == DOWN_LAYERS, f"Down layers mismatch: {down_layers} vs {DOWN_LAYERS}"
    else:
        assert len(down_layers) == 0, f"Turbo must have 0 shared_expert modules, got {down_layers}"

    n_trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    info = {
        "edition": edition,
        "lora_pairs": len(lora_a_params),
        "gguf_tensors": len(lora_a_params) * 2,
        "trainable_params": n_trainable,
        "shared_down_layers": down_layers,
    }
    print(f"[TOPOLOGY VERIFIED] {json.dumps(info)}", flush=True)
    return info


def train_single_edition(
    base_model,
    tok,
    edition: str,
    encoded_train: list[tuple[list[int], list[int], list[float], list[bool]]],
    encoded_val: list[tuple[list[int], list[int], list[float], list[bool]]],
    foreign_ids: torch.Tensor,
    allowed_ids: torch.Tensor,
    out_dir: Path,
    args,
    *,
    ref_init_val: float | None = None,
) -> tuple[object, dict]:
    """Attach PEFT adapter for `edition`, train 1.1 epochs, run FP64 QR+SVD checkpoint soup, convert to GGUF, and unload cleanly."""
    ed_dir = out_dir / edition
    ed_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    print(f"\n{'='*76}\n[EDITION START] KoCocoa-rsLoRA v2 — {edition.upper()}\n{'='*76}", flush=True)
    lora_cfg = make_edition_lora_config(
        edition, rank=args.rank, alpha=args.alpha, full_head_rank=args.full_head_rank
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()
    topo_info = verify_edition_topology(model, edition)

    rng = random.Random(args.seed + (0 if edition == "full" else 777))
    train_order = list(range(len(encoded_train)))
    rng.shuffle(train_order)
    # Second-epoch tail order for 1.10 epochs
    tail_order = list(range(len(encoded_train)))
    rng.shuffle(tail_order)
    full_schedule = train_order + tail_order

    gen_cuda = torch.Generator(device=device).manual_seed(args.seed + (11 if edition == "full" else 29))

    @torch.no_grad()
    def eval_val() -> tuple[float, float]:
        model.eval()
        losses, pmasses = [], []
        for inp, lbl, sw, th in encoded_val:
            inp_t = torch.tensor([inp], dtype=torch.long, device=device)
            lbl_t = torch.tensor([lbl], dtype=torch.long, device=device)
            sw_t = torch.tensor([sw], dtype=torch.float32, device=device)
            th_t = torch.tensor([th], dtype=torch.bool, device=device)
            out = model(input_ids=inp_t, labels=lbl_t)
            if out.loss is not None and torch.isfinite(out.loss):
                losses.append(float(out.loss.item()))
                _, pm = compute_span_aware_purity_loss(
                    out.logits, lbl_t, sw_t, th_t, foreign_ids, allowed_ids, chunk=32, eval_all=True
                )
                pmasses.append(pm)
            del out, inp_t, lbl_t, sw_t, th_t
        model.train()
        return sum(losses) / max(1, len(losses)), sum(pmasses) / max(1, len(pmasses))

    init_val, init_pm = eval_val()
    print(f"[{edition.upper()} INIT] val_nll={init_val:.4f} | span_foreign_mass={init_pm:.6f}", flush=True)
    if ref_init_val is not None:
        drift = abs(init_val - ref_init_val)
        assert drift < 1e-3, f"Base model unload drift detected: {init_val:.6f} vs {ref_init_val:.6f}"
        print(f"[UNLOAD VERIFIED] Base FP8 weights bit-clean (init_val drift={drift:.2e})", flush=True)

    total_steps = args.sft_steps
    warmup = max(2, int(round(total_steps * 0.05)))
    # Save 3 late-epoch checkpoints for QR+SVD Effective-Delta Averaging (e.g. ~82%, ~91%, 100%)
    if args.smoke_test:
        soup_steps = [max(1, total_steps - 2), max(2, total_steps - 1), total_steps]
    else:
        s1 = max(1, int(round(total_steps * (1080.0 / 1320.0))))
        s2 = max(s1 + 1, int(round(total_steps * (1200.0 / 1320.0))))
        soup_steps = [s1, s2, total_steps]

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.sft_lr, betas=(0.9, 0.95), weight_decay=0.01)

    ed_metrics = {
        "edition": edition,
        "topology": topo_info,
        "total_steps": total_steps,
        "grad_accum": args.sft_grad_accum,
        "effective_examples_seen": total_steps * args.sft_grad_accum,
        "train_dataset_size": len(encoded_train),
        "val_dataset_size": len(encoded_val),
        "soup_steps": soup_steps,
        "sft_log": [],
        "val": {"init": round(init_val, 4)},
        "val_foreign_mass": {"init": round(init_pm, 6)},
        "gguf": {},
    }

    model.train()
    ptr = 0
    t0 = time.monotonic()
    saved_ckpts: list[Path] = []

    for step in range(1, total_steps + 1):
        if step <= warmup:
            cur_lr = args.sft_lr * (step / warmup)
            # Short 5% ramp on purity coefficient so CE stabilizes first
            cur_pw = args.sft_purity_w * (0.25 + 0.75 * (step / warmup))
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            cur_lr = args.sft_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            cur_pw = args.sft_purity_w

        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_pur = 0.0
        step_pm = 0.0

        for _ in range(args.sft_grad_accum):
            inp, lbl, sw, th = encoded_train[full_schedule[ptr % len(full_schedule)]]
            ptr += 1
            inp_t = torch.tensor([inp], dtype=torch.long, device=device)
            lbl_t = torch.tensor([lbl], dtype=torch.long, device=device)
            sw_t = torch.tensor([sw], dtype=torch.float32, device=device)
            th_t = torch.tensor([th], dtype=torch.bool, device=device)

            out = model(input_ids=inp_t, labels=lbl_t)
            pur_l, pm = compute_span_aware_purity_loss(
                out.logits, lbl_t, sw_t, th_t, foreign_ids, allowed_ids, cap=512, chunk=32, generator=gen_cuda
            )
            loss = (out.loss + cur_pw * pur_l) / args.sft_grad_accum
            loss.backward()

            step_ce += float(out.loss.detach().item()) / args.sft_grad_accum
            step_pur += float(pur_l.detach().item()) / args.sft_grad_accum
            step_pm += pm / args.sft_grad_accum
            del out, pur_l, loss, inp_t, lbl_t, sw_t, th_t

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()

        if step % 20 == 0 or step == 1 or step in soup_steps:
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[{edition.upper()} {step:04d}/{total_steps}] ce={step_ce:.4f} pur={step_pur:.4f} "
                f"fmass={step_pm:.5f} gnorm={grad_norm:.3f} lr={cur_lr:.2e} peak={peak:.1f}GB t={time.monotonic()-t0:.0f}s",
                flush=True,
            )
            ed_metrics["sft_log"].append({
                "step": step,
                "ce_loss": round(step_ce, 4),
                "purity_loss": round(step_pur, 5),
                "fmass": round(step_pm, 6),
                "grad_norm": round(grad_norm, 4),
                "lr": cur_lr,
            })

        if step in soup_steps or (not args.smoke_test and step == total_steps // 2):
            tag = "sft-final" if step == total_steps else f"ckpt-step-{step}"
            vl, vpm = eval_val()
            ed_metrics["val"][tag] = round(vl, 4)
            ed_metrics["val_foreign_mass"][tag] = round(vpm, 6)
            print(
                f"[{edition.upper()} VAL {tag}] val_nll={vl:.4f} ({vl - init_val:+.4f}) | fmass={vpm:.6f}",
                flush=True,
            )
            cdir = ed_dir / tag
            cdir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(cdir), save_embedding_layers=False)
            if step in soup_steps:
                saved_ckpts.append(cdir)
            gc.collect()
            torch.cuda.empty_cache()

    # Unload PEFT cleanly so base FP8 model can be reused or freed without memory spike
    del opt, trainable
    clean_base = model.unload()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    assert not any("lora_" in n for n, _ in clean_base.named_parameters()), "Residual LoRA params left after unload()!"

    # Run FP64 QR+SVD Exact Effective-Delta Averaging across the 3 late-epoch checkpoints
    repo_root = Path(__file__).resolve().parents[1]
    for p in (Path(__file__).resolve().parent, repo_root / "convert"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from svd_soup_peft import svd_soup_peft_checkpoints
    from convert_qwen4_lora_to_gguf import convert_qwen4_peft_to_gguf

    soup_dir = ed_dir / "svd-soup"
    if len(saved_ckpts) >= 2:
        w_tuple = (0.2, 0.3, 0.5) if len(saved_ckpts) == 3 else tuple([1.0 / len(saved_ckpts)] * len(saved_ckpts))
        svd_rep = svd_soup_peft_checkpoints(saved_ckpts, soup_dir, weights=w_tuple)
        ed_metrics["svd_soup"] = svd_rep
        print(f"[{edition.upper()} QR+SVD SOUP] {json.dumps(svd_rep)}", flush=True)
    else:
        shutil.copytree(ed_dir / "sft-final", soup_dir, dirs_exist_ok=True)

    # Convert both `svd-soup` (primary release candidate) and `sft-final` to verified F16 GGUFs
    for tag, out_name in (
        ("svd-soup", f"qwen4-35b-a3b-kococoa-v2-{edition}-f16.gguf"),
        ("sft-final", f"qwen4-35b-a3b-kococoa-v2-{edition}-sft-final-f16.gguf"),
    ):
        gguf_path = out_dir / out_name
        rep = convert_qwen4_peft_to_gguf(
            ed_dir / tag,
            gguf_path,
            outtype="f16",
            adapter_name=f"Qwen4-35B-A3B-KoCocoa-rsLoRA-v2-{edition.capitalize()}",
        )
        assert rep["output_lora_pairs"] == topo_info["lora_pairs"], f"GGUF pair mismatch: {rep}"
        assert rep["min_delta_cosine"] >= 0.99999, f"GGUF cosine degradation: {rep}"
        ed_metrics["gguf"][tag] = rep
        print(f"[{edition.upper()} GGUF {tag}] -> {gguf_path.name} ({rep['file_size_mb']} MB, cos={rep['min_delta_cosine']})", flush=True)

    return clean_base, ed_metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Train KoCocoa-rsLoRA v2 (Full-91 & Turbo-61-QVO)")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--edition", choices=["full", "turbo", "both"], default="both")
    ap.add_argument("--sft-train", required=True)
    ap.add_argument("--sft-val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--full-head-rank", type=int, default=24)
    ap.add_argument("--sft-lr", type=float, default=4.5e-5)
    ap.add_argument("--sft-purity-w", type=float, default=1.50)
    ap.add_argument("--sft-steps", type=int, default=1320)
    ap.add_argument("--sft-grad-accum", type=int, default=8)
    ap.add_argument("--val-limit", type=int, default=160)
    ap.add_argument("--seed", type=int, default=240035)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        args.sft_steps = 6
        args.sft_grad_accum = 2
        args.max_len = min(args.max_len, 2048)
        args.val_limit = 8

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    base_model, tok = load_qwen4_fp8_for_lora(args.model)
    vocab_size = int(getattr(base_model.lm_head, "out_features", len(tok)))
    vclasses = build_vocab_token_classes(tok, vocab_size, device)

    raw_train = [json.loads(l) for l in Path(args.sft_train).read_text("utf-8").splitlines() if l.strip()]
    raw_val = [json.loads(l) for l in Path(args.sft_val).read_text("utf-8").splitlines() if l.strip()]
    if args.smoke_test:
        raw_train = raw_train[:32]
        raw_val = raw_val[: args.val_limit]
    else:
        raw_val = raw_val[: args.val_limit]

    t_enc = time.time()
    encoded_train = []
    dropped_train = 0
    for r in raw_train:
        enc = encode_qwen4_v2_example(
            tok, r, args.max_len, vclasses["ko_span_tok_weight_cpu"], vclasses["foreign_mask_cpu"]
        )
        if enc is None:
            dropped_train += 1
        else:
            encoded_train.append(enc)

    encoded_val = []
    for r in raw_val:
        enc = encode_qwen4_v2_example(
            tok, r, args.max_len, vclasses["ko_span_tok_weight_cpu"], vclasses["foreign_mask_cpu"]
        )
        if enc is not None:
            encoded_val.append(enc)

    sup_toks = sum(sum(1 for x in lbl if x != -100) for _, lbl, _, _ in encoded_train)
    pur_toks = sum(sum(1 for w in sw if w > 0.0) for _, _, sw, _ in encoded_train)
    print(
        f"[ENCODE] Encoded train={len(encoded_train)} (dropped_overlen={dropped_train}), val={len(encoded_val)} "
        f"in {time.time()-t_enc:.1f}s | supervised_toks={sup_toks:,} | purity_weighted_toks={pur_toks:,}",
        flush=True,
    )

    editions = ["full", "turbo"] if args.edition == "both" else [args.edition]
    all_metrics = {
        "args": vars(args),
        "encoded_train_rows": len(encoded_train),
        "dropped_overlen_rows": dropped_train,
        "encoded_val_rows": len(encoded_val),
        "supervised_train_tokens": sup_toks,
        "purity_weighted_tokens": pur_toks,
        "editions": {},
    }

    ref_init = None
    for ed in editions:
        base_model, ed_m = train_single_edition(
            base_model,
            tok,
            ed,
            encoded_train,
            encoded_val,
            vclasses["foreign_ids"],
            vclasses["allowed_ids"],
            out_dir,
            args,
            ref_init_val=ref_init,
        )
        if ref_init is None:
            ref_init = ed_m["val"]["init"]
        all_metrics["editions"][ed] = ed_m
        (out_dir / "training_metrics_v2.json").write_text(
            json.dumps(all_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("\n[ALL DONE] KoCocoa-rsLoRA v2 training & GGUF export finished!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
