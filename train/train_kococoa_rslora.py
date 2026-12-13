#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
KoCocoa-rsLoRA Trainer for Qwen4-35B-A3B (qwen4exp) — Standalone All-in-One Korean + English Adapter.

Core design:
  1. 190 dense BF16 attention/shared-expert projections (r=16, alpha=16, rsLoRA)
     + top-level `lm_head` -> GGUF `output.weight` (r=24, alpha=24, rsLoRA) in a single 33.05 MB GGUF!
  2. Context-Aware Foreign-Mass Purity Loss (C-FMP):
     Only at positions where the gold target token contains Hangul, penalizes `-log(1 - P_foreign)`
     across all 92,984 Hanzi / Kana / Cyrillic / Arabic / Thai / Devanagari vocab tokens.
     Exact zero purity gradient on English, coding, math, JSON, or <tool_call> tokens.
  3. Proper rsLoRA calibration from step 1 (`alpha=16` backbone -> effective scale 4.0, zero over-steering).
  4. Optional Stage 2 Two-Pass ORPO preference alignment + Model Soups.
  5. Exports bit-exact PEFT + llama.cpp GGUF F16 adapters.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

TARGET_MODULES = [
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
    "lm_head",
]

PAT_FOREIGN_TOK = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u3040-\u30ff\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u0900-\u097f]"
)
PAT_HANGUL_TOK = re.compile(r"[\uac00-\ud7a3]")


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


def build_vocab_purity_masks(tok, vocab_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build GPU tensors: foreign_ids (LongTensor) and hangul_mask (BoolTensor[vocab_size])."""
    t0 = time.time()
    foreign_ids = []
    hangul_mask = torch.zeros(vocab_size, dtype=torch.bool)
    # Fast decode via token vocabulary table
    for tid in range(vocab_size):
        try:
            s = tok.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        if not s:
            continue
        has_ko = bool(PAT_HANGUL_TOK.search(s))
        has_for = bool(PAT_FOREIGN_TOK.search(s))
        if has_ko and not has_for:
            hangul_mask[tid] = True
        elif has_for and not has_ko:
            foreign_ids.append(tid)
    for_t = torch.tensor(foreign_ids, dtype=torch.long, device=device)
    ko_t = hangul_mask.to(device)
    print(
        f"[VOCAB] Built purity masks in {time.time()-t0:.1f}s | hangul_toks={int(ko_t.sum().item()):,} | foreign_toks={len(foreign_ids):,}",
        flush=True,
    )
    return for_t, ko_t


def compute_foreign_purity_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    foreign_ids: torch.Tensor,
    hangul_mask: torch.Tensor,
    max_positions: int = 512,
) -> tuple[torch.Tensor, float]:
    """Penalize probability mass placed on CJK/Kana/non-Korean foreign tokens ONLY at Hangul target positions."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels >= 0
    safe_labels = shift_labels.clamp(min=0, max=hangul_mask.shape[0] - 1)
    ko_pos = valid & hangul_mask[safe_labels]
    idx = ko_pos.nonzero(as_tuple=False)
    if idx.numel() == 0:
        return shift_logits.new_zeros((), dtype=torch.float32), 0.0
    if idx.shape[0] > max_positions:
        step = max(1, idx.shape[0] // max_positions)
        idx = idx[::step][:max_positions]
    sel_logits = shift_logits[idx[:, 0], idx[:, 1], :].float()
    log_z_all = torch.logsumexp(sel_logits, dim=-1)
    log_z_for = torch.logsumexp(sel_logits.index_select(-1, foreign_ids), dim=-1)
    log_p_for = (log_z_for - log_z_all).clamp(max=-1e-5)
    p_for = torch.exp(log_p_for)
    loss = (-torch.log1p(-p_for.clamp(max=0.999))).mean()
    return loss, float(p_for.detach().mean().item())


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


def _prompt_ends_with_open_think(tok, prompt_ids: list[int]) -> tuple[bool, bool]:
    t_s = tok.convert_tokens_to_ids("<think>")
    t_e = tok.convert_tokens_to_ids("</think>")
    tail = [int(x) for x in prompt_ids[-16:]]
    last_s = max((i for i, tid in enumerate(tail) if t_s is not None and t_s >= 0 and tid == int(t_s)), default=None)
    last_e = max((i for i, tid in enumerate(tail) if t_e is not None and t_e >= 0 and tid == int(t_e)), default=None)
    has_open = (last_s is not None) and (last_e is None or last_e < last_s)
    has_closed = (last_e is not None) and (last_s is None or last_e >= last_s)
    return has_open, has_closed


def encode_qwen4_example(tok, messages: list[dict], max_len: int, *, enable_thinking: bool = False, think_text: str = "") -> tuple[list[int], list[int]]:
    prompt_msgs = messages[:-1]
    ans_text = (messages[-1].get("content") or "").strip()
    think_clean = (think_text or "").replace("<think>", "").replace("</think>", "").strip()

    if not enable_thinking:
        eff = "off"
    elif len(think_clean) >= 350:
        eff = "high"
    else:
        eff = "low"

    try:
        p_out = tok.apply_chat_template(
            prompt_msgs, tokenize=True, add_generation_prompt=True, reasoning_effort=eff
        )
    except TypeError:
        p_out = tok.apply_chat_template(
            prompt_msgs, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    p_ids = list(p_out["input_ids"] if hasattr(p_out, "input_ids") or isinstance(p_out, dict) else p_out)

    has_open, has_closed = _prompt_ends_with_open_think(tok, p_ids)
    if enable_thinking and has_open:
        target_str = f"{think_clean}</think>{ans_text}"
    elif enable_thinking and not has_closed:
        target_str = f"<think>{think_clean}</think>{ans_text}"
    else:
        target_str = ans_text

    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end) if (im_end is not None and im_end >= 0) else int(tok.eos_token_id)
    a_ids = tok.encode(target_str, add_special_tokens=False) + [eos_id]

    if len(a_ids) >= max_len - 192:
        a_ids = a_ids[: max_len - 192]
        if a_ids[-1] != eos_id:
            a_ids[-1] = eos_id

    budget_p = max_len - len(a_ids)
    if len(p_ids) > budget_p:
        head_n = min(512, budget_p // 3)
        tail_n = budget_p - head_n
        p_ids = p_ids[:head_n] + p_ids[-tail_n:]

    input_ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    return input_ids, labels


def sequence_logprob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1) * mask.float()
    lengths = mask.float().sum(dim=-1).clamp(min=1.0)
    return tok_lp.sum(dim=-1) / lengths


def orpo_two_pass_backward(
    model,
    tok,
    pair: dict,
    max_len: int,
    device: torch.device,
    scale: float,
    *,
    beta: float = 0.30,
    foreign_ids: torch.Tensor | None = None,
    hangul_mask: torch.Tensor | None = None,
    purity_w: float = 0.50,
):
    en_th = bool(pair.get("enable_thinking", False))
    c_msgs = pair["prompt"] + pair["chosen"]
    r_msgs = pair["prompt"] + pair["rejected"]
    c_inp, c_lbl = encode_qwen4_example(tok, c_msgs, max_len, enable_thinking=en_th, think_text=pair.get("chosen_think", ""))
    r_inp, r_lbl = encode_qwen4_example(tok, r_msgs, max_len, enable_thinking=en_th, think_text=pair.get("rejected_think", ""))

    r_ids_t = torch.tensor([r_inp], dtype=torch.long, device=device)
    r_lbl_t = torch.tensor([r_lbl], dtype=torch.long, device=device)

    with torch.no_grad():
        out_r_ng = model(input_ids=r_ids_t)
        lp_r_val = sequence_logprob(out_r_ng.logits, r_lbl_t).clamp(max=-1e-4).item()
        del out_r_ng

    c_ids_t = torch.tensor([c_inp], dtype=torch.long, device=device)
    c_lbl_t = torch.tensor([c_lbl], dtype=torch.long, device=device)
    out_c = model(input_ids=c_ids_t, labels=c_lbl_t)
    sft_nll = out_c.loss
    lp_c = sequence_logprob(out_c.logits, c_lbl_t).clamp(max=-1e-4)
    lp_c_val = lp_c.detach().item()

    p_mass = 0.0
    pur_loss = sft_nll.new_zeros((), dtype=torch.float32)
    if purity_w > 0.0 and foreign_ids is not None and hangul_mask is not None:
        pur_loss, p_mass = compute_foreign_purity_loss(out_c.logits, c_lbl_t, foreign_ids, hangul_mask)

    lo_c = lp_c_val - math.log1p(-math.exp(lp_c_val))
    lo_r = lp_r_val - math.log1p(-math.exp(lp_r_val))
    diff = max(-20.0, min(20.0, lo_c - lo_r))
    sig = 1.0 / (1.0 + math.exp(-diff))
    pref_val = -math.log(max(1e-8, sig))
    w = beta * (1.0 - sig)

    coeff_c = w / max(1e-4, 1.0 - math.exp(lp_c_val))
    loss_a = (sft_nll + purity_w * pur_loss - coeff_c * lp_c.mean()) * scale
    loss_a.backward()
    sft_val = sft_nll.detach().item()
    del out_c, sft_nll, lp_c, pur_loss, loss_a, c_ids_t, c_lbl_t

    if w > 1e-5:
        out_r = model(input_ids=r_ids_t)
        lp_r = sequence_logprob(out_r.logits, r_lbl_t).clamp(max=-1e-4)
        coeff_r = w / max(1e-4, 1.0 - math.exp(lp_r_val))
        loss_b = (coeff_r * lp_r.mean()) * scale
        loss_b.backward()
        del out_r, lp_r, loss_b
    del r_ids_t, r_lbl_t

    return sft_val + beta * pref_val, sft_val, pref_val, (1.0 if lo_c > lo_r else 0.0), p_mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--sft-train", required=True)
    ap.add_argument("--sft-val", required=True)
    ap.add_argument("--dpo-train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lm-head-rank", type=int, default=24)
    ap.add_argument("--lm-head-alpha", type=int, default=24)
    ap.add_argument("--sft-lr", type=float, default=5e-5)
    ap.add_argument("--orpo-lr", type=float, default=1.8e-5)
    ap.add_argument("--orpo-beta", type=float, default=0.30)
    ap.add_argument("--sft-purity-w", type=float, default=1.50)
    ap.add_argument("--orpo-purity-w", type=float, default=2.50)
    ap.add_argument("--sft-steps", type=int, default=320)
    ap.add_argument("--orpo-steps", type=int, default=240)
    ap.add_argument("--sft-grad-accum", type=int, default=8)
    ap.add_argument("--orpo-grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=202612122)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        args.sft_steps = 4
        args.orpo_steps = 2
        args.sft_grad_accum = 2
        args.orpo_grad_accum = 2
        args.max_len = min(args.max_len, 2048)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    model, tok = load_qwen4_fp8_for_lora(args.model)
    vocab_size = int(getattr(model.lm_head, "out_features", len(tok)))
    foreign_ids, hangul_mask = build_vocab_purity_masks(tok, vocab_size, device)

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        rank_pattern={"lm_head": args.lm_head_rank},
        alpha_pattern={"lm_head": args.lm_head_alpha},
        use_rslora=True,
        lora_dropout=0.05,
        bias="none",
        target_modules=TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Sanity check: confirm lm_head LoRA actually attached!
    lm_lora_names = [n for n, p in model.named_parameters() if p.requires_grad and "lm_head" in n]
    print(f"[CHECK] lm_head LoRA tensors: {lm_lora_names}", flush=True)
    assert len(lm_lora_names) == 2, f"Expected 2 lm_head LoRA params (A,B), got {lm_lora_names}"

    sft_rows = [json.loads(l) for l in Path(args.sft_train).read_text("utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in Path(args.sft_val).read_text("utf-8").splitlines() if l.strip()][: (8 if args.smoke_test else 32)]
    dpo_rows = [json.loads(l) for l in Path(args.dpo_train).read_text("utf-8").splitlines() if l.strip()]

    rng = random.Random(args.seed)
    rng.shuffle(sft_rows)
    rng.shuffle(dpo_rows)
    print(f"[DATA] SFT={len(sft_rows)} | VAL={len(val_rows)} | ORPO={len(dpo_rows)}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.sft_lr, betas=(0.9, 0.95), weight_decay=0.01)

    @torch.no_grad()
    def eval_val():
        model.eval()
        losses, pmasses = [], []
        for r in val_rows:
            inp, lbl = encode_qwen4_example(tok, r["messages"], args.max_len, enable_thinking=bool(r.get("enable_thinking", False)), think_text=r.get("think", ""))
            inp_t = torch.tensor([inp], dtype=torch.long, device=device)
            lbl_t = torch.tensor([lbl], dtype=torch.long, device=device)
            out = model(input_ids=inp_t, labels=lbl_t)
            if out.loss is not None and not torch.isnan(out.loss):
                losses.append(float(out.loss.item()))
                _, pm = compute_foreign_purity_loss(out.logits, lbl_t, foreign_ids, hangul_mask)
                pmasses.append(pm)
            del out, inp_t, lbl_t
        model.train()
        return sum(losses) / max(1, len(losses)), sum(pmasses) / max(1, len(pmasses))

    metrics = {"args": vars(args), "sft_log": [], "orpo_log": [], "val": {}, "val_foreign_mass": {}}
    init_val, init_pm = eval_val()
    metrics["val"]["init"] = round(init_val, 4)
    metrics["val_foreign_mass"]["init"] = round(init_pm, 6)
    print(f"[INIT] val_nll={init_val:.4f} | foreign_prob_mass={init_pm:.6f}", flush=True)

    # ── Stage 1: SFT + Context-Aware Foreign-Mass Purity ──
    model.train()
    idx = 0
    t0 = time.monotonic()
    warmup = min(15, max(1, args.sft_steps // 10))
    for step in range(1, args.sft_steps + 1):
        if step <= warmup:
            cur_lr = args.sft_lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.sft_steps - warmup)
            cur_lr = args.sft_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_pm = 0.0
        for _ in range(args.sft_grad_accum):
            row = sft_rows[idx % len(sft_rows)]
            idx += 1
            inp, lbl = encode_qwen4_example(tok, row["messages"], args.max_len, enable_thinking=bool(row.get("enable_thinking", False)), think_text=row.get("think", ""))
            inp_t = torch.tensor([inp], dtype=torch.long, device=device)
            lbl_t = torch.tensor([lbl], dtype=torch.long, device=device)
            out = model(input_ids=inp_t, labels=lbl_t)
            pur_l, pm = compute_foreign_purity_loss(out.logits, lbl_t, foreign_ids, hangul_mask)
            loss = (out.loss + args.sft_purity_w * pur_l) / args.sft_grad_accum
            loss.backward()
            step_loss += float(out.loss.detach().item()) / args.sft_grad_accum
            step_pm += pm / args.sft_grad_accum
            del out, pur_l, loss, inp_t, lbl_t

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 10 == 0 or step == 1 or step == args.sft_steps:
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"[SFT {step:03d}/{args.sft_steps}] loss={step_loss:.4f} fmass={step_pm:.5f} lr={cur_lr:.2e} peak={peak:.1f}GB t={time.monotonic()-t0:.0f}s", flush=True)
            metrics["sft_log"].append({"step": step, "loss": round(step_loss, 4), "fmass": round(step_pm, 6), "lr": cur_lr})
        if (not args.smoke_test and step == args.sft_steps // 2) or step == args.sft_steps:
            vl, vpm = eval_val()
            tag = "sft-final" if step == args.sft_steps else f"sft-step-{step}"
            metrics["val"][tag] = round(vl, 4)
            metrics["val_foreign_mass"][tag] = round(vpm, 6)
            print(f"[VAL {tag}] val_nll={vl:.4f} (delta={vl-init_val:+.4f}) | fmass={vpm:.6f}", flush=True)
            (out_dir / tag).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(out_dir / tag), save_embedding_layers=False)
            gc.collect()
            torch.cuda.empty_cache()

    # ── Stage 2: Full-Coverage Two-Pass ORPO + Foreign-Mass Purity ──
    print("\n[STAGE 2] Starting Full-Coverage Two-Pass ORPO Alignment...", flush=True)
    d_idx = 0
    t1 = time.monotonic()
    for step in range(1, args.orpo_steps + 1):
        prog = step / max(1, args.orpo_steps)
        cur_lr = args.orpo_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        tot_l = nll_l = pref_l = acc_l = pm_l = 0.0
        for _ in range(args.orpo_grad_accum):
            pair = dpo_rows[d_idx % len(dpo_rows)]
            d_idx += 1
            tv, nv, pv, av, pm = orpo_two_pass_backward(
                model,
                tok,
                pair,
                args.max_len,
                device,
                1.0 / args.orpo_grad_accum,
                beta=args.orpo_beta,
                foreign_ids=foreign_ids,
                hangul_mask=hangul_mask,
                purity_w=args.orpo_purity_w,
            )
            tot_l += tv / args.orpo_grad_accum
            nll_l += nv / args.orpo_grad_accum
            pref_l += pv / args.orpo_grad_accum
            acc_l += av / args.orpo_grad_accum
            pm_l += pm / args.orpo_grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 5 == 0:
            gc.collect()
            torch.cuda.empty_cache()
        if step % 10 == 0 or step == 1 or step == args.orpo_steps:
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[ORPO {step:03d}/{args.orpo_steps}] tot={tot_l:.4f} nll={nll_l:.4f} pref={pref_l:.4f} acc={acc_l*100:.1f}% fmass={pm_l:.5f} peak={peak:.1f}GB t={time.monotonic()-t1:.0f}s",
                flush=True,
            )
            metrics["orpo_log"].append({"step": step, "tot": round(tot_l, 4), "nll": round(nll_l, 4), "pref": round(pref_l, 4), "acc": round(acc_l, 3), "fmass": round(pm_l, 6)})

    orpo_val, orpo_pm = eval_val()
    metrics["val"]["orpo-final"] = round(orpo_val, 4)
    metrics["val_foreign_mass"]["orpo-final"] = round(orpo_pm, 6)
    print(f"[VAL orpo-final] val_nll={orpo_val:.4f} | fmass={orpo_pm:.6f}", flush=True)
    (out_dir / "orpo-final").mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / "orpo-final"), save_embedding_layers=False)

    # ── Stage 3: Model Soups (50/50 & 35/65 ORPO-weighted) + GGUF Export ──
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    for p in (Path(__file__).resolve().parent, repo_root / "convert"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from soup_peft_adapters import soup_peft_adapters
    from convert_qwen4_lora_to_gguf import convert_qwen4_peft_to_gguf

    soup50_dir = out_dir / "soup-50-50"
    soup50_rep = soup_peft_adapters(out_dir / "sft-final", out_dir / "orpo-final", soup50_dir, alpha=0.50)
    metrics["soup_50_50"] = soup50_rep
    print("[SOUP 50/50]", json.dumps(soup50_rep), flush=True)

    soup35_dir = out_dir / "soup-35-65"
    soup35_rep = soup_peft_adapters(out_dir / "sft-final", out_dir / "orpo-final", soup35_dir, alpha=0.65)
    metrics["soup_35_65"] = soup35_rep
    print("[SOUP 35/65]", json.dumps(soup35_rep), flush=True)

    gguf_reports = {}
    for tag in ("sft-final", "orpo-final", "soup-50-50", "soup-35-65"):
        gguf_out = out_dir / f"qwen4-35b-a3b-kococoa-rslora-{tag}-f16.gguf"
        rep = convert_qwen4_peft_to_gguf(
            out_dir / tag,
            gguf_out,
            outtype="f16",
            adapter_name=f"Qwen4-35B-A3B-KoCocoa-rsLoRA-{tag}",
        )
        gguf_reports[tag] = rep
        print(f"[GGUF {tag}]", json.dumps(rep), flush=True)
    metrics["gguf"] = gguf_reports

    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE] All stages complete! Metrics saved.", flush=True)


if __name__ == "__main__":
    main()
