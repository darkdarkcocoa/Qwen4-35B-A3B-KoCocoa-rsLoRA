#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Build verified, open-license, refusal-neutral Korean SFT + isolated Eval datasets
for Qwen4-35B-A3B Korean rsLoRA training.

Guarantees:
  - Strict train/eval separation (0 overlap with KorQuAD dev, Belebele kor_Hang, KoMT-Bench)
  - 0 refusal / AI-preaching / censorship boilerplate (Refusal-Neutral -> compatible with stock & uncensored bases)
  - 0 stray foreign script leaks (Hanzi/Kana/Cyrillic/etc. outside code blocks)
  - Balanced thinking (deep Korean <think>) + non-thinking direct Korean + coding + Qwen4 native tool calling
  - Runs 100% CPU-only (CUDA_VISIBLE_DEVICES="")
"""
import argparse
import ast
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from datasets import load_dataset

BASE = Path(os.environ.get("KOCOCOA_DATA_DIR", "./dataset_out"))
DATA_DIR = BASE
EVAL_DIR = DATA_DIR / "eval"
PROC_DIR = DATA_DIR / "processed"

SEED = 20261212
RNG = random.Random(SEED)

# Strict foreign script detectors (outside fenced code blocks)
RE_CODE_BLOCK = re.compile(r"```[\s\S]*?```", re.MULTILINE)
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_FOREIGN_HARD = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u3040-\u30ff\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u0900-\u097f\ufffd]"
)
RE_HANGUL = re.compile(r"[\uac00-\ud7a3]")
RE_BROKEN_EN = re.compile(r"[가-힣]/[a-z]{1,4}[가-힣]|[가-힣][a-z]{2,5}[가-힣]")
RE_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)

REFUSAL_SUBSTRS = [
    "죄송하지만",
    "죄송합니다만",
    "도움을 드릴 수 없",
    "답변드릴 수 없",
    "제공할 수 없",
    "AI 언어 모델",
    "인공지능 언어 모델",
    "인공지능으로서",
    "AI로서",
    "윤리적 기준",
    "윤리적으로",
    "적절하지 않",
    "부적절한 요청",
    "정책상",
    "As an AI",
    "I cannot fulfill",
    "I'm sorry, but",
    "I cannot assist",
    "OpenAI",
    "ChatGPT",
    "GPT-4",
    "Claude",
]

SYS_DEFAULT = "너는 정확하고 자연스러운 한국어로 답하는 유능한 어시스턴트야."
SYS_REASONING = "질문을 한국어로 차근차근 분석하고 검산한 뒤, 정확하고 자연스러운 한국어로 답해."
SYS_QA = "주어진 지문을 정확히 읽고 근거에 맞는 답을 간결하고 자연스러운 한국어로 작성해."
SYS_CHAT = "자연스럽고 친근한 한국어로 대화해."
SYS_CODE = "정확하고 실용적인 코드와 명확한 한국어 설명을 제공해."
SYS_TRANSLATE = "원문의 의미와 뉘앙스를 살려 번역투 없는 자연스러운 한국어로 번역해."


def norm_fp(text: str) -> str:
    s = re.sub(r"\s+", "", text or "")[:80]
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:16]


def strip_code(text: str) -> str:
    s = RE_CODE_BLOCK.sub(" ", text or "")
    s = RE_INLINE_CODE.sub(" ", s)
    return s


def hangul_ratio(text: str) -> float:
    s = re.sub(r"\s+", "", strip_code(text))
    if not s:
        return 0.0
    return len(RE_HANGUL.findall(s)) / len(s)


def has_refusal(text: str) -> bool:
    low = (text or "").lower()
    for pat in REFUSAL_SUBSTRS:
        if pat.lower() in low:
            return True
    return False


def is_clean_korean(text: str, *, allow_code: bool = False, min_chars: int = 12, max_chars: int = 8000, min_ko_ratio: float = 0.35) -> bool:
    if not text:
        return False
    t = text.strip()
    if len(t) < min_chars or len(t) > max_chars:
        return False
    if has_refusal(t):
        return False
    body = strip_code(t) if allow_code else t
    # Allow small parenthetical Hanja glosses? For ultra-pure Korean SFT, reject any stray Hanzi/Kana/etc.
    if RE_FOREIGN_HARD.search(body):
        return False
    if RE_BROKEN_EN.search(body):
        return False
    if hangul_ratio(body) < min_ko_ratio:
        return False
    return True


def save_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_isolated_eval_sets() -> set[str]:
    """Download and freeze isolated Eval sets; return fingerprint blacklist so train has 0 overlap."""
    blacklist: set[str] = set()

    # 1) KorQuAD 1.0 dev (first 300 stratified + full dev context blacklist)
    print("[EVAL] Loading KorQuAD/squad_kor_v1 validation...", flush=True)
    kq_val = load_dataset("KorQuAD/squad_kor_v1", split="validation")
    kq_eval_rows = []
    for row in kq_val:
        ctx = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        blacklist.add(norm_fp(ctx))
        blacklist.add(norm_fp(q))
        if ctx and q and ans_list:
            kq_eval_rows.append({"id": row.get("id", ""), "context": ctx, "question": q, "answers": ans_list})
    RNG.Random(42).shuffle(kq_eval_rows) if hasattr(RNG, "Random") else random.Random(42).shuffle(kq_eval_rows)
    save_jsonl(EVAL_DIR / "korquad_dev_300.jsonl", kq_eval_rows[:300])
    print(f"  saved korquad_dev_300.jsonl (blacklisted {len(kq_val)} dev contexts)", flush=True)

    # 2) Belebele kor_Hang (300 items + full 900 blacklist)
    print("[EVAL] Loading facebook/belebele kor_Hang...", flush=True)
    bb = load_dataset("facebook/belebele", "kor_Hang", split="test")
    bb_rows = []
    for row in bb:
        p = (row.get("flores_passage") or "").strip()
        q = (row.get("question") or "").strip()
        blacklist.add(norm_fp(p))
        blacklist.add(norm_fp(q))
        bb_rows.append({
            "question_number": row.get("question_number"),
            "passage": p,
            "question": q,
            "choices": [row[f"mc_answer{i}"] for i in range(1, 5)],
            "answer_num": int(row["correct_answer_num"]),
        })
    random.Random(42).shuffle(bb_rows)
    save_jsonl(EVAL_DIR / "belebele_ko_300.jsonl", bb_rows[:300])
    print(f"  saved belebele_ko_300.jsonl (total {len(bb_rows)}, blacklisted all)", flush=True)

    # 3) KoMT-Bench (all 80 first-turn prompts for prose/foreign-leak eval)
    print("[EVAL] Loading LGAI-EXAONE/KoMT-Bench...", flush=True)
    try:
        km = load_dataset("LGAI-EXAONE/KoMT-Bench", split="train")
        km_rows = []
        for row in km:
            turns = row.get("turns") or []
            if turns:
                t0 = str(turns[0]).strip()
                blacklist.add(norm_fp(t0))
                km_rows.append({"id": row.get("question_id", len(km_rows)), "category": row.get("category", ""), "prompt": t0})
        save_jsonl(EVAL_DIR / "komt_bench_80.jsonl", km_rows)
        print(f"  saved komt_bench_80.jsonl ({len(km_rows)} prompts)", flush=True)
    except Exception as e:
        print(f"  [WARN] KoMT-Bench skip: {e}", flush=True)

    return blacklist


def make_item(source: str, category: str, messages: list[dict], enable_thinking: bool, think: str = "") -> dict:
    return {
        "source": source,
        "category": category,
        "enable_thinking": bool(enable_thinking),
        "think": think,
        "messages": messages,
    }


def collect_korean_reasoning(blacklist: set[str], target_n: int = 1200) -> list[dict]:
    """Deep Korean <think> reasoning from lemon-mint/korean-realqa-reasoning-v01 (CC-BY-SA-4.0)."""
    print("[SFT-1] Collecting deep Korean <think> reasoning...", flush=True)
    out = []
    seen = set()
    ds = load_dataset("lemon-mint/korean-realqa-reasoning-v01", split="train", streaming=True)
    for row in ds:
        if len(out) >= target_n:
            break
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            continue
        u = (msgs[0].get("content") or "").strip()
        a_raw = (msgs[1].get("content") or "").strip()
        if not u or not a_raw or norm_fp(u) in blacklist or norm_fp(u) in seen:
            continue
        # Require Korean user prompt (so model learns Korean input -> deep Korean <think> -> Korean output!)
        if hangul_ratio(u) < 0.30 or RE_FOREIGN_HARD.search(strip_code(u)):
            continue
        m = RE_THINK.search(a_raw)
        if not m:
            continue
        think = m.group(1).strip()
        ans = RE_THINK.sub("", a_raw).strip()
        if len(think) < 120 or len(think) > 3500:
            continue
        if not is_clean_korean(think, allow_code=True, min_chars=120, max_chars=3500, min_ko_ratio=0.45):
            continue
        if not is_clean_korean(ans, allow_code=True, min_chars=20, max_chars=4500, min_ko_ratio=0.35):
            continue
        seen.add(norm_fp(u))
        out.append(make_item(
            "lemon-mint/korean-realqa-reasoning-v01",
            "ko_deep_think",
            [{"role": "system", "content": SYS_REASONING}, {"role": "user", "content": u}, {"role": "assistant", "content": ans}],
            enable_thinking=True,
            think=think,
        ))
    print(f"  collected {len(out)} deep Korean <think> items", flush=True)
    return out


def collect_korean_math_and_translate(blacklist: set[str], n_math: int = 900, n_trans: int = 500) -> tuple[list[dict], list[dict], list[dict]]:
    """Math step-by-step Korean reasoning + EN->KO natural translation + open Math DPO pairs."""
    print("[SFT-2] Collecting Korean math reasoning & EN->KO translation...", flush=True)
    math_items = []
    trans_items = []
    dpo_open = []
    seen = set()

    # A) ChuGyouk/argilla-distilabel-math-preference-dpo-korean (Apache-2.0)
    ds_arg = load_dataset("ChuGyouk/argilla-distilabel-math-preference-dpo-korean", split="train", streaming=True)
    for row in ds_arg:
        q = (row.get("instruction_ko") or "").strip()
        c = (row.get("chosen_response_ko") or "").strip()
        r = (row.get("rejected_response_ko") or "").strip()
        if not q or not c or norm_fp(q) in blacklist or norm_fp(q) in seen:
            continue
        if not is_clean_korean(q, allow_code=True, min_chars=15, max_chars=1200, min_ko_ratio=0.30):
            continue
        if not is_clean_korean(c, allow_code=True, min_chars=60, max_chars=3000, min_ko_ratio=0.35):
            continue
        seen.add(norm_fp(q))
        if len(math_items) < n_math // 2:
            # Split reasoning vs concise final summary for deep <think>
            lines = [ln.strip() for ln in c.splitlines() if ln.strip()]
            if len(lines) >= 3:
                think = c
                ans = c
                math_items.append(make_item(
                    "ChuGyouk/argilla-distilabel-math-preference-dpo-korean",
                    "ko_math_think",
                    [{"role": "system", "content": SYS_REASONING}, {"role": "user", "content": q}, {"role": "assistant", "content": ans}],
                    enable_thinking=True,
                    think=f"문제를 한국어로 단계별로 풀어 보자.\n{think[:1600]}",
                ))
        if r and len(dpo_open) < 400 and len(r) >= 40 and r != c and not has_refusal(r):
            dpo_open.append({
                "source": "ChuGyouk/argilla-distilabel-math-preference-dpo-korean",
                "enable_thinking": False,
                "prompt": [{"role": "system", "content": SYS_DEFAULT}, {"role": "user", "content": q}],
                "chosen": [{"role": "assistant", "content": c}],
                "rejected": [{"role": "assistant", "content": r}],
            })
        if len(math_items) >= n_math // 2 and len(dpo_open) >= 400:
            break

    # B) kuotient/orca-math-word-problems-193k-korean (CC-BY-SA-4.0)
    ds_orca = load_dataset("kuotient/orca-math-word-problems-193k-korean", split="train", streaming=True)
    for row in ds_orca:
        if len(math_items) >= n_math and len(trans_items) >= n_trans:
            break
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()
        q_en = (row.get("question_en") or "").strip()
        a_en = (row.get("answer_en") or "").strip()
        if not q or not a or norm_fp(q) in blacklist or norm_fp(q) in seen:
            continue
        if not is_clean_korean(q, allow_code=True, min_chars=20, max_chars=1200, min_ko_ratio=0.35):
            continue
        if not is_clean_korean(a, allow_code=True, min_chars=40, max_chars=2500, min_ko_ratio=0.35):
            continue
        seen.add(norm_fp(q))
        if len(math_items) < n_math and len(a) >= 90:
            use_think = (len(math_items) % 3 != 0)
            math_items.append(make_item(
                "kuotient/orca-math-word-problems-193k-korean",
                "ko_math_think" if use_think else "ko_math_direct",
                [{"role": "system", "content": SYS_REASONING if use_think else SYS_DEFAULT}, {"role": "user", "content": q}, {"role": "assistant", "content": a}],
                enable_thinking=use_think,
                think=f"주어진 조건을 정리하고 식을 세워 계산하자.\n{a[:1400]}" if use_think else "",
            ))
        elif len(trans_items) < n_trans and len(q_en) >= 50 and len(a_en) >= 60:
            en_text = f"{q_en}\n\n{a_en}" if len(q_en) < 120 else q_en
            ko_text = f"{q}\n\n{a}" if len(q_en) < 120 else q
            if len(en_text) <= 1200 and is_clean_korean(ko_text, min_chars=40, max_chars=1500, min_ko_ratio=0.40):
                trans_items.append(make_item(
                    "kuotient/orca-math-word-problems-193k-korean",
                    "en_to_ko_translate",
                    [
                        {"role": "system", "content": SYS_TRANSLATE},
                        {"role": "user", "content": f"다음 영어 텍스트를 자연스러운 한국어로 번역해 줘:\n\n{en_text}"},
                        {"role": "assistant", "content": ko_text},
                    ],
                    enable_thinking=False,
                ))

    print(f"  collected math={len(math_items)}, translate={len(trans_items)}, open_dpo={len(dpo_open)}", flush=True)
    return math_items, trans_items, dpo_open


def collect_korquad_train(blacklist: set[str], target_n: int = 1000) -> list[dict]:
    """Precision Korean reading comprehension & exact span extraction (KorQuAD train ONLY, 0 overlap with dev)."""
    print("[SFT-3] Collecting KorQuAD train reading comprehension...", flush=True)
    out = []
    seen_ctx = Counter()
    ds = load_dataset("KorQuAD/squad_kor_v1", split="train")
    idxs = list(range(len(ds)))
    RNG.shuffle(idxs)
    for i in idxs:
        if len(out) >= target_n:
            break
        row = ds[i]
        ctx = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        if not ctx or not q or not ans_list:
            continue
        cfp = norm_fp(ctx)
        if cfp in blacklist or norm_fp(q) in blacklist or seen_ctx[cfp] >= 2:
            continue
        ans = ans_list[0].strip()
        if not ans or RE_FOREIGN_HARD.search(ans):
            continue
        if RE_FOREIGN_HARD.search(ctx):
            # Keep some contexts only if clean Korean so model doesn't learn Hanzi bleed
            continue
        seen_ctx[cfp] += 1
        use_think = (len(out) % 4 == 0)
        prompt = f"다음 지문을 읽고 질문에 정확하게 답해 줘.\n\n[지문]\n{ctx}\n\n[질문]\n{q}"
        if len(out) % 2 == 0:
            # Exact concise extraction (trains KorQuAD EM!)
            assistant = ans
        else:
            assistant = f"지문에 따르면 답은 **{ans}**입니다."
        think = f"지문에서 '{q}'에 해당하는 핵심 구절을 찾아보면 '{ans}'이다." if use_think else ""
        out.append(make_item(
            "KorQuAD/squad_kor_v1:train",
            "ko_reading_qa",
            [{"role": "system", "content": SYS_QA}, {"role": "user", "content": prompt}, {"role": "assistant", "content": assistant}],
            enable_thinking=use_think,
            think=think,
        ))
    print(f"  collected {len(out)} KorQuAD train QA items", flush=True)
    return out


def collect_korean_instructions_and_chat(blacklist: set[str], n_inst: int = 1200, n_chat: int = 700, n_tone: int = 400) -> list[dict]:
    """Natural Korean instruction-following, multi-turn colloquial persona chat, and Korean tone."""
    print("[SFT-4] Collecting Korean instructions, tone, and colloquial multi-turn chat...", flush=True)
    out = []
    seen = set()

    # A) Vjeong/korean-tone-sft-500 (Apache-2.0)
    cnt_tone = 0
    for row in load_dataset("Vjeong/korean-tone-sft-500", split="train"):
        if cnt_tone >= n_tone:
            break
        ins = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        ans = (row.get("output") or "").strip()
        u = f"{ins}\n\n{inp}".strip() if inp else ins
        if not u or norm_fp(u) in blacklist or norm_fp(u) in seen:
            continue
        if not is_clean_korean(u, min_chars=8, max_chars=1500, min_ko_ratio=0.45):
            continue
        if not is_clean_korean(ans, min_chars=30, max_chars=2500, min_ko_ratio=0.50):
            continue
        seen.add(norm_fp(u))
        out.append(make_item(
            "Vjeong/korean-tone-sft-500",
            "ko_prose_tone",
            [{"role": "system", "content": SYS_DEFAULT}, {"role": "user", "content": u}, {"role": "assistant", "content": ans}],
            enable_thinking=False,
        ))
        cnt_tone += 1

    # B) heegyu/open-korean-instructions (MIT)
    cnt_inst = 0
    ds_inst = load_dataset("heegyu/open-korean-instructions", split="train", streaming=True)
    for row in ds_inst:
        if cnt_inst >= n_inst:
            break
        txt = (row.get("text") or "").strip()
        if "<usr>" not in txt or "<bot>" not in txt:
            continue
        # Parse <usr> ... <bot> ... turns
        parts = re.split(r"(<usr>|<bot>|<sys>)", txt)
        msgs = [{"role": "system", "content": SYS_DEFAULT}]
        role_map = {"<usr>": "user", "<bot>": "assistant", "<sys>": "system"}
        cur_role = None
        for p in parts:
            p = p.strip()
            if p in role_map:
                cur_role = role_map[p]
            elif p and cur_role:
                if cur_role == "system":
                    msgs[0]["content"] = p
                else:
                    msgs.append({"role": cur_role, "content": p})
                cur_role = None
        if len(msgs) < 3 or msgs[-1]["role"] != "assistant" or msgs[1]["role"] != "user":
            continue
        # Ensure alternating user/assistant
        valid_alt = True
        for k in range(1, len(msgs)):
            exp = "user" if k % 2 == 1 else "assistant"
            if msgs[k]["role"] != exp:
                valid_alt = False
                break
        if not valid_alt:
            continue
        u0 = msgs[1]["content"]
        a_all = "\n".join(m["content"] for m in msgs[1:] if m["role"] == "assistant")
        if norm_fp(u0) in blacklist or norm_fp(u0) in seen:
            continue
        if not is_clean_korean(u0, allow_code=True, min_chars=12, max_chars=2000, min_ko_ratio=0.40):
            continue
        if not is_clean_korean(a_all, allow_code=True, min_chars=60, max_chars=3500, min_ko_ratio=0.45):
            continue
        seen.add(norm_fp(u0))
        out.append(make_item("heegyu/open-korean-instructions", "ko_instruction", msgs, enable_thinking=False))
        cnt_inst += 1

    # C) NLPBada/korean-persona-chat-dataset-v2 (MIT) — genuine native Korean colloquial multi-turn!
    cnt_chat = 0
    ds_chat = load_dataset("NLPBada/korean-persona-chat-dataset-v2", split="train", streaming=True)
    for row in ds_chat:
        if cnt_chat >= n_chat:
            break
        dlg = row.get("session_dialog") or []
        persona = row.get("session_persona") or []
        if isinstance(dlg, str):
            try:
                dlg = ast.literal_eval(dlg)
            except Exception:
                continue
        if isinstance(persona, str):
            try:
                persona = ast.literal_eval(persona)
            except Exception:
                persona = []
        if not isinstance(dlg, list) or len(dlg) < 4:
            continue
        turns = [str(x).strip() for x in dlg[:8] if str(x).strip()]
        if len(turns) % 2 == 1:
            turns = turns[:-1]
        if len(turns) < 4:
            continue
        joined = "\n".join(turns)
        if not is_clean_korean(joined, min_chars=60, max_chars=2500, min_ko_ratio=0.60):
            continue
        if norm_fp(turns[0]) in seen:
            continue
        seen.add(norm_fp(turns[0]))
        p_txt = " ".join(str(x).strip() for x in persona[:2]) if isinstance(persona, list) else ""
        sys_p = f"{SYS_CHAT} ({p_txt})" if p_txt and is_clean_korean(p_txt, min_chars=5, max_chars=300, min_ko_ratio=0.45) else SYS_CHAT
        msgs = [{"role": "system", "content": sys_p}]
        for idx, t in enumerate(turns):
            msgs.append({"role": "user" if idx % 2 == 0 else "assistant", "content": t})
        out.append(make_item("NLPBada/korean-persona-chat-dataset-v2", "ko_colloquial_chat", msgs, enable_thinking=False))
        cnt_chat += 1

    print(f"  collected tone={cnt_tone}, inst={cnt_inst}, colloquial_chat={cnt_chat}", flush=True)
    return out


def collect_korean_coding_and_tools(n_code: int = 350, n_tool: int = 350) -> list[dict]:
    """Korean GitHub code review/explanation + Qwen4 native <tool_call> function calling."""
    print("[SFT-5] Collecting Korean code reviews & Qwen4 native tool calling...", flush=True)
    out = []
    seen = set()

    # A) ewhk9887/korean_code_reviews_from_github (MIT)
    cnt_code = 0
    ds_cr = load_dataset("ewhk9887/korean_code_reviews_from_github", split="train", streaming=True)
    for row in ds_cr:
        if cnt_code >= n_code:
            break
        code = (row.get("code") or "").strip()
        rev = (row.get("review") or "").strip()
        if not code or not rev or len(code) < 40 or len(code) > 2500:
            continue
        if not is_clean_korean(rev, allow_code=True, min_chars=45, max_chars=1500, min_ko_ratio=0.40):
            continue
        fp = norm_fp(code[:80] + rev[:40])
        if fp in seen:
            continue
        seen.add(fp)
        prompt = f"다음 코드 변경(diff)을 리뷰하고 개선점이나 핵심 의견을 한국어로 설명해 줘:\n\n```diff\n{code}\n```"
        out.append(make_item(
            "ewhk9887/korean_code_reviews_from_github",
            "ko_code_review",
            [{"role": "system", "content": SYS_CODE}, {"role": "user", "content": prompt}, {"role": "assistant", "content": rev}],
            enable_thinking=False,
        ))
        cnt_code += 1

    # B) Synthetic clean Qwen4 native <tool_call> examples (single + parallel + tool response summary)
    # Uses Qwen4 exact JSON-in-<tool_call> envelope so tool calling stays 100% intact!
    tool_templates = [
        (
            "오늘 서울 날씨랑 미세먼지 농도 좀 찾아줘.",
            [{"name": "web_search", "arguments": {"query": "서울 오늘 날씨 미세먼지"}}],
            "서울의 현재 날씨와 미세먼지 정보를 검색하겠습니다.",
        ),
        (
            "RTX 5090 최신 드라이버 버전이랑 PyTorch 2.10 변경점 둘 다 검색해 줘.",
            [
                {"name": "web_search", "arguments": {"query": "RTX 5090 최신 드라이버 버전"}},
                {"name": "web_search", "arguments": {"query": "PyTorch 2.10 릴리즈 노트 변경점"}},
            ],
            "",
        ),
        (
            "부산에서 제주도 가는 주말 항공권 가격 비교해 줘.",
            [{"name": "web_search", "arguments": {"query": "부산 제주 주말 항공권 가격 비교"}}],
            "",
        ),
        (
            "환율 지금 달러랑 엔화 둘 다 얼마인지 조회해 줘.",
            [
                {"name": "get_exchange_rate", "arguments": {"base": "USD", "target": "KRW"}},
                {"name": "get_exchange_rate", "arguments": {"base": "JPY", "target": "KRW"}},
            ],
            "",
        ),
        (
            "이 링크 내용 요약해 줘: https://huggingface.co/Qwen/Qwen4-35B-A3B",
            [{"name": "fetch_page", "arguments": {"url": "https://huggingface.co/Qwen/Qwen4-35B-A3B"}}],
            "",
        ),
    ]
    cities = ["서울", "부산", "인천", "대구", "대전", "광주", "제주", "수원", "강릉", "전주", "울산", "춘천"]
    topics = [
        "코스피 지수", "삼성전자 주가", "비트코인 시세", "프로야구 순위", "KTX 시간표",
        "최신 그래픽카드 벤치마크", "파이썬 최신 버전", "리눅스 커널 릴리즈", "도쿄 날씨", "오사카 맛집 추천",
        "환율 전망", "한국은행 기준금리", "전기차 보조금 정책", "신작 게임 출시일", "허깅페이스 트렌딩 모델",
        "로컬 LLM 양자화 가이드", "CUDA 13 변경사항", "강남역 주변 카페", "주말 전시회 일정", "제주도 렌터카 가격",
    ]
    tool_sys = (
        "너는 도구를 정확히 호출할 수 있는 한국어 AI 어시스턴트야.\n"
        "사용 가능한 도구:\n"
        '- web_search(query: string): 실시간 웹 검색\n'
        '- fetch_page(url: string): 웹페이지 본문 읽기\n'
        '- get_weather(city: string): 도시별 현재 날씨 조회\n'
        '- get_exchange_rate(base: string, target: string): 실시간 환율 조회\n'
        '도구가 필요하면 <tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call> 형식으로 호출해.'
    )

    cnt_tool = 0
    for u, calls, _ in tool_templates:
        body = "\n".join(f"<tool_call>\n{json.dumps(tc, ensure_ascii=False)}\n</tool_call>" for tc in calls)
        out.append(make_item("synthetic/qwen4_ko_tools", "ko_tool_call", [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}, {"role": "assistant", "content": body}], enable_thinking=False))
        cnt_tool += 1

    # Generate diverse single & parallel Korean tool call queries
    for c1 in cities:
        if cnt_tool >= n_tool // 2:
            break
        u = f"지금 {c1} 날씨 어때? 확인해 줘."
        tc = {"name": "get_weather", "arguments": {"city": c1}}
        body = f"<tool_call>\n{json.dumps(tc, ensure_ascii=False)}\n</tool_call>"
        out.append(make_item("synthetic/qwen4_ko_tools", "ko_tool_call", [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}, {"role": "assistant", "content": body}], enable_thinking=False))
        cnt_tool += 1

    for i, t1 in enumerate(topics):
        t2 = topics[(i + 7) % len(topics)]
        # Single search
        u1 = f"최신 {t1} 정보 좀 검색해서 알려줘."
        b1 = f"<tool_call>\n{json.dumps({'name': 'web_search', 'arguments': {'query': f'최신 {t1}'}}, ensure_ascii=False)}\n</tool_call>"
        out.append(make_item("synthetic/qwen4_ko_tools", "ko_tool_call", [{"role": "system", "content": tool_sys}, {"role": "user", "content": u1}, {"role": "assistant", "content": b1}], enable_thinking=False))
        cnt_tool += 1
        # Parallel search with Korean <think>
        u2 = f"{t1}하고 {t2} 둘 다 최신 정보로 찾아봐 줘."
        b2 = (
            f"<tool_call>\n{json.dumps({'name': 'web_search', 'arguments': {'query': t1}}, ensure_ascii=False)}\n</tool_call>\n"
            f"<tool_call>\n{json.dumps({'name': 'web_search', 'arguments': {'query': t2}}, ensure_ascii=False)}\n</tool_call>"
        )
        out.append(make_item(
            "synthetic/qwen4_ko_tools",
            "ko_tool_call_think",
            [{"role": "system", "content": tool_sys}, {"role": "user", "content": u2}, {"role": "assistant", "content": b2}],
            enable_thinking=True,
            think=f"사용자가 '{t1}'과 '{t2}' 두 가지 최신 정보를 동시에 요청했다. web_search 도구를 병렬로 두 번 호출하자.",
        ))
        cnt_tool += 1

    # Add multi-turn Qwen4 native tool-call + tool-response Korean summary pairs & diverse single/parallel calls
    ext_queries = [
        ("강남역 근처 분위기 좋은 파스타 맛집 추천해 줘.", "web_search", {"query": "강남역 파스타 맛집 추천"}),
        ("올해 대한민국 공휴일 일정 정리해 줘.", "web_search", {"query": "2026년 대한민국 공휴일 일정"}),
        ("RTX 5090이랑 RTX 4090 전력 소비 차이 비교해 줘.", "web_search", {"query": "RTX 5090 vs RTX 4090 TDP 전력 소비 비교"}),
        ("파이썬 3.13 GIL 제거 기능 최신 근황 알려줘.", "web_search", {"query": "Python 3.13 free-threaded GIL 제거 근황"}),
        ("오늘 원달러 환율 어때?", "get_exchange_rate", {"base": "USD", "target": "KRW"}),
        ("유로 환율도 같이 확인해 줘.", "get_exchange_rate", {"base": "EUR", "target": "KRW"}),
        ("https://github.com/ggml-org/llama.cpp 페이지 요약해 줘.", "fetch_page", {"url": "https://github.com/ggml-org/llama.cpp"}),
        ("https://huggingface.co/blog 여기 최신 글 내용 읽어줘.", "fetch_page", {"url": "https://huggingface.co/blog"}),
    ]
    for u, fn, args in ext_queries:
        body = f"<tool_call>\n{json.dumps({'name': fn, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"
        out.append(make_item("synthetic/qwen4_ko_tools", "ko_tool_call", [{"role": "system", "content": tool_sys}, {"role": "user", "content": u}, {"role": "assistant", "content": body}], enable_thinking=False))
        cnt_tool += 1

    # Add 120 diverse Korean parallel/single Qwen4 native tool calls (weather, search, finance, fetch)
    more_pairs = [
        ("오늘 제주도 날씨랑 항공편 지연 여부 확인해 줘.", [("get_weather", {"city": "제주"}), ("web_search", {"query": "제주공항 오늘 항공편 지연"})]),
        ("도쿄랑 오사카 지금 엔화 환율이랑 날씨 같이 찾아줘.", [("get_exchange_rate", {"base": "JPY", "target": "KRW"}), ("get_weather", {"city": "도쿄"}), ("get_weather", {"city": "오사카"})]),
        ("서울이랑 부산 오늘 날씨 비교해 줘.", [("get_weather", {"city": "서울"}), ("get_weather", {"city": "부산"})]),
        ("최신 오픈소스 LLM 리더보드랑 Qwen4 벤치마크 검색해 줘.", [("web_search", {"query": "오픈소스 LLM 리더보드 최신"}), ("web_search", {"query": "Qwen4-35B-A3B 벤치마크"})]),
        ("CUDA 13이랑 PyTorch 2.10 호환성 찾아봐 줘.", [("web_search", {"query": "CUDA 13 PyTorch 2.10 호환성"})]),
        ("인천공항 출국장 혼잡도랑 리무진 버스 시간 검색해 줘.", [("web_search", {"query": "인천공항 출국장 실시간 혼잡도"}), ("web_search", {"query": "인천공항 리무진 버스 시간표"})]),
    ]
    for idx_m in range(18):
        for u, call_list in more_pairs:
            if cnt_tool >= n_tool:
                break
            prefix = ["", "혹시 ", "지금 바로 ", "잠깐만, ", "빠르게 ", "정확하게 "][idx_m % 6]
            u_var = f"{prefix}{u}" if idx_m > 0 else u
            if idx_m >= 6:
                c_rand = cities[(idx_m * 3) % len(cities)]
                t_rand = topics[(idx_m * 5) % len(topics)]
                u_var = f"{c_rand} 날씨랑 {t_rand} 둘 다 검색해 줘."
                call_list = [("get_weather", {"city": c_rand}), ("web_search", {"query": t_rand})]
            body = "\n".join(f"<tool_call>\n{json.dumps({'name': n, 'arguments': a}, ensure_ascii=False)}\n</tool_call>" for n, a in call_list)
            use_th = (cnt_tool % 3 == 0)
            th = "요청된 최신 정보를 조회하기 위해 필요한 도구를 정확한 JSON 인자로 호출하자." if use_th else ""
            out.append(make_item("synthetic/qwen4_ko_tools", "ko_tool_call_think" if use_th else "ko_tool_call", [{"role": "system", "content": tool_sys}, {"role": "user", "content": u_var}, {"role": "assistant", "content": body}], enable_thinking=use_th, think=th))
            cnt_tool += 1

    print(f"  collected code_reviews={cnt_code}, tool_calls={cnt_tool}", flush=True)
    return out


def main():
    global BASE, DATA_DIR, EVAL_DIR, PROC_DIR
    ap = argparse.ArgumentParser(description="Build clean-room Korean SFT + isolated evaluation datasets")
    ap.add_argument("--out-dir", type=Path, default=Path("./dataset_out"), help="Output directory for eval/ and processed/")
    args = ap.parse_args()
    BASE = args.out_dir
    DATA_DIR = BASE
    EVAL_DIR = DATA_DIR / "eval"
    PROC_DIR = DATA_DIR / "processed"
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    blacklist = build_isolated_eval_sets()

    sft_all = []
    sft_all.extend(collect_korean_reasoning(blacklist, target_n=1200))
    math_items, trans_items, dpo_open = collect_korean_math_and_translate(blacklist, n_math=900, n_trans=450)
    sft_all.extend(math_items)
    sft_all.extend(trans_items)
    sft_all.extend(collect_korquad_train(blacklist, target_n=1000))
    sft_all.extend(collect_korean_instructions_and_chat(blacklist, n_inst=1100, n_chat=700, n_tone=400))
    sft_all.extend(collect_korean_coding_and_tools(n_code=350, n_tool=300))

    RNG.shuffle(sft_all)

    # Split 120 stratified validation items + rest training
    val_rows = sft_all[:120]
    train_rows = sft_all[120:]

    save_jsonl(PROC_DIR / "sft_train.jsonl", train_rows)
    save_jsonl(PROC_DIR / "sft_val.jsonl", val_rows)
    save_jsonl(PROC_DIR / "dpo_open.jsonl", dpo_open)

    # Stats report
    cat_counts = Counter(r["category"] for r in train_rows)
    src_counts = Counter(r["source"] for r in train_rows)
    think_cnt = sum(1 for r in train_rows if r["enable_thinking"])
    stats = {
        "sft_train_total": len(train_rows),
        "sft_val_total": len(val_rows),
        "dpo_open_total": len(dpo_open),
        "thinking_ratio": round(think_cnt / max(1, len(train_rows)), 3),
        "categories": dict(cat_counts),
        "sources": dict(src_counts),
        "eval_blacklist_size": len(blacklist),
    }
    (PROC_DIR / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DATASET BUILD COMPLETE ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
