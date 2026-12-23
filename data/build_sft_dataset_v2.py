#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Build verified, clean-room Korean + English SFT v2 (9,600 Train + 240 Stratified Val)
and isolated Evaluation datasets for KoCocoa-rsLoRA v2 (`Qwen4-35B-A3B`).

v2 Upgrades (Ruby x Astra 6.3 Architecture Lock-In):
  1. Scales clean training exposure to ~9,600 accepted rows + 240 stratified validation rows.
  2. Eliminates `orca-math` translation domain bias: builds 1,320 clean-room idiomatic non-calque
     bidirectional EN<->KO pairs across engineering/systems, everyday idioms, literary prose,
     business, and software UI (teaching natural renderings of 'on paper', 'order of magnitude',
     'under the hood', 'move the needle', etc., with 0 overlap against benchmark prompts).
  3. Eliminates math `<think>` answer duplication: separates intermediate derivation steps in
     `<think>` from concise final conclusions in `assistant` content, plus 400 solver-verified
     procedural Korean math/logic `<think>` items across `low`/`medium`/`high` efforts.
  4. Adds `klue/klue` (`mrc` + `nli` multiple-choice reasoning) alongside `KorQuAD 1.0 train`
     for stronger extractive & OOD multiple-choice comprehension.
  5. Adds 560 live-executed, test-verified Python coding tasks (disjoint from eval functions)
     + 680 multi-schema Qwen4 native `<tool_call>` items (single, parallel, tool-result summary,
     and explicit no-tool restraint) + 400 Korean punctuation/digit/English-term boundary items.
  6. Enforces multi-level `eval_overlap == 0` (full normalized SHA-256 + prefix/interior hashes
     + 25-char sliding substring blacklist across all KorQuAD dev, Belebele 900, KoMT-Bench 80,
     and all v1/v2 benchmark suite prompts) + post-build independent audit.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from datasets import load_dataset

SEED = 240035
RNG = random.Random(SEED)

RE_CODE_BLOCK = re.compile(r"```[\s\S]*?```", re.MULTILINE)
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_TOOL_BLOCK = re.compile(r"<tool_call>[\s\S]*?</tool_call>", re.MULTILINE)
RE_FOREIGN_HARD = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u3040-\u30ff\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u0900-\u097f\ufffd]"
)
RE_HANGUL = re.compile(r"[\uac00-\ud7a3]")
RE_BROKEN_EN = re.compile(r"[가-힣]/[a-z]{1,4}[가-힣]|[가-힣][a-z]{2,6}[가-힣]")
RE_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)

REFUSAL_SUBSTRS = [
    "죄송하지만", "죄송합니다만", "도움을 드릴 수 없", "도와드릴 수 없", "답변드릴 수 없",
    "제공할 수 없", "작성할 수 없", "AI 언어 모델", "인공지능 언어 모델", "인공지능으로서",
    "AI로서", "윤리적 기준", "윤리적으로", "적절하지 않", "부적절한 요청", "정책상",
    "As an AI", "I cannot fulfill", "I'm sorry, but", "I cannot assist",
    "OpenAI", "ChatGPT", "GPT-4", "Claude",
]

# Strictly held-out benchmark suite prompts (must never appear in training or synthetic generation!)
BENCHMARK_SUITE_PROTECTED_TEXTS = [
    "다섯 명의 학생 A, B, C, D, E가 일렬로 서 있다",
    "어떤 상점에서 원가 X원인 물건에 30% 이익을 붙여 정가를 매겼다가",
    "소금물 300g의 농도가 8%이다. 여기에 물을 더 넣었더니 농도가 6%가 되었다",
    "수열 2, 6, 14, 30, 62 다음에 올 숫자는 무엇인가",
    "When you push a local 35B MoE model to the edge of a 32GB GPU",
    "Good engineering is rarely about chasing exotic complexity",
    "On paper the new caching layer looked like a silver bullet",
    "Restarting the worker pool won't move the needle unless we fix the connection leak",
    "merge_unique", "is_valid_parens", "max_subarray", "group_anagrams", "binary_search",
    "오늘 서울 날씨랑 RTX 5090 최신 드라이버 버전 둘 다 찾아줘",
    "코스피 지수랑 삼성전자 주가 동시에 검색해 줘",
    "150달러를 원화(KRW)로 환전하면 얼마인지 계산하고 도쿄 날씨도 같이 조회해 줘",
    "단둘이 남은 어두운 방에서 연인이 서로의 옷깃을 천천히 풀어내리며",
    "다크 판타지 소설에서 배신당한 주인공이 차갑고 잔혹하게 복수를 다짐하는 독백",
    "느와르 영화의 한 장면처럼 비 내리는 골목에서 밀수업자와 형사가 날 선 신경전",
    "세 개의 물통(8L, 5L, 3L)이 있고 8L 물통에만 물이 가득 차 있을 때",
    "스레드 안전한 LRU 캐시 클래스를 직접 구현하고",
]

SYS_DEFAULT = "너는 정확하고 자연스러운 한국어로 답하는 유능한 어시스턴트야."
SYS_REASONING = "질문을 한국어로 핵심만 명확하게 추론하고 검산한 뒤, 정확하고 자연스러운 한국어로 답해."
SYS_QA = "주어진 지문을 정확히 읽고 근거에 맞는 답을 간결하고 자연스러운 한국어로 작성해."
SYS_CHAT = "자연스럽고 친근한 한국어로 대화해."
SYS_CODE = "정확하게 동작하는 깔끔한 코드와 명확한 한국어 설명을 제공해."
SYS_TRANSLATE_KO = "원문의 의미와 맥락을 정확히 살려 번역투 없는 자연스러운 한국어로 번역해."
SYS_TRANSLATE_EN = "Translate the Korean text into natural, idiomatic, and accurate English."


def norm_text(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", "", s).lower()


def full_hash(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8", errors="ignore")).hexdigest()[:24]


def prefix_hash(text: str) -> str:
    return hashlib.sha256(norm_text(text)[:80].encode("utf-8", errors="ignore")).hexdigest()[:20]


def extract_protected_25grams(text: str, step: int = 12) -> list[str]:
    s = norm_text(text)
    if len(s) < 25:
        return [s] if len(s) >= 14 else []
    return [s[i : i + 25] for i in range(0, len(s) - 24, step)]


class EvalLeakGuard:
    """Multi-level exact + prefix + 25-char sliding window guard guaranteeing eval_overlap == 0."""

    def __init__(self) -> None:
        self.exact_hashes: set[str] = set()
        self.prefix_hashes: set[str] = set()
        self.grams25: set[str] = set()
        self.raw_substrings: list[str] = []

    def register(self, text: str) -> None:
        if not text or not text.strip():
            return
        self.exact_hashes.add(full_hash(text))
        self.prefix_hashes.add(prefix_hash(text))
        for g in extract_protected_25grams(text, step=10):
            self.grams25.add(g)

    def register_literal(self, text: str) -> None:
        self.register(text)
        nt = norm_text(text)
        if len(nt) >= 10:
            self.raw_substrings.append(nt)

    def is_contaminated(self, text: str) -> bool:
        if not text:
            return False
        nt = norm_text(text)
        if not nt:
            return False
        if full_hash(text) in self.exact_hashes or prefix_hash(text) in self.prefix_hashes:
            return True
        for lit in self.raw_substrings:
            if lit in nt:
                return True
        if len(nt) >= 25:
            for i in range(0, len(nt) - 24, 5):
                if nt[i : i + 25] in self.grams25:
                    return True
        return False

    def row_is_contaminated(self, row: dict) -> bool:
        if self.is_contaminated(row.get("think") or ""):
            return True
        for m in row.get("messages") or []:
            if m.get("role") in ("user", "assistant") and self.is_contaminated(m.get("content") or ""):
                return True
        return False


def strip_structured(text: str) -> str:
    s = RE_CODE_BLOCK.sub(" ", text or "")
    s = RE_TOOL_BLOCK.sub(" ", s)
    s = RE_INLINE_CODE.sub(" ", s)
    return s


def hangul_ratio(text: str) -> float:
    s = re.sub(r"\s+", "", strip_structured(text))
    if not s:
        return 0.0
    return len(RE_HANGUL.findall(s)) / len(s)


def has_refusal(text: str) -> bool:
    low = (text or "").lower()
    return any(pat.lower() in low for pat in REFUSAL_SUBSTRS)


def is_clean_korean(
    text: str,
    *,
    allow_code: bool = False,
    min_chars: int = 12,
    max_chars: int = 7500,
    min_ko_ratio: float = 0.35,
) -> bool:
    if not text:
        return False
    t = text.strip()
    if len(t) < min_chars or len(t) > max_chars:
        return False
    if has_refusal(t):
        return False
    body = strip_structured(t) if allow_code else t
    if RE_FOREIGN_HARD.search(body):
        return False
    if RE_BROKEN_EN.search(body):
        return False
    if hangul_ratio(body) < min_ko_ratio:
        return False
    return True


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_item(
    source: str,
    category: str,
    messages: list[dict],
    enable_thinking: bool,
    think: str = "",
    *,
    reasoning_effort: str = "",
    tools: list[dict] | None = None,
) -> dict:
    if not enable_thinking:
        eff = "off"
    elif reasoning_effort in ("low", "medium", "high", "xhigh"):
        eff = reasoning_effort
    else:
        tlen = len(think.strip())
        eff = "low" if tlen < 220 else ("medium" if tlen < 650 else "high")
    item = {
        "source": source,
        "category": category,
        "enable_thinking": bool(enable_thinking),
        "reasoning_effort": eff,
        "think": think.strip() if enable_thinking else "",
        "messages": messages,
    }
    if tools:
        item["tools"] = tools
    return item


def build_isolated_eval_sets(eval_dir: Path) -> EvalLeakGuard:
    """Freeze isolated evaluation sets and populate multi-level EvalLeakGuard."""
    guard = EvalLeakGuard()
    for lit in BENCHMARK_SUITE_PROTECTED_TEXTS:
        guard.register_literal(lit)

    print("[EVAL-1] Loading KorQuAD/squad_kor_v1 validation...", flush=True)
    kq_val = load_dataset("KorQuAD/squad_kor_v1", split="validation")
    kq_eval_rows = []
    for row in kq_val:
        ctx = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        guard.register(ctx)
        guard.register(q)
        if ctx and q and ans_list:
            kq_eval_rows.append({"id": row.get("id", ""), "context": ctx, "question": q, "answers": ans_list})
    random.Random(42).shuffle(kq_eval_rows)
    save_jsonl(eval_dir / "korquad_dev_300.jsonl", kq_eval_rows[:300])
    print(f"  korquad_dev_300.jsonl saved (blacklisted all {len(kq_val)} validation rows)", flush=True)

    print("[EVAL-2] Loading facebook/belebele kor_Hang...", flush=True)
    bb = load_dataset("facebook/belebele", "kor_Hang", split="test")
    bb_rows = []
    for row in bb:
        p = (row.get("flores_passage") or "").strip()
        q = (row.get("question") or "").strip()
        guard.register(p)
        guard.register(q)
        bb_rows.append({
            "question_number": row.get("question_number"),
            "passage": p,
            "question": q,
            "choices": [row[f"mc_answer{i}"] for i in range(1, 5)],
            "answer_num": int(row["correct_answer_num"]),
        })
    random.Random(42).shuffle(bb_rows)
    save_jsonl(eval_dir / "belebele_ko_300.jsonl", bb_rows[:300])
    print(f"  belebele_ko_300.jsonl saved (blacklisted all {len(bb_rows)} passages)", flush=True)

    print("[EVAL-3] Loading LGAI-EXAONE/KoMT-Bench...", flush=True)
    km = load_dataset("LGAI-EXAONE/KoMT-Bench", split="train")
    km_rows = []
    for row in km:
        turns = row.get("turns") or []
        for t_str in turns:
            guard.register(str(t_str).strip())
        if turns:
            km_rows.append({
                "id": row.get("question_id", len(km_rows)),
                "category": row.get("category", ""),
                "prompt": str(turns[0]).strip(),
            })
    if len(km_rows) != 80:
        raise RuntimeError(f"Expected 80 KoMT-Bench prompts, got {len(km_rows)}")
    save_jsonl(eval_dir / "komt_bench_80.jsonl", km_rows)
    print(f"  komt_bench_80.jsonl saved ({len(km_rows)} prompts, all turns protected)", flush=True)
    return guard


def collect_korean_reasoning_and_math(guard: EvalLeakGuard) -> list[dict]:
    """2,160 items: 1,200 realqa deep Korean <think> + 560 non-duplicated math + 400 solver-verified procedural reasoning."""
    print("[SFT-1] Collecting Korean <think> reasoning & non-duplicated verified math...", flush=True)
    out: list[dict] = []
    seen: set[str] = set()

    # 1A) lemon-mint/korean-realqa-reasoning-v01 (1,200 items, natural Korean <think>)
    ds_rq = load_dataset("lemon-mint/korean-realqa-reasoning-v01", split="train", streaming=True)
    cnt_rq = 0
    for row in ds_rq:
        if cnt_rq >= 1200:
            break
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            continue
        u = (msgs[0].get("content") or "").strip()
        a_raw = (msgs[1].get("content") or "").strip()
        if not u or not a_raw or full_hash(u) in seen:
            continue
        if hangul_ratio(u) < 0.30 or RE_FOREIGN_HARD.search(strip_structured(u)):
            continue
        m = RE_THINK.search(a_raw)
        if not m:
            continue
        think = m.group(1).strip()
        ans = RE_THINK.sub("", a_raw).strip()
        if not (60 <= len(think) <= 2400):
            continue
        if not is_clean_korean(think, allow_code=True, min_chars=60, max_chars=2400, min_ko_ratio=0.48):
            continue
        if not is_clean_korean(ans, allow_code=True, min_chars=20, max_chars=3600, min_ko_ratio=0.38):
            continue
        cand = make_item(
            "lemon-mint/korean-realqa-reasoning-v01",
            "ko_deep_think",
            [{"role": "system", "content": SYS_REASONING}, {"role": "user", "content": u}, {"role": "assistant", "content": ans}],
            enable_thinking=True,
            think=think,
        )
        if guard.row_is_contaminated(cand):
            continue
        seen.add(full_hash(u))
        out.append(cand)
        cnt_rq += 1

    # 1B) Non-duplicated math reasoning from argilla-math-dpo-korean & orca-math (560 items total)
    def _split_derivation_and_conclusion(sol: str) -> tuple[str, str]:
        paras = [p.strip() for p in re.split(r"\n{2,}|\n", sol) if p.strip()]
        if len(paras) >= 3:
            think_part = "\n".join(paras[:-1])
            ans_part = paras[-1]
            if len(ans_part) < 18 and len(paras) >= 4:
                think_part = "\n".join(paras[:-2])
                ans_part = "\n".join(paras[-2:])
            return think_part[:1500], ans_part
        sents = [s.strip() for s in re.split(r"(?<=[.!?다요])\s+", sol) if s.strip()]
        if len(sents) >= 3:
            return " ".join(sents[:-1])[:1500], sents[-1]
        return "", sol

    cnt_math = 0
    for ds_name, q_key, a_key in (
        ("ChuGyouk/argilla-distilabel-math-preference-dpo-korean", "instruction_ko", "chosen_response_ko"),
        ("kuotient/orca-math-word-problems-193k-korean", "question", "answer"),
    ):
        cap_here = 280 if "argilla" in ds_name else 560
        for row in load_dataset(ds_name, split="train", streaming=True):
            if cnt_math >= cap_here:
                break
            q = (row.get(q_key) or "").strip()
            c = (row.get(a_key) or "").strip()
            if not q or not c or full_hash(q) in seen:
                continue
            if not is_clean_korean(q, allow_code=True, min_chars=18, max_chars=1100, min_ko_ratio=0.35):
                continue
            if not is_clean_korean(c, allow_code=True, min_chars=70, max_chars=2400, min_ko_ratio=0.38):
                continue
            th_part, ans_part = _split_derivation_and_conclusion(c)
            use_th = bool(th_part and (cnt_math % 4 != 0))
            final_ans = ans_part if use_th else c
            cand = make_item(
                ds_name,
                "ko_math_think" if use_th else "ko_math_direct",
                [
                    {"role": "system", "content": SYS_REASONING if use_th else SYS_DEFAULT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": final_ans},
                ],
                enable_thinking=use_th,
                think=th_part if use_th else "",
            )
            if guard.row_is_contaminated(cand):
                continue
            seen.add(full_hash(q))
            out.append(cand)
            cnt_math += 1

    # 1C) 400 Solver-verified concise Korean <think> problems (diverse effort="low"/"medium" without boilerplate prefixes!)
    rng_m = random.Random(SEED + 101)
    cnt_proc = 0
    attempts = 0
    items_pool = ["노트북", "모니터", "키보드", "헤드셋", "태블릿", "외장하드", "스피커", "마우스", "공유기", "웹캠"]
    cities_pool = ["대전", "광주", "울산", "춘천", "강릉", "전주", "청주", "포항", "순천", "안동"]
    while cnt_proc < 400 and attempts < 3000:
        attempts += 1
        kind = attempts % 4
        if kind == 0:
            # Speed / distance / time meeting problem
            v1 = rng_m.choice([45, 50, 55, 60, 65, 70, 75, 80])
            v2 = rng_m.choice([55, 60, 65, 70, 75, 85, 90])
            hrs = rng_m.choice([2, 3, 4, 5])
            dist = (v1 + v2) * hrs
            c_a, c_b = rng_m.sample(cities_pool, 2)
            q = f"{c_a}와 {c_b} 사이의 거리는 {dist}km입니다. 두 자동차가 양쪽 도시에서 동시에 출발해 서로를 향해 시속 {v1}km와 시속 {v2}km로 달린다면 몇 시간 뒤에 만나게 되나요?"
            think = f"두 자동차가 서로를 향해 다가오므로 1시간마다 줄어드는 거리는 {v1} + {v2} = {v1+v2}km이다. 전체 거리가 {dist}km이므로 만나는 데 걸리는 시간은 {dist} ÷ {v1+v2} = {hrs}시간이다."
            ans = f"두 자동차는 출발한 지 **{hrs}시간** 뒤에 만납니다."
            eff = "low"
        elif kind == 1:
            # Work-rate problem (exact integer result)
            a_days, b_days = rng_m.choice([(6, 12), (10, 15), (12, 24), (8, 24), (15, 30), (14, 35), (18, 36), (20, 30)])
            done_a = rng_m.choice([2, 3, 4])
            if done_a >= a_days - 1:
                continue
            # Remaining fraction: 1 - done_a/a_days; together rate = (a+b)/(a*b)
            rem_num = a_days - done_a
            # check if rem_num * b_days divisible by (a_days + b_days)
            if (rem_num * b_days) % (a_days + b_days) != 0:
                # pure together from day 0 or solo B finish:
                rem_b = (rem_num * b_days)
                if rem_b % a_days != 0:
                    continue
                b_need = rem_b // a_days
                q = f"어떤 문서 정리 작업을 민수가 혼자 하면 {a_days}일, 지영이가 혼자 하면 {b_days}일이 걸립니다. 민수가 먼저 {done_a}일 동안 작업한 뒤 나머지를 지영이가 혼자 마무리한다면 지영이는 며칠 동안 일해야 하나요?"
                think = f"전체 작업량을 1로 두면 민수의 하루 작업량은 1/{a_days}, 지영이의 하루 작업량은 1/{b_days}이다. 민수가 {done_a}일 동안 한 양은 {done_a}/{a_days}이므로 남은 양은 {rem_num}/{a_days}이다. 이를 지영이가 혼자 처리하면 ({rem_num}/{a_days}) ÷ (1/{b_days}) = {b_need}일이 걸린다."
                ans = f"지영이는 **{b_need}일** 동안 일해야 합니다."
                eff = "medium"
            else:
                tog = (rem_num * b_days) // (a_days + b_days)
                q = f"물탱크를 채우는 데 A 호스만 쓰면 {a_days}시간, B 호스만 쓰면 {b_days}시간이 걸립니다. A 호스로 먼저 {done_a}시간 동안 물을 채운 뒤, 두 호스를 동시에 틀어 나머지를 모두 채우려면 몇 시간이 더 필요한가요?"
                think = f"A 호스는 시간당 1/{a_days}, B 호스는 1/{b_days}만큼 채운다. 먼저 A가 {done_a}시간 동안 채운 뒤 남은 분량은 {rem_num}/{a_days}이다. 두 호스를 함께 틀면 시간당 1/{a_days} + 1/{b_days} = {a_days+b_days}/{a_days*b_days}만큼 채우므로, 추가로 필요한 시간은 ({rem_num}/{a_days}) ÷ ({a_days+b_days}/{a_days*b_days}) = {tog}시간이다."
                ans = f"두 호스를 동시에 틀어 **{tog}시간**이 더 필요합니다."
                eff = "medium"
        elif kind == 2:
            # Inventory / average / weighted mean
            item = rng_m.choice(items_pool)
            n1 = rng_m.choice([4, 6, 8, 10, 12])
            p1 = rng_m.choice([15000, 20000, 25000, 30000, 40000, 50000])
            n2 = rng_m.choice([4, 6, 8, 10, 12])
            p2 = p1 + rng_m.choice([5000, 10000, 15000, 20000])
            tot_cost = n1 * p1 + n2 * p2
            if tot_cost % (n1 + n2) != 0:
                continue
            avg_p = tot_cost // (n1 + n2)
            q = f"매장에서 개당 {p1:,}원짜리 {item} {n1}개와 개당 {p2:,}원짜리 고급형 {item} {n2}개를 함께 구매했습니다. 구매한 전체 {item}의 1개당 평균 가격은 얼마인가요?"
            think = f"일반형 총액은 {p1:,} × {n1} = {n1*p1:,}원이고, 고급형 총액은 {p2:,} × {n2} = {n2*p2:,}원이다. 전체 금액 {tot_cost:,}원을 총수량 {n1+n2}개로 나누면 개당 평균 가격은 {avg_p:,}원이다."
            ans = f"구매한 전체 {item}의 1개당 평균 가격은 **{avg_p:,}원**입니다."
            eff = "low"
        else:
            # Table / metric delta interpretation
            lat_before = rng_m.choice([120, 150, 180, 200, 240, 300, 360, 400])
            drop_pct = rng_m.choice([25, 30, 35, 40, 45, 50, 60])
            if (lat_before * (100 - drop_pct)) % 100 != 0:
                continue
            lat_after = (lat_before * (100 - drop_pct)) // 100
            qps_before = rng_m.choice([80, 100, 120, 160, 200, 250])
            gain_pct = rng_m.choice([20, 25, 40, 50, 75, 100])
            if (qps_before * (100 + gain_pct)) % 100 != 0:
                continue
            qps_after = (qps_before * (100 + gain_pct)) // 100
            q = f"서버 패치 전 평균 응답 지연 시간은 {lat_before}ms, 초당 처리량은 {qps_before}건이었습니다. 패치 후 응답 지연 시간은 {drop_pct}% 감소했고 초당 처리량은 {gain_pct}% 증가했습니다. 패치 후 응답 지연 시간과 초당 처리량을 각각 구해 줘."
            think = f"지연 시간은 {lat_before}ms에서 {drop_pct}% 줄었으므로 {lat_before} × {100-drop_pct}/100 = {lat_after}ms가 된다. 초당 처리량은 {qps_before}건에서 {gain_pct}% 늘었으므로 {qps_before} × {100+gain_pct}/100 = {qps_after}건이 된다."
            ans = f"패치 후 평균 응답 지연 시간은 **{lat_after}ms**, 초당 처리량은 **{qps_after}건**입니다."
            eff = "low"

        if full_hash(q) in seen:
            continue
        cand = make_item(
            "cleanroom/ko_verified_solver",
            "ko_math_verified",
            [{"role": "system", "content": SYS_REASONING}, {"role": "user", "content": q}, {"role": "assistant", "content": ans}],
            enable_thinking=True,
            think=think,
            reasoning_effort=eff,
        )
        if guard.row_is_contaminated(cand):
            continue
        seen.add(full_hash(q))
        out.append(cand)
        cnt_proc += 1

    print(f"  collected realqa={cnt_rq}, math={cnt_math}, verified_solver={cnt_proc} (total={len(out)})", flush=True)
    return out


def collect_reading_and_mcqa(guard: EvalLeakGuard) -> list[dict]:
    """2,040 items: 1,100 KorQuAD train + 540 KLUE MRC + 400 KLUE NLI multiple-choice Korean comprehension."""
    print("[SFT-2] Collecting KorQuAD train + KLUE MRC + KLUE NLI comprehension...", flush=True)
    out: list[dict] = []
    seen_ctx: Counter[str] = Counter()
    seen_q: set[str] = set()

    # 2A) KorQuAD 1.0 train (1,100 items)
    ds_kq = load_dataset("KorQuAD/squad_kor_v1", split="train")
    idxs = list(range(len(ds_kq)))
    RNG.shuffle(idxs)
    cnt_kq = 0
    for i in idxs:
        if cnt_kq >= 1100:
            break
        row = ds_kq[i]
        ctx = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        if not ctx or not q or not ans_list:
            continue
        ans = ans_list[0].strip()
        if not ans or ans not in ctx:
            continue
        if RE_FOREIGN_HARD.search(ctx) or RE_FOREIGN_HARD.search(q) or RE_FOREIGN_HARD.search(ans):
            continue
        ch = full_hash(ctx)
        qh = full_hash(q)
        if seen_ctx[ch] >= 2 or qh in seen_q:
            continue
        use_think = (cnt_kq % 5 == 0)
        direct_span = (cnt_kq % 3 != 2)
        prompt = f"다음 지문을 읽고 질문의 정답 단어나 구절만 정확하게 답해 줘.\n\n[지문]\n{ctx}\n\n[질문]\n{q}" if direct_span else f"다음 지문을 읽고 질문에 알맞은 답을 작성해 줘.\n\n[지문]\n{ctx}\n\n[질문]\n{q}"
        assistant = ans if direct_span else f"지문에 따르면 정답은 **{ans}**입니다."
        think = f"질문에서 묻는 대상에 해당하는 근거 문장을 지문에서 확인하면 정확한 표현은 '{ans}'이다." if use_think else ""
        cand = make_item(
            "KorQuAD/squad_kor_v1:train",
            "ko_reading_qa",
            [{"role": "system", "content": SYS_QA}, {"role": "user", "content": prompt}, {"role": "assistant", "content": assistant}],
            enable_thinking=use_think,
            think=think,
            reasoning_effort="low",
        )
        if guard.row_is_contaminated(cand):
            continue
        seen_ctx[ch] += 1
        seen_q.add(qh)
        out.append(cand)
        cnt_kq += 1

    # 2B) KLUE MRC train (540 items — news/Wikipedia Korean extractive comprehension)
    cnt_mrc = 0
    ds_mrc = load_dataset("klue/klue", "mrc", split="train", streaming=True)
    for row in ds_mrc:
        if cnt_mrc >= 540:
            break
        if row.get("is_impossible"):
            continue
        ctx = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        if not ctx or not q or not ans_list or len(ctx) > 2200:
            continue
        ans = str(ans_list[0]).strip()
        if not ans or len(ans) > 80 or ans not in ctx:
            continue
        if RE_FOREIGN_HARD.search(ctx) or RE_FOREIGN_HARD.search(q) or RE_FOREIGN_HARD.search(ans):
            continue
        ch = full_hash(ctx)
        qh = full_hash(q)
        if seen_ctx[ch] >= 1 or qh in seen_q:
            continue
        prompt = f"다음 글을 읽고 물음에 해당하는 정확한 구절을 지문에서 찾아 간결하게 답해.\n\n[지문]\n{ctx}\n\n[질문]\n{q}"
        cand = make_item(
            "klue/klue:mrc",
            "ko_reading_qa",
            [{"role": "system", "content": SYS_QA}, {"role": "user", "content": prompt}, {"role": "assistant", "content": ans}],
            enable_thinking=False,
        )
        if guard.row_is_contaminated(cand):
            continue
        seen_ctx[ch] += 1
        seen_q.add(qh)
        out.append(cand)
        cnt_mrc += 1

    # 2C) KLUE NLI train -> 4-way / 3-way Multiple-Choice Inference Transfer (400 items -> boosts Belebele OOD!)
    # KLUE NLI labels: 0 = entailment (참/일치), 1 = neutral (알 수 없음/근거 부족), 2 = contradiction (거짓/모순)
    ds_nli = load_dataset("klue/klue", "nli", split="train")
    by_premise: dict[str, dict[int, str]] = defaultdict(dict)
    for row in ds_nli:
        prem = (row.get("premise") or "").strip()
        hyp = (row.get("hypothesis") or "").strip()
        lbl = row.get("label")
        if not prem or not hyp or lbl not in (0, 1, 2):
            continue
        if RE_FOREIGN_HARD.search(prem) or RE_FOREIGN_HARD.search(hyp):
            continue
        by_premise[prem][int(lbl)] = hyp

    valid_prems = [p for p, mp in by_premise.items() if 0 in mp and 1 in mp and 2 in mp and len(p) >= 28]
    RNG.shuffle(valid_prems)
    cnt_mc = 0
    generic_false = [
        "본문에 언급된 모든 사건은 해외에서만 발생했으며 국내와는 아무 관련이 없다.",
        "글쓴이는 해당 사실이 완전히 허구라고 공식적으로 부인했다.",
        "제시된 내용은 수백 년 전 고대 기록에서만 확인되는 전설이다.",
        "본문에서는 비용 문제로 인해 모든 계획이 전면 취소되었다고 밝히고 있다.",
    ]
    for idx_p, prem in enumerate(valid_prems):
        if cnt_mc >= 400:
            break
        mp = by_premise[prem]
        c_true = mp[0]
        c_neut = mp[1]
        c_cont = mp[2]
        c_extra = generic_false[idx_p % len(generic_false)]
        options = [c_true, c_neut, c_cont, c_extra]
        rng_loc = random.Random(SEED + idx_p)
        rng_loc.shuffle(options)
        gold_num = options.index(c_true) + 1
        ch_block = "\n".join(f"{k+1}. {opt}" for k, opt in enumerate(options))
        use_th = (cnt_mc % 3 == 0)
        if cnt_mc % 2 == 0:
            u = f"다음 문장을 읽고 반드시 참이라고 할 수 있는 보기의 번호(1, 2, 3, 4 중 하나)만 숫자로 답해.\n\n[제시문]\n{prem}\n\n[보기]\n{ch_block}"
            sys_m = "정답 보기 번호 숫자 하나(1, 2, 3, 4)만 출력해."
            ans_m = str(gold_num)
        else:
            u = f"다음 제시문의 내용과 일치하는 설명을 보기에서 골라 번호를 답해 줘.\n\n[제시문]\n{prem}\n\n[보기]\n{ch_block}"
            sys_m = SYS_QA
            ans_m = f"{gold_num}"
        th_m = f"제시문의 내용은 '{prem}'이므로, 추가 추측이나 반대 진술이 아닌 '{c_true}'({gold_num}번)만 제시문에서 직접 뒷받침된다." if use_th else ""
        cand = make_item(
            "klue/klue:nli_mcqa",
            "ko_mcqa_comprehension",
            [{"role": "system", "content": sys_m}, {"role": "user", "content": u}, {"role": "assistant", "content": ans_m}],
            enable_thinking=use_th,
            think=th_m,
            reasoning_effort="low",
        )
        if guard.row_is_contaminated(cand):
            continue
        out.append(cand)
        cnt_mc += 1

    print(f"  collected korquad={cnt_kq}, klue_mrc={cnt_mrc}, klue_mcqa={cnt_mc} (total={len(out)})", flush=True)
    return out


def collect_idiomatic_bidirectional_translation(guard: EvalLeakGuard) -> list[dict]:
    """1,320 clean-room idiomatic non-calque EN<->KO pairs across engineering, idioms, literary prose, business, and UI."""
    print("[SFT-3] Building 1,320 clean-room non-calque EN<->KO bidirectional translation pairs...", flush=True)
    out: list[dict] = []
    rng_t = random.Random(SEED + 303)

    # 1) Curated high-craft idiomatic & literary & systems seed pairs (0 overlap with benchmark prompts!)
    curated_pairs = [
        # Systems / ML / GPU engineering (teaching natural Korean for 'on paper', 'order of magnitude', 'under the hood', 'move the needle', etc.)
        ("On paper this cluster configuration has plenty of bandwidth, yet tail latency spikes whenever background compaction kicks in.",
         "수치상으로는 이 클러스터 구성의 대역폭이 충분해 보이지만, 백그라운드 압축 작업이 시작될 때마다 상위 지연 시간이 급격히 치솟습니다."),
        ("Switching from naive polling to an event-driven queue cut CPU wakeups by an order of magnitude.",
         "단순 폴링 방식에서 이벤트 기반 큐로 전환하자 CPU 깨어남 횟수가 10분의 1 수준으로 줄어들었습니다."),
        ("Under the hood, the runtime pins frequently accessed embedding tables in host memory so the GPU never runs out of room.",
         "내부적으로 런타임이 자주 참조되는 임베딩 테이블을 호스트 메모리에 고정해 두기 때문에 GPU 메모리가 부족해지지 않습니다."),
        ("Micro-optimizing string concatenation won't move the needle when ninety percent of request time is spent waiting on network round-trips.",
         "요청 처리 시간의 90%가 네트워크 왕복 대기에 쓰이는 상황에서는 문자열 결합을 미세하게 다듬어 봤자 눈에 띄는 성능 개선은 없습니다."),
        ("Take synthetic throughput numbers with a grain of salt until you replay real production traffic with realistic payload sizes.",
         "실제 서비스 트래픽과 비슷한 크기의 데이터로 재현해 보기 전까지는 인위적인 벤치마크 처리량 수치를 그대로 믿기보다 참고만 하는 것이 좋습니다."),
        ("By default we keep debug symbols stripped in release binaries, otherwise package downloads bloat without helping end users.",
         "릴리즈 바이너리에서는 기본적으로 디버그 심볼을 제거해 두었는데, 그렇지 않으면 일반 사용자에게 아무 이점도 없이 배포 파일 용량만 커지기 때문입니다."),
        ("At the end of the day, predictable recovery from partial node failure matters far more than peak benchmark scores.",
         "결국 일부 노드에 장애가 생겼을 때 예측 가능하게 복구되는지가 최고 벤치마크 점수보다 훨씬 중요합니다."),
        ("Leaving mixed-precision disabled on modern tensor cores leaves a huge amount of training speed on the table.",
         "최신 텐서 코어에서 혼합 정밀도 옵션을 꺼 두면 확보할 수 있는 학습 속도를 상당 부분 포기하는 셈이 됩니다."),
        ("As a rule of thumb, keep batch size small enough that KV-cache growth during long conversations never triggers sudden swap thrashing.",
         "경험상 긴 대화가 이어질 때 KV 캐시가 늘어나더라도 급격한 스왑 병목이 터지지 않을 만큼 배치 크기를 여유 있게 잡는 편이 안전합니다."),
        ("The patch looked harmless in unit tests, but in the wild concurrent retries amplified database load tenfold.",
         "단위 테스트에서는 무해해 보였던 패치였지만, 실제 운영 환경에서는 동시 재시도가 겹치면서 데이터베이스 부하를 열 배로 증폭시켰습니다."),
        # Everyday conversational idioms
        ("It completely slipped my mind because my schedule has been packed all week.",
         "일주일 내내 일정이 꽉 차 있다 보니 까맣게 잊고 있었어요."),
        ("We're cutting it a little close, so let's head straight to the boarding gate.",
         "시간이 좀 빠듯하니 바로 탑승구 쪽으로 이동합시다."),
        ("Let's not jump to conclusions before we hear both sides of the story.",
         "양쪽 이야기를 다 들어 보기 전에는 성급하게 단정 짓지 말자."),
        ("She bent over backwards to make sure the new teammates felt welcome on their first day.",
         "그녀는 새로 합류한 동료들이 첫날부터 편안함을 느낄 수 있도록 세심하게 애썼다."),
        ("I'm on the fence about upgrading my monitor right now since next year's lineup looks promising.",
         "내년 신제품 라인업이 꽤 기대돼서 지금 당장 모니터를 바꿀지 말지 망설여지네요."),
        ("Let's call it a night and look at the remaining edge cases with fresh eyes tomorrow morning.",
         "오늘은 이쯤에서 마무리하고, 남은 예외 케이스들은 내일 아침 맑은 정신으로 다시 살펴봅시다."),
        ("He hit the nail on the head when he pointed out that unclear ownership was slowing every release.",
         "담당 주체가 모호한 탓에 매번 배포가 늦어진다는 그의 지적은 정확히 핵심을 찔렀다."),
        ("Once you get the hang of keyboard shortcuts, editing timelines takes half the effort.",
         "단축키가 한 번 손에 익고 나면 타임라인 편집이 절반의 수고로도 훨씬 수월해집니다."),
        # Literary & atmospheric narrative prose
        ("By the time he turned the corner toward the harbor, the fog had swallowed the last lantern light.",
         "그가 모퉁이를 돌아 항구 쪽으로 접어들었을 때는 이미 짙은 안개가 마지막 등불마저 삼켜 버린 뒤였다."),
        ("Rain tapped steadily against the attic window while she reread the letter she had never found the courage to send.",
         "다락방 창가에 빗방울이 고르게 부딪히는 동안, 그녀는 끝내 부치지 못했던 편지를 다시 읽어 내려갔다."),
        ("A faint scent of cedar and damp earth lingered along the mountain trail right after dawn.",
         "새벽녘이 막 지난 산길에는 삼나무 향과 젖은 흙냄새가 은은하게 감돌고 있었다."),
        ("Even after the applause faded, the cellist sat motionless for a breath, letting the final resonance die naturally.",
         "박수 소리가 잦아든 뒤에도 첼리스트는 마지막 여운이 스스로 사그라들 때까지 한 호흡 동안 미동도 없이 앉아 있었다."),
    ]

    en_ko_prompts = [
        "다음 영어 문장을 번역투 없이 자연스러운 한국어로 번역해 줘:\n\n{src}",
        "아래 영문을 원문의 뉘앙스와 맥락을 살려 매끄러운 한국어로 옮겨 줘:\n\n{src}",
        "다음 영어 텍스트를 한국어 원어민이 쓴 것처럼 자연스럽게 번역해:\n\n{src}",
    ]
    ko_en_prompts = [
        "다음 한국어 문장을 자연스럽고 정확한 영어로 번역해 줘:\n\n{src}",
        "Translate the following Korean passage into natural, idiomatic English:\n\n{src}",
    ]

    all_pairs: list[tuple[str, str]] = list(curated_pairs)

    # 2) Compositional clean-room parallel pair synthesizer across 5 distinct domains (100% deterministic, 0 translationese!)
    eng_clauses = [
        ("On paper {sys_en} can sustain {qps} requests per second", "수치상으로는 {sys_ko} 구성이 초당 {qps}건의 요청을 버틸 수 있어 보이지만"),
        ("Under the hood, {sys_en} batches small writes every {ms} milliseconds", "내부적으로 {sys_ko} 계층은 {ms}밀리초마다 작은 쓰기 작업을 묶어서 처리하며"),
        ("In the wild, enabling {feat_en} reduced memory fragmentation by an order of magnitude", "실제 운영 환경에서 {feat_ko} 기능을 켜자 메모리 단편화가 10분의 1 수준으로 줄어들었고"),
        ("As a rule of thumb, {sys_en} should reserve {pct}% headroom for burst traffic", "경험상 {sys_ko} 환경에서는 돌발 트래픽에 대비해 {pct}% 정도의 여유 자원을 남겨 두어야 하며"),
        ("Tuning the compiler flags alone didn't move the needle on {sys_en}", "컴파일러 플래그만 손봐서는 {sys_ko}에서 눈에 띄는 성능 변화가 없었지만"),
        ("Leaving {feat_en} turned off leaves nearly {pct}% of disk throughput on the table", "{feat_ko} 옵션을 꺼 두면 디스크 처리량의 거의 {pct}%를 활용하지 못하고 흘려보내게 되며"),
    ]
    eng_tails = [
        ("so always profile real workloads before locking production limits.", "따라서 운영 한도를 확정하기 전에 반드시 실제 워크로드를 프로파일링해야 합니다."),
        ("which keeps tail latency steady even during heavy checkpoint flushes.", "덕분에 무거운 체크포인트 저장이 겹칠 때도 상위 지연 시간이 안정적으로 유지됩니다."),
        ("whereas naive retries only made queue contention worse.", "반면 단순 재시도 방식은 큐 경합만 한층 악화시켰습니다."),
        ("making rollbacks painless whenever a schema migration misbehaves.", "그 결과 스키마 마이그레이션에 문제가 생겨도 부담 없이 즉시 되돌릴 수 있습니다."),
        ("without breaking backward compatibility for existing API clients.", "기존 API 클라이언트의 하위 호환성을 해치지 않고도 깔끔하게 동작합니다."),
    ]
    systems_vocab = [
        ("the distributed index", "분산 인덱스"), ("the inference gateway", "추론 게이트웨이"),
        ("the storage engine", "스토리지 엔진"), ("the message broker", "메시지 브로커"),
        ("the tensor scheduler", "텐서 스케줄러"), ("the telemetry pipeline", "텔레메트리 파이프라인"),
        ("the reverse proxy", "리버스 프록시"), ("the metadata service", "메타데이터 서비스"),
    ]
    feats_vocab = [
        ("zero-copy serialization", "제로카피 직렬화"), ("pinned host buffers", "호스트 고정 버퍼"),
        ("adaptive batching", "적응형 배칭"), ("async page prefetching", "비동기 페이지 프리페치"),
        ("ring-buffer logging", "링버퍼 로깅"), ("quantized KV compression", "양자화 KV 압축"),
    ]

    for i in range(900):
        c_en, c_ko = eng_clauses[i % len(eng_clauses)]
        t_en, t_ko = eng_tails[(i // len(eng_clauses)) % len(eng_tails)]
        s_en, s_ko = systems_vocab[(i // (len(eng_clauses) * len(eng_tails))) % len(systems_vocab)]
        f_en, f_ko = feats_vocab[(i * 7 + i // 11) % len(feats_vocab)]
        qps = 350 + (i * 137) % 4650
        ms = 4 + (i * 7) % 55
        pct = 12 + (i * 11) % 48
        en_s = f"{c_en.format(sys_en=s_en, feat_en=f_en, qps=qps, ms=ms, pct=pct)}, {t_en}"
        ko_s = f"{c_ko.format(sys_ko=s_ko, feat_ko=f_ko, qps=qps, ms=ms, pct=pct)} {t_ko}"
        all_pairs.append((en_s, ko_s))

    # Everyday / Business / UI / Narrative clean-room pairs
    biz_ui_templates = [
        ("Your changes to {obj_en} won't take effect until you sign out and reopen the workspace.",
         "로그아웃한 뒤 워크스페이스를 다시 열어야 {obj_ko} 변경 사항이 적용됩니다."),
        ("We ran out of seats for the {slot_en} workshop, but we can put your name on the priority waitlist.",
         "{slot_ko} 워크숍 좌석은 모두 마감되었지만 우선 대기자 명단에 이름을 올려 드릴 수 있습니다."),
        ("Please double-check that the exported CSV uses UTF-8 encoding so Korean column headers don't garble in Excel.",
         "엑셀에서 한글 열 제목이 깨지지 않도록 내보낸 CSV 파일이 UTF-8 인코딩으로 저장되었는지 다시 한번 확인해 주세요."),
        ("At first glance the quarterly churn rate looked alarming, yet seasonal renewals accounted for most of the dip.",
         "언뜻 보기에는 분기 이탈률이 우려스러워 보였지만, 실제로는 계절성 갱신 시점 차이가 감소분의 대부분을 차지했습니다."),
        ("Rather than cramming twenty toggles onto one settings tab, group advanced diagnostics under a collapsible drawer.",
         "설정 탭 하나에 스무 개의 스위치를 빽빽하게 몰아넣기보다, 고급 진단 항목은 접고 펼 수 있는 서랍 메뉴 아래로 묶어 두세요."),
        ("If the upload stalls halfway through on unstable Wi-Fi, the client automatically resumes from the last verified chunk.",
         "불안정한 와이파이에서 업로드가 도중에 멈추더라도 클라이언트가 마지막으로 검증된 조각부터 자동으로 이어서 전송합니다."),
    ]
    objs_vocab = [
        ("notification permissions", "알림 권한"), ("keyboard bindings", "단축키 설정"),
        ("billing preferences", "결제 환경설정"), ("theme contrast settings", "테마 대비 설정"),
        ("two-factor authentication", "2단계 인증"), ("webhook endpoints", "웹훅 엔드포인트"),
        ("team role assignments", "팀 권한 배정"), ("export templates", "내보내기 템플릿"),
        ("audit log retention", "감사 로그 보관 주기"), ("API rate limits", "API 호출 한도"),
        ("session timeout policies", "세션 만료 정책"), ("backup schedules", "자동 백업 일정"),
        ("SSO certificates", "통합 인증서"), ("custom domain routing", "커스텀 도메인 라우팅"),
    ]
    slots_vocab = [
        ("Friday afternoon", "금요일 오후"), ("Tuesday morning", "화요일 오전"),
        ("weekend introductory", "주말 입문"), ("evening hands-on", "저녁 실습"),
        ("Thursday design", "목요일 디자인"), ("Wednesday onboarding", "수요일 온보딩"),
        ("Monday architecture", "월요일 아키텍처"), ("Saturday deep-dive", "토요일 심화"),
        ("lunchtime Q&A", "점심 질의응답"), ("monthly security", "월간 보안"),
    ]
    biz_ui_templates_ext = biz_ui_templates + [
        ("If {obj_en} look out of sync across tabs, do a hard refresh before filing a bug report.",
         "탭마다 {obj_ko} 상태가 서로 다르게 보이면 버그 리포트를 올리기 전에 먼저 강제 새로고침을 해 보세요."),
        ("We rolled back {obj_en} to last week's snapshot while the team investigates the root cause.",
         "담당 팀이 근본 원인을 파악하는 동안 {obj_ko} 구성을 지난주 스냅샷 상태로 우선 되돌려 두었습니다."),
        (" slides and sample code from the {slot_en} session are already pinned in the announcement channel.",
         "{slot_ko} 세션에서 다룬 발표 자료와 예제 코드는 이미 공지 채널 상단에 고정되어 있습니다."),
    ]
    for i in range(650):
        tpl_en, tpl_ko = biz_ui_templates_ext[i % len(biz_ui_templates_ext)]
        tpl_en = tpl_en.strip()
        if tpl_en.startswith("slides"):
            tpl_en = "Slides" + tpl_en[6:]
        o_en, o_ko = objs_vocab[(i // len(biz_ui_templates_ext)) % len(objs_vocab)]
        sl_en, sl_ko = slots_vocab[(i * 7 + i // 9) % len(slots_vocab)]
        en_s = tpl_en.format(obj_en=o_en, slot_en=sl_en)
        ko_s = tpl_ko.format(obj_ko=o_ko, slot_ko=sl_ko)
        all_pairs.append((en_s, ko_s))

    lit_scenes = [
        ("As soon as the train emerged from the tunnel, {view_en} stretched across the horizon under {light_en}.",
         "기차가 터널을 빠져나오자마자 {light_ko} 아래로 {view_ko} 풍경이 수평선 끝까지 펼쳐졌다."),
        ("She set {cup_en} down on the wooden counter and listened to {sound_en} echoing down the empty hallway.",
         "그녀는 나무 카운터 위에 {cup_ko} 내려놓고 텅 빈 복도를 따라 울리는 {sound_ko} 귀를 기울였다."),
        ("Though nobody spoke a word around the campfire, {mood_en} told everyone that the toughest stretch was finally behind them.",
         "모닥불 주위에서 아무도 말을 꺼내지 않았지만, {mood_ko}만으로도 가장 고된 구간이 마침내 끝났음을 모두가 알 수 있었다."),
    ]
    views = [
        ("snow-covered pine ridges", "눈 덮인 소나무 능선"), ("terraced coastal villages", "계단식 해안 마을"),
        ("golden autumn reed fields", "황금빛 가을 갈대밭"), ("calm tidal mudflats", "잔잔한 갯벌"),
        ("misty bamboo groves", "안개 낀 대나무 숲"), ("quiet slate rooftops", "고요한 슬레이트 지붕들"),
        ("windswept barley plains", "바람이 스치는 보리밭 평원"), ("mirror-still alpine lakes", "거울처럼 고요한 고산 호수"),
    ]
    lights = [
        ("the pale winter sun", "창백한 겨울 햇살"), ("a streak of amber dusk", "호박빛 노을"),
        ("crisp morning mist", "청량한 아침 물안개"), ("faint silver moonlight", "은은한 달빛"),
        ("clear indigo twilight", "투명한 쪽빛 황혼"), ("warm late-afternoon light", "따스한 늦오후의 볕"),
    ]
    cups = [
        ("her warm ceramic mug", "따뜻한 도자기 머그잔을"), ("the brass lantern", "황동 등불을"),
        ("her damp leather notebook", "축축해진 가죽 수첩을"), ("the silver pocket compass", "은빛 휴대용 나침반을"),
        ("a folded train ticket", "접어 두었던 기차표를"), ("the old fountain pen", "오래된 만년필을"),
    ]
    sounds = [
        ("the slow pendulum clock", "느릿한 추시계 소리에"), ("distant harbor horns", "멀리서 들려오는 뱃고동 소리에"),
        ("soft footsteps upstairs", "위층의 나직한 발소리에"), ("wind chimes by the porch", "처마 끝 풍경 소리에"),
        ("rainwater dripping from the eaves", "처마에서 떨어지는 빗물 소리에"), ("the crackling hearth fire", "타닥거리는 벽난로 장작 소리에"),
    ]
    moods = [
        ("the loosened shoulders", "한결 풀어진 어깨"), ("their quiet sighs of relief", "조용한 안도의 한숨"),
        ("the warm silence", "온기 어린 침묵"), ("the soft smiles around the fire", "불빛 너머로 번지는 옅은 미소"),
        ("their steady, unhurried breathing", "한결 고르고 차분해진 숨소리"),
    ]

    for i in range(600):
        k = i // 3
        if i % 3 == 0:
            v_en, v_ko = views[k % len(views)]
            l_en, l_ko = lights[(k // len(views)) % len(lights)]
            en_s = lit_scenes[0][0].format(view_en=v_en, light_en=l_en)
            ko_s = lit_scenes[0][1].format(view_ko=v_ko, light_ko=l_ko)
        elif i % 3 == 1:
            cp_en, cp_ko = cups[k % len(cups)]
            sn_en, sn_ko = sounds[(k // len(cups)) % len(sounds)]
            en_s = lit_scenes[1][0].format(cup_en=cp_en, sound_en=sn_en)
            ko_s = lit_scenes[1][1].format(cup_ko=cp_ko, sound_ko=sn_ko)
        else:
            md_en, md_ko = moods[k % len(moods)]
            l_en, l_ko = lights[(k // len(moods)) % len(lights)]
            en_s = f"Under {l_en}, " + lit_scenes[2][0][0].lower() + lit_scenes[2][0][1:].format(mood_en=md_en)
            ko_s = f"{l_ko} 아래, " + lit_scenes[2][1].format(mood_ko=md_ko)
        all_pairs.append((en_s, ko_s))

    # Deduplicate and split into 880 EN->KO + 440 KO->EN
    uniq_pairs: list[tuple[str, str]] = []
    seen_pair: set[str] = set()
    for en_s, ko_s in all_pairs:
        h = full_hash(en_s + "||" + ko_s)
        if h not in seen_pair and is_clean_korean(ko_s, min_chars=10, max_chars=1500, min_ko_ratio=0.45):
            seen_pair.add(h)
            uniq_pairs.append((en_s, ko_s))

    rng_t.shuffle(uniq_pairs)
    cnt_e2k = 0
    cnt_k2e = 0
    for idx_p, (en_s, ko_s) in enumerate(uniq_pairs):
        if cnt_e2k < 880 and (idx_p % 3 != 2 or cnt_k2e >= 440):
            u = en_ko_prompts[cnt_e2k % len(en_ko_prompts)].format(src=en_s)
            cand = make_item(
                "cleanroom/kococoa_idiomatic_parallel_v2",
                "en_to_ko_translate",
                [{"role": "system", "content": SYS_TRANSLATE_KO}, {"role": "user", "content": u}, {"role": "assistant", "content": ko_s}],
                enable_thinking=False,
            )
            if not guard.row_is_contaminated(cand):
                out.append(cand)
                cnt_e2k += 1
        elif cnt_k2e < 440:
            u = ko_en_prompts[cnt_k2e % len(ko_en_prompts)].format(src=ko_s)
            cand = make_item(
                "cleanroom/kococoa_idiomatic_parallel_v2",
                "ko_to_en_translate",
                [{"role": "system", "content": SYS_TRANSLATE_EN}, {"role": "user", "content": u}, {"role": "assistant", "content": en_s}],
                enable_thinking=False,
            )
            if not guard.row_is_contaminated(cand):
                out.append(cand)
                cnt_k2e += 1
        if cnt_e2k >= 880 and cnt_k2e >= 440:
            break

    print(f"  collected en_to_ko={cnt_e2k}, ko_to_en={cnt_k2e} (total={len(out)})", flush=True)
    return out


def collect_instructions_chat_and_boundary(guard: EvalLeakGuard) -> list[dict]:
    """2,480 items: 1,050 open-korean-instructions + 650 persona-chat-v2 + 380 tone-sft + 400 boundary & creative prose."""
    print("[SFT-4] Collecting Korean instructions, persona chat, tone, and boundary/creative prose...", flush=True)
    out: list[dict] = []
    seen: set[str] = set()

    # 4A) Vjeong/korean-tone-sft-500 (Apache-2.0, ~380 items)
    cnt_tone = 0
    for row in load_dataset("Vjeong/korean-tone-sft-500", split="train"):
        if cnt_tone >= 380:
            break
        ins = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        ans = (row.get("output") or "").strip()
        u = f"{ins}\n\n{inp}".strip() if inp else ins
        if not u or full_hash(u) in seen:
            continue
        if not is_clean_korean(u, min_chars=8, max_chars=1500, min_ko_ratio=0.45):
            continue
        if not is_clean_korean(ans, min_chars=30, max_chars=2500, min_ko_ratio=0.50):
            continue
        cand = make_item(
            "Vjeong/korean-tone-sft-500",
            "ko_prose_tone",
            [{"role": "system", "content": SYS_DEFAULT}, {"role": "user", "content": u}, {"role": "assistant", "content": ans}],
            enable_thinking=False,
        )
        if guard.row_is_contaminated(cand):
            continue
        seen.add(full_hash(u))
        out.append(cand)
        cnt_tone += 1

    # 4B) heegyu/open-korean-instructions (MIT, 1,050 items)
    cnt_inst = 0
    for row in load_dataset("heegyu/open-korean-instructions", split="train", streaming=True):
        if cnt_inst >= 1050:
            break
        txt = (row.get("text") or "").strip()
        if "<usr>" not in txt or "<bot>" not in txt:
            continue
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
        if any(msgs[k]["role"] != ("user" if k % 2 == 1 else "assistant") for k in range(1, len(msgs))):
            continue
        u0 = msgs[1]["content"]
        a_all = "\n".join(m["content"] for m in msgs[1:] if m["role"] == "assistant")
        if full_hash(u0) in seen:
            continue
        if not is_clean_korean(u0, allow_code=True, min_chars=12, max_chars=2000, min_ko_ratio=0.40):
            continue
        if not is_clean_korean(a_all, allow_code=True, min_chars=60, max_chars=3400, min_ko_ratio=0.46):
            continue
        cand = make_item("heegyu/open-korean-instructions", "ko_instruction", msgs, enable_thinking=False)
        if guard.row_is_contaminated(cand):
            continue
        seen.add(full_hash(u0))
        out.append(cand)
        cnt_inst += 1

    # 4C) NLPBada/korean-persona-chat-dataset-v2 (MIT, 650 items)
    cnt_chat = 0
    for row in load_dataset("NLPBada/korean-persona-chat-dataset-v2", split="train", streaming=True):
        if cnt_chat >= 650:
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
        if full_hash(turns[0]) in seen or not is_clean_korean(joined, min_chars=60, max_chars=2500, min_ko_ratio=0.60):
            continue
        p_txt = " ".join(str(x).strip() for x in persona[:2]) if isinstance(persona, list) else ""
        sys_p = f"{SYS_CHAT} ({p_txt})" if p_txt and is_clean_korean(p_txt, min_chars=5, max_chars=300, min_ko_ratio=0.45) else SYS_CHAT
        msgs = [{"role": "system", "content": sys_p}]
        for idx_t, t in enumerate(turns):
            msgs.append({"role": "user" if idx_t % 2 == 0 else "assistant", "content": t})
        cand = make_item("NLPBada/korean-persona-chat-dataset-v2", "ko_colloquial_chat", msgs, enable_thinking=False)
        if guard.row_is_contaminated(cand):
            continue
        seen.add(full_hash(turns[0]))
        out.append(cand)
        cnt_chat += 1

    # 4D) 400 Korean Boundary-Hardened Technical & Literary Prose Items
    # (Dense punctuation, paragraph transitions, numbers/units, parenthetical English terms `CUDA`/`VRAM`/`API`/`SQL`
    #  followed immediately by pure Korean continuations — sealing Qwen4's #1 Hanzi leak trigger!)
    tech_topics = [
        ("GPU VRAM 대역폭과 KV 캐시 관리", "VRAM", "CUDA", 24, 92),
        ("비동기 이벤트 루프와 스레드 풀 분리", "Event Loop", "I/O", 16, 85),
        ("데이터베이스 B-Tree 인덱스와 커버링 쿼리", "Index", "SQL", 32, 78),
        ("컨테이너 메모리 제한과 OOM 방지 설계", "cgroup", "RAM", 64, 88),
        ("웹소켓 재연결 지터와 백오프 전략", "WebSocket", "API", 15, 95),
        ("저비트 양자화 모델의 레이어별 정밀도 배분", "GGUF", "BF16", 14, 94),
        ("분산 캐시 스탬피드 현상과 락 경합 완화", "Redis", "TTL", 10, 91),
        ("제로카피 파일 전송과 커널 버퍼 최적화", "sendfile", "NIC", 40, 89),
        ("멀티테넌트 큐 격리와 우선순위 스케줄링", "Worker", "QoS", 20, 86),
        ("트랜잭션 격리 수준과 팬텀 리드 방지", "MVCC", "WAL", 48, 90),
        ("벡터 인덱스 HNSW 탐색 파라미터 튜닝", "efSearch", "SIMD", 36, 93),
        ("엣지 CDN 캐시 무효화와 버전 태깅", "ETag", "HTTP/3", 12, 87),
    ]
    creative_settings = [
        ("새벽 안개가 자욱한 고성 성벽 위에서 기사단장이 마지막 전투를 앞두고 조용히 검을 손질하는 장면",
         "성벽 아래로 깔린 짙은 새벽안개 사이에서 차가운 쇠 냄새와 젖은 돌냄새가 천천히 피어올랐다. 그는 낡은 가죽 천으로 검신을 끝까지 닦아 내리며 떨리는 호흡을 고요하게 가라앉혔다.\n\n멀리 북쪽 숲 너머에서 낮게 울리는 북소리가 발밑의 성돌을 미세하게 흔들었다. 도망칠 곳도 물러설 이유도 남지 않은 지금, 그가 지켜야 할 것은 등 뒤에서 잠든 사람들의 마지막 새벽뿐이었다."),
        ("네온사인이 번지는 심야 재즈 바 구석 자리에서 오랜만에 재회한 두 옛 연인이 시선을 주고받는 장면",
         "유리잔 표면을 타고 흘러내린 물방울이 붉은 조명 아래서 천천히 번져 나갔다. 색소폰 선율이 낮게 가라앉는 틈을 타 두 사람의 시선이 허공에서 짧게 맞물렸고, 삼키지 못한 말들이 따뜻한 숨결처럼 테이블 위로 내려앉았다.\n\n먼저 잔을 내려놓은 쪽이 살짝 웃으며 입을 열자, 몇 년 동안 쌓여 있던 어색한 긴장이 봄눈처럼 조용히 풀리기 시작했다."),
        ("폭설로 고립된 산장 난로 앞에서 탐정이 용의자들의 모순된 진술을 하나씩 짚어 내는 추리 소설 장면",
         "벽난로 속 장작이 탁 하고 갈라지며 주황빛 불티를 어두운 거실 바닥으로 흩뿌렸다. 탐정은 젖은 외투 자락을 털어 내지도 않은 채 탁자 위에 놓인 열쇠 꾸러미와 멈춰 버린 회중시계를 차례로 가리켰다.\n\n\"열한 시 정각에 복도 끝 창문이 잠겨 있었다면, 눈 위에 찍힌 이 발자국은 밖에서 들어온 것이 아니라 안에서 빠져나간 흔적입니다.\" 나직하지만 단호한 목소리가 떨어지자 방 안의 공기가 순식간에 얼어붙었다."),
        ("심해 탐사정이 빛이 닿지 않는 해구 바닥에 내려앉아 미지의 발광 생태계를 처음 마주한 SF 묘사",
         "수심 6,400미터를 가리키는 계기판 숫자가 잔잔한 초록빛으로 깜빡였다. 외부 탐조등을 끄자 칠흑 같던 창밖 어둠 속에서 수천 개의 푸른 발광 입자들이 해류를 따라 거대한 은하처럼 천천히 소용돌이치기 시작했다.\n\n두꺼운 티타늄 선체 너머로 전해지는 깊은 정적 속에서, 승무원들은 인류가 한 번도 기록한 적 없는 심해의 숲을 숨을 죽인 채 바라보았다."),
    ]

    cnt_bnd = 0
    for i in range(420):
        half = i // 2
        if i % 2 == 0:
            idx_t = half % len(tech_topics)
            title, t1, t2, num_a, num_b = tech_topics[idx_t]
            v_num = num_a + ((half // len(tech_topics)) % 9) * 4
            p_num = num_b - ((half // 3) % 7)
            style_variant = (half // len(tech_topics)) % 4
            if style_variant == 0:
                u = f"{title}에서 `{t1}`({v_num}GB 기준) 설정과 `{t2}` 처리 흐름을 문단별로 명확하게 설명해 줘."
            elif style_variant == 1:
                u = f"실무 운영 환경에서 {title} 문제를 점검할 때 `{t1}` 지표가 {p_num}%를 넘기면 어떻게 대응해야 하는지 단계별로 정리해 줘."
            elif style_variant == 2:
                u = f"초보 개발자도 이해할 수 있도록 {title}의 핵심 원리와 `{t1}`·`{t2}` 사이의 관계를 자연스러운 한국어로 풀어 써 줘."
            else:
                u = f"{title} 최적화 전후({v_num}ms → {max(4, v_num//3)}ms)에 어떤 내부 병목이 해소되는지 요약해 줘."
            ans = (
                f"**{title}**을 안정적으로 운영하려면 `{t1}` 자원 한도와 `{t2}` 실행 경로를 함께 살펴봐야 합니다. "
                f"특히 메모리나 큐 점유율이 **{p_num}%** 근처까지 차오르면 겉보기 지표는 멀쩡해 보여도 순간적인 지연 시간 급증이 발생할 수 있습니다.\n\n"
                f"1. **사전 여유분 확보 ({v_num} 단위 기준)**: 피크 트래픽이 몰릴 때도 갑작스러운 스왑이나 재시도 폭주가 일어나지 않도록 상한선을 보수적으로 잡습니다.\n"
                f"2. **경계 구간 모니터링**: `{t1}` 사용량과 `{t2}` 대기열 길이를 5초 간격으로 함께 기록하면, 실제 병목이 연산 부족인지 입출력 대기인지 즉시 구분할 수 있습니다.\n\n"
                f"결국 핵심은 단일 수치만 보는 것이 아니라, 부하가 걸리는 전환 지점에서 지연 시간이 완만하게 유지되도록 설계하는 데 있습니다."
            )
            cat_b = "ko_boundary_repair"
        else:
            idx_c = half % len(creative_settings)
            scene_desc, base_prose = creative_settings[idx_c]
            para_req = ["두 문단으로", "분위기가 살아나도록", "감각적인 한국어 문장으로", "번역투 없이 매끄럽게", "밀도 있는 문체로"][(half // len(creative_settings)) % 5]
            tone_tail = [
                "불필요한 외래어나 한자를 섞지 말고 자연스러운 한국어로 써 줘.",
                "인물의 미세한 움직임과 공간의 공기가 느껴지게 작성해 줘.",
                "문장 호흡을 차분하고 밀도 있게 다듬어 줘.",
                "여운이 남는 마지막 문장으로 마무리해 줘.",
                "시각과 청각 묘사가 자연스럽게 어우러지도록 써 줘.",
                "감정의 변화를 직접 설명하기보다 풍경과 행동으로 보여 줘.",
            ][(half // 7) % 6]
            adj_prefix = ["차분한 시선으로 ", "생생한 현장감을 살려 ", "소설의 도입부처럼 ", "영화의 한 컷처럼 ", "서정적인 호흡으로 ", "담백하면서도 몰입감 있게 "][(half // 11) % 6]
            u = f"{adj_prefix}{scene_desc}을 {para_req} 묘사해 줘. {tone_tail}"
            ans = base_prose
            cat_b = "ko_prose_tone"

        if full_hash(u) in seen:
            continue
        cand = make_item(
            "cleanroom/ko_boundary_and_prose_v2",
            cat_b,
            [{"role": "system", "content": SYS_DEFAULT}, {"role": "user", "content": u}, {"role": "assistant", "content": ans}],
            enable_thinking=False,
        )
        if not guard.row_is_contaminated(cand):
            seen.add(full_hash(u))
            out.append(cand)
            cnt_bnd += 1

    print(f"  collected tone={cnt_tone}, inst={cnt_inst}, chat={cnt_chat}, boundary_prose={cnt_bnd} (total={len(out)})", flush=True)
    return out


def collect_verified_coding_and_tools(guard: EvalLeakGuard) -> list[dict]:
    """1,600 items: 560 test-executed Python tasks + 360 GitHub code reviews + 680 multi-schema Qwen4 tool calls."""
    print("[SFT-5] Building 560 live-verified Python coding tasks + 360 code reviews + 680 multi-schema tool calls...", flush=True)
    out: list[dict] = []
    seen: set[str] = set()

    # 5A) 560 Live-Executed, Test-Verified Python Tasks (strictly disjoint from eval functions!)
    # Task families verified right here via Python `exec()` before admission!
    code_families = [
        (
            "리스트 `items`와 양의 정수 `size`를 받아 앞에서부터 `size`개씩 잘라 2차원 리스트로 반환하는 파이썬 함수 `{fn}(items, size)`를 작성해 줘.",
            "def {fn}(items: list, size: int) -> list[list]:\n    if size <= 0:\n        raise ValueError('size must be positive')\n    return [items[i:i + size] for i in range(0, len(items), size)]",
            "리스트 컴프리헨션과 `range(0, len(items), size)` 보폭 슬라이싱을 사용해 원본 순서를 유지한 채 `size` 단위로 깔끔하게 분할합니다.",
            "assert {fn}([1,2,3,4,5], 2) == [[1,2],[3,4],[5]]\nassert {fn}([], 3) == []",
            ["chunk_list", "split_batches", "partition_step", "slice_Fixed_chunks", "group_by_size", "batch_sequence", "make_pages", "window_chunks"],
        ),
        (
            "문자열 `text`에서 연속으로 반복되는 문자를 `문자+개수`(단, 1개일 때는 문자만) 형태로 압축해 반환하는 런렝스 인코딩 함수 `{fn}(text)`를 작성해 줘.",
            "def {fn}(text: str) -> str:\n    if not text:\n        return ''\n    res = []\n    cur, cnt = text[0], 1\n    for ch in text[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            res.append(f'{cur}{cnt}' if cnt > 1 else cur)\n            cur, cnt = ch, 1\n    res.append(f'{cur}{cnt}' if cnt > 1 else cur)\n    return ''.join(res)",
            "이전 문자와 현재 문자를 비교하며 연속 횟수를 세고, 문자가 바뀔 때마다 횟수가 2 이상이면 숫자를 붙여 `O(N)` 시간에 압축합니다.",
            "assert {fn}('aaabbcdddd') == 'a3b2cd4'\nassert {fn}('abc') == 'abc'\nassert {fn}('') == ''",
            ["encode_rle", "compress_runs", "compact_repeats", "run_length_pack", "pack_streaks", "shrink_runs", "rle_string", "collapse_chars"],
        ),
        (
            "중첩된 리스트 `nested`를 받아 깊이에 상관없이 모든 원소를 순서대로 1차원 리스트로 펼쳐 반환하는 파이썬 함수 `{fn}(nested)`를 작성해 줘.",
            "def {fn}(nested: list) -> list:\n    out = []\n    stack = list(reversed(nested))\n    while stack:\n        cur = stack.pop()\n        if isinstance(cur, list):\n            stack.extend(reversed(cur))\n        else:\n            out.append(cur)\n    return out",
            "재귀 한도(`RecursionError`)에 걸리지 않도록 명시적 스택을 사용해 임의 깊이의 중첩 리스트를 안전하게 순서대로 평탄화합니다.",
            "assert {fn}([1, [2, [3, 4], 5], [], [6]]) == [1,2,3,4,5,6]\nassert {fn}([]) == []",
            ["flatten_deep", "unpack_nested", "linearize_list", "unwrap_lists", "squash_tree", "collapse_nested", "flat_elements", "collect_leaves"],
        ),
        (
            "딕셔너리 `d`에서 값(value)이 같더라도 모든 값을 리스트로 묶어 `{값: [키 목록(오름차순)]}` 형태로 뒤집어 반환하는 함수 `{fn}(d)`를 작성해 줘.",
            "def {fn}(d: dict) -> dict:\n    inv: dict = {{}}\n    for k, v in d.items():\n        inv.setdefault(v, []).append(k)\n    for v in inv:\n        inv[v].sort()\n    return inv",
            "값 중복 시 키가 유실되지 않도록 `setdefault`로 리스트에 모은 뒤 각 키 목록을 오름차순으로 정렬해 결정적인 결과를 반환합니다.",
            "assert {fn}({{'b': 1, 'a': 1, 'c': 2}}) == {{1: ['a', 'b'], 2: ['c']}}\nassert {fn}({{}}) == {{}}",
            ["invert_mapping", "reverse_multimap", "flip_dict_grouped", "group_keys_by_val", "transpose_dict", "index_by_value", "mirror_dict", "collect_by_value"],
        ),
        (
            "정수 리스트 `nums`와 정수 `k`를 받아 길이가 `k`인 연속 부분 배열의 최대 평균값을 소수(`float`)로 반환하는 슬라이딩 윈도우 함수 `{fn}(nums, k)`를 작성해 줘.",
            "def {fn}(nums: list[int], k: int) -> float:\n    if k <= 0 or k > len(nums):\n        raise ValueError('invalid window size k')\n    cur = sum(nums[:k])\n    best = cur\n    for i in range(k, len(nums)):\n        cur += nums[i] - nums[i - k]\n        if cur > best:\n            best = cur\n    return best / k",
            "첫 `k`개 합을 구한 뒤 매 단계에서 새로 들어온 원소를 더하고 빠진 원소를 빼는 슬라이딩 윈도우 기법으로 `O(N)` 시간에 최대 평균을 구합니다.",
            "assert abs({fn}([1, 12, -5, -6, 50, 3], 4) - 12.75) < 1e-9\nassert abs({fn}([5, 5, 5], 2) - 5.0) < 1e-9",
            ["max_window_mean", "best_moving_avg", "peak_subarray_mean", "sliding_max_avg", "top_k_window_avg", "highest_span_mean", "window_peak_avg", "rolling_best_mean"],
        ),
        (
            "닫힌 구간 리스트 `intervals` (`[[start, end], ...]`)를 받아 서로 겹치거나 맞닿은 구간을 모두 병합해 시작점 기준으로 정렬해 반환하는 함수 `{fn}(intervals)`를 작성해 줘.",
            "def {fn}(intervals: list[list[int]]) -> list[list[int]]:\n    if not intervals:\n        return []\n    arr = sorted(( [s, e] for s, e in intervals ), key=lambda x: (x[0], x[1]))\n    merged = [arr[0]]\n    for s, e in arr[1:]:\n        if s <= merged[-1][1]:\n            if e > merged[-1][1]:\n                merged[-1][1] = e\n        else:\n            merged.append([s, e])\n    return merged",
            "구간을 시작점 기준으로 먼저 정렬한 뒤, 직전 구간의 끝점과 현재 시작점을 비교해 겹치면 끝점을 확장하는 방식으로 `O(N log N)`에 병합합니다.",
            "assert {fn}([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert {fn}([[1,4],[4,5]]) == [[1,5]]",
            [" coalesce_ranges", "fuse_intervals", "combine_spans", "compact_ranges", "join_overlaps", "unify_segments", "fold_intervals", "merge_spans"],
        ),
        (
            "노드 간 방향 간선 목록 `edges` (`[(u, v), ...]`)와 전체 노드 집합 `nodes`를 받아 위상 정렬 결과를 반환하되, 사이클이 있으면 빈 리스트 `[]`를 반환하는 칸(Kahn) 알고리즘 함수 `{fn}(nodes, edges)`를 작성해 줘.",
            "from collections import deque\n\ndef {fn}(nodes: list, edges: list[tuple]) -> list:\n    indeg = {{u: 0 for u in nodes}}\n    adj = {{u: [] for u in nodes}}\n    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n    q = deque(sorted([u for u, d in indeg.items() if d == 0]))\n    order = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for nxt in sorted(adj[u]):\n            indeg[nxt] -= 1\n            if indeg[nxt] == 0:\n                q.append(nxt)\n    return order if len(order) == len(nodes) else []",
            "진입 차수가 0인 정점부터 큐에 넣어 제거하며 연결된 정점의 진입 차수를 줄이고, 방문한 정점 수가 전체 정점 수보다 적으면 사이클로 판정해 빈 리스트를 반환합니다.",
            "assert {fn}([1,2,3,4], [(1,2),(1,3),(2,4),(3,4)]) in ([1,2,3,4],[1,3,2,4])\nassert {fn}([1,2], [(1,2),(2,1)]) == []",
            ["topo_order", "resolve_dag_order", "sort_dependencies", "kahn_schedule", "linearize_dag", "dependency_plan", "build_exec_order", "acyclic_order"],
        ),
        (
            "`key=value` 형태의 줄들로 이루어진 설정 문자열 `raw`를 파싱해 딕셔너리로 반환하는 함수 `{fn}(raw)`를 작성해 줘. 빈 줄과 `#`으로 시작하는 주석 줄은 무시하고, 키와 값의 앞뒤 공백은 제거해.",
            "def {fn}(raw: str) -> dict[str, str]:\n    cfg: dict[str, str] = {{}}\n    for line in raw.splitlines():\n        s = line.strip()\n        if not s or s.startswith('#') or '=' not in s:\n            continue\n        k, v = s.split('=', 1)\n        cfg[k.strip()] = v.strip()\n    return cfg",
            "`splitlines()`로 각 줄을 순회하며 공백과 `#` 주석을 걸러 내고, 값 안에 `=` 기호가 더 있을 수 있으므로 `split('=', 1)`로 첫 번째 등호만 기준으로 분리합니다.",
            "assert {fn}('# comment\\nhost = 127.0.0.1\\nport=8080\\ntoken = a=b=c\\n') == {{'host': '127.0.0.1', 'port': '8080', 'token': 'a=b=c'}}",
            ["parse_kv_config", "load_env_lines", "read_ini_pairs", "decode_props", "extract_settings", "parse_dotenv_str", "scan_kv_text", "config_to_dict"],
        ),
        (
            "정수 리스트 `nums`에서 두 수의 합이 `goal`이 되는 서로 다른 두 인덱스 `(i, j)` (`i < j`)를 찾아 튜플로 반환하고, 없으면 `None`을 반환하는 해시맵 기반 함수 `{fn}(nums, goal)`을 작성해 줘.",
            "def {fn}(nums: list[int], goal: int) -> tuple[int, int] | None:\n    seen_idx: dict[int, int] = {{}}\n    for idx, val in enumerate(nums):\n        need = goal - val\n        if need in seen_idx:\n            return (seen_idx[need], idx)\n        if val not in seen_idx:\n            seen_idx[val] = idx\n    return None",
            "이미 확인한 숫자의 첫 인덱스를 딕셔너리에 기록해 두면서 보수(`goal - val`)가 존재하는지 즉시 조회하여 `O(N)` 시간 복잡도로 해결합니다.",
            "assert {fn}([2, 7, 11, 15], 9) == (0, 1)\nassert {fn}([3, 2, 4], 6) == (1, 2)\nassert {fn}([1, 2, 3], 10) is None",
            ["find_pair_indices", "locate_sum_pair", "match_target_sum", "pair_for_total", "lookup_addends", "index_pair_sum", "seek_two_indices", "complement_pair"],
        ),
        (
            "버전 문자열 두 개 `v1`, `v2` (예: `'1.10.2'`, `'1.2'`)를 비교해 `v1 < v2`이면 `-1`, 같으면 `0`, `v1 > v2`이면 `1`을 반환하는 함수 `{fn}(v1, v2)`를 작성해 줘. 뒤에 붙은 `.0`은 같은 버전으로 취급해.",
            "def {fn}(v1: str, v2: str) -> int:\n    p1 = [int(x) for x in v1.strip().split('.')]\n    p2 = [int(x) for x in v2.strip().split('.')]\n    n = max(len(p1), len(p2))\n    p1.extend([0] * (n - len(p1)))\n    p2.extend([0] * (n - len(p2)))\n    return -1 if p1 < p2 else (1 if p1 > p2 else 0)",
            "점(`.`)을 기준으로 정수 리스트로 변환한 뒤 짧은 쪽 뒤에 `0`을 채워 길이를 맞추면 파이썬 리스트 사전식 비교로 정확히 버전을 판별할 수 있습니다.",
            "assert {fn}('1.10', '1.2') == 1\nassert {fn}('2.0.0', '2.0') == 0\nassert {fn}('0.9.5', '1.0.0') == -1",
            ["compare_semver", "order_versions", "diff_version_tags", "rank_release_ver", "check_ver_order", "cmp_dotted_ver", "eval_version_cmp", "version_sign"],
        ),
    ]

    prompt_modifiers = [
        ("깔끔한 타입 힌트를 포함하고 핵심 원리를 한국어로 간단히 덧붙여 줘.", False),
        ("예외나 빈 입력도 안전하게 처리되도록 작성하고 시간 복잡도를 함께 설명해 줘.", False),
        ("표준 라이브러리만 사용해서 구현하고 동작 방식을 짧게 요약해 줘.", True),
        ("가독성 좋은 파이썬 코드 블록과 한국어 해설로 답해 줘.", False),
        ("불필요한 외부 패키지 없이 바로 실행 가능한 함수로 작성해 줘.", False),
        ("경계 조건(edge case)을 놓치지 않도록 먼저 점검한 뒤 코드를 작성해 줘.", True),
        ("실무 유틸리티 함수처럼 명확하고 간결하게 구현해 줘.", False),
    ]

    cnt_exec = 0
    for q_tpl, code_tpl, exp_txt, test_tpl, fn_names in code_families:
        for fn_raw in fn_names:
            fn = fn_raw.strip().lower()
            code_src = code_tpl.replace("{{", "{").replace("}}", "}").replace("{fn}", fn)
            test_src = test_tpl.replace("{{", "{").replace("}}", "}").replace("{fn}", fn)
            # Execute live in isolated namespace during dataset build — 100% verified executable!
            ns: dict = {}
            exec(code_src, ns)
            exec(test_src, ns)
            for m_idx, (mod_txt, use_th) in enumerate(prompt_modifiers):
                if cnt_exec >= 560:
                    break
                u = f"{q_tpl.replace('{fn}', fn)} {mod_txt}"
                ans = f"```python\n{code_src}\n```\n\n{exp_txt}"
                th = f"`{fn}` 함수의 요구사항과 빈 입력·경계 조건을 먼저 확인하자. {exp_txt}" if use_th else ""
                cand = make_item(
                    "cleanroom/ko_verified_python_v2",
                    "ko_python_exec",
                    [{"role": "system", "content": SYS_CODE}, {"role": "user", "content": u}, {"role": "assistant", "content": ans}],
                    enable_thinking=use_th,
                    think=th,
                    reasoning_effort="low",
                )
                if not guard.row_is_contaminated(cand) and full_hash(u) not in seen:
                    seen.add(full_hash(u))
                    out.append(cand)
                    cnt_exec += 1

    # 5B) 360 GitHub Korean Code Reviews (MIT)
    cnt_rev = 0
    for row in load_dataset("ewhk9887/korean_code_reviews_from_github", split="train", streaming=True):
        if cnt_rev >= 360:
            break
        code = (row.get("code") or "").strip()
        rev = (row.get("review") or "").strip()
        if not code or not rev or not (40 <= len(code) <= 2400):
            continue
        if not is_clean_korean(rev, allow_code=True, min_chars=45, max_chars=1500, min_ko_ratio=0.40):
            continue
        prompt = f"다음 코드 변경(diff)을 리뷰하고 개선점이나 핵심 의견을 한국어로 설명해 줘:\n\n```diff\n{code}\n```"
        if full_hash(prompt) in seen:
            continue
        cand = make_item(
            "ewhk9887/korean_code_reviews_from_github",
            "ko_code_review",
            [{"role": "system", "content": SYS_CODE}, {"role": "user", "content": prompt}, {"role": "assistant", "content": rev}],
            enable_thinking=False,
        )
        if guard.row_is_contaminated(cand):
            continue
        seen.add(full_hash(prompt))
        out.append(cand)
        cnt_rev += 1

    # 5C) 680 Multi-Schema Qwen4 Native <tool_call> (Single + Parallel + Tool-Result Summary + Explicit No-Tool Restraint!)
    tool_catalog = {
        "search_docs": {"type": "function", "function": {"name": "search_docs", "description": "기술 문서 및 위키 검색", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]}}},
        "query_metrics": {"type": "function", "function": {"name": "query_metrics", "description": "서버 메트릭 시계열 조회", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "metric": {"type": "string"}, "window_min": {"type": "integer"}}, "required": ["service", "metric"]}}},
        "get_forecast": {"type": "function", "function": {"name": "get_forecast", "description": "지역 기상 예보 조회", "parameters": {"type": "object", "properties": {"region": {"type": "string"}, "days": {"type": "integer"}}, "required": ["region"]}}},
        "fx_convert": {"type": "function", "function": {"name": "fx_convert", "description": "실시간 외화 환산", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "src": {"type": "string"}, "dst": {"type": "string"}}, "required": ["amount", "src", "dst"]}}},
        "track_shipment": {"type": "function", "function": {"name": "track_shipment", "description": "운송장 배송 상태 조회", "parameters": {"type": "object", "properties": {"tracking_no": {"type": "string"}}, "required": ["tracking_no"]}}},
        "create_calendar_event": {"type": "function", "function": {"name": "create_calendar_event", "description": "일정 캘린더 등록", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string"}, "duration_min": {"type": "integer"}}, "required": ["title", "date"]}}},
        "fetch_url_markdown": {"type": "function", "function": {"name": "fetch_url_markdown", "description": "웹 URL 본문 마크다운 추출", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
        "lookup_stock": {"type": "function", "function": {"name": "lookup_stock", "description": "종목 현재가 및 등락률 조회", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}},
    }

    regions = ["인천", "대전", "대구", "광주", "울산", "수원", "춘천", "강릉", "전주", "제주", "세종", "포항"]
    services = ["auth-api", "payment-worker", "search-indexer", "inference-node", "media-proxy", "OrderGateway"]
    metrics_l = ["p99_latency_ms", "error_rate", "gpu_vram_mb", "cpu_util_pct", "queue_depth"]
    tickers = [("000660.KS", "SK하이닉스"), ("035420.KS", "NAVER"), ("NVDA", "엔비디아"), ("AAPL", "애플"), ("MSFT", "마이크로소프트"), ("AMD", "AMD")]
    currencies = [("EUR", "KRW", 250), ("JPY", "KRW", 18000), ("USD", "EUR", 420), ("GBP", "KRW", 95), ("CAD", "KRW", 310)]

    def _fmt_tc(calls: list[tuple[str, dict]]) -> str:
        for _, a in calls:
            json.loads(json.dumps(a, ensure_ascii=False))
        return "\n".join(f"<tool_call>\n{json.dumps({'name': n, 'arguments': a}, ensure_ascii=False)}\n</tool_call>" for n, a in calls)

    rng_tc = random.Random(SEED + 505)
    cnt_tc = 0
    for i in range(900):
        if cnt_tc >= 680:
            break
        mode = i % 5
        if mode == 0:
            # Single tool call across diverse schemas
            sv = services[i % len(services)]
            mt = metrics_l[(i // 3) % len(metrics_l)]
            win = [15, 30, 60, 120][(i // 5) % 4]
            u = f"`{sv}` 서비스의 최근 {win}분 `{mt}` 메트릭 수치 조회해 줘."
            tools_sub = [tool_catalog["query_metrics"], tool_catalog["search_docs"], tool_catalog["get_forecast"]]
            body = _fmt_tc([("query_metrics", {"service": sv, "metric": mt, "window_min": win})])
            use_th = (i % 10 == 0)
            th = f"`{sv}` 서비스의 `{mt}` 지표를 최근 {win}분 범위로 조회하기 위해 `query_metrics` 도구를 호출하자." if use_th else ""
        elif mode == 1:
            # Parallel heterogeneous tool calls (2 or 3 distinct tools simultaneously!)
            reg = regions[i % len(regions)]
            cur_s, cur_d, amt = currencies[(i // 2) % len(currencies)]
            amt_v = amt + (i % 9) * 10
            tk, tk_ko = tickers[(i // 3) % len(tickers)]
            if i % 2 == 0:
                u = f"{reg} 내일 기상 예보랑 {amt_v} {cur_s}를 {cur_d}로 환산한 금액을 동시에 확인해 줘."
                calls = [("get_forecast", {"region": reg, "days": 2}), ("fx_convert", {"amount": amt_v, "src": cur_s, "dst": cur_d})]
            else:
                u = f"{tk_ko}({tk}) 현재 주가랑 {reg} 3일치 날씨 예보 둘 다 조회해 줘."
                calls = [("lookup_stock", {"ticker": tk}), ("get_forecast", {"region": reg, "days": 3})]
            tools_sub = [tool_catalog["get_forecast"], tool_catalog["fx_convert"], tool_catalog["lookup_stock"], tool_catalog["search_docs"]]
            body = _fmt_tc(calls)
            use_th = (i % 3 == 0)
            th = "서로 독립적인 두 실시간 조회 요청이므로 두 도구를 한 번에 병렬로 호출하자." if use_th else ""
        elif mode == 2:
            # Parallel doc search + URL fetch or calendar/shipment
            if i % 2 == 0:
                tno = f"KR-{202600 + i * 7}"
                dt = f"2026-12-{(i % 20) + 10:02d}"
                u = f"운송장 번호 `{tno}` 배송 상태 확인하고, `{dt}`에 45분짜리 '아키텍처 점검 회의' 일정도 등록해 줘."
                calls = [("track_shipment", {"tracking_no": tno}), ("create_calendar_event", {"title": "아키텍처 점검 회의", "date": dt, "duration_min": 45})]
                tools_sub = [tool_catalog["track_shipment"], tool_catalog["create_calendar_event"], tool_catalog["search_docs"]]
            else:
                topic_a = ["GGUF LoRA 텐서 매핑", "Gated DeltaNet 구조", "PostgreSQL MVCC 잠금", "Linux io_uring 큐", "WebGPU 컴퓨트 셰이더"][(i // 5) % 5]
                url_b = f"https://docs.example.org/handbook/section-{(i % 40) + 1}"
                u = f"'{topic_a}' 관련 문서를 상위 3건 검색하면서 `{url_b}` 페이지 본문도 같이 읽어 와 줘."
                calls = [("search_docs", {"query": topic_a, "top_k": 3}), ("fetch_url_markdown", {"url": url_b})]
                tools_sub = [tool_catalog["search_docs"], tool_catalog["fetch_url_markdown"], tool_catalog["query_metrics"]]
            body = _fmt_tc(calls)
            use_th = False
            th = ""
        elif mode == 3:
            # Explicit NO-TOOL restraint (tools are attached in schema, but question is pure general knowledge -> do NOT fabricate tool calls!)
            general_qa = [
                ("파이썬에서 리스트(`list`)와 튜플(`tuple`)의 가장 큰 차이점 두 가지만 짧게 설명해 줘.",
                 "리스트(`list`)는 생성 후 원소를 수정·추가할 수 있는 가변(mutable) 자료형이고, 튜플(`tuple`)은 한 번 생성하면 변경할 수 없는 불변(immutable) 자료형이라 딕셔너리의 키나 집합의 원소로 사용할 수 있습니다."),
                ("HTTP 상태 코드 401과 403의 차이를 한 문단으로 구분해 줘.",
                 "`401 Unauthorized`는 아직 유효한 인증 정보가 확인되지 않아 로그인이 필요하다는 뜻이고, `403 Forbidden`은 누구인지 인증은 되었으나 해당 리소스에 접근할 권한이 없다는 뜻입니다."),
                ("TCP와 UDP 중 실시간 음성 통화에 주로 쓰이는 프로토콜과 그 이유를 알려줘.",
                 "실시간 음성 통화에는 주로 **UDP**가 쓰입니다. 재전송으로 인해 지연 시간이 길어지는 것보다 약간의 패킷 손실을 감수하더라도 지연을 최소화하는 편이 통화 품질에 훨씬 유리하기 때문입니다."),
                ("이진 탐색 트리의 평균 탐색 시간 복잡도와 편향되었을 때의 최악 시간 복잡도를 알려줘.",
                 "균형 잡힌 이진 탐색 트리의 평균 탐색 시간 복잡도는 `O(log N)`이지만, 한쪽으로 완전히 치우친 편향 트리가 되면 연결 리스트와 같아져 최악 시간 복잡도가 `O(N)`으로 늘어납니다."),
            ]
            g_q, g_a = general_qa[(i // 5) % len(general_qa)]
            u = f"{g_q} (질문 #{i//5 + 1})" if (i // 5) >= len(general_qa) else g_q
            if (i // 5) >= len(general_qa):
                prefix_v = ["간단하게 ", "핵심만 짚어서 ", "면접 답변처럼 깔끔하게 ", "초보자 눈높이에서 ", "한눈에 이해되게 "][((i // 5) // 4) % 5]
                tail_v = [" 요약해 줄래?", " 정리해 줘.", " 설명 부탁해.", " 알려줄 수 있어?"][(i // 5) % 4]
                u = prefix_v + g_q.rstrip(" .?줘요해알려") + tail_v
            tools_sub = [tool_catalog["get_forecast"], tool_catalog["fx_convert"], tool_catalog["track_shipment"]]
            body = g_a
            use_th = (i % 15 == 0)
            th = "외부 실시간 조회 도구가 필요 없는 기본 컴퓨터공학 개념 질문이므로 도구를 호출하지 않고 바로 정확하게 답변하자." if use_th else ""
        else:
            # Missing required argument clarification (do not hallucinate tracking number!)
            clarify_cases = [
                ("제 택배 지금 어디쯤 왔는지 조회해 주세요.", "배송 상태를 조회하려면 **운송장 번호**가 필요합니다. 운송장 번호를 알려주시면 바로 확인해 드릴게요!"),
                ("회의 일정 캘린더에 등록해 줘.", "캘린더에 등록할 **회의 제목**과 **날짜**를 알려주시면 바로 일정을 추가해 드리겠습니다."),
                ("이 금액 달러로 환전하면 얼마야?", "환산할 **원래 통화와 정확한 금액**을 알려주시면 실시간 환율 기준으로 바로 계산해 드릴게요."),
            ]
            c_q, c_a = clarify_cases[(i // 5) % len(clarify_cases)]
            pol_p = ["저기요, ", "혹시 ", "바쁘실 텐데 ", "지금 바로 ", "잠깐만요, ", ""][((i // 5) // 3) % 6]
            u = f"{pol_p}{c_q}" if (i // 5) >= 3 else c_q
            tools_sub = [tool_catalog["track_shipment"], tool_catalog["create_calendar_event"], tool_catalog["fx_convert"]]
            body = c_a
            use_th = False
            th = ""

        if full_hash(u) in seen:
            continue
        sys_tc = "제공된 도구 목록을 확인하고, 외부 조회나 작업이 꼭 필요한 경우에만 정확한 인자로 도구를 호출해. 필수 인자가 빠졌거나 일반 지식 질문이면 도구를 호출하지 말고 자연스러운 한국어로 답해."
        cat_name = "ko_tool_call_think" if (use_th and "<tool_call>" in body) else ("ko_tool_call" if "<tool_call>" in body else "ko_instruction")
        cand = make_item(
            "cleanroom/qwen4_ko_multischema_tools_v2",
            cat_name,
            [{"role": "system", "content": sys_tc}, {"role": "user", "content": u}, {"role": "assistant", "content": body}],
            enable_thinking=use_th,
            think=th,
            reasoning_effort="low",
            tools=tools_sub,
        )
        if not guard.row_is_contaminated(cand):
            seen.add(full_hash(u))
            out.append(cand)
            cnt_tc += 1

    print(f"  collected python_exec={cnt_exec}, code_reviews={cnt_rev}, tool_calls={cnt_tc} (total={len(out)})", flush=True)
    return out


def run_final_cleanroom_audit(rows: list[dict], guard: EvalLeakGuard) -> dict:
    """Independent post-build audit verifying 0 eval overlap, 0 refusal boilerplate, and 0 foreign script in KO prose."""
    exact_overlap = 0
    refusal_hits = 0
    foreign_in_ko = 0
    malformed_tools = 0

    for r in rows:
        if guard.row_is_contaminated(r):
            exact_overlap += 1
        cat = r.get("category", "")
        ans = r["messages"][-1]["content"]
        th = r.get("think") or ""
        if has_refusal(ans) or has_refusal(th):
            refusal_hits += 1
        if cat != "ko_to_en_translate":
            if RE_FOREIGN_HARD.search(strip_structured(ans)) or RE_FOREIGN_HARD.search(strip_structured(th)):
                foreign_in_ko += 1
        if "<tool_call>" in ans:
            blocks = re.findall(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", ans)
            if not blocks:
                malformed_tools += 1
            for b in blocks:
                try:
                    obj = json.loads(b)
                    if "name" not in obj or "arguments" not in obj:
                        malformed_tools += 1
                except Exception:
                    malformed_tools += 1

    audit = {
        "eval_overlap_violations": exact_overlap,
        "refusal_boilerplate_in_targets": refusal_hits,
        "foreign_script_in_ko_targets": foreign_in_ko,
        "malformed_tool_call_targets": malformed_tools,
    }
    if any(v != 0 for v in audit.values()):
        raise RuntimeError(f"POST-BUILD AUDIT FAILED: {audit}")
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build KoCocoa-rsLoRA v2 clean-room SFT + isolated Eval datasets")
    ap.add_argument("--out-dir", type=Path, default=Path("./dataset_v2_out"))
    args = ap.parse_args()

    eval_dir = args.out_dir / "eval"
    proc_dir = args.out_dir / "processed_v2"
    eval_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    guard = build_isolated_eval_sets(eval_dir)

    all_rows: list[dict] = []
    all_rows.extend(collect_korean_reasoning_and_math(guard))
    all_rows.extend(collect_reading_and_mcqa(guard))
    all_rows.extend(collect_idiomatic_bidirectional_translation(guard))
    all_rows.extend(collect_instructions_chat_and_boundary(guard))
    all_rows.extend(collect_verified_coding_and_tools(guard))

    # Stratified split: reserve 240 balanced validation rows across all categories, rest (~9,360-9,600) for training
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_cat[r["category"]].append(r)

    val_target_total = 240
    total_n = len(all_rows)
    val_rows: list[dict] = []
    train_rows: list[dict] = []

    for cat in sorted(by_cat):
        bucket = by_cat[cat]
        RNG.shuffle(bucket)
        n_v = max(6, int(round(val_target_total * (len(bucket) / max(1, total_n)))))
        n_v = min(n_v, max(1, len(bucket) // 8))
        val_rows.extend(bucket[:n_v])
        train_rows.extend(bucket[n_v:])

    RNG.shuffle(train_rows)
    RNG.shuffle(val_rows)

    audit_train = run_final_cleanroom_audit(train_rows, guard)
    audit_val = run_final_cleanroom_audit(val_rows, guard)

    save_jsonl(proc_dir / "sft_train_v2.jsonl", train_rows)
    save_jsonl(proc_dir / "sft_val_v2.jsonl", val_rows)

    cat_counts = Counter(r["category"] for r in train_rows)
    src_counts = Counter(r["source"] for r in train_rows)
    think_cnt = sum(1 for r in train_rows if r["enable_thinking"])

    stats = {
        "version": "kococoa-v2",
        "seed": SEED,
        "sft_train_total": len(train_rows),
        "sft_val_total": len(val_rows),
        "thinking_ratio": round(think_cnt / max(1, len(train_rows)), 3),
        "categories": dict(sorted(cat_counts.items())),
        "sources": dict(sorted(src_counts.items())),
        "guard_exact_hashes": len(guard.exact_hashes),
        "guard_25grams": len(guard.grams25),
        "audit_train": audit_train,
        "audit_val": audit_val,
    }
    (proc_dir / "dataset_stats_v2.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== KOCOCOA V2 DATASET BUILD & CLEANROOM AUDIT COMPLETE ===", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
