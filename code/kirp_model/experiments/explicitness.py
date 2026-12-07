# -*- coding: utf-8 -*-


import argparse
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))

from kg.construction import JAPANESE_ALIAS_MAP


def _katakana_to_hiragana(s: str) -> str:
    return "".join(
        chr(ord(ch) - 0x60) if 0x30A1 <= ord(ch) <= 0x30F6 else ch
        for ch in s)


def normalize_form(s: str) -> str:
    
    s = unicodedata.normalize("NFKC", s).strip().lower()
    s = _katakana_to_hiragana(s)
    s = JAPANESE_ALIAS_MAP.get(s, s)
    return s


def target_variants(target: str):
    
    norm = normalize_form(target)
    variants = {norm, norm.replace(" ", ""), norm.replace("-", ""),
                norm.replace("_", "")}
    stripped = re.sub(r"(株式会社|\(株\)|㈱)$", "", norm).strip()
    if stripped:
        variants.add(stripped)
    
    return {v for v in variants if len(v) >= 3}


def rule_match(text: str, target: str) -> bool:
    
    norm_text = normalize_form(text)
    return any(v in norm_text for v in target_variants(target))


PROMPT_LLM_RECHECK = """You are an expert in stance detection. The following text does not explicitly mention the target. Judge whether the text still refers to the target in another way, for example through pronouns, descriptions, or closely related expressions.

[Text]: {text}
[Target]: {target}

Answer with exactly one word: Yes or No."""


def llm_recheck(llm, text: str, target: str):
    
    response = llm(PROMPT_LLM_RECHECK.format(text=text, target=target))
    low = response.strip().lower()
    if low.startswith("yes"):
        return True, True
    if low.startswith("no"):
        return False, True
    m = re.search(r"\b(yes|no)\b", low)
    if m:
        return m.group(1) == "yes", True
    return None, False


def main():
    parser = argparse.ArgumentParser(
        description="Annotate target explicitness (paper Sec. VI-B).")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--use-llm", action="store_true",
                        help="run the LLM re-check for rule-unmatched "
                             "instances (requires LLM_API_KEY)")
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    with open(args.data, encoding="utf-8") as f:
        dataset = json.load(f)

    llm = None
    if args.use_llm:
        from cot.baselines import CachedClient
        from llm_client import OpenAICompatClient
        llm = CachedClient(OpenAICompatClient(), cache_dir=args.cache_dir)

    rows = []
    n_rule = n_llm = n_human = 0
    for d in dataset:
        text, target = d["text"], d["target"]
        if rule_match(text, target):
            explicitness, method, llm_decision = "explicit", "rule", None
            n_rule += 1
        elif llm is not None:
            decision, parseable = llm_recheck(llm, text, target)
            if parseable and decision is not None:
                explicitness = "explicit" if decision else "implicit"
                method = "llm"
                n_llm += 1
            else:
                explicitness, method = "implicit", "human"
                n_human += 1
            llm_decision = decision
        else:
            explicitness, method, llm_decision = "implicit", "human", None
            n_human += 1
        rows.append({
            "text": text, "target": target,
            "label": d.get("label"), "topic": d.get("topic", ""),
            "explicitness": explicitness, "method": method,
            "llm_decision": llm_decision,
        })

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} instances: rule={n_rule}, "
          f"llm={n_llm}, human-flagged={n_human}")
    print(f"annotations written to {args.out}")


if __name__ == "__main__":
    main()
