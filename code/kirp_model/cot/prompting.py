"""
Reflective Chain-of-Thought Prompting  (§4.3)
Three-stage counterfactual reasoning pipeline:
  Stage 1: Generate Criteria   → T_cri  (counterfactual explanations)
  Stage 2: Reflection          → T_ref  (identify logical flaws)
  Stage 3: Correct             → T_cor  (entity replacement)
Output: concatenated [original_data | criteria | stance]
"""

import json
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

import torch


@dataclass
class CoTOutput:
    """Output of one Reflective CoT pass for a single hypothetical stance."""
    stance_hypothesis: str       # S_p: Favor | Against | Neutral | Irrelevant
    criteria: str                # T_cri
    reflection: str              # T_ref
    correction: str              # T_cor
    is_reasonable: bool          # whether S_p was judged reasonable after reflection
    final_stance: str            # S_L: the LLM-resolved stance label


# ═══════════════════════════════════════════════════════════════
# Prompt Templates  (following the paper's Case Study format)
# ═══════════════════════════════════════════════════════════════

STAGE1_TEMPLATE = """You are an expert in the field of stance detection, and there is a new type of stance detection work that requires your cooperation. What you need to do is:
Generate a possible reasonable explanation for the stance of Text [Text] being [Stance], without considering whether the stance is reasonable or not.

[Text]: {text}
[Target]: {target}
[Stance]: {stance}

You need to generate a reply in the following format:
The following are {num_exp} possible reasonable explanations for Text [Text]'s stance on Target [Target] being [Stance].
1. explanation 1
2. explanation 2
3. explanation 3"""

STAGE2_TEMPLATE = """Based on the above explanation, please reflect on whether the position of text [text] towards target [target], which is [stance], is reasonable. If not, please point out the unreasonable aspects of the above explanation.

[Original Text]: {text}
[Target]: {target}
[Stance]: {stance}
[Explanation to reflect on]:
{criteria}

Also you need to generate a reply in the following format:
The stance of text [text] towards target [target] is that [stance] is [reasonable/unreasonable], and the above explanation has the following [reasonable/unreasonable] aspects:
1. reflection 1
2. reflection 2
3. reflection 3"""

STAGE3_TEMPLATE = """How to modify the content of text [text], target [target], and stance [{stance}] in order to establish stance [{stance}]. You can only modify some nouns in the text. Please use **bold** to distinguish the modified vocabulary from the original text.

[Original Text]: {text}
[Target]: {target}
[Stance]: {stance}
[Reflections so far]:
{reflection}

Also you need to generate a reply in the following format:
The possible modifications are as follows:
[text1] -> [text2]
[target1] -> [target2]
[stance1] -> [stance2]"""


# ═══════════════════════════════════════════════════════════════
# Reflective CoT Engine
# ═══════════════════════════════════════════════════════════════

class ReflectiveCoT:
    """
    Three-stage prompting chain that generates rich contextual
    semantics and stance reasoning for each <text, target> pair.
    """

    def __init__(self,
                 llm_client,           # e.g. OpenAI / DeepSeek client
                 model: str = "deepseek-chat",
                 temperature: float = 0.3,
                 max_tokens: int = 1024,
                 num_explanations: int = 3,
                 cache_dir: Optional[str] = None):
        self.llm = llm_client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.num_explanations = num_explanations
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage 1: Generate counterfactual criteria  (§4.3)
    # ------------------------------------------------------------------

    def _generate_criteria(self, text: str, target: str,
                           stance: str) -> str:
        """Generate T_cri: counterfactual explanations for <text,target>
        under hypothetical stance S_p."""
        prompt = STAGE1_TEMPLATE.format(
            text=text, target=target, stance=stance,
            num_exp=self.num_explanations,
        )
        return self._call_llm(prompt)

    # ------------------------------------------------------------------
    # Stage 2: Reflect on explanations  (§4.3)
    # ------------------------------------------------------------------

    def _reflect(self, text: str, target: str, stance: str,
                 criteria: str) -> Tuple[str, bool]:
        """Generate T_ref: reflect on counterfactual explanations,
        judge whether S_p is reasonable."""
        prompt = STAGE2_TEMPLATE.format(
            text=text, target=target, stance=stance, criteria=criteria,
        )
        response = self._call_llm(prompt)
        # heuristic: extract reasonableness from response
        is_reasonable = "unreasonable" not in response.lower()[:200]
        return response, is_reasonable

    # ------------------------------------------------------------------
    # Stage 3: Correct by entity replacement  (§4.3)
    # ------------------------------------------------------------------

    def _correct(self, text: str, target: str, stance: str,
                 reflection: str) -> str:
        """Generate T_cor: replace key entities to make S_p valid."""
        prompt = STAGE3_TEMPLATE.format(
            text=text, target=target, stance=stance, reflection=reflection,
        )
        return self._call_llm(prompt)

    # ------------------------------------------------------------------
    # Full pipeline for one <text, target> pair
    # ------------------------------------------------------------------

    def process(self, text: str, target: str,
                stance_values: Optional[List[str]] = None
                ) -> List[CoTOutput]:
        """
        Run the full 3-stage reflective CoT for a single <text,target> pair,
        iterating over all four hypothetical stance values S_p.

        Returns list[CoTOutput], one per hypothetical stance.
        """
        if stance_values is None:
            stance_values = ["Favor", "Against", "Neutral", "Irrelevant"]

        results: List[CoTOutput] = []
        for s_p in stance_values:
            # Stage 1
            t_cri = self._generate_criteria(text, target, s_p)
            # Stage 2
            t_ref, is_reasonable = self._reflect(text, target, s_p, t_cri)
            # Stage 3
            t_cor = self._correct(text, target, s_p, t_ref)

            # Aggregate to determine S_L
            # (simplified: use the first reasonable stance, or the
            #  stance whose criteria+reflection+correction are consistent)
            final_stance = self._resolve_stance(s_p, t_cri, t_ref, t_cor,
                                                is_reasonable)

            results.append(CoTOutput(
                stance_hypothesis=s_p,
                criteria=t_cri,
                reflection=t_ref,
                correction=t_cor,
                is_reasonable=is_reasonable,
                final_stance=final_stance,
            ))
        return results

    def generate_augmented_data(self, text: str, target: str
                                ) -> List[str]:
        """
        Produce concatenated [original_data | criteria | stance]
        strings from all four hypothetical stances, for downstream
        small-model training.
        """
        cot_outputs = self.process(text, target)
        augmented: List[str] = []
        for out in cot_outputs:
            concat = (
                f"[DATA] {text} [TARGET] {target} "
                f"[CRITERIA] {out.criteria} "
                f"[STANCE] {out.final_stance}"
            )
            augmented.append(concat)
        return augmented

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_stance(self, s_p: str, t_cri: str, t_ref: str,
                        t_cor: str, is_reasonable: bool) -> str:
        """Determine final stance label S_L from CoT outputs."""
        if is_reasonable:
            return s_p
        # If unreasonable, try to infer from correction
        correction_lower = t_cor.lower()
        for stance in ["favor", "against", "neutral", "irrelevant"]:
            if stance in correction_lower:
                return stance.capitalize()
        return s_p   # fallback

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM API with caching."""
        cache_key = hashlib.md5(prompt.encode()).hexdigest()
        if self.cache_dir:
            cache_file = self.cache_dir / f"{cache_key}.json"
            if cache_file.exists():
                return json.loads(cache_file.read_text())["response"]

        # --- Replace with your LLM API call ---
        # Example for OpenAI-compatible API:
        # response = self.llm.chat.completions.create(
        #     model=self.model,
        #     messages=[{"role": "user", "content": prompt}],
        #     temperature=self.temperature,
        #     max_tokens=self.max_tokens,
        # )
        # result = response.choices[0].message.content
        result = f"[LLM response for: {prompt[:80]}...]"

        if self.cache_dir:
            cache_file = self.cache_dir / f"{cache_key}.json"
            cache_file.write_text(json.dumps({"response": result}))
        return result
