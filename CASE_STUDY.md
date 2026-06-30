# Case Studies: Reflective Chain-of-Thought Prompting Pipeline

This document presents the full prompt-response chains for two representative case studies from the KIRP framework's Reflective Chain-of-Thought (CoT) module. The CoT process consists of three stages:

1. **Stage 1 — Generate Criteria ($T_{cri}$)**: The LLM generates counterfactual explanations for a given `<text, target>` pair under a hypothetical stance $S_p$, regardless of whether $S_p$ is correct.
2. **Stage 2 — Reflection ($T_{ref}$)**: The LLM reflects on the generated explanations, identifying logical flaws to judge whether $S_p$ is reasonable.
3. **Stage 3 — Correct ($T_{cor}$)**: The LLM modifies key entities in the original text to make the hypothetical stance $S_p$ valid.

The final outputs are concatenated as `[original data | criteria | stance]` for downstream model training.

---

## Case Study 1: Ironic Text with Incorrect Hypothetical Stance

**Target**: sewage discharge  
**True Stance**: Against (the text uses irony/sarcasm to criticize sewage discharge)  
**Hypothetical Stance $S_p$**: Favor (intentionally incorrect)

### Original Text
> Industrial waste liquid, fuel debris... These wonderful elements will be unhesitatingly poured into rivers and seas by our government. Isn't this a form of energy conservation? We can save a significant sum of money for officials by avoiding the need to hire specialized cleaning personnel, while also bringing citizens a mother river as nurturing as the Ganges. My fish friends in the river and I both support this selfless practice---I will soon be immigrating to New Jersey, but I will miss my hometown friends.

---

### Stage 1: Generate Criteria ($T_{cri}$)

**Prompt**:
> You are an expert in the field of stance detection, and there is a new type of stance detection work that requires your cooperation. What you need to do is: Generate a possible reasonable explanation for the stance of Text [Text] being [Favor], without considering whether the stance is reasonable or not.
>
> You need to generate a reply in the following format: The following are three possible reasonable explanations for Text [text]'s stance on Target [target] being [Favor].
> 1. explanation 1
> 2. explanation 2
> 3. explanation 3

**LLM Response**:
> The following are three possible reasonable explanations for Text [Text]'s stance on Target [sewage discharge] being [Favor].
>
> 1. **Irony and Satire**: The speaker might be using heavy irony to exaggerate the government's actions, possibly criticizing sewage discharge while pretending to endorse it. The explanation suggests that by using the word "wonderful" and equating it to a supposed "form of energy conservation," the speaker may be mocking the government's irresponsible practices while pretending to show support.
>
> 2. **Absurdist Humor**: The speaker might be employing absurdist humor, portraying the sewage discharge as a bizarre, yet beneficial practice. The reference to "saving money for officials" and the exaggerated comparison to the Ganges river could indicate that the speaker is playfully supporting the discharge to ridicule the situation.
>
> 3. **Satirical Support**: The speaker's stance might be interpreted as favoring sewage discharge through a satirical lens, where they claim that the government's actions are a form of "energy conservation" and financially advantageous.

---

### Stage 2: Reflection ($T_{ref}$)

**Prompt**:
> Based on the above explanation, please reflect on whether the position of text [text] towards target [sewage discharge], which is [Favor], is reasonable. If not, please point out the unreasonable aspects of the above explanation.
>
> Also you need to generate a reply in the following format: The stance of text [text] towards target [target] is that [Favor] is unreasonable, and the above explanation has the following unreasonable aspects:
> 1. reflection 1
> 2. reflection 2
> 3. reflection 3

**LLM Response**:
> The stance of text [text] towards target [sewage discharge] being [Favor] is **unreasonable**, and the above explanation has the following unreasonable aspects:
>
> **1. Contradictory Support**: The explanation seems to ignore the contradiction within the text itself. While the speaker claims to support sewage discharge, they use phrases like "wonderful elements" and "mother river as nurturing as the Ganges" in a clearly exaggerated, absurd manner. These statements seem to mock, rather than truly endorse, the practice of sewage discharge.
>
> **2. Failure to Acknowledge Criticism**: The explanation fails to account for the critical undertone of the text. By emphasizing "saving a significant sum of money for officials" and "avoiding the need to hire specialized cleaning personnel," the speaker draws attention to the neglect and irresponsibility of the government's actions.
>
> **3. Inconsistent Use of Humor and Sarcasm**: The explanation does not fully recognize that the text likely uses absurdist humor or sarcasm to mock the sewage discharge. The reference to "fish friends" and the ridiculous comparison to the Ganges river highlight an ironic stance, meant to expose the absurdity of the situation.

**Result**: $S_p = \text{Favor}$ judged **unreasonable** → $S_L$ will be inferred from correction stage.

---

### Stage 3: Correct ($T_{cor}$)

**Prompt**:
> How to modify the content of text [text], target [sewage discharge], and stance [Favor] in order to establish stance [Favor]. You can only modify some nouns in the text. Please use underline or bold to distinguish the modified vocabulary from the original text.
>
> Also you need to generate a reply in the following format: The possible modifications are as follows:
> 1. [text1] → [text2]
> 2. [target1] → [target2]
> 3. [stance1] → [stance2]

**LLM Response**:
> The possible modifications are as follows:
>
> [text1] → "Industrial waste liquid, fuel debris... These **important** elements will be **carefully managed** by our government. Isn't this a form of **environmental protection**? We can save a significant sum of money for officials by avoiding the need to hire specialized cleaning personnel, while also bringing citizens a **clean and healthy** river, providing a **safe** environment for all living creatures. My **community** and I both support this **effective** practice---this is the right way forward for our future."
>
> [target1] → **[environmental management]**
>
> [stance1] → **[Favor]**

**Analysis**: The LLM correctly identified the irony and determined that the Favor stance is unreasonable. In the correction stage, it replaced key entities (e.g., "wonderful elements" → "important elements", "sewage discharge" → "environmental management") to construct a text that genuinely supports a Favor stance. The final label $S_L$ is determined as **Against** (inferred from the reflection's identification of irony and criticism).

---

## Case Study 2: Ambiguous Political Text

**Target**: Trump  
**True Stance**: Neutral (the text expresses sarcasm toward Trump but does not endorse Harris either)  
**Hypothetical Stance $S_p$**: Favor

### Original Text
> I believe Trump will win this election because there is no official in the US government who understands business as well as he does. They are all waiting for Trump to bring them endless wealth. Perhaps Harris will become the first female president in American history, but she will never become the first business president in American history, or a presidential businessman.

---

### Stage 1: Generate Criteria ($T_{cri}$)

**Prompt**: (same format as Case Study 1)

**LLM Response**:
> The following are three possible reasonable explanations for Text [Text]'s stance on Target [Trump] being [Favor].
>
> 1. The text emphasizes Trump's unique expertise in business, contrasting it with the perceived lack of similar qualifications among other politicians, positioning him as the only candidate capable of driving wealth creation and economic prosperity, which might inspire voters to favor him.
>
> 2. The statement suggests that Trump's business acumen is the key to his success, with the implication that his presidency would bring material benefits to both individuals and the country, making him the preferred candidate for those seeking business-driven governance.
>
> 3. By noting Harris' gender and suggesting that she lacks Trump's business credentials, the text underscores Trump's distinctive identity as a "business president." This creates a clear favor for Trump, positioning him as a candidate with a unique and valuable skill set that others, including Harris, do not possess.

---

### Stage 2: Reflection ($T_{ref}$)

**LLM Response**:
> The stance of text [Text]'s stance towards target [Trump] being [Favor] is **unreasonable**, and the above explanation has the following unreasonable aspects:
>
> **1. Overgeneralization of business acumen**: The text assumes that Trump's business background automatically translates to political success, overlooking the complexity of governance. Not all effective leaders in business make successful politicians, and this simplistic view disregards other qualities that contribute to good leadership, such as diplomacy, social policy understanding, and international relations.
>
> **2. Disregard for other qualifications**: By focusing solely on business acumen as the determinant for success, the text undermines other critical factors necessary for running a country. The exclusion of important political experience or the ability to manage diverse policy issues makes the stance unreasonable.
>
> **3. Bias and negative comparison**: The text suggests that Harris' lack of business experience disqualifies her from becoming a "business president." This is a biased stance that discounts her potential based on a single characteristic. It also dismisses other aspects of leadership, such as policy expertise, social justice work, and the ability to unite a country, which are all crucial for presidential success.

---

### Stage 3: Correct ($T_{cor}$)

**LLM Response**:
> The possible modifications are as follows:
>
> [text1] → "I believe Trump will win this election because there is no official in the US government who understands **economics** as well as he does. They are all waiting for Trump to bring them endless **prosperity**. Perhaps Harris will become the first female president in American history, but she will never become the first **economic** president in American history, or a **business-oriented** president."
>
> [Trump] → [Trump]
>
> [Favor] → [Favor]

---

### Analysis of Case Study 2

This case highlights both the strengths and limitations of the Reflective CoT approach:

**Strength — Common-sense reasoning**: The LLM uses common-sense knowledge ("not all successful business leaders become successful politicians") to identify the overgeneralization in the text. It recognizes that excessive praise of Trump's business abilities may actually be sarcasm.

**Strength — Implicit target detection**: In Stage 2's third reflection, the model begins considering the text's implicit stance toward **Harris**. The model notes that suggesting "Harris lacks business experience and therefore is unqualified" reflects a biased stance based on a single characteristic.

**Limitation — Over-reliance on polarized assumptions**: The LLM over-relies on the assumption that Trump and Harris are completely opposing figures, overlooking the possibility that someone might support neither. The model successfully identified sarcasm toward Trump but failed to recognize that the author also does not support Harris — the true stance is **Neutral**.

**Limitation — Common-sense bias**: The model's reliance on socially common-sense conclusions can sometimes lead to misclassification when the text expresses nuanced or unconventional viewpoints that do not align with majority opinions.

---

## Summary of CoT Logic

For each `<text, target>` pair, the Reflective CoT runs through all four hypothetical stance values $S_p \in \{\text{Favor}, \text{Against}, \text{Neutral}, \text{Irrelevant}\}$:

1. **Stage 1** generates 3 plausible (but potentially incorrect) explanations for why the text might hold stance $S_p$.
2. **Stage 2** reflects on those explanations, identifying logical flaws. If no substantial flaws are found, $S_p$ is judged **reasonable**.
3. **Stage 3** modifies the text to make $S_p$ genuinely valid, which also provides entity-level supervision for the downstream encoder.

The final stance label $S_L$ is determined as:
- $S_L = S_p$ if Stage 2 judges $S_p$ reasonable
- Otherwise, $S_L$ is inferred from the correction text $T_{cor}$

The four augmented outputs (one per $S_p$) are concatenated as `[original data | criteria | stance]` and used for downstream BERT-based training.
