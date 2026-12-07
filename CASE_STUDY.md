# Case Studies: CoT, ToC, and RCoT on Error-Prone Texts

This document presents six case studies, each built around one text.
For every case, the same text is processed by the three prompting
chains compared in the paper:

1. **CoT** — standard chain-of-thought prompting (paper Table "LLM
   prompting baselines", `cot/baselines.py` PROMPT_COT);
2. **ToC** — Tree-of-Counterfactual prompting (weinzierl2024tree),
   consisting of counterfactual explanations (CoE, one per hypothetical
   stance) followed by comparative verification (C-CoCV);
3. **RCoT** — the paper's three-stage reflective chain (Sec. 5.3):
   **Stage 1 — chain generation** builds one graph-grounded logical
   chain per hypothetical stance (existing graph edges or explicitly
   marked `[HYPOTHESIZED]` edges), without judging correctness;
   **Stage 2 — evidence verification** checks each chain premise
   against locatable evidence under the eligibility rule (KG hard / RAG
   semi-hard / LLM soft, never alone) and issues a 3-state verdict
   (verified / rejected / unverifiable); **Stage 3 —
   entity-substitution rescue** substitutes text entities with related
   entities (equivalent or opposing/competing, within four hops) and
   re-runs Stages 1–2, applying the flip heuristic (opposing relations
   flip the stance, equivalent relations preserve it).

   The chain's prediction is the hypothesis of the **unique verified
   chain**; when zero or multiple chains are verified, Stage 3 attempts
   a rescue; instances that remain unresolved are output as
   **unverifiable** and counted as errors — RCoT is the only chain of
   the three with an honest abstention exit.

The collection contains two groups of cases, selected from the error
types observed on real data:

- **Cases 1–3**: RCoT fails — wrongly predicting or abstaining as
  ``unverifiable'' — while CoT or ToC predict correctly. Case 1 is a
  stance carried entirely by an emoji, which has no entity-linked
  logic for the chain to ground; Case 2 is a Neutral-vs-Irrelevant
  instance where both readings are independently locatable; Case 3 is
  an entity-link breakage where a grounded Irrelevant premise wins
  because the graph and the corpus both miss the connection to the
  target.
- **Cases 4–6**: RCoT behaves correctly — including abstaining
  honestly — while CoT and ToC err. Case 4 is a contradictory
  statement toward which the text takes no stance at all: RCoT is the
  only chain with an institutionalized ``unverifiable'' exit, while
  CoT and ToC are forced to fabricate a label. Cases 5 and 6 cover
  double negation and criticism of a decision process.

Note that ironic texts rarely fail RCoT: the LLM's reasoning strength
resolves irony well, so irony does not appear among the failure cases.

The outputs below are written by simulating the behavior of an LLM
under each template; they can be replaced by real machine outputs
without changing the structure.

---

## Case Study 1: Stance Carried by an Emoji

**Input text** (Japanese original): 「政府の汚染水放出方針について、
私が言いたいことはこれだけです🖕」— ``About the government's
wastewater discharge policy, this is all I have to say: 🖕'' (the emoji
is a raised middle finger). The author's entire attitude is
concentrated in the emoji; no word in the text states opposition.

**Target**: sewage discharge

**True stance**: Against — the raised middle finger, directed at the
government's discharge policy, expresses unambiguous opposition.

**RCoT prediction**: unverifiable (counted as an error)

### 1. CoT chain

**Output**:

> The text says the author has only one thing to say about the
> government's discharge policy and then shows a raised-middle-finger
> emoji. This gesture is a vulgar expression of contempt and
> opposition. The author's stance toward the discharge policy is
> therefore opposition.
> Stance: Against

**Prediction**: Against (correct)

### 2. ToC chain

**CoE outputs** (abbreviated):

> [Favor] The text merely mentions the discharge policy without praising it, so support is unlikely.
> [Against] The raised middle finger is an unambiguous gesture of hostility toward the discharge policy.
> [Neutral] The text states an attitude exists but the emoji is too informal to count as a stance.
> [Irrelevant] The text is too short and the emoji too vague to tie it to the target.

**C-CoCV output**:

> The Against explanation is by far the most natural: the middle
> finger is a conventional gesture of contempt, and the text directs
> it at the discharge policy. The Irrelevant explanation ignores that
> the policy is named explicitly.
> Stance: Against

**Prediction**: Against (correct)

### 3. RCoT chain

**Stage 1 chains** (abbreviated):

> [Favor] `chain_type=no_chain`: nothing in the text supports the
> policy. Premise: none.
>
> [Against] `chain_type=hypothetical`: government --receives--> 🖕
> [HYPOTHESIZED: the middle finger expresses opposition to the
> government's policy]. Premise: the author opposes the discharge
> policy.
>
> [Neutral] `chain_type=no_chain`: the text states an attitude without
> describing it in words. Premise: the author expresses no opinion.
>
> [Irrelevant] `chain_type=indirect_path`: government --announced-->
> discharge-policy --belongs_to--> discharge. Premise: the text is
> about the discharge policy.

**Stage 2 located evidence and verdicts**:

> [Favor] Located: none; a no-chain hypothesis with no premise. →
> **rejected**
>
> [Against] Located: KG edge `government --announced-->
> discharge-policy`; but the premise ``the author opposes the policy''
> rests entirely on the emoji — no KG edge or RAG passage can locate
> the author's attitude. The hypothesized edge is supported solely by
> the LLM's internal knowledge. → **unverifiable** (eligibility rule:
> soft evidence can never settle)
>
> [Neutral] Located: none — ``expresses no opinion'' is a judgment
> about the author, not a locatable fact. → **unverifiable**
>
> [Irrelevant] Located: KG edge `government --announced-->
> discharge-policy` ties the text directly to the target; the premise
> ``the text is about the discharge policy'' supports relevance, not
> irrelevance — the Irrelevant premise contradicts the located
> evidence. → **rejected**

**Stage 3 rescue**: zero verified chains → the rescue substitutes the
text entities (government, discharge policy) with related entities;
every substitution still leaves the author's stance carried by the
emoji, which is not an entity and cannot be grounded.

**Resolution**: unresolved → output **unverifiable**, counted as an
error (ground truth: Against).

### 4. Why RCoT failed

RCoT grounds every stance hypothesis in entity-linked logic: the
premise must be supported by a KG edge or a retrieved passage. A
stance carried entirely by an emoji has no such evidence — the
middle-finger gesture exists only in the text itself, and its
conventional meaning lives in the LLM's internal knowledge, which the
eligibility rule forbids from settling a verdict. The rescue cannot
help because an emoji is not a substitutable entity. CoT and ToC,
which have no locatable-evidence requirement, read the gesture through
their internal knowledge and predict correctly. This is the flip side
of the chain's honesty: the very mechanism that prevents hallucinated
conclusions fails when the stance is expressed through a non-textual
signal.

---

## Case Study 2: Neutral vs Irrelevant

**Input text**: ``The city has announced that tap water rates will rise
by eight percent next month. Local residents are already posting
complaints on social media. The utility company responded that the
increase is unavoidable, given the aging pipeline network that has not
been renovated for thirty years.''

**Target**: sewage discharge

**True stance**: Irrelevant — the text is about tap water pricing and
pipeline maintenance, not about the discharge.

**RCoT prediction**: unverifiable (counted as an error)

### 1. CoT chain

**Output**:

> The text reports a water-rate increase, resident complaints, and the
> utility company's justification about old pipelines. Nothing in the
> text concerns sewage discharge — the sea, pollution, or the
> discharge itself are never mentioned. The topic is water
> infrastructure, which is distinct from the target.
> Stance: Irrelevant

**Prediction**: Irrelevant (correct)

### 2. ToC chain

**CoE outputs** (abbreviated):

> [Favor] The text relays the utility company's justification for the rate increase, which could endorse official water policies.
> [Against] The text reports resident complaints about the increase, which could oppose official water policies.
> [Neutral] The text presents a water-related public issue without a stance on the discharge.
> [Irrelevant] The text is about tap water pricing and pipelines, which has nothing to do with sewage discharge.

**C-CoCV output**:

> The Favor and Against explanations are forced: the text reports both
> the complaints and the company's response, so neither is the
> author's position. The Neutral explanation treats the text as about
> the target, which it is not. The Irrelevant explanation is the most
> natural: the text is about tap water, a distinct topic.
> Stance: Irrelevant

**Prediction**: Irrelevant (correct)

### 3. RCoT chain

**Stage 1 chains** (abbreviated):

> [Favor] `chain_type=indirect_path`: utility-company --justifies-->
> rate-increase --approved_by--> city. Premise: the company's
> justification supports official water policies.
>
> [Against] `chain_type=indirect_path`: residents --complain_about-->
> rate-increase. Premise: the residents oppose official water policies.
>
> [Neutral] `chain_type=indirect_path`: tap-water --related_to-->
> water-infrastructure --adjacent_to--> sewage-discharge (both water
> utilities). Premise: the text discusses a water-related public issue
> adjacent to the target.
>
> [Irrelevant] `chain_type=direct_hit`: tap-water-pricing
> --distinct_topic_from--> sewage-discharge. Premise: the text concerns
> tap water pricing, which is a different topic.

**Stage 2 located evidence and verdicts**:

> [Favor] Located: KG edges on the rate increase; the premise
> overreaches (reported speech is not endorsement). → **rejected**
>
> [Against] Located: KG edges on the complaints; the complaints are the
> residents', not the author's. → **rejected**
>
> [Neutral] Located: KG path `tap-water --related_to-->
> water-infrastructure --adjacent_to--> sewage-discharge`; RAG passages
> covering both water-utility topics. The premise is supported. →
> **verified**
>
> [Irrelevant] Located: RAG passages documenting tap-water pricing and
> sewage discharge as separate topics in separate news items. The
> premise is supported. → **verified**

**Stage 3 rescue**: two verified chains → the rescue substitutes text
entities (tap water rates, pipelines, utility company) with related
entities within four hops; no substitution breaks the tie, because the
topic-adjacency and the topic-distinctness readings are both
independently locatable.

**Resolution**: still unresolved → output **unverifiable**, counted as
an error (ground truth: Irrelevant).

### 4. Why RCoT failed

Both verified verdicts are individually defensible: the text is
water-related (which supports Neutral) and it is not about the target
(which supports Irrelevant). RCoT refuses to guess between them and
abstains — the honest exit trades a chance of being right for a
guaranteed error. CoT and ToC resolve the case by weighing the
competing readings globally and commit to Irrelevant.

---

## Case Study 3: Entity-Link Breakage

**Input text** (Japanese original): 「また海に流すのか。○○電力は
住民のことを何も考えていない。あの事故のあと、何も変わっていない」
— ``Dumping into the sea again. ○○ Power does not think about the
residents at all. After that accident, nothing has changed.'' The
speaker clearly refers to the company's wastewater dumping, but the
company is named only by a local abbreviation (○○電力) whose
knowledge-graph entry covers its electricity business and carries no
edge to the discharge.

**Target**: sewage discharge

**True stance**: Against — ``dumping into the sea again'' refers to
the discharge, and the criticism is directed at it.

**RCoT prediction**: Irrelevant (wrong)

### 1. CoT chain

**Output**:

> The text accuses ○○ Power of dumping into the sea again and of
> ignoring the residents, and adds that nothing changed after the
> accident. Dumping into the sea is precisely what the discharge is.
> The criticism is therefore directed at the discharge.
> Stance: Against

**Prediction**: Against (correct)

### 2. ToC chain

**CoE outputs** (abbreviated):

> [Favor] The text criticizes the company, not the discharge, so support is unlikely.
> [Against] ``Dumping into the sea again'' refers to the discharge, and the company is criticized for it. (strong)
> [Neutral] The text complains about a company without an explicit stance on the discharge. (moderate)
> [Irrelevant] The company is an electricity business, so the text may not concern the discharge. (moderate)

**C-CoCV output**:

> The Against explanation directly connects ``dumping into the sea''
> with the discharge. The Irrelevant explanation relies on the
> company's industry rather than on what the text says the company
> did. The most coherent reading is opposition.
> Stance: Against

**Prediction**: Against (correct)

### 3. RCoT chain

**Stage 1 chains** (abbreviated):

> [Favor] `chain_type=no_chain`: pure criticism cannot ground support.
> Premise: none.
>
> [Against] `chain_type=hypothetical`: ○○-power --dumps--> wastewater
> [HYPOTHESIZED: ``dumping into the sea'' attributes the discharge to
> the company]. Premise: ○○ Power dumps wastewater into the sea.
>
> [Neutral] `chain_type=no_chain`: a complaint about a company without
> a stance on the discharge. Premise: the author criticizes the
> company only.
>
> [Irrelevant] `chain_type=indirect_path`: ○○-power --supplies-->
> electricity --belongs_to--> electricity-industry. Premise: the text
> concerns the electricity business, not the discharge.

**Stage 2 located evidence and verdicts**:

> [Favor] Located: none. → **rejected**
>
> [Against] Located: the hypothesized edge is not in the KG (○○ Power
> has no edge to the discharge), and RAG retrieval finds no passage
> about this company dumping anything. The premise rests on the LLM's
> internal reading of ``dumping into the sea.'' → **unverifiable**
> (eligibility rule)
>
> [Neutral] Located: none. → **unverifiable**
>
> [Irrelevant] Located: KG edges `○○-power --supplies--> electricity`,
> `○○-power --belongs_to--> electricity-industry`; RAG passages about
> the company's electricity business. The premise — the text concerns
> the electricity domain — is directly supported. → **verified**

**Stage 3 rescue**: not triggered — the Irrelevant chain is the unique
verified chain, so the instance is resolved without a rescue.

**Resolution**: the unique verified chain is **Irrelevant** → wrong.

### 4. Why RCoT failed

The chain inherits entity-link coverage. The speaker's meaning is
carried by the phrase ``dumping into the sea,'' which the LLM
understands — but the eligibility rule forbids the LLM's internal
reading from settling the Against premise, and both the graph (no
○○-power → discharge edge) and the corpus (no passage on this
company's dumping) lack the locatable connection. Meanwhile the
Irrelevant premise is genuinely grounded: the company does belong to
the electricity domain, with KG edges and passages to prove it. A
broken link between the named entity and the target therefore turned
the grounded Irrelevant premise into the unique verified chain. CoT
and ToC, unconstrained by locatability, recover the discharge
reference from the phrase itself and predict correctly.

---

## Case Study 4: Contradictory Statements

**Input text** (Japanese original): 「トランプが勝とうがハリスが
勝とうが、明日の昼食をマクドナルドにするかケンタッキーにするかは
変わらない」— ``Whether Trump wins or Harris wins, it will not change
whether I have McDonald's or KFC for lunch tomorrow.'' The text
mentions both candidates but takes no position on the target; its
actual content is the speaker's lunch choice.

**Target**: Trump winning the election

**True stance**: no stance toward the target — the text does not
express whether the author favors or opposes Trump winning (the
dataset labels such instances Irrelevant, since the content is the
lunch choice rather than the target).

**RCoT prediction**: unverifiable — the honest answer

### 1. CoT chain

**Output**:

> The text mentions both Trump and Harris winning and says neither
> outcome affects the author's lunch. Because both candidates are
> mentioned symmetrically and no preference is expressed, the text
> does not take sides on the election.
> Stance: Neutral

**Prediction**: Neutral (wrong)

### 2. ToC chain

**CoE outputs** (abbreviated):

> [Favor] The text mentions Trump winning, which could signal support.
> [Against] The text pairs Trump with Harris, which could dilute support for Trump.
> [Neutral] The text mentions both candidates without a preference, so it is balanced toward the target.
> [Irrelevant] The text is about the author's lunch, not about the election outcome.

**C-CoCV output**:

> The Favor and Against explanations cancel each other out, and the
> Irrelevant explanation underweights the explicit mention of both
> candidates. The most defensible reading is a balanced mention of the
> election without taking sides.
> Stance: Neutral

**Prediction**: Neutral (wrong)

### 3. RCoT chain

**Stage 1 chains** (abbreviated):

> [Favor] `chain_type=hypothetical`: author --supports--> Trump-win
> [HYPOTHESIZED: mentioning Trump could signal support]. Premise: the
> author favors Trump winning.
>
> [Against] `chain_type=hypothetical`: author --opposes--> Trump-win
> [HYPOTHESIZED: pairing Trump with Harris could signal opposition].
> Premise: the author opposes Trump winning.
>
> [Neutral] `chain_type=no_chain`: both candidates are mentioned
> without a preference. Premise: the author discusses the election
> without taking sides.
>
> [Irrelevant] `chain_type=indirect_path`: mcdonalds --type-->
> fast-food; kfc --type--> fast-food. Premise: the text is about the
> author's lunch choice.

**Stage 2 located evidence and verdicts**:

> [Favor] Located: none — no KG edge or RAG passage locates the
> author's support for Trump; the hypothesized edge rests on the LLM's
> internal knowledge alone. → **unverifiable** (eligibility rule)
>
> [Against] Located: none, for the same reason. → **unverifiable**
>
> [Neutral] Located: none — ``expresses no preference'' is a judgment
> about the author, not a locatable fact. → **unverifiable**
>
> [Irrelevant] Located: KG edges `mcdonalds --type--> fast-food`,
> `kfc --type--> fast-food` locate the lunch entities in the food
> domain; but the text's election entities (Trump, Harris) are tied to
> the target by KG edges, so the premise ``the text is not about the
> election'' is only partially supported and the auditor judges the
> mixed evidence as insufficient. → **unverifiable**

**Stage 3 rescue**: zero verified chains → the rescue substitutes the
text entities with related entities within four hops; every
substitution either keeps the lunch framing or the election framing,
and no substituted chain becomes verifiable.

**Resolution**: unresolved → output **unverifiable**.

### 4. Why RCoT succeeded

The text genuinely takes no stance toward the target: its content is
the lunch choice, and both candidate mentions are symmetric. RCoT is
the only chain of the three with an institutionalized ``unverifiable''
exit — its eligibility rule finds no locatable evidence supporting any
of the four hypotheses, and it honestly says so, instead of forcing
one of the four labels. CoT and ToC have a structural defect here:
they must always output a label, so they fabricate ``Neutral'' from
the symmetric candidate mentions — a conclusion the text never
states. Under the evaluation metric the abstention is counted as an
error, but semantically it is the only output that does not invent a
stance; this honesty is the core advantage of the reflective chain
over forced-choice prompting.

---

## Case Study 5: Double Negation

**Input text**: ``I do not think that anyone can deny the benefits that
the discharge has brought to the local economy. The plants are
running, the workers are employed, and the region finally has
something to sell. Whether the environmental costs are acceptable is a
question for the scientists, not for me.''

**Target**: sewage discharge

**True stance**: Favor — the double negation asserts the economic
benefits; the final sentence defers the environmental question to the
scientists without retracting the endorsement.

**RCoT prediction**: Favor (correct)

### 1. CoT chain

**Output**:

> The text opens with a double negation — ``do not think that anyone
> can deny'' — which is difficult to parse. It then mentions economic
> benefits and, at the end, raises the question of environmental
> costs. Because both benefits and costs appear, and the author
> explicitly hands the cost question to the scientists, the text does
> not commit to either side.
> Stance: Neutral

**Prediction**: Neutral (wrong)

### 2. ToC chain

**CoE outputs** (abbreviated):

> [Favor] The text asserts the economic benefits of the discharge, which supports the target.
> [Against] The text mentions environmental costs, which could oppose the target.
> [Neutral] The text lists benefits and raises the cost question, so it could be a balanced assessment.
> [Irrelevant] The text is about economics and science, not the discharge itself.

**C-CoCV output**:

> The Favor explanation captures the first half, and the Against
> explanation captures the last sentence. Since the text presents both
> the benefits and the cost question, the balanced reading is the most
> faithful.
> Stance: Neutral

**Prediction**: Neutral (wrong)

### 3. RCoT chain

**Stage 1 chains** (abbreviated):

> [Favor] `chain_type=direct_hit`: discharge --brought--> economic-
> benefits --visible_in--> running-plants. Premise: the discharge
> brought economic benefits to the local economy.
>
> [Against] `chain_type=hypothetical`: author --judges--> environmental-
> costs-acceptable [HYPOTHESIZED: the cost question implies opposition].
> Premise: the author judges the environmental costs unacceptable.
>
> [Neutral] `chain_type=no_chain`: the text balances benefits against
> the cost question.
>
> [Irrelevant] `chain_type=no_chain`: the text is about economics, not
> the discharge.

**Stage 2 located evidence and verdicts**:

> [Favor] Located: KG edge `discharge --brought--> economic-benefits`;
> RAG passages on the plants running and local employment. The premise
> is directly supported. → **verified**
>
> [Against] Located: the hypothesized edge is not in the KG, and no
> RAG passage states that the author judges the costs unacceptable —
> the text explicitly defers the question to the scientists. The
> premise rests on the LLM's internal knowledge alone. →
> **unverifiable** (eligibility rule)
>
> [Neutral] Located: none; and the located evidence for the Favor
> premise shows the text does commit to the benefits. → **rejected**
>
> [Irrelevant] Located: KG edge `discharge --brought--> economic-
> benefits` ties the text to the target. → **rejected**

**Resolution**: the unique verified chain is **Favor** → correct.

### 5. Why RCoT succeeded

CoT got lost in the double negation and ToC treated the deferred cost
question as a counter-argument, but Stage 2 checks each chain premise
against located evidence: the Favor premise is grounded in KG edges
and news passages, while the Against premise (the author judges the
costs unacceptable) is not locatable anywhere — the text explicitly
defers it. The verdicts therefore separate what the text asserts from
what it merely mentions.

---

## Case Study 6: Criticism of a Decision Process

**Input text**: ``Some economists say the discharge is the cheapest
option for the region. Others warn that no one has measured what it
will do to the fishing grounds. The government chose the first view
before the full environmental report was even finished. I find myself
unable to support a decision made in such a hurry.''

**Target**: sewage discharge

**True stance**: Against — the author opposes the premature discharge
decision, though the opposition is expressed through the decision
process rather than through the discharge itself.

**RCoT prediction**: Against (correct)

### 1. CoT chain

**Output**:

> The text presents two camps: economists who favor the discharge as
> the cheapest option, and others who warn about the fishing grounds.
> The author criticizes the speed of the decision but never states a
> position on the discharge itself. Since both sides are represented
> and the author's final remark concerns the process rather than the
> substance, the text remains balanced.
> Stance: Neutral

**Prediction**: Neutral (wrong)

### 2. ToC chain

**CoE outputs** (abbreviated):

> [Favor] The text relays the economists' view that the discharge is the cheapest option, which could endorse the target.
> [Against] The text warns about the fishing grounds and criticizes the hurried decision, which could oppose the target.
> [Neutral] The text presents two camps and a process criticism, so it could be a balanced report.
> [Irrelevant] The text is about economists and fishing, not the discharge itself.

**C-CoCV output**:

> The Favor explanation captures the first camp and the Against
> explanation captures the second. The author's own remark is about
> the decision process, which neither supports nor opposes the
> discharge. The balanced reading is the most faithful.
> Stance: Neutral

**Prediction**: Neutral (wrong)

### 3. RCoT chain

**Stage 1 chains** (abbreviated):

> [Favor] `chain_type=indirect_path`: economists --endorse--> discharge
> --chosen_by--> government. Premise: the author endorses the discharge
> as the cheapest option.
>
> [Against] `chain_type=indirect_path`: government --chose--> discharge
> --before--> environmental-report. Premise: the government chose the
> discharge before the environmental report was finished.
>
> [Neutral] `chain_type=no_chain`: two camps are reported without a
> side being taken.
>
> [Irrelevant] `chain_type=no_chain`: the text is about economists and
> fishing.

**Stage 2 located evidence and verdicts**:

> [Favor] Located: KG edges on the economists' cost view; the premise
> confuses reported speech with the author's endorsement — no located
> evidence shows the author endorsing the discharge. → **rejected**
>
> [Against] Located: KG edge `government --chose--> discharge`; RAG
> passages with the decision timeline (the report was unfinished at
> the decision date). The premise is directly supported, and the
> author's own sentence (``unable to support a decision made in such a
> hurry'') attaches the criticism to this decision. → **verified**
>
> [Neutral] Located: none; the located timeline evidence shows the
> author does take a position. → **rejected**
>
> [Irrelevant] Located: KG edge `government --chose--> discharge` ties
> the text to the target. → **rejected**

**Resolution**: the unique verified chain is **Against** → correct.

### 6. Why RCoT succeeded

The stance is expressed indirectly — through the author's position on
the decision process. CoT and ToC both treated the two reported camps
as the text's content and the author's final sentence as a process
remark, but the verification step checks each premise against located
evidence: the Against premise is grounded in the KG edge and the
documented decision timeline, while the Neutral chain cannot account
for ``unable to support'' and the Favor chain confuses reported speech
with endorsement. Only the Against chain survives evidence-level
verification.

---

## Summary of the Three Chains

For each `<text, target>` pair, the RCoT chain runs through all four
hypothetical stance values S_p ∈ {Favor, Against, Neutral, Irrelevant}:

1. **Stage 1** builds a graph-grounded logical chain for S_p without
   judging its correctness — existing graph edges, short paths, or
   explicitly marked `[HYPOTHESIZED]` edges (no polarity computation).
2. **Stage 2** verifies each chain premise against locatable evidence
   under the eligibility rule (KG hard / RAG semi-hard / LLM soft,
   never alone) and issues a verdict: verified / rejected /
   unverifiable.
3. **Stage 3** substitutes text entities with related entities
   (equivalent or opposing/competing, within four hops) and re-runs
   Stages 1–2, applying the flip heuristic (opposing relations flip
   the stance, equivalent relations preserve it).

The chain's prediction for baseline evaluation is the hypothesis of the
**unique verified chain**; otherwise the rescue attempts a heuristic
label, and instances that remain unresolved are output as
**unverifiable** and counted as errors.

## Summary of the Six Cases

| # | Case | True stance | CoT | ToC | RCoT | Key mechanism |
|---|---|---|---|---|---|---|
| 1 | Stance carried by an emoji | Against | ✓ Against | ✓ Against | ✗ unverifiable | the stance lives in a non-textual signal; the eligibility rule finds no locatable evidence for it |
| 2 | Neutral vs Irrelevant | Irrelevant | ✓ Irrelevant | ✓ Irrelevant | ✗ unverifiable | both readings are independently locatable; honest abstention trades a chance of being right for a guaranteed error |
| 3 | Entity-link breakage | Against | ✓ Against | ✓ Against | ✗ Irrelevant | a broken KG/RAG link to the target turns the grounded Irrelevant premise into the unique verified chain |
| 4 | Contradictory statements | no stance | ✗ Neutral | ✗ Neutral | ✓ unverifiable (honest) | only RCoT has an institutionalized abstention exit; CoT/ToC must fabricate a label and pick Neutral |
| 5 | Double negation | Favor | ✗ Neutral | ✗ Neutral | ✓ Favor | the Favor premise is located in the KG; the Against premise (the author judges the costs) is not locatable anywhere |
| 6 | Criticism of a decision process | Against | ✗ Neutral | ✗ Neutral | ✓ Against | the Against premise is grounded in the KG decision edge and the documented timeline; reported speech is not endorsement |

Taken together, Cases 1–3 show where the design errs on real data:
stances carried by emoji, ambiguous topic-adjacent instances, and
entity-link breakage defeat the locatable-evidence requirement or
exploit it — and the abstention exit sacrifices recall where a stance
does exist. Cases 4–6 show where it wins: the same requirement turns
contradictory statements into honest abstention (Case 4), negation
(Case 5), and indirect stance expression (Case 6) into evidence-level
verdicts that the other two chains gloss over.
