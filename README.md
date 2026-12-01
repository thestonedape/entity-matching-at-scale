# Entity Matching at Scale: Retrieval and Reranking

A retrieval and ranking pipeline that links millions of noisy business records to the reference entity they belong to. Built as a team entry for the **Amazon ML Challenge 2026** (Business Entity Resolution), where it reached a **macro F0.5 of 0.983** on the public leaderboard.

> This repository is a technical write-up of the solution: architecture, validation design, measured results and lessons. The competition data belongs to the organisers and is not included, and the original source code was not preserved after the contest.

---

## The problem

Each reference record (S1) is a deduplicated business. Two other sources (S2, S3) contain noisy copies of those businesses, plus many records that belong to no S1 at all. For every S1, the system must return the set of S2/S3 records that refer to the same business.

| | Train | Test |
|---|---|---|
| Reference records (S1) | 2,206,821 (US 1,323,633, India 883,188) | 1,732,544 (US 663,106, India 809,986, France 259,452) |
| Source records (S2 + S3) | 10,320,219 | 9,969,589 |
| True matches | 7,638,365 (3.46 per S1, 5.6 % of S1 have none) | hidden |

**Metric:** macro F0.5 per S1, so precision counts twice as much as recall. Each S2/S3 record can belong to at most one S1.

**Why it is hard**

- Only 15 to 26 % of true pairs have identical normalised names.
- Names contain typos, digits in place of letters (`phy5icians`), concatenated web names (`sterlingappliance com`), acronyms, shuffled words, changed legal suffixes and, in India, names written in 9 native scripts.
- Addresses are reordered, abbreviated, partly missing (about 4 %) or carry edited house numbers.
- France appears only in the test set, with no labels.
- The test set is denser than training (about 40 % of source records have no owner, against 26 % in training), so there are more look-alike decoys per entity.

---

## Results

| Version | Change | Public macro F0.5 |
|---|---|---|
| v4 | TF-IDF retrieval + LightGBM pair scorer + owner gate | 0.961 |
| v5 | + France over-matching correction | 0.964 |
| v6 | + fine-tuned BGE reranker on uncertain pairs, fused with LightGBM | 0.974 |
| v6b | + second reranker trained on hard negatives, France routed through India models | 0.975 |
| **Final** | further upstream changes on the last day of the contest | **0.983** |

Validation (cross-fitted halves, v6b): US 0.990, India 0.982.

---

## Architecture

```mermaid
flowchart LR
    A[Raw records] --> B[Normalisation]
    B --> C[Candidate retrieval<br/>3 TF-IDF channels, both directions]
    C --> D[Pair features<br/>108 features]
    D --> E[Stage A<br/>LightGBM, cross-fitted]
    E --> F[BGE reranker lanes<br/>uncertain pairs only]
    E --> G[CatBoost and context lanes]
    F --> H[Fusion stacker<br/>+ owner or NONE selector]
    G --> H
    H --> I[Sibling rescue<br/>recover never-retrieved matches]
    I --> J[Per-country decision<br/>France via India models]
```

| Stage | What it does |
|---|---|
| **Normalisation** | Unicode NFKC, transliteration to Latin script, lowercasing, legal-form and street-type abbreviations, US state codes, house number, suffix (bis/ter) and postcode extraction. |
| **Candidate retrieval** | Three TF-IDF channels (name character 3–4-grams, address character 3–4-grams, word unigrams over name and address), queried in both directions (S1 → source and source → S1), top 5 per channel, per country. About 66 candidates per S1. Candidate-level F0.5 ceiling: US 0.998, India 0.989. |
| **Pair features** | 108 features: string and address similarities, house-number and postcode agreement, legal form, token rarity (IDF, name frequency), acronyms, shared addresses, channel scores and ranks, competitor context (how this pair compares with the S1's and the target's other candidates), and a learned transliteration dictionary for Indian names. |
| **Stage A** | LightGBM per country, cross-fitted over two halves of the training data so every downstream model only sees out-of-sample scores. |
| **Reranker lanes** | `bge-reranker-v2-m3` cross-encoder fine-tuned per half on the uncertain tail only (targets whose best Stage A probability is between 0.05 and 0.98 or whose margin is small), scoring the top 3 competitors. A second lane was trained by a teammate with extra hard negatives. CatBoost and a context model (Stage B) act as further lanes. |
| **Fusion** | A cross-fitted stacker combines Stage A with all lanes; an owner/NONE selector decides, per source record, which S1 owns it or whether none does. Branch outputs are merged after isotonic calibration. |
| **Sibling rescue** | For source records left unassigned, find the most similar records that were assigned, propose their owners, and accept a pair only if a cross-fitted LightGBM rescue model passes on both halves. |
| **France** | No French labels exist, so France is scored by the India-trained models (see below) and over-matching is corrected by a France-only cut. |

---

## Key measured findings

**The reranker is the strongest model on the hard pairs.** On India's uncertain tail, the fine-tuned BGE reranker reached AUC 0.990 and average precision 0.961–0.964, against 0.975 and 0.908–0.910 for LightGBM. Fusing it gained +0.005 (US) and +0.008 (India) on validation and **+0.010 on the public leaderboard**. Restricting it to the uncertain tail kept GPU cost manageable: an error decomposition showed the confident region was worth at most +0.002.

**Hard negatives helped.** The hard-negative reranker beat the base reranker (average precision 0.967–0.970 against 0.961–0.964), and adding it improved all four validation cells.

**Most remaining errors were missed retrievals, not wrong decisions.** Error decomposition on validation showed that rejected true pairs and never-retrieved matches dominated the loss, with precision near 99 % and recall near 94 %. In India, about 47k true pairs were never retrieved, 62 % of them with native-script names.

**Sibling rescue recovered part of that recall.** 94 % of never-retrieved India pairs belonged to an S1 that already had a correct match, and half of them had a sibling with name similarity of 0.9 or more. Proposing owners through assigned siblings reached 40 % of the never-retrieved true pairs, and the rescue model added about 13k pairs per half at 95–96 % precision: **+0.0019 macro F0.5 on India**.

**A learned transliteration dictionary fixed native-script names.** Simple transliteration turns प्राइवेट into "praivet". A dictionary learned from training pairs only (1,335 entries) raised exact name token-set agreement on held-out pairs from 0.4 % to 62.5 %.

**India models transfer better than US models.** With no French labels, the choice of source country was tested by training on one country and scoring the other: US → India lost 0.055 F0.5, India → US lost only 0.017. Routing France through India-trained models changed 2.6 % of French decisions and improved the public score by +0.0004 (about +0.0025 within France).

---

## Validation design

| Setting | Definition | Purpose |
|---|---|---|
| Primary | Train on half A, score half B, and vice versa. Halves are stratified by match count; matched records follow their owner, decoys are split by address group. | Main number for every decision |
| Stress test | 48 % of S1 removed together with their matches, so the remaining records become ownerless decoys, as in the denser test set | Robustness of decision thresholds |
| Leaderboard probes | Submissions that change only the France rows | France settings, where no labels exist |

**Decision rule:** a component enters the final stack only if it adds marginal F0.5 on top of the stronger components already in it, with no country or half dropping by more than 0.001. All downstream layers are retrained on the final base rather than reused from an older one.

Leakage checks: record IDs and file row order carry no signal (rank correlation 0.001), and there are no cross-country links in training.

---

## What did not work (measured)

| Idea | Result |
|---|---|
| Set-aware decoder for the per-S1 decision | −0.0001 to −0.0002 on India; the selector was already calibrated |
| Averaging or intersecting earlier submissions | −0.002 to −0.004; the newer system dominated |
| Features chosen to be stable across countries | Worse transfer in both directions (−0.007 to −0.013) |
| Broad direct retrieval for missed pairs | 5–7× more candidates than the sibling route for the same recall |
| Requiring the same state | Lost 28 % (India) and 15 % (US) of true pairs; geography kept only as a feature |
| Région ↔ département mapping for France | Raised agreement more on hard negatives (+0.051) than on true pairs (+0.007) |
| Zero-shot LLM embeddings, CatBoost alone | Below the fused system |

---

## Lessons

1. **Decompose the error before adding models.** The decomposition showed where the remaining F0.5 was, which ruled out expensive ideas (broad reranking, listwise selection) with low ceilings.
2. **Spend GPU only where models disagree.** Reranking the uncertain tail gave most of the reranker's value at a fraction of the cost.
3. **Validate the way the test differs.** The test set was denser and contained an unseen country, so the stress test and cross-country transfer tests mattered as much as the main validation score.
4. **Leaderboard gaps need a cause.** The gap between validation (0.974) and the leaderboard (0.962) in an early version came from country mix, the unlabelled French data and test density, each measured separately.

---

## Stack

Python, pandas, Polars, scikit-learn (TF-IDF), LightGBM, CatBoost, XGBoost, PyTorch, Hugging Face (`bge-reranker-v2-m3`), AnyAscii, AWS, Kaggle and a PBS cluster for compute.

## Team

Team entry for the Amazon ML Challenge 2026. The hard-negative reranker lane was trained by a teammate; this write-up is by Nishant Kumar Jha ([github.com/thestonedape](https://github.com/thestonedape)).
