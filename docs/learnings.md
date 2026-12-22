# What we learned

A running record: what works, what does not, which numbers were wrong and why. Add a dated section per round and correct old
entries in place. This repo is public: model and method facts go here; win rates, sales counts, amounts and anything about
a single store's business go to `reports/private/` (git-ignored).

## Round 2, 2026-12-21

### Result

AUC, always on the same test rows. 0.5 is random order, 1.0 is perfect.

| Setup | Monthly retrain, Jan-Aug 2026 | Holdout, from 2026-04-01 | Live deals, 2026-11-28 .. 12-21 |
|---|---|---|---|
| Production recipe (16 features) | 0.729 | 0.756 | 0.799 (the deployed v2) |
| + repaired labels | 0.743 | 0.773 | |
| + all features | 0.763 | 0.787 | |
| + average of three models | 0.782 | 0.793 | 0.841 |
| + decision answers, OpenAI | 0.791 | 0.801 | 0.850 |
| + decision answers, Gemini | 0.798 | 0.805 | 0.849 |
| + both | 0.797 | 0.806 | 0.849 |
| One LightGBM + OpenAI / Gemini | 0.780 / 0.791 | 0.794 / 0.794 | 0.855 / 0.850 |

Live gain over the deployed model: +0.051, 90% range +0.026 .. +0.070. Wins found in the top 20% of the list: 65% -> 75%;
in the top 10%: 45% -> 50%.

How to read it:

- Never compare numbers from different test sets. The holdout figure of the first round (0.77) and today's live figure (0.85)
  are different tests; on today's holdout the same recipe scores 0.756.
- The live test covers 23 days of outcomes. The size of the gain is uncertain, its direction is not. Repeat it in spring 2027.
- Deals under 7 days old are still hard: 0.63 -> 0.67 live. Part of the overall figure is telling old stale deals from new ones.
- The live set was not used to build the models, but it has now been looked at for six variants. Differences between the new
  variants on it (0.849 .. 0.855) are noise. The next choice needs new live deals.

### What helped

1. **Repairing labels.** Some deals marked lost, or left open, have an invoice, an install booking or a sale row. They are wins.
   Cancelled sales do not count.
2. **More features** (`src/feats2.py`), useful together; no single group has a large effect. A past invoice (returning buyer) is
   the strongest single fact, but few deals have one.
3. **Averaging different models**: LightGBM, ExtraTrees, CatBoost, mean of log-odds. Soft labels for still-open deals (`_em`) help
   a little.
4. **Decision models reading the history** (`src/decide.py`). First time text added anything; TF-IDF, embeddings, sentiment and
   a fine-tuned MiniLM did not. The gain sits where there is text (+0.013 OpenAI, +0.018 Gemini) and is about zero without
   it. Shuffled answers give nothing (0.783 against 0.785 without answers, 0.794 with real ones). On live deals the extra gain is
   about +0.01 and its range touches zero.

### Decision models: OpenAI `gpt-6-luna` and Gemini Decision 2

- Same 10,965 histories, 17 questions. Gemini is ahead by +0.007 on monthly retrains (+0.004 .. +0.010), level on the holdout and
  on live deals. Using both adds nothing.
- With no training, "will buy" gives AUC 0.666 (OpenAI) and 0.679 (Gemini). Both overstate the chance, by 1.6 and 1.8 times: use
  the answers as features, never show them as probabilities.
- `will_buy` and `readiness` alone carry almost all of the gain (tested with OpenAI on the holdout).
- About $3.30 (OpenAI) and $1.40 (Gemini) for the full run at $0.10 per 1M input tokens; 5 and 37 minutes. In the Gemini run 143
  requests failed after six tries and passed on a second run. The cause was not logged; a later burst of 300 short requests ran
  at 48 a second without errors.
- Access: `gpt-6-luna` was not available on our Bedrock account, so it is called directly. Gemini through the AI Studio API needs
  prepaid credits; on Vertex AI (`locations/global/decisions`) it bills the project. There a `score` question takes `criteria`
  as a list of strings.
- Names, phones, e-mails, addresses and links are removed before sending (`scrub` in `src/decide.py`). Do not use a free tier.

### Traps: numbers that looked good and were wrong

- **Invoices before the deal.** They lifted the holdout by about 0.03. Cause: one store typed past sales into the CRM in its first
  weeks, so the invoice preceded the "deal". Deals with an invoice 1-90 days before creation are left out; only invoices older
  than 90 days count as history.
- **`customers.qbo_id`** is set at the sale. Match invoices by e-mail or name, and drop addresses shared by many customers.
- **Task deadlines** (`act_overdue`): reps move them later, so the stored value knows the future.
- **Customer names** are edited around the sale.
- **Labels as of today in a past retrain.** `asof_train` in `src/lab.py` gives each monthly retrain only what was known then.
- Check every jump: find the deals behind it, then ask when each value was written. `field_changes` answers that for many fields.

### What did not help

TabICL (monthly 0.736), logistic regression (0.733), a denser snapshot grid, salesperson features (removing them costs nothing, and it
avoids trouble when deals are reassigned in bulk), smaller or hand-picked feature sets (a plateau, all within 0.01).

### Why accuracy differs between stores

Mostly missing records, not the model. Averaged within stores, AUC is 0.81 for deals with two or more kinds of logged activity
and 0.72 for the rest, though not in every store. Two stores log almost no quotes, calls or texts. Logging more is likely worth
more than another model.

### Production issue found: stage names

The Lambda maps a stage by its list name (`rules.stage_map` in the model file, written by `src/export.py`); an unknown name becomes
"other". In December 2026 lists were renamed at companies 12 and 13 ("Short Term Leads" -> "Short Term Quote", "Long Terms Lead"
-> "Long Terms Quote", same ids) and new ones appeared, some at company 4. `stage_max_ord` is then wrong for those deals. It does
not explain the live gain: without the affected deals it is 0.805 -> 0.859. **Not fixed yet**: `STAGE_MAP` in `src/build.py` knows
the new names, `src/export.py` and the deployed model do not. Better: map by list id.

### Open

- Ship? Suggested: one LightGBM with OpenAI answers. The Lambda already runs LightGBM trees and the backend already uses OpenAI.
  It needs the new features, the decision call and the stage fix. By the numbers Gemini is an equal choice.
- At company 1, won deals have a linked quote far more often than lost ones. Not checked whether quotes get linked because of the
  sale, which would be a leak.
- `deals.description` stays excluded: we could not confirm that its changes are tracked.
- Rep actions still have no proven effect.

## Round 1, 2026-11-27 .. 12-04

- 16 features are as good as 116 (holdout 0.77 for both). See the README for features and leakage rules.
- One more week of data changed nothing. More deals help slowly: 0.736 with a quarter of the training deals, 0.769 with all.
- The first AUC for the GMQ stores (0.88) was inflated by CRM-sync artifacts; the honest figure was about 0.81.
- City, zip and its demographics, area code, name and e-mail address are noise.
