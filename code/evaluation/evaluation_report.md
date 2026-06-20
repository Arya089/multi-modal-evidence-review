# Evaluation Report — Multi-Modal Evidence Review

## System Overview

The pipeline uses Claude claude-sonnet-4-6 (vision) to analyze damage claim images alongside claim conversation text and user history, producing structured JSON verdicts per claim.

---

## Approximate Model Calls

| Dataset       | Rows | API Calls | Notes                          |
|---------------|------|-----------|--------------------------------|
| Sample claims | 20   | 20        | One call per claim row         |
| Test claims   | 44   | 44        | One call per claim row         |
| **Total**     | **64** | **64**  | No batching; sequential calls  |

Each call sends all images for that claim in a single multimodal message (1–3 images per call).

---

## Approximate Token Usage

### Per-call estimate (average):
| Component             | Tokens (est.)  |
|-----------------------|----------------|
| System prompt         | ~600           |
| Images (1–3 × ~1200) | ~1,200–3,600   |
| User message text     | ~400           |
| Output (JSON)         | ~250           |
| **Total per call**    | **~2,450–4,850** |

### Full test set (44 calls):
| Direction | Tokens (est.) |
|-----------|---------------|
| Input     | ~140,000      |
| Output    | ~11,000       |
| **Total** | **~151,000**  |

---

## Images Processed

| Dataset  | Image Files |
|----------|-------------|
| Sample   | 33          |
| Test     | 82          |
| **Total** | **115**    |

---

## Approximate Cost (Test Set)

Using **claude-sonnet-4-6** pricing (as of June 2026):

| Component     | Tokens  | Rate (per 1M) | Cost     |
|---------------|---------|----------------|----------|
| Input tokens  | 140,000 | $3.00          | $0.42    |
| Output tokens | 11,000  | $15.00         | $0.165   |
| **Total**     |         |                | **~$0.59** |

> Pricing assumption: claude-sonnet-4-6 at $3/MTok input, $15/MTok output (standard API pricing).

---

## Approximate Latency / Runtime

| Stage                 | Time (est.)      |
|-----------------------|------------------|
| Per API call          | 8–15 seconds     |
| 44 test claims        | ~6–11 minutes    |
| 20 sample claims      | ~3–5 minutes     |
| Total pipeline (both) | ~10–16 minutes   |

Inter-call delay: 1 second added between calls to reduce burst rate pressure.

---

## TPM / RPM Considerations

- **claude-sonnet-4-6** default limits: 2,000 RPM, 200,000 TPM (Tier 1)
- This pipeline: ~4 RPM, ~10,000 TPM peak → well within limits
- **Retry strategy**: exponential backoff on 429/529 errors (up to 3 retries, 5s → 10s → 15s delays)
- **No caching needed** at this scale; all claims are unique
- **No batching used**: sequential processing is sufficient and simpler to debug

---

## Design Decisions

1. **One API call per claim** — images + conversation + history sent together for full context
2. **System prompt encodes all allowed values** — prevents hallucinated outputs
3. **User history merged post-parse** — history flags always appended from CSV, not inferred
4. **text_instruction_present flagging** — prompt explicitly instructs model to flag and ignore embedded instructions in images or conversation
5. **Fallback handling** — JSON parse failures produce safe `not_enough_information` defaults with `manual_review_required` flag
6. **Evaluation uses Jaccard similarity for risk_flags** — since flag order and partial overlap matter

---

## Evaluation Summary (Sample Claims)

Run `python code/evaluation/evaluate.py` after `python code/main.py sample` to see:
- Per-field accuracy across 20 labeled sample rows
- Per-row claim status comparison table
- Overall weighted score
