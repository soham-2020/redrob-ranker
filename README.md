# ⚡ Redrob — Intelligent Candidate Discovery & Ranking

> **India Runs Data & AI Challenge** — Hackathon submission by [@sohamvashistha](https://github.com/sohamvashistha)

[![HuggingFace Space](https://img.shields.io/badge/🤗%20Demo-HuggingFace%20Space-orange)](https://huggingface.co/spaces/sohamvashistha/redrob-ranker)
[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🎯 Challenge

Given ~100,000 candidate profiles, rank the **top 100 most relevant candidates** for:

> **Senior AI Engineer (Founding Team)** — Redrob AI, Pune/Noida, India

The key challenge: the dataset is intentionally noisy with keyword stuffers — candidates whose skill lists contain AI keywords but whose career history shows no actual ML experience. The ranker must detect and penalise these.

---

## 🏗️ Architecture

```
candidates.jsonl (100K candidates)
        │
        ▼
┌──────────────────┐
│   BRONZE LAYER   │  Raw JSONL as-is
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   SILVER LAYER   │  silver_transform()
│                  │  • Parse & normalize
│                  │  • Extract career_text
│                  │  • Detect consulting-only careers
│                  │  • Calculate days_inactive
│                  │  • Location classification
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│    GOLD LAYER    │  compute_final_score()
│                  │  • AI Skills Score (35%)
│                  │  • Career Quality Score (35%)
│                  │  • Behavioral Score (20%)
│                  │  • Location Score (10%)
│                  │  • Hard disqualifier penalties
└────────┬─────────┘
         │
         ▼
   submission.csv
   (top 100 ranked)
```

---

## 📊 Scoring Methodology

### 1. AI/ML Skills — 35%

Matches candidate skills against a JD-derived skill list, but **validates against career history** using a trust multiplier:

| Condition | Trust |
|-----------|-------|
| Skill mentioned in career history + endorsements | 1.0 |
| Skill has endorsements but not in career text | 0.6–0.8 |
| Skill listed with 0 endorsements, not in career | 0.2 |

**Key skills weighted:** FAISS, Milvus, Qdrant, Pinecone, Weaviate, Elasticsearch, sentence-transformers, NDCG, MRR, LTR, NLP, BERT, LoRA, QLoRA, RAG, XGBoost

### 2. Career Quality — 35%

| Signal | Weight |
|--------|--------|
| Years of experience (ideal: 6–8) | 25% |
| Product company experience (not pure consulting) | 20% |
| Production ML evidence in job descriptions | 30% |
| Job stability (avg tenure ≥ 24 months) | 15% |
| Education tier (tier_1 > tier_4) | 10% |

**Hard disqualifiers (per JD):**
- Full career at TCS/Wipro/Infosys/Cognizant/Accenture/Capgemini → `0.4x` multiplier
- Non-tech title (Marketing Manager, HR, etc.) with zero ML evidence → `0.25x` multiplier

### 3. Platform Availability — 20%

| Signal | Weight |
|--------|--------|
| `open_to_work_flag` | 25% |
| `last_active_date` recency | 20% |
| `recruiter_response_rate` | 15% |
| `notice_period_days` (≤30 preferred) | 15% |
| `interview_completion_rate` | 10% |
| `github_activity_score` | 10% |
| Verified email + phone + LinkedIn | 5% |

### 4. Location — 10%

Pune / Noida / Delhi NCR / Mumbai / Hyderabad / Bengaluru = full score. Outside India = 0.1.

---

## 🚀 How to Run

### Prerequisites
```bash
pip install pandas tqdm
```

### Run the Ranker
```bash
python rank.py
```

Reads `data/candidates.jsonl` → outputs `submission.csv`

**Runtime:** ~35 seconds for 100,000 candidates on CPU. Zero network calls.

### Validate Submission
```bash
python validate_submission.py submission.csv
```

### Run the Demo UI
```bash
pip install streamlit
streamlit run app.py
```

---

## 📁 File Structure

```
redrob-ranker/
├── rank.py                    # Main ranking pipeline (Bronze → Silver → Gold)
├── app.py                     # Streamlit frontend (cyberpunk terminal UI)
├── requirements.txt           # Dependencies
├── submission.csv             # Output: top 100 ranked candidates
├── submission_metadata.yaml   # Hackathon submission metadata
└── data/
    ├── candidates.jsonl        # 100K candidate profiles (487MB)
    ├── sample_candidates.json  # Sample for testing
    ├── job_description.docx    # Target JD
    └── validate_submission.py  # Official validator
```

---

## 🖥️ Live Demo

👉 **[https://huggingface.co/spaces/sohamvashistha/redrob-ranker](https://huggingface.co/spaces/sohamvashistha/redrob-ranker)**

Upload `sample_candidates.json` to see the ranker in action with the cyberpunk HUD interface.

---

## 🔍 Key Design Decisions

1. **No LLM APIs** — Fully offline, runs on CPU, no network calls during ranking (per spec)
2. **Trust multiplier** — Prevents keyword stuffers from gaming the skill score
3. **Career text as ground truth** — Job descriptions are the most reliable signal, not self-reported skills
4. **Explicit disqualifiers** — Mirrors the JD's own stated disqualifiers (consulting-only, ghost candidates)
5. **Behavioral signals** — A perfect-on-paper candidate who is inactive is deprioritised

---

## 📝 License

MIT License — see [LICENSE](LICENSE)
