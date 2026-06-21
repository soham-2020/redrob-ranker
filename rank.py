#!/usr/bin/env python3
"""
Redrob Hackathon — Intelligent Candidate Discovery & Ranking
Job: Senior AI Engineer (Founding Team)
"""

import json, csv, math
from datetime import date
from pathlib import Path
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
# JD ANALYSIS — Key signals extracted from job_description.docx
# ─────────────────────────────────────────────────────────────

# Core AI/ML skills the JD explicitly wants — with importance weights
CORE_AI_SKILLS = {
    # MUST HAVE: Embeddings & Vector Search
    'sentence-transformers': 10, 'sentence transformers': 10,
    'faiss': 10, 'milvus': 10, 'pinecone': 10, 'qdrant': 10,
    'weaviate': 10, 'opensearch': 9, 'elasticsearch': 9,
    'vector search': 10, 'dense retrieval': 10, 'hybrid search': 10,
    'bge': 9, 'e5': 9, 'embeddings': 8, 'semantic search': 9,
    'information retrieval': 10, 'retrieval': 8, 'bm25': 8,

    # MUST HAVE: Ranking & Evaluation
    'ndcg': 10, 'mrr': 9, 'map': 8, 'learning to rank': 10,
    'learning-to-rank': 10, 'ltr': 9,
    'ranking systems': 9, 'recommendation systems': 8,
    'a/b testing': 8, 'ab testing': 8,

    # NICE TO HAVE: LLMs & Fine-tuning
    'lora': 8, 'qlora': 8, 'peft': 8, 'fine-tuning llms': 8,
    'fine tuning': 7, 'rag': 7, 'llm': 6, 'llms': 6,

    # NLP / IR
    'nlp': 9, 'natural language processing': 9,
    'bert': 8, 'transformers': 8, 'huggingface': 7, 'hugging face': 7,

    # LTR Models
    'xgboost': 7, 'lightgbm': 6,

    # Python (must have)
    'python': 6,
}

# Consulting-only career = penalty (JD explicitly disqualifies pure services background)
CONSULTING_FIRMS = {
    'tcs', 'tata consultancy', 'infosys', 'wipro', 'accenture',
    'cognizant', 'capgemini', 'hcl', 'tech mahindra', 'mphasis',
    'hexaware', 'mindtree', 'ltimindtree', 'l&t infotech'
}

# Skills that indicate wrong domain (CV, speech, robotics, pure frontend)
NON_RELEVANT_SKILLS = {
    'computer vision', 'image classification', 'object detection',
    'yolo', 'opencv', 'image segmentation',
    'speech recognition', 'tts', 'asr',
    'robotics', 'ros',
    'photoshop', 'figma', 'illustrator', 'graphic design',
    'solidworks', 'creo', 'ansys', 'cad',
    'react', 'angular', 'vue', 'css', 'html', 'javascript', 'typescript',
    'accounting', 'sap', 'erp', 'tally',
}

# Preferred India locations from JD
INDIA_PREFERRED = {
    'pune', 'noida', 'hyderabad', 'mumbai', 'delhi', 'gurgaon',
    'gurugram', 'bengaluru', 'bangalore', 'ncr', 'india'
}

# Non-tech titles — penalize heavily if no ML in career history
NON_TECH_TITLES = {
    'marketing manager', 'hr manager', 'sales executive', 'accountant',
    'civil engineer', 'mechanical engineer', 'graphic designer',
    'content writer', 'customer support', 'operations manager',
    'business analyst', 'project manager'
}

TODAY = date(2026, 6, 21)


# ─────────────────────────────────────────────────────────────
# SILVER LAYER — Parse & Normalize
# ─────────────────────────────────────────────────────────────

def silver_transform(raw: dict) -> dict:
    profile  = raw.get('profile', {})
    career   = raw.get('career_history', [])
    skills   = raw.get('skills', [])
    signals  = raw.get('redrob_signals', {})
    education = raw.get('education', [])

    # Full text (for broad matching)
    all_text = ' '.join([
        profile.get('headline', ''),
        profile.get('summary', ''),
        profile.get('current_title', ''),
        ' '.join(s.get('name', '') for s in skills),
        ' '.join(j.get('title', '') + ' ' + j.get('description', '') for j in career),
        ' '.join(c.get('name', '') for c in raw.get('certifications', [])),
    ]).lower()

    # Career text only — ground truth for skill validation
    career_text = ' '.join(
        j.get('title', '') + ' ' + j.get('description', '')
        for j in career
    ).lower()

    # Is the ENTIRE career at consulting firms only?
    companies = {j.get('company', '').lower() for j in career}
    is_full_consulting = len(companies) > 0 and all(
        any(cf in c for cf in CONSULTING_FIRMS) for c in companies
    )

    # Days since last active
    days_inactive = 9999
    last_active_str = signals.get('last_active_date', '')
    if last_active_str:
        try:
            days_inactive = (TODAY - date.fromisoformat(last_active_str)).days
        except:
            pass

    # Location check
    location = (profile.get('location', '') + ' ' + profile.get('country', '')).lower()
    is_india_preferred = any(loc in location for loc in INDIA_PREFERRED)

    return {
        'candidate_id'      : raw.get('candidate_id', ''),
        'profile'           : profile,
        'career'            : career,
        'skills'            : skills,
        'education'         : education,
        'signals'           : signals,
        'all_text'          : all_text,
        'career_text'       : career_text,
        'is_full_consulting': is_full_consulting,
        'has_product_exp'   : not is_full_consulting,
        'days_inactive'     : days_inactive,
        'notice_days'       : signals.get('notice_period_days', 90),
        'is_india_preferred': is_india_preferred,
        'willing_to_relocate': signals.get('willing_to_relocate', False),
        'years_exp'         : profile.get('years_of_experience', 0),
        'current_title'     : profile.get('current_title', '').lower(),
    }


# ─────────────────────────────────────────────────────────────
# GOLD LAYER — Score Each Component
# ─────────────────────────────────────────────────────────────

def score_ai_skills(c: dict):
    """
    Score AI/ML skills — VALIDATED against career history.
    Keyword stuffers get penalized. (JD explicitly warned about this trap.)
    Returns (score 0-1, count of valid core skills, list of matched skill names)
    """
    skills_list  = c['skills']
    career_text  = c['career_text']
    total_weight = 0.0
    matched      = []
    non_rel_count = 0

    for skill in skills_list:
        name        = skill.get('name', '').lower()
        proficiency = skill.get('proficiency', 'beginner')
        endorsements = skill.get('endorsements', 0)
        duration_months = skill.get('duration_months', 0)

        # Count non-relevant domain skills
        if any(nr in name for nr in NON_RELEVANT_SKILLS):
            non_rel_count += 1
            continue

        # Find weight for this skill
        weight = 0
        for key, w in CORE_AI_SKILLS.items():
            if key in name or name in key:
                weight = w
                break
        if weight == 0:
            continue

        # ── TRUST MULTIPLIER ──
        # Skill in career history = real evidence. Skill only in skills list = suspect.
        first_word = name.split()[0]
        in_career  = first_word in career_text

        if endorsements == 0 and not in_career:
            trust = 0.2   # Almost certainly stuffed
        elif endorsements < 3 and not in_career:
            trust = 0.4
        elif duration_months < 6:
            trust = 0.6
        else:
            trust = 1.0

        prof_mult = {'beginner': 0.4, 'intermediate': 0.7,
                     'advanced': 0.9, 'expert': 1.0}.get(proficiency, 0.5)

        weighted = weight * trust * prof_mult
        if weighted > 1.0:
            matched.append(skill.get('name', ''))
            total_weight += weighted

    # Normalize against top-8 possible skills
    max_possible = sum(sorted(CORE_AI_SKILLS.values(), reverse=True)[:8])
    score = min(total_weight / max_possible, 1.0)

    # Penalty if majority of skills are in wrong domain (CV, speech, frontend)
    total = len(skills_list)
    if total > 0 and non_rel_count / total > 0.5:
        score *= 0.4

    return score, len(matched), matched


def score_career(c: dict) -> float:
    career       = c['career']
    career_text  = c['career_text']
    years_exp    = c['years_exp']
    current_title = c['current_title']

    score = 0.0

    # 1. Years of experience (JD ideal: 6-8 yrs)
    if 6 <= years_exp <= 8:
        exp_score = 1.0
    elif 5 <= years_exp < 6 or 8 < years_exp <= 9:
        exp_score = 0.85
    elif 4 <= years_exp < 5 or 9 < years_exp <= 12:
        exp_score = 0.65
    elif years_exp > 12:
        exp_score = 0.45
    else:
        exp_score = max(0, years_exp / 5) * 0.4
    score += exp_score * 0.25

    # 2. Product company experience
    if c['has_product_exp']:
        score += 0.20

    # 3. Production ML evidence in actual job descriptions
    ml_keywords = [
        'ranking', 'retrieval', 'recommendation', 'embeddings', 'vector',
        'search', 'nlp', 'machine learning', 'deep learning', 'model',
        'inference', 'pipeline', 'production', 'deployed', 'bert',
        'transformer', 'fine-tun', 'a/b', 'evaluation', 'recall', 'precision'
    ]
    ml_hits = sum(1 for kw in ml_keywords if kw in career_text)
    ml_score = min(ml_hits / 5, 1.0)
    score += ml_score * 0.30

    # 4. Non-tech title with no ML evidence = heavy penalty (the main trap!)
    is_non_tech = any(nt in current_title for nt in NON_TECH_TITLES)
    if is_non_tech and ml_hits < 2:
        score *= 0.25   # Marketing Manager with AI skills but no ML history = trash

    # 5. Job stability (JD wants someone who stays 3+ years)
    if len(career) > 1:
        durations = [j.get('duration_months', 0) for j in career[:-1]]
        avg_tenure = sum(durations) / len(durations) if durations else 0
        if avg_tenure >= 24:
            score += 0.15
        elif avg_tenure >= 18:
            score += 0.08

    # 6. Education tier bonus
    best_tier = 4
    for edu in c['education']:
        t = edu.get('tier', 'tier_4')
        try:
            n = int(t.replace('tier_', ''))
            best_tier = min(best_tier, n)
        except:
            pass
    score += {1: 0.10, 2: 0.07, 3: 0.03, 4: 0.0}.get(best_tier, 0.0)

    return min(score, 1.0)


def score_location(c: dict) -> float:
    if c['is_india_preferred']:
        return 1.0
    elif 'india' in c['profile'].get('country', '').lower():
        return 0.7
    elif c['willing_to_relocate']:
        return 0.4
    return 0.1


def score_behavioral(c: dict) -> float:
    s     = c['signals']
    score = 0.0

    # Open to work — biggest availability signal
    if s.get('open_to_work_flag', False):
        score += 0.25

    # Recency of activity (ghost candidates don't get hired)
    days = c['days_inactive']
    if days <= 7:      score += 0.20
    elif days <= 30:   score += 0.15
    elif days <= 90:   score += 0.08
    elif days <= 180:  score += 0.02

    # Recruiter response rate
    score += s.get('recruiter_response_rate', 0) * 0.15

    # Notice period (JD wants < 30 days)
    notice = c['notice_days']
    if notice <= 15:   score += 0.15
    elif notice <= 30: score += 0.12
    elif notice <= 60: score += 0.06

    # Interview completion rate
    score += s.get('interview_completion_rate', 0) * 0.10

    # Trust signals
    trust = sum([
        s.get('verified_email', False),
        s.get('verified_phone', False),
        s.get('linkedin_connected', False),
    ])
    score += (trust / 3) * 0.05

    # GitHub activity = external validation (JD specifically wants this)
    gh = s.get('github_activity_score', -1)
    if gh > 0:
        score += (gh / 100) * 0.10

    return min(score, 1.0)


def compute_final_score(c: dict):
    skill_score, skill_count, matched_skills = score_ai_skills(c)
    career_score    = score_career(c)
    location_score  = score_location(c)
    behavioral_score = score_behavioral(c)

    # Weighted combination
    final = (
        skill_score      * 0.35 +
        career_score     * 0.35 +
        location_score   * 0.10 +
        behavioral_score * 0.20
    )

    # Hard penalties
    if c['is_full_consulting']:
        final *= 0.4   # Full consulting career = disqualifier per JD

    if c['days_inactive'] > 180 and not c['signals'].get('open_to_work_flag'):
        final *= 0.5   # Ghost candidate

    # Build reasoning string
    rr        = c['signals'].get('recruiter_response_rate', 0)
    top_skills = ', '.join(matched_skills[:3]) if matched_skills else 'None'
    reasoning  = (
        f"{c['profile'].get('current_title','?')} | "
        f"{c['years_exp']:.1f} yrs exp | "
        f"{skill_count} AI skills ({top_skills}) | "
        f"response rate {rr:.2f} | "
        f"inactive {c['days_inactive']}d | "
        f"notice {c['notice_days']}d"
    )

    return round(final, 4), reasoning


# ─────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────

def main():
    data_path   = Path('data/candidates.jsonl')
    output_path = Path('submission.csv')

    print("🚀 Starting Redrob Candidate Ranker...")
    print(f"   Reading from: {data_path}")

    results = []

    with open(data_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Scoring candidates"):
            line = line.strip()
            if not line:
                continue
            try:
                raw       = json.loads(line)
                candidate = silver_transform(raw)
                score, reasoning = compute_final_score(candidate)
                results.append({
                    'candidate_id': candidate['candidate_id'],
                    'score'       : score,
                    'reasoning'   : reasoning,
                })
            except json.JSONDecodeError:
                continue

    print(f"\n✅ Scored {len(results)} candidates. Picking top 100...")

    # Sort: highest score first, tie-break by candidate_id ascending
    results.sort(key=lambda x: (-x['score'], x['candidate_id']))
    top100 = results[:100]

    # Write submission.csv
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['candidate_id', 'rank', 'score', 'reasoning'])
        for rank, r in enumerate(top100, 1):
            writer.writerow([r['candidate_id'], rank, r['score'], r['reasoning']])

    print(f"📄 submission.csv written!")
    print("\n🏆 Top 10 Candidates:")
    for i, r in enumerate(top100[:10], 1):
        print(f"  {i:2}. {r['candidate_id']} | score={r['score']} | {r['reasoning'][:80]}...")


if __name__ == '__main__':
    main()