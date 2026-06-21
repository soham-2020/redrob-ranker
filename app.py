import sys
sys.path.insert(0, '.')
from rank import silver_transform, compute_final_score

import streamlit as st
import json, csv, io, pandas as pd, time

st.set_page_config(
    page_title="REDROB // CANDIDATE INTELLIGENCE SYSTEM",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

/* ═══════════════════════════════════════════
   BASE RESET
═══════════════════════════════════════════ */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, .stApp {
    background: #060810 !important;
    color: #c9d1d9 !important;
    font-family: 'Inter', sans-serif !important;
}

/* Kill streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem 4rem 2rem !important; max-width: 1400px !important; }
section[data-testid="stSidebar"] { display: none; }

/* ═══════════════════════════════════════════
   SCANLINE OVERLAY
═══════════════════════════════════════════ */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(0, 255, 136, 0.015) 2px,
        rgba(0, 255, 136, 0.015) 4px
    );
    pointer-events: none;
    z-index: 0;
}

/* ═══════════════════════════════════════════
   TOP STATUS BAR
═══════════════════════════════════════════ */
.status-bar {
    background: #0d1117;
    border-bottom: 1px solid #00ff8820;
    padding: 0.4rem 2rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #00ff88;
    display: flex;
    gap: 2rem;
    margin: -1.5rem -2rem 1.5rem -2rem;
    letter-spacing: 0.05em;
}
.status-dot {
    display: inline-block;
    width: 6px; height: 6px;
    background: #00ff88;
    border-radius: 50%;
    animation: pulse-green 1.5s infinite;
    margin-right: 6px;
    vertical-align: middle;
}
@keyframes pulse-green {
    0%, 100% { opacity: 1; box-shadow: 0 0 6px #00ff88; }
    50%       { opacity: 0.4; box-shadow: none; }
}
.status-dim { color: #30363d; }

/* ═══════════════════════════════════════════
   HERO / HEADER
═══════════════════════════════════════════ */
.hero-wrap {
    position: relative;
    border: 1px solid #00ff8830;
    border-radius: 4px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    background: linear-gradient(135deg, #0d1117 60%, #0a2818 100%);
    overflow: hidden;
}
.hero-wrap::before {
    content: '';
    position: absolute;
    top: -50%; right: -10%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(0,255,136,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #00ff88;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
}
.hero-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.1;
    text-shadow: 0 0 30px rgba(0,255,136,0.3);
}
.hero-title span { color: #00ff88; }
.hero-sub {
    margin-top: 0.8rem;
    font-size: 0.85rem;
    color: #8b949e;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.02em;
}
.hero-corner {
    position: absolute;
    top: 1rem; right: 1.5rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: #21262d;
    text-align: right;
    line-height: 1.8;
}

/* ═══════════════════════════════════════════
   SIGNAL GRID (Score components)
═══════════════════════════════════════════ */
.signal-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}
.signal-card {
    background: #0d1117;
    border: 1px solid #21262d;
    border-left: 3px solid #00ff88;
    border-radius: 4px;
    padding: 1rem 1.2rem;
    position: relative;
    overflow: hidden;
}
.signal-card::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, #00ff88, transparent);
}
.signal-pct {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
    color: #00ff88;
}
.signal-name {
    font-size: 0.75rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.3rem;
}
.signal-desc {
    font-size: 0.72rem;
    color: #484f58;
    margin-top: 0.5rem;
    line-height: 1.4;
}

/* ═══════════════════════════════════════════
   METRIC STRIP
═══════════════════════════════════════════ */
.metric-strip {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}
.metric-box {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 4px;
    padding: 1.2rem 1rem;
    text-align: center;
}
.metric-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    color: #00d4ff;
}
.metric-lbl {
    font-size: 0.7rem;
    color: #484f58;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.4rem;
}

/* ═══════════════════════════════════════════
   SECTION HEADER
═══════════════════════════════════════════ */
.sec-hdr {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #00ff88;
    padding: 0.5rem 0;
    border-bottom: 1px solid #00ff8820;
    margin: 2rem 0 1rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.sec-hdr::before {
    content: '//';
    color: #30363d;
}

/* ═══════════════════════════════════════════
   CANDIDATE ROW (HUD style)
═══════════════════════════════════════════ */
.cand-row {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 4px;
    padding: 1rem 1.5rem;
    margin-bottom: 0.6rem;
    display: grid;
    grid-template-columns: 60px 1fr auto;
    gap: 1rem;
    align-items: center;
    transition: border-color 0.15s, background 0.15s;
    position: relative;
    overflow: hidden;
}
.cand-row:hover {
    border-color: #00ff8850;
    background: #111820;
}
.cand-row::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    background: linear-gradient(to bottom, #00ff88, #00d4ff);
}
.rank-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: #21262d;
    text-align: center;
}
.rank-num.top3 { color: #00ff88; text-shadow: 0 0 10px #00ff8860; }
.cand-info {}
.cand-name {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #00d4ff;
    letter-spacing: 0.05em;
}
.cand-role { font-size: 0.9rem; font-weight: 600; color: #e6edf3; margin: 0.2rem 0; }
.cand-meta {
    font-size: 0.75rem;
    color: #484f58;
    font-family: 'JetBrains Mono', monospace;
    display: flex;
    gap: 1.5rem;
    flex-wrap: wrap;
}
.tag-green { color: #00ff88; }
.tag-cyan  { color: #00d4ff; }
.tag-warn  { color: #f0883e; }
.tag-dim   { color: #30363d; }
.score-block { text-align: right; min-width: 120px; }
.score-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.5rem;
    font-weight: 700;
    color: #00ff88;
}
.score-bar-wrap {
    width: 120px;
    height: 4px;
    background: #21262d;
    border-radius: 2px;
    margin-top: 0.4rem;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #00ff88, #00d4ff);
    border-radius: 2px;
}
.score-label {
    font-size: 0.65rem;
    color: #484f58;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 0.2rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ═══════════════════════════════════════════
   UPLOAD ZONE
═══════════════════════════════════════════ */
div[data-testid="stFileUploader"] {
    background: #0d1117 !important;
    border: 1px dashed #00ff8840 !important;
    border-radius: 4px !important;
    padding: 1rem !important;
}
div[data-testid="stFileUploader"] label {
    color: #8b949e !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.8rem !important;
}

/* ═══════════════════════════════════════════
   DATAFRAME
═══════════════════════════════════════════ */
.stDataFrame {
    border: 1px solid #21262d !important;
    border-radius: 4px !important;
    overflow: hidden !important;
}

/* ═══════════════════════════════════════════
   DOWNLOAD BUTTON
═══════════════════════════════════════════ */
.stDownloadButton > button {
    background: transparent !important;
    border: 1px solid #00ff88 !important;
    color: #00ff88 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    border-radius: 4px !important;
    transition: all 0.15s !important;
    width: 100%;
}
.stDownloadButton > button:hover {
    background: #00ff8815 !important;
    box-shadow: 0 0 20px #00ff8830 !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: #0d1117 !important;
    border: 1px solid #21262d !important;
    border-radius: 4px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.8rem !important;
    color: #8b949e !important;
}

/* Spinner */
.stSpinner > div { border-top-color: #00ff88 !important; }

/* Divider */
hr { border-color: #21262d !important; }

/* Alerts */
.stSuccess { background: #0a2818 !important; border-color: #00ff88 !important; color: #00ff88 !important; }
.stInfo    { background: #0d1b2a !important; border-color: #00d4ff !important; color: #00d4ff !important; }
</style>
""", unsafe_allow_html=True)


# ── Status Bar ────────────────────────────────────────────────
from datetime import datetime
now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
st.markdown(f"""
<div class="status-bar">
    <span><span class="status-dot"></span>SYSTEM ONLINE</span>
    <span class="status-dim">|</span>
    <span>ENGINE: RULE-BASED + SIGNAL WEIGHTED</span>
    <span class="status-dim">|</span>
    <span>MODEL: REDROB-RANKER v1.0</span>
    <span class="status-dim">|</span>
    <span style="margin-left:auto">{now} IST</span>
</div>
""", unsafe_allow_html=True)


# ── Hero ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
    <div class="hero-corner">
        REDROB.AI<br>
        INTERNAL SYSTEM<br>
        CLEARANCE: OPEN
    </div>
    <div class="hero-tag">⚡ Intelligent Candidate Discovery &amp; Ranking System</div>
    <div class="hero-title">CANDIDATE<br><span>INTELLIGENCE</span> SYSTEM</div>
    <div class="hero-sub">
        TARGET ROLE: Senior AI Engineer (Founding Team) &nbsp;·&nbsp;
        Redrob AI &nbsp;·&nbsp; Pune / Noida, India<br>
        DATASET: candidates.jsonl &nbsp;·&nbsp;
        OUTPUT: top-100 ranked submission.csv
    </div>
</div>
""", unsafe_allow_html=True)


# ── Scoring Signal Grid ───────────────────────────────────────
st.markdown('<div class="sec-hdr">SCORING ARCHITECTURE</div>', unsafe_allow_html=True)
st.markdown("""
<div class="signal-grid">
    <div class="signal-card">
        <div class="signal-pct">35%</div>
        <div class="signal-name">AI / ML Skills</div>
        <div class="signal-desc">Skills validated against career history. Keyword stuffers penalised via trust multiplier.</div>
    </div>
    <div class="signal-card">
        <div class="signal-pct">35%</div>
        <div class="signal-name">Career Quality</div>
        <div class="signal-desc">Production ML evidence in job descriptions. Product company exp. Stability score.</div>
    </div>
    <div class="signal-card">
        <div class="signal-pct">20%</div>
        <div class="signal-name">Availability</div>
        <div class="signal-desc">Activity recency · response rate · notice period · open-to-work flag · GitHub score.</div>
    </div>
    <div class="signal-card">
        <div class="signal-pct">10%</div>
        <div class="signal-name">Location</div>
        <div class="signal-desc">Pune / Noida / Delhi NCR / Mumbai / Hyderabad / Bengaluru preferred per JD.</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Upload ────────────────────────────────────────────────────
st.markdown('<div class="sec-hdr">DATA INPUT</div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "[ DROP FILE ] candidates.jsonl  ·  sample_candidates.json",
    type=["jsonl", "json"]
)


if uploaded:
    with st.spinner("PARSING CANDIDATES..."):
        content = uploaded.read().decode("utf-8")
        candidates_raw = []
        try:
            parsed = json.loads(content)
            if isinstance(parsed, list):
                candidates_raw = parsed
        except:
            for line in content.strip().splitlines():
                line = line.strip()
                if line:
                    try:
                        candidates_raw.append(json.loads(line))
                    except:
                        pass

    if not candidates_raw:
        st.error("PARSE ERROR — Invalid JSONL or JSON array.")
        st.stop()

    with st.spinner(f"SCORING {len(candidates_raw):,} CANDIDATES — PROCESSING..."):
        results = []
        for raw in candidates_raw:
            try:
                c = silver_transform(raw)
                score, reasoning = compute_final_score(c)
                sig = c['signals']
                loc = c['profile'].get('location', '')
                india_locs = ['india','pune','noida','delhi','hyderabad','mumbai','bengaluru','bangalore','gurgaon']
                is_india = any(l in loc.lower() for l in india_locs)
                results.append({
                    'candidate_id' : c['candidate_id'],
                    'name'         : c['profile'].get('anonymized_name', '—'),
                    'score'        : score,
                    'reasoning'    : reasoning,
                    'title'        : c['profile'].get('current_title', '—'),
                    'years_exp'    : c['years_exp'],
                    'location'     : loc,
                    'is_india'     : is_india,
                    'open_to_work' : sig.get('open_to_work_flag', False),
                    'notice_days'  : c['notice_days'],
                    'response_rate': round(sig.get('recruiter_response_rate', 0), 2),
                    'days_inactive': c['days_inactive'],
                    'github_score' : sig.get('github_activity_score', -1),
                    'verified'     : sig.get('verified_email', False) and sig.get('verified_phone', False),
                })
            except:
                pass

    results.sort(key=lambda x: (-x['score'], x['candidate_id']))
    top100 = results[:100]
    for i, r in enumerate(top100, 1):
        r['rank'] = i

    # ── Metrics ───────────────────────────────────────────────
    st.markdown('<div class="sec-hdr">SYSTEM METRICS</div>', unsafe_allow_html=True)
    t10 = top100[:10]
    avg_top10 = sum(r['score'] for r in t10) / len(t10) if t10 else 0
    open_count = sum(1 for r in t10 if r['open_to_work'])
    india_count = sum(1 for r in t10 if r['is_india'])
    notice_ready = sum(1 for r in t10 if r['notice_days'] <= 30)

    st.markdown(f"""
    <div class="metric-strip">
        <div class="metric-box">
            <div class="metric-val">{len(candidates_raw):,}</div>
            <div class="metric-lbl">Candidates Scanned</div>
        </div>
        <div class="metric-box">
            <div class="metric-val">{top100[0]['score']:.4f}</div>
            <div class="metric-lbl">Top Score</div>
        </div>
        <div class="metric-box">
            <div class="metric-val">{avg_top10:.4f}</div>
            <div class="metric-lbl">Avg Score (Top 10)</div>
        </div>
        <div class="metric-box">
            <div class="metric-val">{open_count}/10</div>
            <div class="metric-lbl">Open to Work (Top 10)</div>
        </div>
        <div class="metric-box">
            <div class="metric-val">{notice_ready}/10</div>
            <div class="metric-lbl">Notice ≤30d (Top 10)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Top 10 HUD Cards ──────────────────────────────────────
    st.markdown('<div class="sec-hdr">TOP 10 CANDIDATES — HUD VIEW</div>', unsafe_allow_html=True)

    for r in top100[:10]:
        top3_cls = "top3" if r['rank'] <= 3 else ""
        score_pct = int(r['score'] * 100)

        notice_tag = (
            f'<span class="tag-green">NOTICE {r["notice_days"]}D</span>' if r['notice_days'] <= 30
            else f'<span class="tag-warn">NOTICE {r["notice_days"]}D</span>'
        )
        active_tag = (
            f'<span class="tag-green">ACTIVE {r["days_inactive"]}D AGO</span>' if r['days_inactive'] <= 30
            else f'<span class="tag-warn">INACTIVE {r["days_inactive"]}D</span>'
        )
        work_tag = '<span class="tag-green">OPEN_TO_WORK=TRUE</span>' if r['open_to_work'] else '<span class="tag-dim">OPEN_TO_WORK=FALSE</span>'
        gh_tag = f'<span class="tag-cyan">GH={r["github_score"]:.0f}</span>' if r['github_score'] > 0 else '<span class="tag-dim">GH=NULL</span>'
        india_tag = '<span class="tag-green">INDIA ✓</span>' if r['is_india'] else f'<span class="tag-dim">{r["location"]}</span>'

        st.markdown(f"""
        <div class="cand-row">
            <div class="rank-num {top3_cls}">#{r['rank']}</div>
            <div class="cand-info">
                <div class="cand-name">{r['candidate_id']} &nbsp;<span style="color:#484f58;font-size:0.7rem;">// {r['name']}</span></div>
                <div class="cand-role">{r['title']}</div>
                <div class="cand-meta">
                    <span class="tag-cyan">{r['years_exp']:.1f} YRS EXP</span>
                    {notice_tag}
                    {active_tag}
                    {work_tag}
                    <span>RESPONSE {r['response_rate']:.0%}</span>
                    {gh_tag}
                    {india_tag}
                </div>
            </div>
            <div class="score-block">
                <div class="score-val">{r['score']:.4f}</div>
                <div class="score-bar-wrap">
                    <div class="score-bar-fill" style="width:{score_pct}%"></div>
                </div>
                <div class="score-label">MATCH SCORE</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Reasoning expander ────────────────────────────────────
    st.markdown('<div class="sec-hdr">REASONING LOG — TOP 20</div>', unsafe_allow_html=True)
    for r in top100[:20]:
        with st.expander(f"[ #{r['rank']} ] {r['candidate_id']}  ·  {r['title']}  ·  {r['score']:.4f}"):
            st.code(r['reasoning'], language=None)

    # ── Full table ────────────────────────────────────────────
    st.markdown('<div class="sec-hdr">FULL RANKING TABLE — TOP 100</div>', unsafe_allow_html=True)
    df = pd.DataFrame(top100)
    df['Open'] = df['open_to_work'].map({True: 'YES', False: 'NO'})
    df['India'] = df['is_india'].map({True: 'YES', False: 'NO'})
    show_df = df[['rank','candidate_id','name','score','title','years_exp','location','Open','notice_days','response_rate','India']].copy()
    show_df.columns = ['#','ID','Name','Score','Title','Exp','Location','Open','Notice(d)','RespRate','India']
    st.dataframe(show_df, use_container_width=True, hide_index=True, height=400)

    # ── Download ──────────────────────────────────────────────
    st.markdown('<div class="sec-hdr">EXPORT</div>', unsafe_allow_html=True)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['candidate_id','rank','score','reasoning'])
    for r in top100:
        w.writerow([r['candidate_id'], r['rank'], r['score'], r['reasoning']])

    st.download_button(
        "[ EXPORT ] DOWNLOAD submission.csv",
        data=buf.getvalue(),
        file_name="submission.csv",
        mime="text/csv",
        use_container_width=True
    )

else:
    # Empty state terminal
    st.markdown("""
    <div style="
        border: 1px solid #21262d;
        border-radius: 4px;
        padding: 4rem 2rem;
        text-align: center;
        background: #0d1117;
        margin-top: 1rem;
    ">
        <div style="font-family:'JetBrains Mono',monospace; color:#21262d; font-size:3rem;">█</div>
        <div style="font-family:'JetBrains Mono',monospace; color:#30363d; font-size:0.85rem; margin-top:1rem; letter-spacing:0.1em;">
            AWAITING INPUT — DROP candidates.jsonl OR sample_candidates.json TO BEGIN
        </div>
        <div style="color:#21262d; font-size:0.7rem; margin-top:0.8rem; font-family:'JetBrains Mono',monospace;">
            SUPPORTED FORMATS: JSONL · JSON ARRAY &nbsp;|&nbsp; MAX FILE: 200MB
        </div>
    </div>
    """, unsafe_allow_html=True)