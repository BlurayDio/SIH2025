"""
Legislation Comments — Full Consolidated Pipeline
Updated:
- Embeddings: MiniLM (all-MiniLM-L6-v2)
- Summarization: Long-T5 (google/long-t5-tglobal-base or large)
"""

import os
import re
import pickle
import math
import json
from collections import defaultdict
from typing import List, Dict, Any, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sklearn.metrics.pairwise import cosine_similarity

# Optional FAISS
try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False

# ---------------------------
# Configuration / Hyperparams
# ---------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
SUMMARIZER_MODEL = "google/long-t5-tglobal-base"  # try "large" if GPU is big enough
SENTIMENT_MODEL = None
EMBED_CACHE_PATH = "embed_cache.pkl"
DEDUP_THRESHOLD = 0.9
CLAUSE_MATCH_THRESHOLD = 0.65
UIS_SCALE = 0.20
NON_LOGGED_IN_MULTIPLIER = 0.75
INAPPROPRIATE_WORDS = ['fuck', 'shit', 'bitch', 'asshole', 'nigga', 'damn']

WEIGHTS_COMPONENT = {
    "depth": 0.30,
    "originality": 0.25,
    "reliability": 0.20,
    "engagement": 0.10,
    "spare": 0.15
}

# ---------------------------
# Models Init
# ---------------------------
print("Loading models...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

tokenizer = AutoTokenizer.from_pretrained(SUMMARIZER_MODEL)
summarizer_model = AutoModelForSeq2SeqLM.from_pretrained(SUMMARIZER_MODEL)

def longt5_summarize(text: str, max_length: int = 150, min_length: int = 40) -> str:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=4096
    )
    summary_ids = summarizer_model.generate(
        inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=max_length,
        min_length=min_length,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

# ---------------------------
# Embedding cache
# ---------------------------
if os.path.exists(EMBED_CACHE_PATH):
    try:
        with open(EMBED_CACHE_PATH, "rb") as f:
            EMBED_CACHE = pickle.load(f)
    except Exception:
        EMBED_CACHE = {}
else:
    EMBED_CACHE = {}

def save_embed_cache():
    try:
        with open(EMBED_CACHE_PATH, "wb") as f:
            pickle.dump(EMBED_CACHE, f)
    except Exception:
        pass

def get_embedding(text: str) -> np.ndarray:
    text = text.strip()
    if text in EMBED_CACHE:
        return EMBED_CACHE[text]
    emb = embed_model.encode([text])[0]
    EMBED_CACHE[text] = emb
    return emb

# ---------------------------
# Utility functions
# ---------------------------
_SENT_SPLIT_RE = re.compile(r'(?<=[\.\?\!])\s+')

def split_sentences(text: str) -> List[str]:
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    return sents if sents else [text.strip()]

def detect_sentiment_sentence(sent: str, fallback_user_sentiment: str = None) -> str:
    s = sent.lower()
    support_keywords = ['support', 'welcome', 'agree', 'good', 'positive', 'benefit', 'encourage']
    oppose_keywords = ['oppose', 'against', 'wrong', 'bad', 'concern', 'increase cost', 'negative', 'reject', 'harm']
    suggest_keywords = ['suggest', 'recommend', 'should', 'need', 'consider', 'change', 'modify', 'phased', 'phase']
    if any(k in s for k in support_keywords):
        return 'supportive'
    if any(k in s for k in oppose_keywords):
        return 'oppositional'
    if any(k in s for k in suggest_keywords):
        return 'suggestive'
    return fallback_user_sentiment or 'unclear'

def contains_inappropriate(text: str) -> bool:
    low = text.lower()
    return any(w in low for w in INAPPROPRIATE_WORDS)

# ---------------------------
# Core scoring
# ---------------------------
def depth_score(text: str) -> float:
    words = text.split()
    word_count = len(words)
    sentence_count = text.count('.') + text.count('!') + text.count('?')
    unique_words = len(set(words))
    vocab_richness = unique_words / (word_count + 1e-5)
    word_norm = min(word_count / 200, 1.0)
    sentence_norm = min(sentence_count / 10, 1.0)
    vocab_norm = min(vocab_richness, 1.0)
    return float(0.4*word_norm + 0.3*sentence_norm + 0.2*vocab_norm)

def originality_score(text: str, other_embs: np.ndarray) -> Tuple[float,np.ndarray]:
    emb = get_embedding(text)
    if other_embs is None or len(other_embs)==0:
        return 1.0, emb
    sims = cosine_similarity(emb.reshape(1,-1), other_embs)[0]
    max_sim = float(np.max(sims))
    return float(max(0.0, 1.0 - max_sim)), emb

def engagement_score(text: str, total_clauses: int) -> float:
    clause_matches = re.findall(r'(Clause|Section)\s*\d+(\.\d+)?', text)
    return float(min(len(set(clause_matches)) / (total_clauses+1e-5), 1.0))

def reliability_score(emb: np.ndarray, cluster_centroid: np.ndarray) -> float:
    if emb is None or cluster_centroid is None:
        return 0.5
    sim = cosine_similarity(emb.reshape(1,-1), cluster_centroid.reshape(1,-1))[0][0]
    return float(max(0.0, min(sim, 1.0)))

def stakeholder_multiplier(stakeholder_type: str) -> float:
    mapping = {'Individual':1.0, 'NGO':1.5, 'Industry':2.0, 'Regulator':3.0}
    return mapping.get(stakeholder_type, 1.0)

def compute_uis_components(text: str, other_embs: np.ndarray, cluster_centroid: np.ndarray, total_clauses:int, stakeholder_type:str) -> Dict[str,float]:
    d = depth_score(text)
    o, emb = originality_score(text, other_embs)
    e = engagement_score(text, total_clauses)
    r = reliability_score(emb, cluster_centroid)
    base = WEIGHTS_COMPONENT['depth']*d + WEIGHTS_COMPONENT['originality']*o + WEIGHTS_COMPONENT['reliability']*r + WEIGHTS_COMPONENT['engagement']*e
    return {"depth":d, "originality":o, "engagement":e, "reliability":r, "base_norm":base, "multiplier":stakeholder_multiplier(stakeholder_type), "embedding":emb}

# ---------------------------
# Main pipeline
# ---------------------------
def run_pipeline(notice_clauses: Dict[str,str], comments: List[Dict[str,Any]], total_clauses:int=None) -> Dict[str,Any]:
def run_pipeline(notice_clauses: Dict[str,str], comments: List[Dict[str,Any]], total_clauses:int=None) -> Dict[str,Any]:
    if total_clauses is None:
        total_clauses = max([int(c.split('.')[0]) if isinstance(c,str) and c.split('.')[0].isdigit() else 0 for c in notice_clauses.keys()]+[0])
    clause_texts = {cid: txt for cid, txt in notice_clauses.items()}
    clause_embs = {cid: get_embedding(txt) for cid, txt in clause_texts.items()}
    clause_ids = list(clause_embs.keys())
    clause_emb_matrix = np.vstack([clause_embs[c] for c in clause_ids]) if clause_embs else np.zeros((0, embed_model.get_sentence_embedding_dimension()))

    # Split into sentences
    all_sentences, sent_meta = [], []
    for i, c in enumerate(comments):
        text = c.get('text','').strip()
        sents = split_sentences(text)
        for j, s in enumerate(sents):
            all_sentences.append(s)
            sent_meta.append((i, j, s, c.get('sentiment', None)))
    sent_embs = embed_model.encode(all_sentences) if all_sentences else np.zeros((0, embed_model.get_sentence_embedding_dimension()))

    # Build FAISS index for clauses
    if len(clause_emb_matrix)>0:
        if FAISS_AVAILABLE:
            clause_index = faiss.IndexFlatIP(clause_emb_matrix.shape[1])
            clause_embs_norm = clause_emb_matrix.copy().astype(np.float32)
            faiss.normalize_L2(clause_embs_norm)
            clause_index.add(clause_embs_norm)
        else:
            clause_index = clause_emb_matrix

    # Deduplicate sentences
    unique_sentences, unique_embs, unique_map = [], [], {}
    for idx, emb in enumerate(sent_embs):
        if not unique_embs:
            unique_embs.append(emb)
            unique_sentences.append(all_sentences[idx])
            unique_map[idx]=0
            continue
        sims = cosine_similarity(emb.reshape(1,-1), np.vstack(unique_embs))[0]
        best = float(np.max(sims))
        if best>=DEDUP_THRESHOLD:
            j = int(np.argmax(sims))
            unique_map[idx]=j
        else:
            unique_map[idx]=len(unique_embs)
            unique_embs.append(emb)
            unique_sentences.append(all_sentences[idx])
    unique_embs = np.vstack(unique_embs) if unique_embs else np.zeros((0, embed_model.get_sentence_embedding_dimension()))

    # Sentiment detection
    unique_sentiment = {}
    for u_idx, sent_text in enumerate(unique_sentences):
        fallback = None
        for k, v in enumerate(sent_meta):
            if unique_map[k]==u_idx:
                fallback = v[3]
                break
        unique_sentiment[u_idx] = detect_sentiment_sentence(sent_text, fallback_user_sentiment=fallback)

    results_per_clause = defaultdict(lambda: defaultdict(list))
    trace_top_comments = defaultdict(lambda: defaultdict(list))

    cluster_centroid = np.mean(unique_embs, axis=0) if unique_embs.shape[0]>0 else np.zeros((embed_model.get_sentence_embedding_dimension(),))

    # Assign sentences to clauses and score
    for u_idx, sent_text in enumerate(unique_sentences):
        emb = unique_embs[u_idx].reshape(1,-1)
        occ0 = sent_meta[[k for k,v in enumerate(sent_meta) if unique_map[k]==u_idx][0]]
        comment_idx = occ0[0]
        original_comment = comments[comment_idx]
        user_id = original_comment.get('user_id','guest')
        current_clause = original_comment.get('clause','uncategorized')

        # Clause reassignment
        if len(clause_emb_matrix)>0:
            if FAISS_AVAILABLE:
                q = emb.astype(np.float32)
                faiss.normalize_L2(q)
                D, I = clause_index.search(q, k=min(5, clause_emb_matrix.shape[0]))
                best_sim, best_idx = float(D[0][0]), int(I[0][0])
                best_clause_candidate = clause_ids[best_idx]
            else:
                sims = cosine_similarity(emb, clause_emb_matrix)[0]
                best_idx = int(np.argmax(sims))
                best_sim = float(sims[best_idx])
                best_clause_candidate = clause_ids[best_idx]
        else:
            best_clause_candidate, best_sim = current_clause, 0.0

        assigned_clause = best_clause_candidate if (best_sim >= CLAUSE_MATCH_THRESHOLD and best_clause_candidate != current_clause) else current_clause
        sentiment = unique_sentiment[u_idx]

        comps = compute_uis_components(sent_text, unique_embs, cluster_centroid, total_clauses or 10, original_comment.get('stakeholder_type','Individual'))
        inapprop = contains_inappropriate(sent_text)
        inapprop_pen = 0.1 * sum(1 for w in INAPPROPRIATE_WORDS if w in sent_text.lower())
        base_norm, multiplier = comps['base_norm'], comps['multiplier']
        uis_raw = base_norm * multiplier * UIS_SCALE
        prelim_score = (base_norm * 0.7) + uis_raw
        prelim_score = prelim_score * (1 - min(inapprop_pen, 0.5))

        results_per_clause[assigned_clause][sentiment].append({
            "sentence": sent_text,
            "user_id": user_id,
            "orig_comment_idx": comment_idx,
            "prelim_score": float(prelim_score),
            "uis_components": comps,
            "inappropriate": bool(inapprop),
            "assigned_clause": assigned_clause,
            "best_clause_sim": float(best_sim)
        })
        trace_top_comments[assigned_clause][sentiment].append((float(prelim_score), sent_text, user_id))

    # Summaries
    clause_sentiment_summaries = defaultdict(dict)
    clause_combined_summaries = {}
    low_coverage_alerts, sentiment_drifts = [], []

    for cl in set(list(results_per_clause.keys()) + list(clause_ids)):
        sdict = results_per_clause.get(cl, {})
        total_count = sum(len(v) for v in sdict.values())
        if total_count < 3:
            low_coverage_alerts.append((cl, total_count))

        counts = {s: len(sdict.get(s,[])) for s in ['supportive','suggestive','oppositional','unclear']}
        if max(counts.values() or [0])>0 and (len([c for c in counts.values() if c>0])>1):
            dom = max(counts.values())
            if dom/(sum(counts.values())+1e-9) < 0.7:
                sentiment_drifts.append((cl, counts))

        combined_parts = []
        for s in ['supportive','suggestive','oppositional','unclear']:
            items = sdict.get(s, [])
            if not items:
                clause_sentiment_summaries[cl][s] = ""
                continue
            items_sorted = sorted(items, key=lambda x: x['prelim_score'], reverse=True)
            topk = min(10, len(items_sorted))
            seed_text = " ".join([it['sentence'] for it in items_sorted[:topk]])
            try:
                abstr = longt5_summarize(seed_text, max_length=150, min_length=40)
            except Exception:
                abstr = " ".join([it['sentence'] for it in items_sorted[:min(5,len(items_sorted))]])
            clause_sentiment_summaries[cl][s] = abstr
            combined_parts.append(f"{s.capitalize()}: {abstr}")
        clause_combined_summaries[cl] = " ".join(combined_parts)

    # Aggregate parent clauses
    aggregated_parent = {}
    parent_children = defaultdict(list)
    for cid in clause_ids:
        parent = cid.split('.')[0]
        if parent != cid:
            parent_children[parent].append(cid)
    for parent, children in parent_children.items():
        parts = []
        if clause_combined_summaries.get(parent):
            parts.append(clause_combined_summaries[parent])
        for ch in children:
            if ch in clause_combined_summaries:
                count_ch = sum(len(results_per_clause.get(ch,{}).get(s,[])) for s in results_per_clause.get(ch,{}))
                parts.append(f"(sub {ch} - {count_ch} comments) {clause_combined_summaries[ch]}")
        agg_text = " ".join(parts)
        try:
            agg_summ = longt5_summarize(agg_text, max_length=160, min_length=40)
        except Exception:
            agg_summ = agg_text[:1000]
        aggregated_parent[parent] = agg_summ

    try:
        save_embed_cache()
    except Exception:
        pass

    return {
        "clause_sentiment_summaries": clause_sentiment_summaries,
        "clause_combined": clause_combined_summaries,
        "aggregated_parent": aggregated_parent,
        "low_coverage_alerts": low_coverage_alerts,
        "sentiment_drifts": sentiment_drifts,
        "trace_top_comments": trace_top_comments,
    }

# ---------------------------
# Entry point
# ---------------------------
if __name__ == "__main__":
    # Load input JSON
    with open("Entirefile.json", "r") as f:
        data = json.load(f)

    notice_clauses = data["notice_clauses"]
    comments = data["comments"]

    # Run pipeline
    results = run_pipeline(notice_clauses, comments)

    # Print summaries instead of saving
    print("\n=== Clause Summaries ===")
    for cid, summary in results["clause_combined"].items():
        print(f"\nClause {cid}:")
        print(summary)

    print("\n=== Aggregated Parent Summaries ===")
    for pid, summary in results["aggregated_parent"].items():
        print(f"\nParent Clause {pid}:")
        print(summary)

    print("\n=== Low Coverage Alerts ===")
    for alert in results["low_coverage_alerts"]:
        print(alert)

    print("\n=== Sentiment Drifts ===")
    for drift in results["sentiment_drifts"]:
        print(drift)

    print("\n✅ Processing complete.")