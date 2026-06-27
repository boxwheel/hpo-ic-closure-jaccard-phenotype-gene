"""
IC-Weighted Ancestor-Closure Jaccard ranker for phenotype-to-gene ranking.

Hypothesis: Apply ancestor-closure first, THEN down-weight each term by
information content (IC) to suppress uninformative high-frequency ancestors.
This should preserve the +20% MRR gain from closure while fixing the
Hits@50 regression caused by common ancestor dilution.

IC(t) = -log2(freq(t) / N_diseases) where freq(t) = # diseases (all types,
aspect P) in phenotype.hpoa with t in their ancestor-expanded annotation set.

Weighted Jaccard(Q, G) = Σ_{t∈Q∩G} IC(t) / Σ_{t∈Q∪G} IC(t)

Inputs : data/phenotype.hpoa   (version 2026-06-23)
         data/phenotype_to_genes.txt (version 2026-06-23)
         data/hp.obo            (version 2026-06-23)
Split  : 80/20 leave-disease-out, seed=42 (identical to baseline and closure)
Prior  : closure MRR=0.1404, Hits@50=0.3343  (node tbd)
         baseline MRR=0.1167, Hits@50=0.3493  (node 8067ff04)

Guardrail: strictly non-diagnostic; public data only; no patient data.
"""

import json
import math
import random
import time
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent.parent / "data"
OUT  = Path(__file__).parent


# ── OBO parsing ───────────────────────────────────────────────────────────────

def parse_obo_parents(obo_path: Path) -> dict:
    """Parse [Term] blocks → {term_id: [parent_id, …]} for is-a edges."""
    parents: dict = defaultdict(list)
    current_id = None
    is_obsolete = False
    with open(obo_path) as fh:
        in_term = False
        for line in fh:
            line = line.rstrip()
            if line == "[Term]":
                in_term, current_id, is_obsolete = True, None, False
            elif line == "" and in_term:
                in_term, current_id = False, None
            elif in_term:
                if line.startswith("id: "):
                    current_id = line[4:].strip()
                elif line.startswith("is_a: ") and current_id and not is_obsolete:
                    parents[current_id].append(line[6:].split("!")[0].strip())
                elif line.startswith("is_obsolete: true"):
                    is_obsolete = True
    return dict(parents)


def build_closure(parents: dict) -> dict:
    """Memoised transitive closure: term → frozenset of all is-a ancestors."""
    memo: dict = {}

    def anc(t: str) -> frozenset:
        if t in memo:
            return memo[t]
        result: set = set()
        for p in parents.get(t, []):
            result.add(p)
            result |= anc(p)
        memo[t] = frozenset(result)
        return memo[t]

    all_terms = set(parents.keys())
    for ps in parents.values():
        all_terms.update(ps)

    print(f"  {len(all_terms):,} OBO terms – building transitive closure…", flush=True)
    for t in all_terms:
        anc(t)
    print(f"  Closure computed for {len(memo):,} terms.", flush=True)
    return memo


def make_expander(closure: dict):
    """Return expand(term_set) – adds the term itself plus all is-a ancestors."""
    _cache: dict = {}

    def expand_one(t: str) -> frozenset:
        if t not in _cache:
            _cache[t] = frozenset({t} | closure.get(t, frozenset()))
        return _cache[t]

    def expand(terms) -> frozenset:
        out: set = set()
        for t in terms:
            out |= expand_one(t)
        return frozenset(out)

    return expand


# ── Data loading ──────────────────────────────────────────────────────────────

def load_disease_hpos_omim(path: Path) -> dict:
    """OMIM diseases, aspect P, no NOT — used as queries."""
    d: dict = defaultdict(set)
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 11:
                continue
            db_id, _, qual, hpo_id, _, _, _, _, _, _, aspect = p[:11]
            if db_id.startswith("OMIM:") and aspect == "P" and qual != "NOT":
                d[db_id].add(hpo_id)
    return {k: frozenset(v) for k, v in d.items()}


def load_all_disease_hpos(path: Path) -> dict:
    """All disease types (OMIM+ORPHA+DECIPHER), aspect P, no NOT — for IC corpus."""
    d: dict = defaultdict(set)
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 11:
                continue
            db_id, _, qual, hpo_id, _, _, _, _, _, _, aspect = p[:11]
            if aspect == "P" and qual != "NOT":
                d[db_id].add(hpo_id)
    return {k: frozenset(v) for k, v in d.items()}


def load_gene_disease_hpos(path: Path) -> dict:
    """All disease types for gene profiles. Matching baseline: 5,267 candidate genes."""
    d: dict = defaultdict(set)
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("hpo_id"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 5:
                continue
            hpo_id, _, _, gene_sym, disease_id = p[:5]
            d[(gene_sym, disease_id)].add(hpo_id)
    return {k: frozenset(v) for k, v in d.items()}


# ── IC computation ────────────────────────────────────────────────────────────

def compute_ic(all_disease_hpos: dict, expand, term_to_idx: dict) -> np.ndarray:
    """
    IC(t) = -log2(freq(t) / N_diseases) using all diseases from phenotype.hpoa
    as the IC corpus (all types, aspect P, no NOT).
    freq(t) = # diseases whose expanded HPO set contains t.
    """
    N = len(all_disease_hpos)
    term_freq = np.zeros(len(term_to_idx), dtype=np.int32)

    print(f"  Computing IC from {N:,} diseases (all types)…", flush=True)
    for raw_terms in all_disease_hpos.values():
        exp = expand(raw_terms)
        for t in exp:
            if t in term_to_idx:
                term_freq[term_to_idx[t]] += 1

    # IC = -log2(p); terms with freq=0 get IC=0 (unseen → no signal either way)
    ic_arr = np.zeros(len(term_to_idx), dtype=np.float32)
    for idx in range(len(term_to_idx)):
        f = term_freq[idx]
        if f > 0:
            ic_arr[idx] = -math.log2(f / N)
        # else IC stays 0 (term not seen in any disease → uninformative)

    print(f"  IC range: min={ic_arr.min():.3f}  max={ic_arr.max():.3f}  "
          f"mean={ic_arr[ic_arr > 0].mean():.3f}", flush=True)
    return ic_arr


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    print("=== IC-Weighted Ancestor-Closure Jaccard Ranker ===", flush=True)
    print(f"Data: {DATA}", flush=True)

    # 1. OBO → closure
    print("\n[1/7] Parsing HPO OBO…", flush=True)
    closure = build_closure(parse_obo_parents(DATA / "hp.obo"))
    expand  = make_expander(closure)

    # 2. Annotations
    print("\n[2/7] Loading annotation files…", flush=True)
    disease_hpos     = load_disease_hpos_omim(DATA / "phenotype.hpoa")   # OMIM queries
    all_disease_hpos = load_all_disease_hpos(DATA / "phenotype.hpoa")    # IC corpus
    gd_hpos          = load_gene_disease_hpos(DATA / "phenotype_to_genes.txt")

    all_genes   = sorted({g for g, _ in gd_hpos})
    gene_to_idx = {g: i for i, g in enumerate(all_genes)}
    n_genes     = len(all_genes)
    print(f"  OMIM query diseases: {len(disease_hpos):,} | "
          f"IC corpus diseases: {len(all_disease_hpos):,}", flush=True)
    print(f"  (gene,disease) pairs: {len(gd_hpos):,} | Genes: {n_genes:,}", flush=True)

    # 3. 80/20 leave-disease-out split (seed=42, identical to baseline)
    diseases_with_genes = {did for _, did in gd_hpos}
    common_diseases     = sorted(set(disease_hpos) & diseases_with_genes)
    rng = random.Random(42)
    shuffled = list(common_diseases)
    rng.shuffle(shuffled)
    n_train   = int(0.8 * len(shuffled))
    train_ids = set(shuffled[:n_train])
    test_ids  = set(shuffled[n_train:])
    test_list = sorted(test_ids)
    n_test    = len(test_list)
    print(f"\n[3/7] Split (seed=42): {len(train_ids):,} train | {n_test:,} test", flush=True)

    # 4. Build expanded gene profiles (same logic as closure Jaccard)
    print("\n[4/7] Building ancestor-expanded gene profiles…", flush=True)
    t4 = time.time()

    all_term_strs: set = set()
    gene_str_counts = [Counter() for _ in range(n_genes)]
    test_gd_strs: dict = {}

    for (gene, did), raw in gd_hpos.items():
        exp = expand(raw)
        all_term_strs |= exp
        g_idx = gene_to_idx[gene]
        for t in exp:
            gene_str_counts[g_idx][t] += 1
        if did in test_ids:
            test_gd_strs[(gene, did)] = exp

    term_list   = sorted(all_term_strs)
    term_to_idx = {t: i for i, t in enumerate(term_list)}
    n_terms     = len(term_list)
    print(f"  Unique expanded HPO terms: {n_terms:,}", flush=True)
    print(f"  (gene, test-disease) pairs for LDO: {len(test_gd_strs):,}", flush=True)

    # Convert to index-based counters and build gene matrix
    gene_tidx_counts = [Counter() for _ in range(n_genes)]
    gene_matrix = np.zeros((n_genes, n_terms), dtype=np.bool_)
    for g_idx, str_cnt in enumerate(gene_str_counts):
        for t_str, cnt in str_cnt.items():
            t_idx = term_to_idx[t_str]
            gene_matrix[g_idx, t_idx] = True
            gene_tidx_counts[g_idx][t_idx] = cnt
    del gene_str_counts

    test_gd_idxs: dict = {
        k: frozenset(term_to_idx[t] for t in v if t in term_to_idx)
        for k, v in test_gd_strs.items()
    }
    del test_gd_strs

    disease_to_genes: dict = defaultdict(set)
    for (gene, did) in gd_hpos:
        if did in test_ids:
            disease_to_genes[did].add(gene)

    print(f"  Profiles built in {time.time()-t4:.1f}s", flush=True)

    # 5. Compute IC weights
    print("\n[5/7] Computing IC weights…", flush=True)
    ic_arr = compute_ic(all_disease_hpos, expand, term_to_idx)

    # Build IC-weighted gene matrix: gene_mat_ic[g, t] = IC(t) if t ∈ gene_g, else 0
    gene_mat_ic = np.where(gene_matrix, ic_arr[np.newaxis, :], np.float32(0)).astype(np.float32)
    gene_row_ic_sums = gene_mat_ic.sum(axis=1)  # (n_genes,) – Σ IC(t) for t in gene

    # 6. Evaluate on test set
    print("\n[6/7] Evaluating on test diseases…", flush=True)
    t6 = time.time()

    hits = {1: 0, 5: 0, 10: 0, 50: 0}
    rr_sum = 0.0
    rank_buckets = {"1": 0, "2-5": 0, "6-10": 0, "11-50": 0, "51-200": 0, ">200": 0}
    explanation_rows = []
    alpha_tb = np.arange(n_genes, dtype=np.int32)

    for i, did in enumerate(test_list):
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{n_test}  ({time.time()-t6:.1f}s elapsed)", flush=True)

        # Expand disease query to ancestor closure
        raw_query = disease_hpos[did]
        qexp      = expand(raw_query)

        # Binary query vector and query IC sum
        qvec_bin = np.zeros(n_terms, dtype=np.float32)
        query_ic_sum = 0.0
        for t in qexp:
            if t in term_to_idx:
                t_idx = term_to_idx[t]
                qvec_bin[t_idx] = 1.0
                query_ic_sum   += ic_arr[t_idx]

        # Weighted intersection: Σ_{t ∈ gene_g ∩ query} IC(t)
        # = gene_mat_ic @ qvec_bin  (IC for terms in gene, 1 for terms in query)
        inter_ic = gene_mat_ic @ qvec_bin        # (n_genes,) float32

        # Weighted union: gene_ic_sum + query_ic_sum - intersection_ic
        union_ic = gene_row_ic_sums + query_ic_sum - inter_ic
        scores   = np.where(union_ic > 0, inter_ic / union_ic, np.float32(0))

        # LDO correction for genes with entries for this test disease
        assoc_genes = disease_to_genes.get(did, set())
        for gene in assoc_genes:
            if gene not in gene_to_idx:
                continue
            g_idx = gene_to_idx[gene]
            d_contrib_idxs = test_gd_idxs.get((gene, did), frozenset())
            if not d_contrib_idxs:
                continue
            # Rebuild LDO profile: include term t if it appears from ≥1 other disease
            ldo_ic_vec = np.zeros(n_terms, dtype=np.float32)
            for t_idx, cnt in gene_tidx_counts[g_idx].items():
                if cnt > (1 if t_idx in d_contrib_idxs else 0):
                    ldo_ic_vec[t_idx] = ic_arr[t_idx]
            ldo_inter_ic = float(np.dot(ldo_ic_vec, qvec_bin))
            ldo_sum_ic   = float(ldo_ic_vec.sum())
            ldo_union_ic = ldo_sum_ic + query_ic_sum - ldo_inter_ic
            scores[g_idx] = ldo_inter_ic / ldo_union_ic if ldo_union_ic > 0 else 0.0

        # Rank: descending score, alphabetical tiebreak
        sort_idx = np.lexsort((alpha_tb, -scores))
        ranks    = np.empty(n_genes, dtype=np.int32)
        ranks[sort_idx] = np.arange(1, n_genes + 1, dtype=np.int32)

        best_rank = n_genes + 1
        for gene in assoc_genes:
            if gene in gene_to_idx:
                best_rank = min(best_rank, int(ranks[gene_to_idx[gene]]))

        for k in hits:
            if best_rank <= k:
                hits[k] += 1
        rr_sum += 1.0 / best_rank

        if best_rank == 1:
            rank_buckets["1"] += 1
        elif best_rank <= 5:
            rank_buckets["2-5"] += 1
        elif best_rank <= 10:
            rank_buckets["6-10"] += 1
        elif best_rank <= 50:
            rank_buckets["11-50"] += 1
        elif best_rank <= 200:
            rank_buckets["51-200"] += 1
        else:
            rank_buckets[">200"] += 1

        top5 = [{"rank": int(r + 1),
                  "gene": all_genes[sort_idx[r]],
                  "score": round(float(scores[sort_idx[r]]), 6)}
                for r in range(min(5, n_genes))]
        explanation_rows.append({
            "disease_id": did,
            "n_query_hpos_raw": len(raw_query),
            "n_query_hpos_expanded": len(qexp),
            "true_genes": sorted(assoc_genes),
            "best_rank": best_rank,
            "top5": top5,
        })

    elapsed = time.time() - t0
    print(f"\n[7/7] Done. Elapsed: {elapsed:.1f}s", flush=True)

    mrr = rr_sum / n_test
    h1  = hits[1]  / n_test
    h5  = hits[5]  / n_test
    h10 = hits[10] / n_test
    h50 = hits[50] / n_test

    closure_baseline = {"MRR": 0.1404, "Hits@1": 0.097,
                        "Hits@5": 0.1813, "Hits@10": 0.2157, "Hits@50": 0.3343}
    exact_baseline   = {"MRR": 0.1167, "Hits@1": 0.0739,
                        "Hits@5": 0.1522, "Hits@10": 0.1993, "Hits@50": 0.3493}
    metrics = {"MRR": round(mrr, 4), "Hits@1": round(h1, 4),
               "Hits@5": round(h5, 4), "Hits@10": round(h10, 4), "Hits@50": round(h50, 4)}

    results = {
        "method": "IC-Weighted Ancestor-Closure Jaccard",
        "ic_corpus": "phenotype.hpoa all disease types aspect-P no-NOT",
        "data_version": "2026-06-23",
        "seed": 42,
        "n_train_diseases": len(train_ids),
        "n_test_diseases": n_test,
        "n_candidate_genes": n_genes,
        "n_terms_after_expansion": n_terms,
        "ic_stats": {
            "min": float(round(ic_arr.min(), 4)),
            "max": float(round(ic_arr.max(), 4)),
            "mean_nonzero": float(round(float(ic_arr[ic_arr > 0].mean()), 4)),
            "n_terms_with_ic_gt0": int((ic_arr > 0).sum()),
        },
        "elapsed_seconds": round(elapsed, 1),
        "metrics": metrics,
        "closure_baseline_metrics": closure_baseline,
        "exact_baseline_metrics": exact_baseline,
        "delta_vs_closure": {k: round(metrics[k] - closure_baseline[k], 4) for k in metrics},
        "delta_vs_exact":   {k: round(metrics[k] - exact_baseline[k], 4) for k in metrics},
        "rank_distribution": {
            k: {"count": v, "pct": round(v / n_test * 100, 1)}
            for k, v in rank_buckets.items()
        },
    }

    print("\n=== RESULTS ===")
    print(json.dumps(metrics, indent=2))
    print("\nDelta vs closure baseline:")
    print(json.dumps(results["delta_vs_closure"], indent=2))
    print("\nDelta vs exact-term baseline:")
    print(json.dumps(results["delta_vs_exact"], indent=2))
    print("\nRank distribution:")
    for bucket, v in rank_buckets.items():
        print(f"  {bucket:>8}: {v:4d}  ({v / n_test * 100:4.1f}%)")

    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    (OUT / "explanation_table.json").write_text(json.dumps(explanation_rows, indent=2))
    print(f"\nOutputs → {OUT}/", flush=True)

    return results


if __name__ == "__main__":
    main()
