# IC-Weighted Ancestor-Closure Jaccard — HPO Phenotype-to-Gene Ranking

**Flywheel node**: `2bb76e19-5587-504f-96f4-27c3ca5dd633`  
**Campaign root**: `23a0ab07-7efe-5683-aa96-8886749c682a`  
**Status**: GREEN — hypothesis confirmed

## What this does

Ranks candidate genes for a query disease by IC-weighted ancestor-closure Jaccard similarity between the disease's HPO phenotype terms and each gene's associated HPO terms.

**Method**: Expand both query and gene profiles to ancestor closure (transitive is-a ancestors), then compute weighted Jaccard where each term is weighted by its Information Content:

```
IC(t) = -log2(freq(t) / N_diseases)
freq(t) = # diseases (all types, aspect P, no NOT) with t in ancestor-expanded HPO set
Weighted-Jaccard(Q, G) = Σ_{t∈Q∩G} IC(t) / Σ_{t∈Q∪G} IC(t)
```

## Results

| Method | MRR | Hits@1 | Hits@5 | Hits@10 | Hits@50 |
|---|---|---|---|---|---|
| **IC-Weighted Closure (this)** | **0.1506** | **0.1007** | **0.1925** | **0.2410** | **0.3970** |
| Ancestor-Closure Jaccard | 0.1404 | 0.0970 | 0.1813 | 0.2157 | 0.3343 |
| Exact-term Jaccard (baseline) | 0.1167 | 0.0739 | 0.1522 | 0.1993 | 0.3493 |
| Plain IC-Jaccard (REFUTED) | 0.0530 | — | — | — | — |

**vs closure**: MRR +7.3%, Hits@50 +18.8% — fixes the Hits@50 regression  
**vs exact baseline**: MRR +29%, Hits@50 +13.6% — improves on all metrics

## Hypothesis confirmed

- IC-weighting suppresses uninformative common ancestors (e.g. HP:0000118) that diluted closure scores
- Unlike plain IC-Jaccard (REFUTED), the ancestor-expanded profiles keep informative intermediate terms even after leave-disease-out correction, so IC-weighting has signal to work with

## Data

- HPO 2026-06-23 (`phenotype.hpoa`, `phenotype_to_genes.txt`, `hp.obo`)
- 80/20 leave-disease-out split, seed=42 (identical to baseline)
- 1,340 test OMIM diseases, 5,267 candidate genes

## Reproduce

```bash
# Download HPO data (2026-06-23)
mkdir -p data
curl -fsSL -o data/hp.obo "https://purl.obolibrary.org/obo/hp/releases/2026-06-23/hp.obo"
curl -fsSL -o data/phenotype.hpoa "https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa"
curl -fsSL -o data/phenotype_to_genes.txt "https://purl.obolibrary.org/obo/hp/hpoa/phenotype_to_genes.txt"

pip install numpy

python3 hpo-ic-closure-jaccard/run_ic_closure_jaccard.py
```

Runtime: ~19 seconds on 4 vCPU / 8 GB RAM (no GPU needed).

## Guardrail

Strictly non-diagnostic. Public data only. No patient data used.
