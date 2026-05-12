# SDR — Dataset expansion + targeted novelty (X+) design

**Status:** approved by user in brainstorming session 2026-05-11; ready for implementation plan
**Approach:** **X+** (pure addition + targeted novelty inserts)
**Repo:** https://github.com/cujoramirez/SDR  (branch: `main`)
**Working dir:** `/Users/gading/Documents/SDR-main`
**Platform:** macOS Apple Silicon M5 (10 cores, 24 GB, Python 3.12 in `sdp_research/.venv`)

---

## Overview

Extend the Software Defect Prediction (SDP) replication pipeline from 23 projects / 3 metric families to ~38-50 projects / 6 metric families by integrating three new dataset families. Re-run the full experimental pipeline including TabPFN zero-shot baselines and cross-family cross-project (CFCP) transfer experiments. Update the paper with new numbers and two new sections (TabPFN-vs-GBT with error analysis; CFCP cross-paradigm transfer). Produce a separate honest novelty / venue-fit assessment document. Commit and push to `main` as separate logical commits.

Three new families:

1. **Liu et al. ISSTA 2021 — GHPR** (just-in-time, commit-level). Source: https://github.com/ZZR0/ISSTA21-JIT-DP. 14 Kamei metrics.
2. **Ferenc et al. SQJ 2020 — BugHunter Unified Bug Dataset** (Java class-level). Sources: PROMISE / Zenodo.
3. **Madeyski & Jureczko SQJ 2015 — MJ12A "PropProjects"** (file/class-level with process metrics). Source: https://madeyski.e-informatyka.pl/tools/software-defect-prediction/ and `reproducer::Madeyski15EISEJ.PropProjects` R package.

---

## Key decisions (the four answers locked in this session)

| # | Question | Answer | Reasoning |
|---|----------|--------|-----------|
| 1 | Which "Mockus" dataset? | **Madeyski-Jureczko MJ12A** | Largest project count (~30+), pure PROC focus matches gap in current pipeline (only AEEEM has PROC currently), best PROMISE-derived process-metric superset. |
| 2 | JIT integration strategy | **New `JIT` feature group, same pipeline (orthogonal)** | Kamei commit-level metrics are conceptually different from CK static metrics. Orthogonal feature-group routing keeps Friedman tests defensible — no apples-to-oranges. |
| 3 | Re-run scope | **`make all` + `make gpu-tabpfn` + `make cfcp`** | TabPFN run gives the novelty assessment teeth with concrete numbers. Cost is ~90 min incremental beyond baseline. CFCP enables cross-paradigm transfer story. |
| 4 | `stats.py` best_model anchor | **Report both GBT and RF anchors** | The mechanism is real and reproducible — picking either alone is brittle. Two-anchor reporting is the honest framing. |

Overall architectural philosophy: **X+** = pure addition + two targeted novelty inserts (TabPFN vs GBT + CFCP), without gold-plating (no SHAP-on-MJ12A extension, no broader stats.py refactor).

---

## Section 1: Data layout, config, feature groups

### Directory additions

```
sdp_research/data/raw/
├── jureczko/      (existing, 9 CSVs)
├── aeeem/         (existing, 5 CSVs)
├── nasa/          (existing, 9 CSVs)
├── jit/           ← new, commit-level CSVs from ZZR0/ISSTA21-JIT-DP
├── bughunter/     ← new, class-level CSVs from PROMISE/Zenodo
└── mj12a/         ← new, file/class-level CSVs from Madeyski site or reproducer R package
```

### `src/config.py` additions (purely additive)

- New path constants: `JIT_RAW_DIR`, `BUGHUNTER_RAW_DIR`, `MJ12A_RAW_DIR`.
- New dataset lists: `JIT_DATASETS`, `BUGHUNTER_DATASETS`, `MJ12A_DATASETS` — populated from discovery during the first download then materialized for reproducibility.
- New URL base constants: `JIT_GITHUB_BASE`, `BUGHUNTER_BASE`, `MJ12A_BASE`. (Renamed from spec draft's `*_URL_TEMPLATE` — these are base URLs, not format strings, so `_BASE` is more accurate. The plan locked the final names.)
- New `JIT_FEATURES` list (the 14 Kamei metrics): `NS, NM, ND, LA, LD, LT, AGE, NUC, EXP, REXP, SEXP, NDEV, FIX, ENT`. Placed near existing `SIZE_FEATURES`/`STAT_FEATURES`/`PROC_FEATURES`.
- Extend `TARGET_COLUMN_CANDIDATES` with `defect`, `defective`, `buggy`, `contains_bug`. Also remove the pre-existing `Defective` entry, which is shadowed by the lowercase `defective` via case-insensitive matching in `preprocess.detect_target_column()`.
- Extend LOC column candidates with JIT-specific names (`LT` as the effort denominator for Recall@20%LOC).

### `src/features.py` — `get_feature_groups()` extension

Single function extended with three new `dataset_type` branches:

- `dataset_type == "jit"` → returns `{"SIZE": None, "STAT": None, "PROC": None, "JIT": <14 cols>, "ALL": <14 cols>}`. **Orthogonal:** JIT datasets contribute only to JIT/ALL rows in stats tables. Existing datasets never expose `JIT`.
- `dataset_type == "bughunter"` → SIZE + STAT candidates (mirrors Jureczko routing). PROC inspected after first download; enable if matched.
- `dataset_type == "mj12a"` → SIZE + STAT + PROC all three enabled. This is the family that fills the gap of "Jureczko-style projects with PROC available."

### Net feature-group matrix after integration

| Family | SIZE | STAT | PROC | JIT |
|---|---|---|---|---|
| jureczko (existing) | ✓ | ✓ | ✗ | ✗ |
| aeeem (existing) | ✗ | ✗ | ✓ | ✗ |
| nasa (existing) | ✓ | ✓ | ✗ | ✗ |
| jit (new) | ✗ | ✗ | ✗ | ✓ |
| bughunter (new) | ✓ | ✓ | verify after first download (likely ✗) | ✗ |
| mj12a (new) | ✓ | ✓ | ✓ | ✗ |

---

## Section 2: Pipeline behavior changes

### `src/experiments_wp.py` — `_load_all_datasets()` registration

Extend the family iteration loop (currently lines 355-359 in experiments_wp.py) with three new entries:

```python
for ds_dir, ds_type, names in [
    (JURECZKO_RAW_DIR, "jureczko", None),
    (AEEEM_RAW_DIR,    "aeeem",    None),
    (NASA_RAW_DIR,     "nasa",     None),
    (JIT_RAW_DIR,      "jit",      None),       # new
    (BUGHUNTER_RAW_DIR,"bughunter",None),       # new
    (MJ12A_RAW_DIR,    "mj12a",    None),       # new
]:
```

Add JIT-specific LOC candidates (`LT`, `LA`, `LD`) and `target_col` candidates (`contains_bug`, `buggy`, `defect`) to the column-detection loops.

### Per-dataset hygiene the loader needs

- **JIT:** drop string columns (commit hash, author email, timestamp). The existing `select_dtypes(exclude=["number"])` filter handles this, but log explicitly.
- **MJ12A:** keep **one version per project** (the latest release at time of dataset collection) to avoid version-leakage in LOPO-CP. Madeyski's dataset uses suffixed version names (e.g., `ant-1.7`, `ant-1.6`); pick the highest-version slug per project via natural version sort (`packaging.version.Version`). If a project has no versioned slug, keep the only file. If two slugs tie, prefer the larger row count.
- **BugHunter:** at download time, keep **class-granularity files only**; drop method-granularity and file-granularity. This slots BugHunter into the same SIZE/STAT pipeline as Jureczko.

### `src/experiments_cp.py` — LOPO-within-family CP and CFCP

- **LOPO-within-family auto-extends.** Existing `run_cross_project_lopo` iterates by `dataset_type`; new types `jit`, `bughunter`, `mj12a` become three new family groups automatically.
- **CFCP (cross-family CP)** auto-pairs every family with every other family. Going from 3 families → 6 families means 6×5 = **30 directed cross-family pairs** vs current 3×2 = 6. The Makefile target `make cfcp` already wires this.

### `src/stats.py` — multi-anchor feature-group test (Q4=C)

Around line 495, replace the single-anchor `best_model = ranks.median().idxmax()` with a two-anchor pattern: compute the Friedman feature-group test for *each* of the top-2 ranking models (one by mean, one by median). Emit two rows in `friedman_feature_ranks.csv` tagged `anchor_model=GBT` and `anchor_model=RF`. Visualizations and paper read both. ~8-10 LoC change, no API break.

### Files unchanged (per X+ scope)

- `src/preprocess.py` — column dtype handling already covers new families.
- `src/visualizations.py` — results CSVs are family-agnostic; new datasets picked up automatically.
- `src/models.py` — no model changes; TabPFN already bundled.
- `src/shap_analysis.py` — deliberately not extended to MJ12A/PROC (X+ scope decision).

### Tests to add

New files `tests/test_features_new_families.py` and `tests/test_loader_new_families.py`, plus extension of `tests/test_stats.py` (or new file):

- `test_jit_feature_group_orthogonal`: synthetic JIT-shaped DataFrame, assert `groups["JIT"]` populated and `groups["STAT"]`, `groups["SIZE"]`, `groups["PROC"]` are None.
- `test_jit_loader_drops_string_cols`: synthetic CSV with commit-hash/author columns, assert loader drops them.
- `test_mj12a_all_three_groups_available`: synthetic MJ12A-shaped DataFrame (CK + process metrics), assert SIZE/STAT/PROC/ALL all populated.
- `test_mj12a_latest_version_filter`: synthetic dir with `proj-1.0.csv`, `proj-1.4.csv`, `proj-2.1.csv` → assert only `proj-2.1.csv` is loaded.
- `test_bughunter_class_only_filter`: synthetic raw dir with class/method/file granularity CSVs → assert only class-granularity loaded.
- `test_bughunter_loads_with_target`: smoke test for column detection on a real BugHunter CSV after download (skipped if file missing).
- `test_stats_multi_anchor`: feed synthetic feature-group results with known rank pattern; assert two rows emitted with `anchor_model in {GBT, RF}` and the correct anchored p-values.

Target: pytest goes from 38 passed → 45 passed (7 new tests).

---

## Section 3: Run plan, outputs, runtime budget

### Sequential run order (each idempotent / incremental)

```
1. make data            → download 3 new families       (~30 min, mostly network)
2. make test            → 38 → 44+ tests pass            (~10 s)
3. make all             → WP + CP for 5 baselines       (~150 min)
4. make cfcp            → 30 cross-family pairs          (~75 min)
5. make gpu-tabpfn      → adds TabPFN to WP + CP CSVs   (~90 min, incremental)
6. make gpu-cfcp        → TabPFN on cross-family CP     (~30 min, new target)
7. make stats shap viz  → re-derive all tables/figures   (~2 min)
```

**Total wall clock estimate:** ~6 hours. Each step is crash-safe (results saved after every dataset). All experiment scripts have incremental mode via `completed_combos` keyed on `(dataset, feature_group, model)`.

### New Makefile target

`make gpu-cfcp` running `SDP_RUN_CFCP=1 SDP_ENABLE_TABPFN=1 python -m src.experiments_cp`. Cleaner than running the env-var command directly.

### Expected output diffs

| CSV | Before | After |
|---|---|---|
| `wp_results_raw.csv` | 23 ds × 4 grp × 5 mdl × 10 folds ≈ 4,600 rows | ~38-50 ds × variable groups × 6 mdl × 10 folds → ~10-12k rows |
| `wp_results_summary.csv` | ~460 rows | ~1100 rows |
| `cp_results_raw.csv` | ~520 rows | ~1400 rows |
| `cfcp_results_raw.csv` | 0 rows (never run) | ~5,400 rows |
| `friedman_feature_ranks.csv` | 1 row/p-value | 2 rows (GBT-anchor, RF-anchor) |
| `friedman_model_ranks.csv` | 4 rows (per feature group) | 4-5 rows (depending on JIT inclusion) |

New figures in `results/figures/`:
- `cfcp_heatmap.png` — 6×6 matrix of cross-family AUC-PR transfer.
- `tabpfn_vs_gbt_scatter.png` — per-project TabPFN AUC-PR vs GBT AUC-PR.
- `feature_group_anchor_comparison.png` — Friedman test under GBT vs RF anchors.

### Risks flagged

- **MJ12A download path.** The R-package data export might require a working R install; alternative is direct download from the SQJ paper's supplement. Verify a download path at implementation time and fall back if needed.
- **JIT row count.** GHPR has ~30k commits per project across ~10 projects. CV times scale with rows; per-project WP fold time could be 3-5× longer than for ~500-row Jureczko projects. The 150 min estimate above already pads for this. If it blows out, downsample to ~5k stratified rows per project and document the choice.
- **BugHunter URL stability.** PROMISE links sometimes rot. Verify URL at implementation time and fall back to the SQJ supplement.
- **TabPFN may underperform GBT.** If so, frame as "competitive at zero training cost" with error analysis (defect rate, dataset size, feature dimensionality vs win/loss). Null result with mechanism is still publishable.

---

## Section 4: Paper updates

### Data-driven updates (required by dataset addition)

- **Title:** `"23 Projects and Three Metric Families"` → `"{N} Projects and Four Metric Families"`. N is the actual count after MJ12A version-filtering and BugHunter class-only filtering (estimated 38-46). The "Four Metric Families" comes from adding JIT to SIZE/STAT/PROC.
- **Abstract numbers:** AUC-ROC/AUC-PR/F1/MCC/R@20/Popt@20 cell values; Friedman χ² value; WP-CP median drop; total experiment count (currently "3,200 within-project rows and 320 cross-project rows" — both will roughly double).
- **Dataset table** (typically Table 1): add new rows / family blocks; update family count from 3 → 6; add "Metric family origin" column if not present.
- **Methodology paragraph on feature groups:** add JIT group definition (14 Kamei metrics). Note JIT is orthogonal — only available on JIT family.
- **Threats to validity:** one sentence noting that JIT datasets are commit-level whereas the other five families are class/file-level, and Friedman tests run separately per feature group so the comparison is valid within-group but not across granularities.

### New content required by X+ commitments

- **TabPFN-vs-GBT subsection** (~3/4 to 1 page including error analysis). Per-family TabPFN AUC-PR vs GBT AUC-PR with win/tie/loss counts and Wilcoxon p-value. **Error analysis sub-table regardless of outcome:** per-project TabPFN-minus-GBT delta plotted against defect rate, dataset size, and feature dimensionality. If TabPFN wins → frame as "zero-shot foundation-model wins." If TabPFN loses → frame as "competitive at zero compute" with the mechanism (which projects, why) identified.
- **CFCP subsection** (~1/2 page + 1 figure). 6×5 table of median AUC-PR drops for cross-family transfer. Heatmap figure. Frame as "cross-paradigm transfer is uniformly harder than in-paradigm transfer, with file-level → JIT being the hardest (~X% drop)."
- **Feature-group test reporting (Q4=C).** Update existing claim from "Friedman feature-group p = 0.012" to a two-anchor formulation: "Friedman feature-group test (anchored on best mean-rank model GBT): p = X; (anchored on best median-rank model RF): p = Y." Honest framing of the brittleness.

### Stays unchanged

- Author block (Hazwinda Zaira, Bina Nusantara University)
- Methodology of nested CV / SMOTE / Wilcoxon / Cliff's δ
- Existing SHAP/RF/STAT/Jureczko analysis (X+ scope decision)
- Existing introduction and related work (light touch: add 1-2 references for new datasets)

### Bibitem additions

- Ferenc et al. (2020) BugHunter Unified Bug Dataset (SQJ)
- Madeyski & Jureczko (2015) "Which Process Metrics" (SQJ)
- Liu et al. (2021) JIT-Defects4J / GHPR (ISSTA)
- TabPFN bibitem already present (commit `d4ccca4`)

**Net paper-size change estimate:** current ~40 KB / ~15 pages → ~50-55 KB / ~17-18 pages.

---

## Section 5: Novelty assessment document + git workflow

### File path

`sdp_research/docs/novelty_assessment.md` (new directory; project currently has no `docs/`).

### Structure (~2000 words)

1. **Executive summary** (1 paragraph) — venue tier we honestly target, 2-3 strongest findings, honest "no, this doesn't clear ICSE main track" line if that's where the data lands.

2. **What the new run actually shows** — anchored on just-produced CSVs:
   - Headline per-model AUC-PR/MCC/R@20/Popt@20 across the new project count
   - TabPFN-vs-GBT outcome with error analysis (per-project scatter; defect rate × dataset size correlation with TabPFN advantage)
   - CFCP cross-paradigm transfer matrix and median drop
   - Feature-group test under both anchors (Q4=C honest reframing)
   - WP-vs-CP gap on the new families (is JIT harder than file-level CP?)

3. **Reference baselines comparison** — concrete numbers, not vibes:
   - Lessmann 2008 (10 datasets, 22 classifiers, WP only): we have ~40 datasets × 5-6 classifiers, WP+CP+CFCP. More scale, less classifier breadth, more rigor.
   - Ghotra 2015 (18 datasets, 21 classifiers, WP only): similar comparison.
   - Hosseini 2017 meta-analysis: they synthesized; we ran.
   - Yatish 2019 LDPB: we use their data + 3 more families.
   - Pornprasit 2021/22 line-level: they're at finer granularity than us.
   - Tantithamthavorn 2018 HPO: they focused on tuning; we use it as fixed methodology.

4. **Honest weaknesses** (brief listed 5; assess what survives):
   - ✅ JIT integration adds the just-in-time paradigm (partial resolution to brief weakness #4).
   - ✅ TabPFN activation addresses brief weakness #5 (no DL/transfer-learning baseline).
   - ⚠️ SHAP scope unchanged (still RF/STAT/Jureczko only) — explicitly chose not to extend in X+.
   - ⚠️ Feature-group effect remains marginal (Q4=C makes this honest but doesn't change the signal).
   - ❌ Still a replication-plus-scale study, not a novel method.

5. **Venue ladder with rationale**:
   - **Strong fit:** PROMISE 2026 — exact match for replication scope.
   - **Moderate fit:** MSR 2026 short paper, ESEM 2026, ICSME 2026.
   - **Patient submission:** EMSE / IST journal, SQJ.
   - **Stretch with current scope:** ICSE/FSE/ASE — would need at least one of the four levers the brief named. TabPFN error analysis at this scale is closest to lever (a) but isn't quite ICSE-novel alone.

6. **What would unlock the next tier** — concrete, costed next steps:
   - Line/method-level granularity (Pornprasit-style) — significant work.
   - New cost model combining Popt@20 with calibrated probabilities — moderate.
   - Hyperparameter-search-cost study (Tantithamthavorn angle on 6 families) — small, real contribution.
   - Pre-trained TabPFN finetuning if it loses zero-shot — moderate, novel for SDP.

7. **Recommendation** — single venue suggestion to submit to first, with rationale.

### Tone

"HONEST, NOT FLATTERING" per brief. **Avoid:** "comprehensive," "state-of-the-art," "first to," "unprecedented scale." **Use:** "competitive on N of M projects," "the effect did not survive RF anchoring," "this work does not contribute a new method."

### Git commit plan (separate logical commits to `main`)

```
1.  feat(data): integrate BugHunter Java class-level family
2.  feat(data): integrate Madeyski-Jureczko MJ12A (PROC for Jureczko)
3.  feat(data): integrate Liu GHPR JIT family + new JIT feature group
4.  feat(features): orthogonal JIT group in get_feature_groups
5.  test: add coverage for new family loaders + JIT feature routing
6.  feat(stats): multi-anchor reporting for feature-group Friedman test
7.  feat(makefile): add gpu-cfcp target
8.  feat(viz): add cfcp_heatmap, tabpfn_vs_gbt_scatter figures
9.  results: regenerate WP/CP/CFCP/TabPFN/stats/figures on 6 families
10. paper: update title, abstract, dataset table for 6-family scope
11. paper: add TabPFN-vs-GBT section with error analysis
12. paper: add CFCP cross-paradigm transfer section
13. paper: report feature-group test under both anchors (Q4=C)
14. docs: add novelty_assessment.md
```

All commits co-authored by Claude per existing convention. Push to `main` (per brief). No PR / branch workflow.

---

## Out of scope (X+ exclusions)

The following were considered and *deliberately excluded* to keep scope focused:

- **SHAP extension to MJ12A's PROC group.** Better coverage, not novelty. Reviewers expect this anyway; it doesn't change the venue.
- **Broader stats.py refactor.** Q4=C handles the one place anchor sensitivity matters. Going further is gold-plating.
- **MLP baseline (`make gpu-mlp`).** Small-data tabular is not MLP's strength; unlikely to beat GBT; won't move the assessment.
- **Family-registry refactor in `_load_all_datasets()` (option Y).** Pure addition is lower regression risk; can refactor later if family #7 comes up.
- **Multi-version MJ12A data.** Filtered to latest-version-per-project to avoid LOPO version-leakage.
- **Method/file-granularity BugHunter files.** Class-only for direct slot into existing pipeline.
- **Method-level / line-level prediction (Pornprasit-style).** Significant separate work; called out in novelty assessment as future direction.
- **New method or cost model.** Out of scope for this iteration; called out as ICSE-tier unlock.

---

## Open questions resolved this session

1. **Mockus dataset interpretation.** Zenodo 835534 ruled out (maintenance classification, not defect prediction). Madeyski-Jureczko MJ12A chosen over Moser Eclipse 2008.
2. **JIT integration architecture.** Orthogonal feature group, not merged into ALL/STAT.
3. **Re-run scope.** TabPFN included as 6th model. MLP excluded.
4. **`stats.py` best_model anchor.** Two-anchor reporting (GBT and RF).
5. **MJ12A version handling.** Latest version per project.
6. **TabPFN loss case.** Error analysis regardless of outcome; null result with mechanism is publishable.
7. **Paper edit scope.** Larger than "table + abstract" framing in brief; X+ adds two real sections (TabPFN + CFCP) plus methodology/threats updates.

---

## Reference URLs

- Repo: https://github.com/cujoramirez/SDR
- JIT data source: https://github.com/ZZR0/ISSTA21-JIT-DP
- MJ12A: https://madeyski.e-informatyka.pl/tools/software-defect-prediction/
- MJ12A R package: https://rdrr.io/cran/reproducer/man/Madeyski15EISEJ.PropProjects.html
- Yatish 2019 LDPB (current data backbone): used via awsm-research/Large-Defect-Prediction-Benchmark

---

**Next step:** invoke `superpowers:writing-plans` skill to produce a step-by-step implementation plan from this design.
