# Novelty Assessment

This document is an internal, honest assessment of what the X+ extension of this study contributes, what it does not, and where it stands relative to the literature it cites. It is written in plain language for the supervisor and any reviewer who picks up the work mid-stream. Numbers below are the ones in `results/tables/` as of the 16–18 May 2026 pipeline run; if those change, this document needs to change with them.

## Executive summary

The X+ extension takes the original 23-project / 3-family / 5-baseline study and (i) adds three new dataset families (BugHunter, Liu GHPR JIT, Madeyski–Jureczko MJ12A) to reach 64 projects across six families, (ii) adds two targeted novelty inserts — a zero-shot TabPFN v2 baseline and a cross-family CP analysis — and (iii) tightens the statistical reporting with dual-anchor Friedman tests. It does not propose a new model, a new metric, or a new explanation framework. The contributions are scale, breadth, and honesty rather than methodological novelty. On that footing the work is a reasonable PROMISE 2026 submission; it is a clear stretch for ICSE/FSE/ASE without a methodological insert this paper does not have.

## What this paper contributes

1. **A six-family unified evaluation across 64 projects.** Identical preprocessing, identical nested-CV protocol, identical metric set, identical statistical pipeline. Three families (Jureczko, AEEEM, NASA) anchor the work in canonical SDP benchmarks. Three more (MJ12A, BugHunter, Liu GHPR JIT) extend the study to class-level Jureczko-style projects with process metrics (MJ12A, 20 projects), recent large class-level Java systems (BugHunter, 15 projects with two systems > 20 000 classes), and commit-level just-in-time prediction (JIT, 6 projects). The replication is reproducible from raw data download through final figures with deterministic seeds and family-prefixed dataset naming.

2. **An honest cross-family transfer (CFCP) result.** Of 30 directed (train family → test family) pairs, only three produce results after feature alignment: `mj12a→jureczko`, `jureczko→mj12a`, and `jit→bughunter`. The headline finding is structural rather than performance-based: metric-schema overlap, not model quality, is the binding constraint on cross-family transfer. Where the schemas overlap, the larger pool wins regardless of direction (`mj12a→jureczko` median AUC-PR 0.857 beats Jureczko's in-family LOPO baseline of 0.636 by +0.22). Where they do not, no model fits at all.

3. **A zero-shot foundation-model baseline (TabPFN v2) compared head-to-head with GBT on the 12 projects where it fits within a 24 GB unified-memory budget.** TabPFN wins on 8 of 12 (mean Δ = +0.004 AUC-PR, median +0.006; statistically indistinguishable at n=12). The per-project deltas correlate with project size (r = -0.41) and feature count (r = +0.52), consistent with TabPFN's small-data, feature-rich pretraining distribution. The result is reported with explicit limitations: 52 of 64 projects exceeded the 24 GB MPS budget, the comparison does not claim to extend to the BugHunter / JIT scale.

4. **Dual-anchor Friedman reporting for the feature-group omnibus.** On the original 23-dataset slice, the feature-group test produced p = 0.012 under an RF anchor and p = 0.092 under a GBT anchor — a brittle conclusion that single-anchor reporting would have erased. On 64 projects, both anchors clear significance comfortably (p = 1.2e-5 RF, p = 0.003 GBT), and the rank order ALL > STAT > SIZE is identical under both. We keep the dual-anchor reporting because the underlying dependence on a single judgement (which model defines "best") was real on the smaller sample and would have been hidden by a single-anchor headline.

5. **Engineering artefacts useful beyond this paper.** A loader that resolves cross-family CSV-stem collisions deterministically (the AEEEM/JIT `jdt` clash and the Jureczko/MJ12A `ant-1.7`/`camel-1.6`/`log4j-1.2`/`lucene-2.4`/`poi-3.0` clashes); a multi-anchor Friedman implementation that survives the JIT-orthogonal pivot collapse; size-gated SVM and TabPFN fall-backs that document compute boundaries instead of failing silently. The pipeline ships these as one reproducible Makefile.

## What this paper does not contribute

1. **A new method.** No new model, no new feature, no new explanation framework, no new evaluation metric. RF, GBT, LR, NB, SVM, TabPFN are off-the-shelf. SHAP is off-the-shelf. Friedman + Nemenyi + Wilcoxon + Cliff's δ are off-the-shelf. The MJ12A and BugHunter datasets were curated by other groups; we read them.

2. **A claim about TabPFN at scale.** The TabPFN comparison covers 12 of 64 projects, all under 1 000 raw rows. We do not claim TabPFN matches GBT on the BugHunter or JIT families; on the contrary, we explicitly disclose that TabPFN was excluded from those families for memory reasons. A workstation with ≥ 64 GB unified memory or a discrete CUDA GPU could close this gap; this paper does not. The finding is "competitive on small projects" rather than "TabPFN wins SDP."

3. **A general cross-family transfer claim.** CFCP returns results on 3 of 30 directed pairs. The other 27 pairs share fewer than two features after alignment, so we cannot say anything about them. We treat the sparsity as the finding rather than imputing or reframing it. Anyone reading the CFCP heatmap should see mostly empty cells; the empty cells are honest.

4. **A method-/line-level pivot.** The unit of analysis is class for the CK-style families, module for NASA, and commit for JIT. We do not predict at method or line level (e.g., Just-in-Time Quality Assurance per Kamei does, but we do not borrow that). The granularity heterogeneity is documented in threats-to-validity.

5. **A deep-learning baseline beyond TabPFN.** No MLP, no CNN, no transformer fine-tuning beyond TabPFN's zero-shot inference. An MLP was considered and excluded from scope.

6. **A SHAP redesign.** We extended SHAP to the JIT family (RF anchor on the JIT feature group) and contrasted the JIT rankings with the CK rankings, but the SHAP machinery itself is unchanged from the May-10 baseline.

## How the results compare with prior work

- **Lightweight vs. complex models.** Our finding that RF/GBT/LR are statistically indistinguishable under the Nemenyi CD (Friedman χ² = 61.98, p < 1e-6) is consistent with Fu & Menzies 2016 ("simple learners can match complex ones"), Ghotra et al.\ 2015 ("classification technique matters less than preprocessing"), and Tantithamthavorn et al.\ 2019 ("automated parameter optimisation effect sizes are smaller than commonly reported"). We do not extend that conclusion; we replicate it at a larger scale.

- **WP vs. CP gap.** Our median 21.7 % AUC-PR degradation matches the Hosseini et al.\ 2019 SLR meta-analysis range and is in line with Zimmermann et al.\ 2009. No surprise.

- **MJ12A → Jureczko transfer beats Jureczko in-family.** This is the closest thing to a novel quantitative result. We have not seen it reported elsewhere, though the broader observation that larger training pools help cross-project models has been made several times. The effect size (+0.22 AUC-PR) is large enough that it would survive a different anchor or metric; whether it survives a different statistical test (e.g., Wilcoxon paired across the 9 test projects with effect size) should be checked before claiming it formally.

- **TabPFN on SDP.** Hollmann et al.\ 2025 demonstrated TabPFN v2 on a broad set of small tabular tasks. Applying it to SDP is a natural extension that, to our knowledge, has not been reported with this metric set and this protocol. The finding "competitive at zero compute on small SDP projects, doesn't scale on consumer hardware" is incremental rather than transformative.

## Effect-size scrutiny

The fields below are the places a reviewer is most likely to push back, with our preemptive answer:

- *"You added BugHunter and MJ12A to inflate the dataset count without changing the methodology."* Defensible: the MJ12A family closes the canonical Jureczko gap on process metrics (the original paper noted PROC was AEEEM-only); BugHunter introduces the class-level scale at which RBF-SVM and TabPFN run out of compute, which is the basis for the threats-to-validity section. JIT is genuinely a different granularity. We are explicit that the lightweight-vs-complex conclusion does not require these families; the new families' value is in characterising the scaling boundary.

- *"Friedman χ² jumped from 17.76 to 61.98 — that just reflects more data."* Yes, almost certainly. The increase is consistent with the n = 64 vs n = 23 increase. We do not claim the increase as a new finding; we note that the conclusion now sits well clear of significance under both anchors.

- *"Your TabPFN coverage is so partial you cannot make any claim."* This is the strongest criticism. We agree the claim is restricted to small projects. We make no claim beyond what the 12 projects support. Trying to extrapolate would be the dishonest move.

- *"Cross-family transfer on 3 of 30 pairs is not a result."* Disagree: the structural reason (schema overlap is the bottleneck) is the result. Anyone trying CFCP without family-prefix-aware data hygiene will hit the same wall. Reporting it explicitly saves the next group a week of debugging.

- *"You're comparing models trained with different hyperparameter grids (SVM lighter on n > 5000, TabPFN no GridSearch)."* Documented in threats-to-validity. The alternative — silently giving SVM a singleton grid on small datasets too, or skipping SVM on large ones — is worse for transparency. The grids are conservative defaults, not advantageous to any particular baseline.

## Venue fit

**PROMISE 2026 — strong fit.** The contribution shape (scale, breadth, honest reporting, reproducible artefact) matches PROMISE's traditional appetite. The dual-anchor reporting, the family-prefixed naming, and the size-gated baselines are the kind of pipeline rigour PROMISE explicitly invites. The CFCP sparsity finding is the kind of "what does not work" result that PROMISE has historically welcomed.

**TSE / EMSE — possible fit if extended.** With one additional methodological insert (e.g., a hybrid trained-on-MJ12A predictor evaluated explicitly as a transfer model, or a workstation-class TabPFN run on all 64 projects with a proper power analysis), this could be a TSE/EMSE empirical study. As it stands the case is on the edge.

**ICSE / FSE / ASE — stretch with current scope.** These venues typically reward methodological novelty; this paper does not contribute a method. We would expect a desk reject at ICSE on novelty grounds. If pushed, the angle would need to be the CFCP-asymmetry result (MJ12A → Jureczko transfer beating in-family LOPO), pitched as a finding about training-pool size dominating schema-matched transfer — but that single result is not enough to carry an ICSE paper.

**MSR — adjacent fit.** The MSR repertoire of dataset and tool papers could accept the artefact-side of this work (the loader + reproducible pipeline + the disambiguated MJ12A/Jureczko/BugHunter/JIT joint table) as a dataset contribution. The empirical evaluation would be secondary in that framing.

## Recommended next steps before submission

1. Verify the `mj12a → jureczko` finding with a paired Wilcoxon across the nine test projects and report Cliff's δ; right now the headline number is a median, not a tested effect.
2. Re-run TabPFN on at least 5 of the larger projects (e.g., a CUDA-equipped workstation or a TabPFN-client API call) to bracket the size dependence with at least one data point above 5 000 samples.
3. Tighten the granularity-heterogeneity threats paragraph by quantifying how much of the model-level Friedman result is driven by within-family ranking vs.\ cross-family ranking.
4. Decide whether the 5 Jureczko-MJ12A name overlaps count as 5 datasets, 10 datasets, or somewhere in between; the current "treat as distinct" convention works for the paper but the supervisor should sign off explicitly.
5. Tighten the abstract sentence on TabPFN — the current wording ("matches GBT") is technically true on the 12 projects but invites overclaiming reads; one phrasing pass before submission would help.

## Bottom line

The X+ extension turns a competent 23-project replication into a competent 64-project replication with two well-scoped novelty inserts. It does not change the field. It does what it claims and is honest about what it does not. PROMISE 2026 is the natural home; anything beyond that requires methodological work that this paper deliberately scoped out.
