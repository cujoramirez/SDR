"""Gather all experimental results for the paper."""
import pandas as pd
import numpy as np

wp = pd.read_csv('results/tables/wp_results_summary.csv')
print('=== WP SUMMARY (mean AUC-PR by model, feature group) ===')
pivot = wp.pivot_table(values='auc_pr_mean', index='model', columns='feature_group', aggfunc='mean')
print(pivot.round(4).to_string())
print()

all_fg = wp[wp['feature_group']=='ALL']
print('=== MULTI-METRIC (ALL features, mean across datasets) ===')
for m in ['LR','RF','GBT','NB','SVM']:
    sub = all_fg[all_fg['model']==m]
    roc = sub['auc_roc_mean'].mean()
    pr = sub['auc_pr_mean'].mean()
    f1 = sub['f1_mean'].mean()
    mcc = sub['mcc_mean'].mean()
    ba = sub['balanced_accuracy_mean'].mean()
    rec = sub['recall_at_20pct_loc_mean'].mean()
    print(f'  {m}: ROC={roc:.4f} PR={pr:.4f} F1={f1:.4f} MCC={mcc:.4f} BA={ba:.4f} R@20={rec:.4f}')

print()
print('=== FEATURE GROUP COMPARISON (GBT model, mean across datasets) ===')
for fg in ['SIZE','STAT','PROC','ALL']:
    sub = wp[(wp['model']=='GBT') & (wp['feature_group']==fg)]
    if len(sub) > 0:
        print(f'  {fg} (n={len(sub)}): AUC-PR={sub["auc_pr_mean"].mean():.4f} +/- {sub["auc_pr_mean"].std():.4f}')

print()
print('=== CP RESULTS ===')
cp = pd.read_csv('results/tables/cp_results_raw.csv')
for m in ['LR','RF','GBT','NB','SVM']:
    sub = cp[(cp['model']==m) & (cp['feature_group']=='ALL')]
    print(f'  {m}: AUC-PR={sub["auc_pr"].mean():.4f} +/- {sub["auc_pr"].std():.4f}, AUC-ROC={sub["auc_roc"].mean():.4f}')

print()
print('=== WP vs CP COMPARISON ===')
wpcp = pd.read_csv('results/tables/wp_vs_cp_stats.csv')
print(wpcp.to_string(index=False))

print()
print('=== FRIEDMAN MODEL RANKS ===')
fm = pd.read_csv('results/tables/friedman_model_ranks.csv')
print(fm.to_string(index=False))

print()
print('=== FRIEDMAN FEATURE RANKS ===')
ff = pd.read_csv('results/tables/friedman_feature_ranks.csv')
print(ff.to_string(index=False))

print()
print('=== RANKING TABLE (top 20) ===')
rt = pd.read_csv('results/tables/ranking_table.csv')
print(rt.head(20).to_string(index=False))

print()
print('=== MODEL COMPARISON STATS (ALL features, significant) ===')
mc = pd.read_csv('results/tables/model_comparison_stats.csv')
sig = mc[(mc['feature_group']=='ALL') & (mc['significant']==True)]
print(sig[['model_a','model_b','mean_a','mean_b','p_value','cliff_delta','magnitude','winner']].to_string(index=False))

print()
print('=== FEATURE GROUP STATS ===')
fg = pd.read_csv('results/tables/feature_group_stats.csv')
print(fg[['feature_group_a','feature_group_b','mean_a','mean_b','p_value','significant','cliff_delta','magnitude','winner']].to_string(index=False))

print()
print('=== DATASET SUMMARY ===')
wp_raw = pd.read_csv('results/tables/wp_results_raw.csv')
for ds in sorted(wp_raw['dataset'].unique()):
    sub = wp_raw[wp_raw['dataset']==ds].iloc[0]
    n = sub['n_train'] + sub['n_test']
    dr = (sub['defect_rate_train'] + sub['defect_rate_test']) / 2
    print(f'  {ds}: ~{int(n)} rows, defect_rate~{dr:.2%}')

print()
print('=== BASELINE ===')
bl = pd.read_csv('results/tables/wp_baseline.csv')
print(f'  DummyStratified mean AUC-PR: {bl["auc_pr"].mean():.4f}')
print(f'  DummyStratified mean AUC-ROC: {bl["auc_roc"].mean():.4f}')
