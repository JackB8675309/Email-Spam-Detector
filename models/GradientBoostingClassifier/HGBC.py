#
#Author: Jack Bettey
#Created: 24/11/26
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    precision_recall_curve, ConfusionMatrixDisplay, PrecisionRecallDisplay,
)
HERE = Path(__file__).resolve().parent / "reports"
DATA = Path(__file__).resolve().parents[2] / "data" / "raw" / "email_phishing_data.csv"

emails = pd.read_csv(DATA).dropna().drop_duplicates()
print(emails.shape)
print(emails["label"].value_counts())

w = emails["num_words"].clip(lower=1)
emails["unique_ratio"]    = emails["num_unique_words"] / w #442
emails["stopword_ratio"]  = emails["num_stopwords"] / w #437
emails["spelling_ratio"]  = emails["num_spelling_errors"] / w #453
emails["links_per_word"]  = emails["num_links"] / w #455
emails["urgent_per_word"] = emails["num_urgent_keywords"] / w #450
emails["has_link"]        = (emails["num_links"] > 0).astype(int) #467
emails["has_email_addr"]  = (emails["num_email_addresses"] > 0).astype(int) #467
emails["log_words"]       = np.log1p(emails["num_words"]) #467

X = emails.drop(columns=["label"])
y = emails["label"]

#train 60%, validation 20%, test 20%

X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, random_state = 67, stratify = y)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size = 0.25, random_state = 67, stratify = y_tmp)

def recall_at_fpr(y_true, probs, cap = 0.02):
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    thr = np.quantile(probs[y_true == 0], 1 - cap)
    return (probs[y_true == 1] > thr).mean()

def threshold_for_fp_limit(y_true, probs, max_fp_per_1000 = 25, headroom = 0.8):
    cap = max_fp_per_1000 / 1000 * headroom
    legit = np.asarray(probs)[np.asarray(y_true) == 0]
    return float(np.quantile(legit, 1 - cap))

def val_score(model):
    model.fit(X_train, y_train)
    return average_precision_score(y_val, model.predict_proba(X_val)[:, 1])

# learning rate

best_lr, best_s = None, -1
for lr in [0.03, 0.05, 0.08, 0.1]:
    s = val_score(HistGradientBoostingClassifier(learning_rate = lr, max_iter = 500, class_weight = None, random_state = 67))
    print("learning_rate", lr, "->", round(s, 4))
    if s > best_s:
        best_lr, best_s = lr, s

#tree size

best_leaves, best_s = None, -1
for leaves in [8, 15, 31, 63, 127, 255, 511]:
    s = val_score(HistGradientBoostingClassifier(learning_rate=best_lr, max_iter = 500, max_leaf_nodes=leaves, class_weight = None, random_state = 67))
    print("max_lef_nodes", leaves, "->", round(s, 4))
    if s > best_s:
        best_leaves, best_s = leaves, s
print("Best settings -> learning_rate:", best_lr, "| max_leaf_nodes:", best_leaves)

HGBC = HistGradientBoostingClassifier(learning_rate = best_lr, max_iter = 500, max_leaf_nodes = best_leaves,class_weight = None, random_state = 67)
HGBC.fit(X_train, y_train)

val_probs = HGBC.predict_proba(X_val)[:, 1]
print("Val PR-AUC:", round(average_precision_score(y_val, val_probs), 4), "| chance level:", round(y_val.mean(), 4))

cap = 0.05
#use these capacities for different results:
#   0.70: 99% class 0 precision and 99% class 1 recall
#   0.05: 96% class 0 precision and 95% class 0 recall

legit_val = val_probs[y_val.values == 0]
threshold = float(np.quantile(legit_val, 1 - cap))
print("Chosen threshold:", round(float(threshold), 4))

HERE.mkdir(exist_ok=True)
joblib.dump({"model": HGBC, "threshold": threshold}, HERE / "hgbc.joblib")

test_probs = HGBC.predict_proba(X_test)[:, 1]
y_pred = (test_probs >= threshold).astype(int)
print("Test PR-AUC:", round(average_precision_score(y_test, test_probs), 4), "| chance level:", round(y_test.mean(), 4))
print(classification_report(y_test, y_pred, digits=3))

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")
print("False positive rate:", round(fp / (fp + tn), 4))
print("Legit emails flagged per 1,000:", round(1000 * fp / (fp + tn), 1))

# Testing to find optimal sizes, trainings, ratios, and capacities
# def eval_cols(cols):
#     m = HistGradientBoostingClassifier(learning_rate=best_lr, max_iter=500, max_leaf_nodes=best_leaves, class_weight="balanced", random_state=67)
#     m.fit(X_train[cols], y_train)
#     return recall_at_fpr(y_val, m.predict_proba(X_val[cols])[:, 1], cap=cap)

# # all_cols = list(X_train.columns)
# raw_cols = ["num_words", "num_unique_words", "num_stopwords", "num_links", "num_unique_domains", "num_email_addresses", "num_spelling_errors", "num_urgent_keywords"]
# ratio_cols = ["unique_ratio", "stopword_ratio", "spelling_ratio", "links_per_word", "urgent_per_word"]

# print("raw counts only:", round(eval_cols(raw_cols), 3))
# print("engineered only:", round(eval_cols([c for c in all_cols if c not in raw_cols]), 3))
# print("all features:   ", round(eval_cols(all_cols), 3))
# for c in ratio_cols:
#     print("without", c, "->", round(eval_cols([x for x in all_cols if x != c]), 3))

# r = tp / (tp + fn)       # recall
# f = fp / (fp + tn)       # false positive rate
# for share in [0.005, 0.0132, 0.05, 0.10, 0.30]:
#     prec = r * share / (r * share + f * (1 - share))
#     print(f"phishing = {share:.2%} of mail -> precision {prec:.3f}")

# for cw in [None, {0: 1, 1: 5}, {0: 1, 1: 10}, {0: 1, 1: 20}, "balanced"]:
#     s = val_score(HistGradientBoostingClassifier(learning_rate=best_lr, max_iter = 500, max_leaf_nodes=best_leaves, class_weight=cw, random_state=67))
#     print("class_weight", cw, "->", round(s, 4))

# for c in [0.01, 0.02, 0.05, 0.10]:
#     print("cap", c, "-> validation recall", round(recall_at_fpr(y_val, val_probs, cap=c), 3))

#Claude generated: charts saved to /Users/jackbettey/Email-Spam-Detector/reports

REPORTS = Path(__file__).resolve().parents[2] / "reports"
REPORTS.mkdir(exist_ok=True)

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE = "#2a78d6"

def new_fig(title, subtitle=None, size=(7, 4.6)):
    fig, ax = plt.subplots(figsize=size, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="semibold", pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=INK2, fontsize=9)
    return fig, ax

def save(fig, name):
    fig.savefig(REPORTS / name, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

def chart_pr_curve():
    prec_c, rec_c, _ = precision_recall_curve(y_test, test_probs)
    chance = y_test.mean()
    fig, ax = new_fig("Precision vs recall (test set)",
                      f"PR-AUC {average_precision_score(y_test, test_probs):.3f}; chance level is {chance:.3f}")
    ax.plot(rec_c, prec_c, color=BLUE, linewidth=2, solid_capstyle="round")
    ax.axhline(chance, color=MUTED, linewidth=1)
    ax.text(0.99, chance + 0.015, "chance (random flagging)", color=MUTED, fontsize=8, ha="right")
    op_r, op_p = tp / (tp + fn), tp / (tp + fp)
    ax.plot([op_r], [op_p], "o", color=BLUE, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.annotate(f"chosen threshold\nrecall {op_r:.0%}, precision {op_p:.0%}", (op_r, op_p),
                xytext=(10, 14), textcoords="offset points", color=INK2, fontsize=9)
    ax.set_xlabel("Recall (share of phishing caught)", color=INK2)
    ax.set_ylabel("Precision (share of flags that are phishing)", color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "pr_curve.png")

def chart_recall_vs_fp():
    caps = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
    rec_v = [recall_at_fpr(y_val, val_probs, cap=cp) for cp in caps]
    x = [cp * 1000 for cp in caps]
    fig, ax = new_fig("Phishing caught vs legit emails flagged", "validation set; each point is one threshold")
    ax.plot(x, rec_v, color=BLUE, linewidth=2, marker="o", markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2)
    ax.axvline(25, color=MUTED, linewidth=1)
    ax.text(26, 0.02, "25 per 1,000 goal", color=MUTED, fontsize=8)
    if cap in caps:
        i = caps.index(cap)
        ax.annotate(f"current cap: {rec_v[i]:.0%} caught", (x[i], rec_v[i]), xytext=(8, -16),
                    textcoords="offset points", color=INK2, fontsize=9)
    ax.set_xlabel("Legit emails flagged per 1,000", color=INK2)
    ax.set_ylabel("Phishing caught (recall)", color=INK2)
    ax.set_ylim(0, 1)
    save(fig, "recall_vs_false_positives.png")

def chart_confusion():
    cm = np.array([[tn, fp], [fn, tp]])
    shares_cm = cm / cm.sum(axis=1, keepdims=True)      # color by row share so the small phishing row is visible
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#cde2fb", "#256abf", "#0d366b"])
    fig, ax = plt.subplots(figsize=(5.2, 4.6), facecolor=SURFACE)
    ax.imshow(shares_cm, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{shares_cm[i, j]:.1%} of row", ha="center", va="center",
                    color="#ffffff" if shares_cm[i, j] > 0.5 else INK, fontsize=11)
    ax.set_xticks([0, 1], ["predicted legit", "predicted phishing"], color=INK2)
    ax.set_yticks([0, 1], ["actually legit", "actually phishing"], color=INK2)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"Confusion matrix (test set, threshold {threshold:.3f})", loc="left",
                 color=INK, fontsize=12, fontweight="semibold", pad=10)
    save(fig, "confusion_matrix.png")

def chart_precision_vs_prevalence():
    rec_t, fpr_t = tp / (tp + fn), fp / (fp + tn)
    xs = np.linspace(0.002, 0.30, 200)
    ys = rec_t * xs / (rec_t * xs + fpr_t * (1 - xs))
    fig, ax = new_fig("Precision depends on how common phishing is",
                      "same model and threshold; only the phishing share of mail changes")
    ax.plot(xs * 100, ys, color=BLUE, linewidth=2)
    for share, label in [(0.0132, "original data, 1.3%"), (float(y_test.mean()), "this test set, 3.0%")]:
        pv = rec_t * share / (rec_t * share + fpr_t * (1 - share))
        ax.plot([share * 100], [pv], "o", color=BLUE, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(f"{label}: {pv:.0%}", (share * 100, pv), xytext=(10, -14),
                    textcoords="offset points", color=INK2, fontsize=9)
    ax.set_xlabel("Phishing share of all mail (%)", color=INK2)
    ax.set_ylabel("Precision (share of flags that are phishing)", color=INK2)
    ax.set_ylim(0, 1)
    save(fig, "precision_vs_prevalence.png")

def chart_feature_importance():
    imp = permutation_importance(HGBC, X_val, y_val, scoring="average_precision", n_repeats=5, random_state=67)
    vals = pd.Series(imp.importances_mean, index=X_val.columns).sort_values()
    fig, ax = new_fig("Which features matter", "drop in PR-AUC when a feature is shuffled (validation set)", size = (7, 5.5))
    ax.barh(vals.index, vals.values, height = 0.5, color = BLUE)
    ax.grid(axis="y", visible=False)
    for name, v in list(vals.items())[-3:]:
        ax.text(v, name, f" {v:.3f}", va="center", color=INK2, fontsize=9)
    ax.set_xlabel("Drop in PR-AUC", color=INK2)
    save(fig, "feature_importance.png")

chart_pr_curve()
chart_recall_vs_fp()
chart_confusion()
chart_precision_vs_prevalence()
chart_feature_importance()          # slowest one
print("Charts saved to", REPORTS)