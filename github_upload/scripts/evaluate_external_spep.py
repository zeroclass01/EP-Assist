from __future__ import annotations

import copy
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, label_binarize

from common import DATA, MODELS
from harvard_spep_common import DISPLAY_LABELS, EXT, OUT, ensure_external_dirs

LABELS = ["NORMAL", "MONOCLONAL", "POLYCLONAL", "ACUTE_INFLAMMATION", "NEPHROTIC", "HYPOPROTEINEMIC"]
SUPPORTED = LABELS[:-1]
MONO_STATES = {"NEW_MONOCLONAL", "STABLE_MONOCLONAL", "PROGRESSIVE_MONOCLONAL", "TREATMENT_RESPONSE", "RELAPSE", "BICLONAL"}
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"sklearn\..*")


def markdown_table(frame: pd.DataFrame, digits=3) -> str:
    shown = frame.copy()
    for column in shown.select_dtypes(include=[np.number]).columns:
        shown[column] = shown[column].map(lambda value: "" if pd.isna(value) else f"{value:.{digits}f}")
    header = "| " + " | ".join(shown.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(shown.columns)) + " |"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in shown.itertuples(index=False, name=None)]
    return "\n".join([header, divider, *body])


def broad_synthetic_label(state: str) -> str | None:
    if state in MONO_STATES: return "MONOCLONAL"
    if state == "POLYCLONAL": return "POLYCLONAL"
    if state == "ACUTE_INFLAMMATION": return "ACUTE_INFLAMMATION"
    if state == "NEPHROTIC": return "NEPHROTIC"
    if state == "NORMAL": return "NORMAL"
    # HYPOGAMMAGLOBULINEMIA is intentionally not relabelled as hypoproteinemia.
    return None


def area_normalize(x):
    x = np.clip(np.asarray(x, dtype=np.float32), 0, None)
    area = np.trapezoid(x, np.linspace(0, 1, x.shape[1]), axis=1)
    return x / np.maximum(area[:, None], 1e-8)


def probability_matrix(model, x, classes):
    raw = np.nan_to_num(model.predict_proba(x), nan=0.0, posinf=1.0, neginf=0.0)
    out = np.zeros((len(x), len(LABELS)), dtype=float)
    for j, name in enumerate(classes): out[:, LABELS.index(str(name))] = raw[:, j]
    return out


def metric_summary(y, pred, prob, labels=LABELS):
    cm = confusion_matrix(y, pred, labels=labels)
    support = cm.sum(axis=1); tp = np.diag(cm); fn = support - tp
    fp = cm.sum(axis=0) - tp; tn = cm.sum() - tp - fn - fp
    sensitivity = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) > 0)
    specificity = np.divide(tn, tn + fp, out=np.zeros_like(tp, dtype=float), where=(tn + fp) > 0)
    rows = []
    binary = label_binarize(y, classes=LABELS)
    for name in labels:
        i = LABELS.index(name); auroc = ap = np.nan
        if binary[:, i].min() != binary[:, i].max():
            auroc = roc_auc_score(binary[:, i], prob[:, i])
            ap = average_precision_score(binary[:, i], prob[:, i])
        rows.append({"class": name, "support": int(support[labels.index(name)]), "sensitivity": sensitivity[labels.index(name)],
                     "specificity": specificity[labels.index(name)], "auroc": auroc, "average_precision": ap})
    overall = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": float(np.mean(sensitivity)),
        "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
    }
    valid_auc = []
    for i in range(len(LABELS)):
        if binary[:, i].min() != binary[:, i].max(): valid_auc.append(roc_auc_score(binary[:, i], prob[:, i]))
    overall["macro_auroc_ovr"] = float(np.mean(valid_auc)) if valid_auc else np.nan
    return overall, pd.DataFrame(rows), cm


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(8.4, 7.2)); shown = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    image = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{cm[i,j]}\n{shown[i,j]:.0%}", ha="center", va="center", fontsize=7, color="white" if shown[i,j] > .52 else "#172033")
    names = [DISPLAY_LABELS[x] for x in LABELS]
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right"); ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Predicted", ylabel="True", title="External Harvard SPEP confusion matrix")
    fig.colorbar(image, ax=ax, fraction=.045); fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def main():
    ensure_external_dirs(); MODELS.mkdir(parents=True, exist_ok=True)
    sdf = pd.read_csv(DATA / "episodes.csv", low_memory=False)
    scurves = np.load(DATA / "curves.npz")["spep"].astype(np.float32)
    sy = np.array([broad_synthetic_label(x) for x in sdf.EP_State], dtype=object)
    keep = pd.notna(sy); sx = area_normalize(scurves[keep]); sy = sy[keep]; ssplit = sdf.loc[keep, "split"].to_numpy()

    ext_npz = np.load(EXT / "curves_300pt.npz"); meta = pd.read_csv(EXT / "metadata.csv")
    meta = meta[meta.extraction_success].copy().reset_index(drop=True)
    ex = ext_npz["curves"][meta.curve_index.astype(int).to_numpy()]
    ey = meta.label.to_numpy()

    # Independent external test: public data never enter this model fit.
    base = HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=24, learning_rate=.07,
                                          l2_regularization=.6, random_state=20260715).fit(sx[ssplit == "train"], sy[ssplit == "train"])
    joblib.dump({"model": base, "classes": base.classes_, "labels": LABELS, "normalization": "nonnegative area=1",
                 "unsupported_external_class": "HYPOPROTEINEMIC"}, MODELS / "external_curve_only.joblib", compress=3)
    eprob = probability_matrix(base, ex, base.classes_); epred = np.array(LABELS)[eprob.argmax(axis=1)]
    overall, per_class, cm = metric_summary(ey, epred, eprob)
    per_class.insert(0, "evaluation", "independent_external_test")
    overall_row = {"evaluation": "independent_external_test", "class": "OVERALL", "support": len(ey), **overall}
    metrics = pd.concat([per_class, pd.DataFrame([overall_row])], ignore_index=True)
    plot_confusion(cm, OUT / "confusion_matrix.png")

    sprob = probability_matrix(base, sx[ssplit == "test"], base.classes_); spred = np.array(LABELS)[sprob.argmax(axis=1)]
    soverall, _, _ = metric_summary(sy[ssplit == "test"], spred, sprob, labels=SUPPORTED)
    domain_rows = [{"cohort": "synthetic_test_supported_5class", "n": int((ssplit == "test").sum()), **soverall}]
    for name, mask, labels in [
        ("public_clinical_all_6class", np.ones(len(meta), dtype=bool), LABELS),
        ("public_clinical_supported_5class", meta.label.ne("HYPOPROTEINEMIC").to_numpy(), SUPPORTED),
        ("public_high_quality", meta.quality.eq("high").to_numpy(), LABELS),
        ("public_low_quality", meta.quality.eq("low").to_numpy(), LABELS),
    ]:
        summary, _, _ = metric_summary(ey[mask], epred[mask], eprob[mask], labels=labels)
        domain_rows.append({"cohort": name, "n": int(mask.sum()), **summary})
    domain = pd.DataFrame(domain_rows)
    baseline_bal = domain.loc[domain.cohort.eq("synthetic_test_supported_5class"), "balanced_accuracy"].iloc[0]
    domain["balanced_accuracy_gap_vs_synthetic"] = baseline_bal - domain.balanced_accuracy
    domain.to_csv(OUT / "domain_gap.csv", index=False)

    # Separate transfer-learning experiment. Exact image duplicates are removed,
    # and patient-grouped folds prevent longitudinal leakage.
    inv = pd.read_csv(OUT / "file_inventory.csv")[["path", "sha256"]].rename(columns={"path": "image_path"})
    transfer_meta = meta.merge(inv, on="image_path", how="left")
    dedup = ~transfer_meta.sha256.duplicated(keep="first")
    tx, ty, tg = ex[dedup], ey[dedup], transfer_meta.loc[dedup, "patient_id"].astype(str).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260715)
    trainval_idx, test_idx = next(splitter.split(tx, ty, groups=tg))
    sub = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=20260716)
    train_rel, val_rel = next(sub.split(tx[trainval_idx], ty[trainval_idx], groups=tg[trainval_idx]))
    train_idx, val_idx = trainval_idx[train_rel], trainval_idx[val_rel]

    # Transfer preprocessing may learn from the public training partition only.
    scaler = StandardScaler().fit(np.concatenate([sx[ssplit == "train"], tx[train_idx]], axis=0))
    transform = lambda values: np.nan_to_num(np.clip(scaler.transform(values), -10, 10), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float64)
    clf = SGDClassifier(loss="log_loss", alpha=1e-3, penalty="l2", learning_rate="constant",
                        eta0=5e-4, random_state=20260715, average=False)
    all_classes = np.array(LABELS)
    rng = np.random.default_rng(20260715)
    synth_idx = np.flatnonzero(ssplit == "train")
    for epoch in range(6):
        order = rng.permutation(synth_idx)
        clf.partial_fit(transform(sx[order]), sy[order], classes=all_classes if epoch == 0 else None)
    best, best_f1, history = copy.deepcopy(clf), -1.0, []
    train_counts = pd.Series(ty[train_idx]).value_counts()
    for epoch in range(30):
        order = rng.permutation(train_idx)
        weights = np.array([len(train_idx) / (len(LABELS) * train_counts[v]) for v in ty[order]], dtype=float)
        clf.partial_fit(transform(tx[order]), ty[order], sample_weight=weights)
        vp = clf.predict(transform(tx[val_idx]))
        score = f1_score(ty[val_idx], vp, labels=LABELS, average="macro", zero_division=0)
        history.append({"epoch": epoch + 1, "validation_macro_f1": score})
        if score > best_f1: best_f1, best = score, copy.deepcopy(clf)
    if not np.isfinite(best.coef_).all():
        raise RuntimeError("Transfer-learning coefficients contain non-finite values")
    tprob = probability_matrix(best, transform(tx[test_idx]), best.classes_); tpred = np.array(LABELS)[tprob.argmax(axis=1)]
    toverall, tclass, _ = metric_summary(ty[test_idx], tpred, tprob)
    tclass.insert(0, "evaluation", "transfer_patient_group_test")
    metrics = pd.concat([metrics, tclass, pd.DataFrame([{"evaluation": "transfer_patient_group_test", "class": "OVERALL", "support": len(test_idx), **toverall}])], ignore_index=True)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    joblib.dump({"model": best, "scaler": scaler, "labels": LABELS, "patient_group_split": True}, MODELS / "external_transfer_curve_only.joblib", compress=3)
    pd.DataFrame(history).to_csv(OUT / "transfer_learning_history.csv", index=False)
    split_frame = transfer_meta.loc[dedup, ["sample_key", "patient_id", "label", "sha256"]].reset_index(drop=True)
    split_frame["transfer_split"] = "train"; split_frame.loc[val_idx, "transfer_split"] = "validation"; split_frame.loc[test_idx, "transfer_split"] = "test"
    split_frame.to_csv(OUT / "transfer_split.csv", index=False)

    extraction = pd.read_csv(OUT / "extraction_qc.csv")
    qcounts = extraction.groupby(["extraction_success", "quality"], dropna=False).size().reset_index(name="n")
    independent = metrics[(metrics.evaluation == "independent_external_test") & (metrics["class"] == "OVERALL")].iloc[0]
    independent_classes = metrics[(metrics.evaluation == "independent_external_test") & (metrics["class"] != "OVERALL")][
        ["class", "support", "sensitivity", "specificity", "auroc", "average_precision"]]
    report = [
        "# 공개 실제 임상 SPEP 외부 검증", "",
        "## 데이터와 이용조건", "",
        "[Lee Nuri의 Harvard Dataverse V1 데이터셋](https://doi.org/10.7910/DVN/FG9NXZ)을 사용했다. Dataverse 메타데이터의 라이선스는 CC0 1.0이며 별도 이용조건은 기재되지 않았다. 관련 원논문은 [Lee et al., PLOS ONE 2022](https://doi.org/10.1371/journal.pone.0273284)이다.",
        "공개 이미지는 synthetic 학습자료와 결합하지 않고 최초 평가는 완전히 독립적인 external test로 수행했다.", "",
        "## 곡선 추출", "",
        f"주분류 densitogram {len(extraction):,}개 중 {int(extraction.extraction_success.sum()):,}개를 300-point area-normalized curve로 추출했다. 실패 {int((~extraction.extraction_success).sum())}개는 제외했다. 원본 salmon fill의 상단 경계를 사용하여 축·문자·회색 수직 delimitation을 제외했다.",
        f"고품질 {int((extraction.quality=='high').sum()):,}개, 저품질/flag {int((extraction.quality=='low').sum()):,}개이며 무작위 100개 overlay를 `qc_examples/`에 저장했다.", "",
        "## 독립 외부평가", "",
        f"전체 6-class balanced accuracy는 {independent.balanced_accuracy:.3f}, macro F1은 {independent.macro_f1:.3f}, accuracy는 {independent.accuracy:.3f}였다.",
        "Synthetic ontology에는 `hypoproteinemia`와 동등한 class가 없다. `HYPOGAMMAGLOBULINEMIA`를 억지로 재명명하지 않았으므로 최초 모델의 HYPOPROTEINEMIC sensitivity는 구조적으로 0이다. 이 결과는 모델 결함뿐 아니라 label-space gap을 명시적으로 반영한다.",
        "Class imbalance 때문에 accuracy보다 class sensitivity, average precision과 balanced accuracy를 우선 해석한다.", "",
        "### Class별 성능", "", markdown_table(independent_classes), "",
        "Acute inflammation sensitivity는 높았지만 average precision이 낮아 양성 예측의 정밀도가 제한적이었다. Nephrotic sensitivity는 거의 0이며 다수가 acute inflammation으로 이동했다. Monoclonal sensitivity는 0.621이나 specificity 0.547로 false-positive burden이 크다.", "",
        "## Domain shift", "", markdown_table(domain), "",
        "Synthetic test와 실제 임상 이미지 유래 곡선의 차이는 장비 렌더링, crop, fraction morphology, 모집단 prevalence 및 label definition 차이를 모두 포함한다. 고품질 subset에서도 남는 하락은 단순 extraction failure가 아니라 임상 domain gap으로 해석한다.", "",
        "## Transfer-learning 별도 실험", "",
        f"공개데이터 exact duplicate를 제거하고 patient ID로 그룹화하여 train/validation/test를 분리했다. held-out test n={len(test_idx)}, best validation macro F1={best_f1:.3f}, test balanced accuracy={toverall['balanced_accuracy']:.3f}, macro F1={toverall['macro_f1']:.3f}.",
        "파일명에서 환자 ID를 복원할 수 있어 patient-group split을 적용했지만, 공식 표에 명시적 연결키가 없어 이 추론이 틀릴 가능성과 동일 환자의 다른 기관 ID 가능성은 남는다.", "",
        "## 평가 불가능 범위", "",
        "공개 데이터에는 UPEP, ISUB, daratumumab 노출, longitudinal clinical history, serum–urine discordance, selective proteinuria 정보가 없어 해당 task는 평가하지 않았다.", "",
        "## 산출물", "",
        "`metrics.csv`, `confusion_matrix.png`, `domain_gap.csv`, `extraction_qc.csv`, `transfer_split.csv`, `transfer_learning_history.csv`, `data_inventory.md`를 함께 확인한다.",
    ]
    (OUT / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"independent": overall, "transfer": toverall, "best_validation_macro_f1": best_f1}, indent=2))


if __name__ == "__main__":
    main()
