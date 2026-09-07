import os
import json
import copy
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.optim.lr_scheduler import CosineAnnealingLR

from models import init_model_dict, init_optim
from train_test import (
    prepare_trte_data,
    struct_heter_graph,
    train_epoch,
    test_epoch,
)
from utils import cal_sample_weight

cuda = True if torch.cuda.is_available() else False


# =========================================================
# 1. Dataset / metric helpers
# =========================================================
def get_dataset_cfg(data_folder: str):
    if data_folder == "BRCA":
        return {
            "adj_cfg": [6, 0.7],
            "dim_he_list": [400, 300, 200],
            "num_heads": 4,
            "model_dropout": 0.5,
        }
    elif data_folder == "COADREAD":
        return {
            "adj_cfg": [6, 0.5],
            "dim_he_list": [400, 300, 200],
            "num_heads": 4,
            "model_dropout": 0.5,
        }
    elif data_folder == "STAD":
        return {
            "adj_cfg": [6, 0.4],
            "dim_he_list": [300, 200, 200],
            "num_heads": 4,
            "model_dropout": 0.5,
        }
    elif data_folder == "UCEC":
        return {
            "adj_cfg": [8, 0.5],
            "dim_he_list": [300, 200, 200],
            "num_heads": 4,
            "model_dropout": 0.5,
        }
    else:
        raise ValueError(f"Unsupported data_folder: {data_folder}")


def compute_metrics(y_true, prob, num_class):
    y_pred = prob.argmax(1)
    acc = accuracy_score(y_true, y_pred)

    if num_class == 2:
        f1w = f1_score(y_true, y_pred)
        aux = roc_auc_score(y_true, prob[:, 1])
        aux_name = "auc"
    else:
        f1w = f1_score(y_true, y_pred, average="weighted")
        aux = f1_score(y_true, y_pred, average="macro")
        aux_name = "f1m"

    return {
        "acc": float(acc),
        "f1w": float(f1w),
        aux_name: float(aux),
        "aux_name": aux_name,
    }


def compare_metrics(base_metrics, cur_metrics, score_weights):
    aux_name = base_metrics["aux_name"]

    d_acc = base_metrics["acc"] - cur_metrics["acc"]
    d_f1w = base_metrics["f1w"] - cur_metrics["f1w"]
    d_aux = base_metrics[aux_name] - cur_metrics[aux_name]

    score = (
        score_weights["acc"] * d_acc
        + score_weights["f1w"] * d_f1w
        + score_weights["aux"] * d_aux
    )

    return {
        "delta_acc": float(d_acc),
        "delta_f1w": float(d_f1w),
        f"delta_{aux_name}": float(d_aux),
        "importance_score": float(score),
    }


def load_feature_names(data_folder, view_id, feat_dim):
    candidate_files = [
        f"{view_id}_featname.csv"
    ]

    for fn in candidate_files:
        path = os.path.join(data_folder, fn)
        if os.path.exists(path):
            try:
                arr = pd.read_csv(path, header=None).iloc[:, 0].astype(str).tolist()
                if len(arr) >= feat_dim:
                    return arr[:feat_dim]
            except Exception:
                pass

    return [f"view{view_id}_feat_{i}" for i in range(feat_dim)]


# =========================================================
# 2. Model state helpers
# =========================================================
def clone_state_dict(model_dict):
    state = {}
    for name, module in model_dict.items():
        state[name] = {
            k: v.detach().cpu().clone()
            for k, v in module.state_dict().items()
        }
    return state


def load_state_dict_from_memory(model_dict, state_dict_cpu):
    device = torch.device("cuda:0" if cuda else "cpu")
    for name, module in model_dict.items():
        cur_state = {}
        for k, v in state_dict_cpu[name].items():
            cur_state[k] = v.to(device)
        module.load_state_dict(cur_state)
    return model_dict


def save_model_dict_cpu(folder, state_dict_cpu):
    os.makedirs(folder, exist_ok=True)
    for module_name, state in state_dict_cpu.items():
        torch.save(state, os.path.join(folder, f"{module_name}.pth"))


# =========================================================
# 3. Context prep
# =========================================================
def prepare_context(data_folder, view_list, num_class, lr_e, num_epoch):
    cfg = get_dataset_cfg(data_folder)
    adj_cfg = cfg["adj_cfg"]
    dim_he_list = cfg["dim_he_list"]
    num_heads = cfg["num_heads"]
    model_dropout = cfg["model_dropout"]

    data_tr_list, data_trte_list, trte_idx, labels_trte = prepare_trte_data(data_folder, view_list)

    labels_tr_tensor = torch.LongTensor(labels_trte[trte_idx["tr"]])
    sample_weight_tr = torch.FloatTensor(
        cal_sample_weight(labels_trte[trte_idx["tr"]], num_class)
    )

    if cuda:
        labels_tr_tensor = labels_tr_tensor.cuda()
        sample_weight_tr = sample_weight_tr.cuda()

    graph_tr_list, graph_te_list = struct_heter_graph(
        data_tr_list, data_trte_list, trte_idx, adj_cfg
    )

    dim_list = [x.shape[1] for x in data_tr_list]
    dim_gen_list = [x.shape[0] for x in data_tr_list]

    model_dict = init_model_dict(
        num_view=len(view_list),
        num_class=num_class,
        dim_list=dim_list,
        dim_gen_list=dim_gen_list,
        dim_he_list=dim_he_list,
        model_dopout=model_dropout,
        num_heads=num_heads,
    )

    if cuda:
        for m in model_dict:
            model_dict[m].cuda()

    optim_dict = init_optim(len(view_list), model_dict, lr_e)
    schedulers = {
        k: CosineAnnealingLR(optim_dict[k], T_max=num_epoch, eta_min=1e-6)
        for k in optim_dict
    }

    return {
        "cfg": cfg,
        "adj_cfg": adj_cfg,
        "data_tr_list": data_tr_list,
        "data_trte_list": data_trte_list,
        "trte_idx": trte_idx,
        "labels_trte": labels_trte,
        "labels_tr_tensor": labels_tr_tensor,
        "sample_weight_tr": sample_weight_tr,
        "graph_tr_list": graph_tr_list,
        "graph_te_list": graph_te_list,
        "model_dict": model_dict,
        "optim_dict": optim_dict,
        "schedulers": schedulers,
    }


# =========================================================
# 4. Train one run and keep best epoch
# =========================================================
def train_and_select_best_model(
    data_folder,
    view_list,
    num_class,
    lr_e,
    num_epoch,
    model_dir=None,
):
    ctx = prepare_context(data_folder, view_list, num_class, lr_e, num_epoch)

    model_dict = ctx["model_dict"]
    optim_dict = ctx["optim_dict"]
    schedulers = ctx["schedulers"]

    data_tr_list = ctx["data_tr_list"]
    data_trte_list = ctx["data_trte_list"]
    graph_tr_list = ctx["graph_tr_list"]
    graph_te_list = ctx["graph_te_list"]
    labels_tr_tensor = ctx["labels_tr_tensor"]
    sample_weight_tr = ctx["sample_weight_tr"]
    trte_idx = ctx["trte_idx"]
    labels_trte = ctx["labels_trte"]

    aux_name = "auc" if num_class == 2 else "f1m"

    best_acc, best_f1w, best_aux, best_epoch = 0.0, 0.0, 0.0, 0
    best_state = None

    for epoch in range(num_epoch + 1):
        train_epoch(
            data_tr_list,
            graph_tr_list,
            labels_tr_tensor,
            sample_weight_tr,
            model_dict,
            optim_dict,
        )

        for key in schedulers:
            schedulers[key].step()

        te_prob = test_epoch(data_trte_list, graph_te_list, trte_idx["te"], model_dict)
        y_true = labels_trte[trte_idx["te"]]
        metric_dict = compute_metrics(y_true, te_prob, num_class)

        cur_acc = metric_dict["acc"]
        cur_f1w = metric_dict["f1w"]
        cur_aux = metric_dict[aux_name]

        better = False
        if cur_acc > best_acc:
            better = True
        elif cur_acc == best_acc and cur_f1w > best_f1w:
            better = True
        elif cur_acc == best_acc and cur_f1w == best_f1w and cur_aux > best_aux:
            better = True

        if better:
            best_acc = cur_acc
            best_f1w = cur_f1w
            best_aux = cur_aux
            best_epoch = epoch
            best_state = clone_state_dict(model_dict)

        if epoch % 50 == 0:
            print(
                f"Epoch {epoch:4d} | Cur: ACC={cur_acc:.4f} F1w={cur_f1w:.4f} "
                f"{aux_name}={cur_aux:.4f} | "
                f"Best(Ep {best_epoch}): ACC={best_acc:.4f} F1w={best_f1w:.4f} {aux_name}={best_aux:.4f}"
            )

    if best_state is None:
        raise RuntimeError("best_state is None.")

    load_state_dict_from_memory(model_dict, best_state)

    if model_dir is not None:
        save_model_dict_cpu(model_dir, best_state)

    train_summary = {
        "best_epoch": int(best_epoch),
        "best_acc": float(best_acc),
        "best_f1w": float(best_f1w),
        f"best_{aux_name}": float(best_aux),
        "aux_name": aux_name,
    }

    ctx["model_dict"] = model_dict
    ctx["train_summary"] = train_summary
    return ctx


# =========================================================
# 5. Baseline + perturbation
# =========================================================
@torch.no_grad()
def evaluate_baseline(ctx, num_class):
    model_dict = ctx["model_dict"]
    data_trte_list = ctx["data_trte_list"]
    graph_te_list = ctx["graph_te_list"]
    trte_idx = ctx["trte_idx"]
    labels_trte = ctx["labels_trte"]

    prob = test_epoch(data_trte_list, graph_te_list, trte_idx["te"], model_dict)
    y_true = labels_trte[trte_idx["te"]]
    return compute_metrics(y_true, prob, num_class)


def get_first_layer_coarse_score(model_dict, view_idx_zero_based):
    encoder = model_dict[f"E{view_idx_zero_based + 1}"]
    linear = encoder.proj_sam[0].clf[0]
    w = linear.weight.detach().abs().mean(dim=0).cpu().numpy()
    return w


@torch.no_grad()
def evaluate_one_feature_drop(
    ctx,
    num_class,
    view_pos,
    feat_idx,
    baseline_metrics,
    score_weights,
):
    model_dict = ctx["model_dict"]
    adj_cfg = ctx["adj_cfg"]
    trte_idx = ctx["trte_idx"]
    labels_trte = ctx["labels_trte"]

    data_tr_list = [x.clone() for x in ctx["data_tr_list"]]
    data_trte_list = [x.clone() for x in ctx["data_trte_list"]]

    data_tr_list[view_pos][:, feat_idx] = 0.0
    data_trte_list[view_pos][:, feat_idx] = 0.0

    _, graph_te_list = struct_heter_graph(data_tr_list, data_trte_list, trte_idx, adj_cfg)

    prob = test_epoch(data_trte_list, graph_te_list, trte_idx["te"], model_dict)
    y_true = labels_trte[trte_idx["te"]]
    cur_metrics = compute_metrics(y_true, prob, num_class)
    diff_dict = compare_metrics(baseline_metrics, cur_metrics, score_weights)

    out = {
        "feature_idx": int(feat_idx),
        "cur_acc": float(cur_metrics["acc"]),
        "cur_f1w": float(cur_metrics["f1w"]),
        baseline_metrics["aux_name"]: float(cur_metrics[baseline_metrics["aux_name"]]),
    }
    out.update(diff_dict)
    return out


def rank_features_for_one_view(
    ctx,
    num_class,
    view_pos,
    topk_pre,
    topk_final,
    baseline_metrics,
    score_weights,
):
    view_id = ctx["view_list"][view_pos]
    feat_dim = ctx["data_tr_list"][view_pos].shape[1]
    feature_names = load_feature_names(ctx["data_folder"], view_id, feat_dim)

    coarse_score = get_first_layer_coarse_score(ctx["model_dict"], view_pos)

    coarse_df = pd.DataFrame({
        "view_id": view_id,
        "feature_idx": np.arange(feat_dim, dtype=int),
        "feature_name": feature_names,
        "coarse_score": coarse_score.astype(float),
    }).sort_values("coarse_score", ascending=False).reset_index(drop=True)

    if topk_pre is None or topk_pre <= 0 or topk_pre > feat_dim:
        candidate_idx = coarse_df["feature_idx"].tolist()
    else:
        candidate_idx = coarse_df["feature_idx"].iloc[:topk_pre].tolist()

    rows = []
    for rank_i, feat_idx in enumerate(candidate_idx, start=1):
        print(f"[View {view_id}] candidate {rank_i}/{len(candidate_idx)} | feat={feat_idx}")
        row = evaluate_one_feature_drop(
            ctx=ctx,
            num_class=num_class,
            view_pos=view_pos,
            feat_idx=feat_idx,
            baseline_metrics=baseline_metrics,
            score_weights=score_weights,
        )
        row["view_id"] = int(view_id)
        row["feature_name"] = feature_names[feat_idx]
        row["coarse_score"] = float(coarse_score[feat_idx])
        rows.append(row)

        if cuda and rank_i % 20 == 0:
            torch.cuda.empty_cache()

    fine_df = pd.DataFrame(rows).sort_values(
        ["importance_score", "delta_acc", "delta_f1w"],
        ascending=False
    ).reset_index(drop=True)

    if topk_final is not None and topk_final > 0:
        top_df = fine_df.head(topk_final).copy()
    else:
        top_df = fine_df.copy()

    return coarse_df, fine_df, top_df


# =========================================================
# 6. One-run biomarker pipeline
# =========================================================
def run_biomarker_pipeline_single_run(
    data_folder,
    view_list,
    num_class,
    lr_e,
    num_epoch,
    output_dir,
    model_dir=None,
    topk_pre=100,
    topk_final=20,
    score_weights=None,
    run_id=1,
):
    if score_weights is None:
        score_weights = {"acc": 1.0, "f1w": 1.0, "aux": 0.5}

    os.makedirs(output_dir, exist_ok=True)

    ctx = train_and_select_best_model(
        data_folder=data_folder,
        view_list=view_list,
        num_class=num_class,
        lr_e=lr_e,
        num_epoch=num_epoch,
        model_dir=model_dir,
    )

    ctx["data_folder"] = data_folder
    ctx["view_list"] = view_list

    baseline_metrics = evaluate_baseline(ctx, num_class)

    run_summary = {
        "run_id": int(run_id),
        "data_folder": data_folder,
        "view_list": view_list,
        "num_class": num_class,
        "lr_e": lr_e,
        "num_epoch": num_epoch,
        "topk_pre": topk_pre,
        "topk_final": topk_final,
        "score_weights": score_weights,
        "train_summary": ctx["train_summary"],
        "baseline_metrics": baseline_metrics,
    }

    with open(os.path.join(output_dir, f"run{run_id}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)

    top_df_list = []
    fine_df_list = []

    for view_pos in range(len(view_list)):
        view_id = view_list[view_pos]

        coarse_df, fine_df, top_df = rank_features_for_one_view(
            ctx=ctx,
            num_class=num_class,
            view_pos=view_pos,
            topk_pre=topk_pre,
            topk_final=topk_final,
            baseline_metrics=baseline_metrics,
            score_weights=score_weights,
        )

        coarse_df.to_csv(
            os.path.join(output_dir, f"run{run_id}_view{view_id}_coarse.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        fine_df.to_csv(
            os.path.join(output_dir, f"run{run_id}_view{view_id}_fine.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        top_df.to_csv(
            os.path.join(output_dir, f"run{run_id}_view{view_id}_top{topk_final}.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        fine_df = fine_df.copy()
        fine_df["run_id"] = int(run_id)

        top_df = top_df.copy()
        top_df["run_id"] = int(run_id)

        fine_df_list.append(fine_df)
        top_df_list.append(top_df)

    all_fine_df = pd.concat(fine_df_list, axis=0, ignore_index=True)
    all_top_df = pd.concat(top_df_list, axis=0, ignore_index=True)

    return run_summary, all_fine_df, all_top_df


# =========================================================
# 7. Multi-run aggregation
# =========================================================
def aggregate_importance_across_runs(
    all_runs_fine_df,
    aux_name,
    output_dir,
    topk_final=20,
):
    os.makedirs(output_dir, exist_ok=True)

    # 只聚合真实被评估过的候选特征
    group_cols = ["view_id", "feature_idx", "feature_name"]

    agg_dict = {
        "coarse_score": ["mean", "std"],
        "importance_score": ["mean", "std"],
        "delta_acc": ["mean", "std"],
        "delta_f1w": ["mean", "std"],
        f"delta_{aux_name}": ["mean", "std"],
    }

    agg_df = all_runs_fine_df.groupby(group_cols, as_index=False).agg(agg_dict)

    agg_df.columns = [
        "view_id",
        "feature_idx",
        "feature_name",
        "coarse_score_mean",
        "coarse_score_std",
        "importance_mean",
        "importance_std",
        "delta_acc_mean",
        "delta_acc_std",
        "delta_f1w_mean",
        "delta_f1w_std",
        f"delta_{aux_name}_mean",
        f"delta_{aux_name}_std",
    ]

    agg_df = agg_df.sort_values(
        ["view_id", "importance_mean", "delta_acc_mean", "delta_f1w_mean"],
        ascending=[True, False, False, False]
    ).reset_index(drop=True)

    agg_df.to_csv(
        os.path.join(output_dir, "all_views_importance_mean_std.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # 每个组学分别导出 topk_final
    top_per_view = []
    for view_id in sorted(agg_df["view_id"].unique()):
        sub = agg_df[agg_df["view_id"] == view_id].copy()
        sub = sub.sort_values(
            ["importance_mean", "delta_acc_mean", "delta_f1w_mean"],
            ascending=False
        ).reset_index(drop=True)
        top_sub = sub.head(topk_final).copy()
        top_sub["rank_in_view"] = np.arange(1, len(top_sub) + 1)

        top_sub.to_csv(
            os.path.join(output_dir, f"view{view_id}_importance_mean_std_top{topk_final}.csv"),
            index=False,
            encoding="utf-8-sig"
        )
        top_per_view.append(top_sub)

    if len(top_per_view) > 0:
        merged_top = pd.concat(top_per_view, axis=0, ignore_index=True)
        merged_top = merged_top.sort_values(
            ["importance_mean", "delta_acc_mean", "delta_f1w_mean"],
            ascending=False
        ).reset_index(drop=True)

        merged_top.to_csv(
            os.path.join(output_dir, f"all_views_top{topk_final}_mean_std.csv"),
            index=False,
            encoding="utf-8-sig"
        )

    return agg_df


def aggregate_run_summaries(run_summaries, output_dir):
    rows = []
    for s in run_summaries:
        row = {
            "run_id": s["run_id"],
            "best_epoch": s["train_summary"]["best_epoch"],
            "best_acc": s["train_summary"]["best_acc"],
            "best_f1w": s["train_summary"]["best_f1w"],
            "baseline_acc": s["baseline_metrics"]["acc"],
            "baseline_f1w": s["baseline_metrics"]["f1w"],
        }
        aux_name = s["baseline_metrics"]["aux_name"]
        row[f"best_{aux_name}"] = s["train_summary"][f"best_{aux_name}"]
        row[f"baseline_{aux_name}"] = s["baseline_metrics"][aux_name]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(
        os.path.join(output_dir, "run_level_summary.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    stats = {}
    for col in df.columns:
        if col == "run_id":
            continue
        stats[f"{col}_mean"] = float(df[col].mean())
        stats[f"{col}_std"] = float(df[col].std(ddof=1)) if len(df) > 1 else 0.0

    with open(os.path.join(output_dir, "run_level_summary_mean_std.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    return df, stats


# =========================================================
# 8. Multi-run stable biomarker pipeline
# =========================================================
def run_biomarker_pipeline_multi_run(
    data_folder,
    view_list,
    num_class,
    lr_e,
    num_epoch,
    runs,
    output_dir,
    topk_pre=100,
    topk_final=20,
    score_weights=None,
):
    if score_weights is None:
        score_weights = {"acc": 1.0, "f1w": 1.0, "aux": 0.5}

    os.makedirs(output_dir, exist_ok=True)

    run_summaries = []
    fine_df_all_runs = []
    top_df_all_runs = []

    for run_id in range(1, runs + 1):
        print("\n" + "#" * 15 + f" BIOMARKER RUN {run_id}/{runs} " + "#" * 15)

        run_dir = os.path.join(output_dir, f"run_{run_id}")
        model_dir = os.path.join(run_dir, "best_model")
        os.makedirs(run_dir, exist_ok=True)

        run_summary, fine_df, top_df = run_biomarker_pipeline_single_run(
            data_folder=data_folder,
            view_list=view_list,
            num_class=num_class,
            lr_e=lr_e,
            num_epoch=num_epoch,
            output_dir=run_dir,
            model_dir=model_dir,
            topk_pre=topk_pre,
            topk_final=topk_final,
            score_weights=score_weights,
            run_id=run_id,
        )

        run_summaries.append(run_summary)
        fine_df_all_runs.append(fine_df)
        top_df_all_runs.append(top_df)

        if cuda:
            torch.cuda.empty_cache()

    all_runs_fine_df = pd.concat(fine_df_all_runs, axis=0, ignore_index=True)
    all_runs_top_df = pd.concat(top_df_all_runs, axis=0, ignore_index=True)

    all_runs_fine_df.to_csv(
        os.path.join(output_dir, "all_runs_fine_importance_raw.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    all_runs_top_df.to_csv(
        os.path.join(output_dir, "all_runs_top_importance_raw.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    aux_name = run_summaries[0]["baseline_metrics"]["aux_name"]

    agg_df = aggregate_importance_across_runs(
        all_runs_fine_df=all_runs_fine_df,
        aux_name=aux_name,
        output_dir=output_dir,
        topk_final=topk_final,
    )

    run_summary_df, run_summary_stats = aggregate_run_summaries(
        run_summaries=run_summaries,
        output_dir=output_dir,
    )

    final_summary = {
        "data_folder": data_folder,
        "view_list": view_list,
        "num_class": num_class,
        "lr_e": lr_e,
        "num_epoch": num_epoch,
        "runs": runs,
        "topk_pre": topk_pre,
        "topk_final": topk_final,
        "score_weights": score_weights,
        "aux_name": aux_name,
        "run_summary_stats": run_summary_stats,
    }

    with open(os.path.join(output_dir, "final_summary.json"), "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)

    return final_summary, agg_df, run_summary_df