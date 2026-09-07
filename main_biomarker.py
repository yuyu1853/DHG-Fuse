import os
import time
from feat_importance import run_biomarker_pipeline_multi_run


if __name__ == "__main__":
    # =========================
    # Basic experiment config
    # =========================
    data_folder = "COADREAD"   # BRCA / COADREAD / STAD / UCEC
    view_list = [1, 2, 3]
    lr_e = 5e-4
    num_epoch = 500
    runs = 5

    num_class_map = {
        "BRCA": 5,
        "COADREAD": 4,
        "STAD": 4,
        "UCEC": 3,
    }
    num_class = num_class_map[data_folder]

    # =========================
    # Biomarker config
    # =========================
    # 先粗筛，再精排
    topk_pre = 150
    topk_final = 20

    # importance = 1.0*ΔACC + 1.0*ΔF1w + 0.5*ΔF1m/AUC
    score_weights = {
        "acc": 1.0,
        "f1w": 1.0,
        "aux": 0.5,
    }

    # =========================
    # Output
    # =========================
    exp_name = time.strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join("biomarker_results_stable", f"{data_folder}_{exp_name}")

    print("=" * 70)
    print("Stable Biomarker Extraction (multi-run mean ± std)")
    print(f"Dataset     : {data_folder}")
    print(f"Views       : {view_list}")
    print(f"num_class   : {num_class}")
    print(f"lr_e        : {lr_e}")
    print(f"num_epoch   : {num_epoch}")
    print(f"runs        : {runs}")
    print(f"topk_pre    : {topk_pre}")
    print(f"topk_final  : {topk_final}")
    print(f"output_dir  : {output_dir}")
    print("=" * 70)

    final_summary, agg_df, run_summary_df = run_biomarker_pipeline_multi_run(
        data_folder=data_folder,
        view_list=view_list,
        num_class=num_class,
        lr_e=lr_e,
        num_epoch=num_epoch,
        runs=runs,
        output_dir=output_dir,
        topk_pre=topk_pre,
        topk_final=topk_final,
        score_weights=score_weights,
    )

    print("\nDone.")
    print("Final summary:")
    print(final_summary)