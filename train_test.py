""" Training and testing of the model
"""
import os
import numpy as np
import dgl
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from models import init_model_dict, init_optim
from utils import  cal_sample_weight, gen_adj_mat_tensor, gen_test_adj_mat_tensor ,cal_adj_mat_parameter

cuda = True if torch.cuda.is_available() else False


# -------------------------
# Data loading
# -------------------------
def prepare_trte_data(data_folder, view_list):
    num_view = len(view_list)
    labels_tr = np.loadtxt(os.path.join(data_folder, "labels_tr.csv"), delimiter=",").astype(int)
    labels_te = np.loadtxt(os.path.join(data_folder, "labels_te.csv"), delimiter=",").astype(int)

    data_tr_list, data_te_list = [], []
    for i in view_list:
        data_tr_list.append(np.loadtxt(os.path.join(data_folder, f"{i}_tr.csv"), delimiter=","))
        data_te_list.append(np.loadtxt(os.path.join(data_folder, f"{i}_te.csv"), delimiter=","))

    num_tr = data_tr_list[0].shape[0]
    num_te = data_te_list[0].shape[0]

    data_mat_list = [np.concatenate((data_tr_list[i], data_te_list[i]), axis=0) for i in range(num_view)]
    data_tensor_list = [torch.FloatTensor(x) for x in data_mat_list]
    if cuda:
        data_tensor_list = [x.cuda() for x in data_tensor_list]

    idx_dict = {"tr": list(range(num_tr)), "te": list(range(num_tr, num_tr + num_te))}

    data_train_list = [x[idx_dict["tr"]].clone() for x in data_tensor_list]
    data_all_list = [torch.cat((x[idx_dict["tr"]].clone(), x[idx_dict["te"]].clone()), 0) for x in data_tensor_list]

    labels = np.concatenate((labels_tr, labels_te))
    return data_train_list, data_all_list, idx_dict, labels


# -------------------------
# Graph construction
# -------------------------
def struct_heter_graph(data_tr_list, data_trte_list, trte_idx, adj_cfg):
    graph_tr_list = []
    graph_te_list = []
    device = torch.device("cuda:0") if cuda else torch.device("cpu")

    print("Start build the Heterogeneous Graphs !")
    adj_metric = "cosine"

    # 1) Build sample-sample adjacency indices (COO) per view
    adj_tr_list = []
    adj_te_list = []
    for i in range(len(data_tr_list)):

        adj_param = cal_adj_mat_parameter(adj_cfg[0], data_tr_list[i], adj_metric)

        adj_tr = gen_adj_mat_tensor(data_tr_list[i], adj_param, adj_metric)

        adj_te = gen_test_adj_mat_tensor(data_trte_list[i], trte_idx, adj_param, adj_metric)

        adj_tr_list.append(adj_tr)
        adj_te_list.append(adj_te)

    # 2) Build heterogeneous graphs
    for i in range(len(data_tr_list)):
        # -------- Train graph (only training samples as 'sam' nodes) --------
        sim_tr = adj_tr_list[i].to(device)
        s_s_src_tr, s_s_dst_tr = sim_tr[0, :], sim_tr[1, :]

        data_tr = data_tr_list[i].to(device)  # (N_tr, F)
        N_tr, Fdim = data_tr.shape

        s_idx_tr, g_idx_tr = (data_tr > adj_cfg[1]).nonzero(as_tuple=True)  # sam_idx, gen_idx
        g_s_src_tr, g_s_dst_tr = g_idx_tr, s_idx_tr

        g_tr = dgl.heterograph(
            {
                ("sam", "insam", "sam"): (s_s_src_tr, s_s_dst_tr),
                ("gen", "belongs_sam", "sam"): (g_s_src_tr, g_s_dst_tr),
            },
            num_nodes_dict={"sam": N_tr, "gen": Fdim},
        ).to(device)

        g_tr.nodes["sam"].data["feat"] = data_tr
        # Keep gene node features derived from TRAIN samples (avoid leakage)
        g_tr.nodes["gen"].data["feat"] = data_tr_list[i].to(device).T  # (F_dim, N_tr)

        graph_tr_list.append(g_tr)

        # -------- Test graph (train+test samples as 'sam' nodes) --------
        sim_te = adj_te_list[i].to(device)
        s_s_src_te, s_s_dst_te = sim_te[0, :], sim_te[1, :]

        data_all = data_trte_list[i].to(device)  # (N_total, F)
        N_total, _ = data_all.shape

        s_idx_all, g_idx_all = (data_all > adj_cfg[1]).nonzero(as_tuple=True)
        g_s_src_all, g_s_dst_all = g_idx_all, s_idx_all

        g_te = dgl.heterograph(
            {
                ("sam", "insam", "sam"): (s_s_src_te, s_s_dst_te),
                ("gen", "belongs_sam", "sam"): (g_s_src_all, g_s_dst_all),
            },
            num_nodes_dict={"sam": N_total, "gen": Fdim},
        ).to(device)

        g_te.nodes["sam"].data["feat"] = data_all

        g_te.nodes["gen"].data["feat"] = data_tr_list[i].to(device).T  # (Fdim, N_tr)

        graph_te_list.append(g_te)

    print("Graphs Built Successfully!")
    return graph_tr_list, graph_te_list

def add_feature_noise(graph_list, noise_level=0.01):
    if noise_level <= 0:
        return graph_list
    new_graph_list = []
    for g in graph_list:
        g_new = g.clone()
        feat = g.nodes["sam"].data["feat"]
        noise = torch.randn_like(feat) * noise_level
        g_new.nodes["sam"].data["feat"] = feat + noise
        new_graph_list.append(g_new)
    return new_graph_list


# -------------------------
# Train / Test epoch
# -------------------------
def train_epoch(data_list, graph_list, label, sample_weight, model_dict, optim_dict, train_fusion=True):
    loss_dict = {}
    criterion = torch.nn.CrossEntropyLoss(reduction="none")

    for m in model_dict:
        model_dict[m].train()

    num_view = len(data_list)
    num_tr = label.shape[0]
    noisy_graph_list = add_feature_noise(graph_list, noise_level=0.01)

    for i in range(num_view):
        optim_dict[f"C{i+1}"].zero_grad()

        output_dict = model_dict[f"E{i+1}"](noisy_graph_list[i])  # {'sam': feat, 'con_loss': loss}
        encoded_all = output_dict["sam"]
        consistency_loss = output_dict["con_loss"]

        encoded_tr = encoded_all[:num_tr]
        ci = model_dict[f"C{i+1}"](encoded_tr)

        cls_loss = torch.mean(torch.mul(criterion(ci, label), sample_weight))
        total_loss = cls_loss + 0.5 * consistency_loss

        total_loss.backward()
        optim_dict[f"C{i+1}"].step()
        loss_dict[f"C{i+1}"] = total_loss.detach().cpu().item()

    if train_fusion:
        optim_dict["Fus"].zero_grad()
        feat_list = []
        with torch.no_grad():
            for i in range(num_view):
                output_dict = model_dict[f"E{i + 1}"](noisy_graph_list[i])
                feature_all = output_dict["sam"]
                feat_list.append(feature_all[:num_tr])

        fusion_loss, _ = model_dict["Fus"](feat_list, label)
        fusion_loss.backward()
        optim_dict["Fus"].step()
        loss_dict["Fus"] = fusion_loss.detach().cpu().item()

    return loss_dict


@torch.no_grad()
def test_epoch(data_list, graph_list, te_idx, model_dict):
    for m in model_dict:
        model_dict[m].eval()

    ci_list = []
    for i in range(len(data_list)):
        output_dict = model_dict[f"E{i+1}"](graph_list[i])
        ci_list.append(output_dict["sam"])

    clogit = model_dict["Fus"].infer(ci_list)
    clogit = clogit[te_idx, :]
    prob = F.softmax(clogit, dim=1).cpu().numpy()
    return prob


# -------------------------
# Main train-test loop
# -------------------------
def train_test(data_folder, view_list, num_class, lr_e,testonly, num_epoch):
    test_interval = 1
    num_view = len(view_list)

    num_heads = 4
    model_dopout = 0.5
    # dataset-specific hyperparams
    if data_folder == "BRCA":
        adj_cfg = [50, 0.7]
        dim_he_list = [400, 300, 200]

    if data_folder == "COADREAD":
        adj_cfg = [6, 0.5]
        dim_he_list = [400, 300, 200]


    if data_folder ==("STAD"):
        adj_cfg = [6, 0.4]
        dim_he_list = [300, 200, 200]


    if data_folder == "UCEC":
        adj_cfg = [8, 0.5]
        dim_he_list = [300, 200, 200]


    data_tr_list, data_trte_list, trte_idx, labels_trte = prepare_trte_data(data_folder, view_list)

    labels_tr_tensor = torch.LongTensor(labels_trte[trte_idx["tr"]])
    sample_weight_tr = torch.FloatTensor(cal_sample_weight(labels_trte[trte_idx["tr"]], num_class))

    if cuda:
        labels_tr_tensor = labels_tr_tensor.cuda()
        sample_weight_tr = sample_weight_tr.cuda()

    graph_tr_list, graph_te_list = struct_heter_graph(data_tr_list, data_trte_list, trte_idx, adj_cfg)

    dim_list = [x.shape[1] for x in data_tr_list]
    dim_gen_list = [x.shape[0] for x in data_tr_list]

    model_dict = init_model_dict(
        num_view, num_class, dim_list, dim_gen_list, dim_he_list,
        model_dopout=model_dopout, num_heads=num_heads
    )
    if testonly:
        if data_folder == 'COADREAD':
            model_dict["E1"].load_state_dict(torch.load("./model/COADREAD/1/ROSMAP_E1.pth"))
            model_dict["E2"].load_state_dict(torch.load("./model/COADREAD/1/ROSMAP_E2.pth"))
            model_dict["E3"].load_state_dict(torch.load("./model/COADREAD/1/ROSMAP_E3.pth"))
            model_dict["C1"].load_state_dict(torch.load("./model/COADREAD/1/ROSMAP_C1.pth"))
            model_dict["C2"].load_state_dict(torch.load("./model/COADREAD/1/ROSMAP_C2.pth"))
            model_dict["C3"].load_state_dict(torch.load("./model/COADREAD/1/ROSMAP_C3.pth"))
            model_dict["Fus"].load_state_dict(torch.load("./model/COADREAD/1/ROSMAP_Fus.pth"))
        if data_folder == 'BRCA':
            model_dict["E1"].load_state_dict(torch.load("./model/BRCA/1/BRCA_E1.pth"))
            model_dict["E2"].load_state_dict(torch.load("./model/BRCA/1/BRCA_E2.pth"))
            model_dict["E3"].load_state_dict(torch.load("./model/BRCA/1/BRCA_E3.pth"))
            model_dict["C1"].load_state_dict(torch.load("./model/BRCA/1/BRCA_C1.pth"))
            model_dict["C2"].load_state_dict(torch.load("./model/BRCA/1/BRCA_C2.pth"))
            model_dict["C3"].load_state_dict(torch.load("./model/BRCA/1/BRCA_C3.pth"))
            model_dict["Fus"].load_state_dict(torch.load("./model/BRCA/1/BRCA_Fus.pth"))
        for m in model_dict:
            if cuda:
                model_dict[m].cuda()
        te_prob = test_epoch(data_trte_list, graph_te_list, trte_idx["te"], model_dict)

        print("Test ACC: {:.3f}".format(accuracy_score(labels_trte[trte_idx["te"]], te_prob.argmax(1))))
        print("Test F1 weighted: {:.3f}".format(
                f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1), average='weighted')))
        print("Test F1 macro: {:.3f}".format(
                f1_score(labels_trte[trte_idx["te"]], te_prob.argmax(1), average='macro')))

    else:
        if cuda:
            for m in model_dict:
                model_dict[m].cuda()

        print("\nTraining with Cosine Annealing...")

        optim_dict = init_optim(num_view, model_dict, lr_e)
        schedulers = {k: CosineAnnealingLR(optim_dict[k], T_max=num_epoch, eta_min=1e-6) for k in optim_dict}

        best_acc, best_f1w, best_f1m, best_epoch = 0.0, 0.0, 0.0, 0

        for epoch in range(num_epoch + 1):
            train_epoch(
                data_tr_list, graph_tr_list, labels_tr_tensor,
                 sample_weight_tr, model_dict, optim_dict
            )

            for key in schedulers:
                schedulers[key].step()

            if epoch % test_interval == 0:
                te_prob = test_epoch(data_trte_list, graph_te_list, trte_idx["te"], model_dict)

                y_true = labels_trte[trte_idx["te"]]
                y_pred = te_prob.argmax(1)

                cur_acc = accuracy_score(y_true, y_pred)
                if num_class == 2:
                    cur_f1w = f1_score(y_true, y_pred)
                    cur_f1m = roc_auc_score(y_true, te_prob[:, 1])
                else:
                    cur_f1w = f1_score(y_true, y_pred, average="weighted")
                    cur_f1m = f1_score(y_true, y_pred, average="macro")

                if (cur_acc > best_acc) or (cur_acc == best_acc and cur_f1w > best_f1w):
                    best_acc, best_f1w, best_f1m, best_epoch = cur_acc, cur_f1w, cur_f1m, epoch


                if epoch % 50 == 0:
                    print(
                        f"Epoch {epoch:4d} | Cur: ACC={cur_acc:.3f} F1w={cur_f1w:.3f} F1m={cur_f1m:.3f} "
                        f"| Best (Ep {best_epoch}): ACC={best_acc:.3f} F1w={best_f1w:.3f} F1m={best_f1m:.3f}"
                    )

        print("\n" + "=" * 30)
        print("Final Best Results:")
        print(f"Best Epoch: {best_epoch}")
        print(f"Best Test ACC: {best_acc:.4f}")
        print(f"Best Test F1 weighted: {best_f1w:.4f}")
        if num_class == 2:
            print(f"Best Test AUC: {best_f1m:.4f}")
        else:
            print(f"Best Test F1 macro: {best_f1m:.4f}")
        print("=" * 30)

