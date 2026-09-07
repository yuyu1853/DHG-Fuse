""" Components of the model
"""
import torch
import torch.nn as nn
import dgl.nn.pytorch as dglnn
import torch.nn.functional as F
from SelfAttention import ScaledDotProductAttention

def xavier_init(m):
    if type(m) == nn.Linear:
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
           m.bias.data.fill_(0.0)

class LinearLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.clf = nn.Sequential(nn.Linear(in_dim, out_dim))
        self.clf.apply(xavier_init)

    def forward(self, x):
        x = self.clf(x)
        return x

#Channel Attention Module
class SE_Block(nn.Module):
    def __init__(self, in_dim, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, in_dim // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_dim // reduction, in_dim, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.fc(x)
        return x * w



class DSOSL(nn.Module):
    def __init__(self, in_feats, out_feats, hid_feats, dropout, num_heads=4):
        super().__init__()
        self.dropout = dropout

        internal_dim = hid_feats[0]

        # 1. Feature Projection
        self.proj_sam = nn.Sequential(
            LinearLayer(in_feats[0], internal_dim),
            nn.PReLU() # Parametric ReLU, more flexible than the standard ReLU
        )
        self.proj_gen = nn.Sequential(
            LinearLayer(in_feats[1], internal_dim),
            nn.PReLU()
        )

        # 2. Semantic Views Encoders

        # View 1: Similarity (GATv2)
        self.sim_gat = dglnn.GATv2Conv(internal_dim, internal_dim // num_heads, num_heads=num_heads,
                                       feat_drop=dropout, attn_drop=dropout, allow_zero_in_degree=True)

        # View 2: Interaction (HeteroConv)
        self.inter_gat = dglnn.HeteroGraphConv({
            'belongs_sam': dglnn.GATv2Conv(internal_dim, internal_dim // num_heads, num_heads=num_heads,
                                           feat_drop=dropout, attn_drop=dropout, allow_zero_in_degree=True)
        }, aggregate='mean')

        # 3. Gated Fusion Mechanism (Better than Softmax)
        # Learn a gate for each view independently: alpha * Z1 + beta * Z2
        self.sim_gate = nn.Sequential(nn.Linear(internal_dim, 1), nn.Sigmoid())
        self.inter_gate = nn.Sequential(nn.Linear(internal_dim, 1), nn.Sigmoid())

        # 4. SE-Block
        self.se_block = SE_Block(internal_dim)

        # Final Projection
        if internal_dim != out_feats:
            self.out_proj = LinearLayer(internal_dim, out_feats)
        else:
            self.out_proj = nn.Identity()

    def forward(self, graph):
        h = graph.ndata['feat']

        # Step 1: Projection
        z_sam = self.proj_sam(h['sam'])
        z_gen = self.proj_gen(h['gen'])

        # Step 2: Micro-Level Attention

        # View 1: Similarity

        g_sim = graph['sam', 'insam', 'sam']
        z_sam_sim = self.sim_gat(g_sim, z_sam)
        z_sam_sim = z_sam_sim.flatten(1)

        # View 2: Interaction

        g_inter = graph['gen', 'belongs_sam', 'sam']
        h_dict = {'sam': z_sam, 'gen': z_gen}
        res_dict = self.inter_gat(g_inter, h_dict)
        z_sam_inter = res_dict['sam'].flatten(1)

        # Step 3: Gated Fusion (Macro-Level)
        # Calculate gates
        g_sim = self.sim_gate(z_sam_sim)     # (N, 1) in [0, 1]
        g_inter = self.inter_gate(z_sam_inter) # (N, 1) in [0, 1]

        # Fused Feature
        z_final = g_sim * z_sam_sim + g_inter * z_sam_inter

        # Step 4: Consistency Loss Calculation
        # Minimize distance between the two views (Auxiliary Task)
        z_sim_norm = F.normalize(z_sam_sim, dim=1)
        z_inter_norm = F.normalize(z_sam_inter, dim=1)
        consistency_loss = F.mse_loss(z_sim_norm, z_inter_norm)

        # Step 5: Post-processing（残差连接+通道注意力）
        z_final = z_final + z_sam # Residual
        z_final = self.se_block(z_final) # Channel Attention

        return {
            'sam': self.out_proj(z_final),
            'con_loss': consistency_loss
        }

# Fusion head
class FusionHead(nn.Module):
    def __init__(self, num_view, hidden_dim_list, num_class, dropout):
        super().__init__()
        self.views = num_view
        self.classes = num_class
        self.dropout = dropout


        self.selfattentionLayer = Self_attention(hidden_dim_list[0])


        mm_layers = []
        for layer in range(1, len(hidden_dim_list) - 1):
            mm_layers.append(LinearLayer(self.views * hidden_dim_list[0], hidden_dim_list[layer]))
            mm_layers.append(nn.ReLU())
            mm_layers.append(nn.Dropout(p=dropout))

        if len(mm_layers):
            mm_layers.append(LinearLayer(hidden_dim_list[-1], num_class))
        else:
            mm_layers.append(LinearLayer(self.views * hidden_dim_list[-1], num_class))

        self.MMClasifier = nn.Sequential(*mm_layers)

    def forward(self, feature, label=None, infer=False):
        """
        feature: list length V, each tensor [N, d]
        label:   [N] (LongTensor) when training
        """
        # per-view activation + dropout
        all_cord = []
        for view in range(self.views):
            fv = F.relu(feature[view])
            fv = F.dropout(fv, self.dropout, training=self.training)
            all_cord.append(fv)

        # fusion + classification
        MMfeature = self.selfattentionLayer(all_cord)      # [N, V*d]
        MMlogit = self.MMClasifier(MMfeature)             # [N, C]

        if infer or (label is None):
            return MMlogit

        criterion = torch.nn.CrossEntropyLoss(reduction="none")
        loss = torch.mean(criterion(MMlogit, label))

        # keep MoE gate regularization (anti-collapse)
        if hasattr(self.selfattentionLayer, "gate_kl"):
            loss = loss + 0.02 * self.selfattentionLayer.gate_kl

        return loss, MMlogit

    def infer(self, data_list):
        return self.forward(data_list, infer=True)


class Classifier_1(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.clf = nn.Sequential(nn.Linear(in_dim, out_dim))
        self.clf.apply(xavier_init)

    def forward(self, x):
        x = self.clf(x)
        return x



class Self_attention(nn.Module):
    """
    Attention baseline + MoE-style view aggregation as a SAFE additive enhancement.
    """
    def __init__(self, dim_he_list):
        super().__init__()


        self.ScaledDotProductAttention = ScaledDotProductAttention(
            d_model=dim_he_list, d_k=dim_he_list, d_v=dim_he_list, h=8
        )
        self.ScaledDotProductAttention.apply(xavier_init)

        self.dropout = 0.5


        self.gate_ln = nn.LayerNorm(dim_he_list)
        self.moe_gate = nn.Sequential(
            nn.Linear(dim_he_list, dim_he_list // 4),
            nn.ReLU(),
            nn.Linear(dim_he_list // 4, 1)
        )


        self.delta = nn.Parameter(torch.zeros(1))

    def forward(self, in_list):
        num_view = len(in_list)
        num_feat = in_list[0].shape[1]

        # stack => [N,V,d]
        if num_view == 3:
            x = torch.stack([in_list[0], in_list[1], in_list[2]], dim=1)
        elif num_view == 2:
            x = torch.stack([in_list[0], in_list[1]], dim=1)
        else:
            x = in_list[0].unsqueeze(1)

        # ===== baseline attention output =====
        sa = self.ScaledDotProductAttention(x, x, x)   # [N,V,d]

        # ===== MoE =====
        xg = self.gate_ln(x.detach())                  # [N,V,d]
        logits = self.moe_gate(xg)                     # [N,V,1]
        T = 2.0
        w = torch.softmax(logits / T, dim=1)

        w2 = w.squeeze(-1)  # [N, V]

        # 1) Entropy
        entropy = -(w2 * torch.log(w2 + 1e-8)).sum(dim=1).mean()  # Tensor

        # 2)  KL regularization term
        V = w2.size(1)
        uniform = torch.full_like(w2, 1.0 / V)
        kl_to_uniform = (w2 * (torch.log(w2 + 1e-8) - torch.log(uniform + 1e-8))).sum(dim=1).mean()  # Tensor


        self.gate_kl = kl_to_uniform
        self.gate_entropy = entropy


        with torch.no_grad():
            self.last_entropy = float(entropy.detach().cpu().item())
            self.last_w_mean = w.mean(dim=0).squeeze(-1).detach().cpu().numpy()
            self.last_delta = float(torch.tanh(self.delta).detach().cpu().item())

        fused = torch.sum(w * x.detach(), dim=1)       # [N,d]

        strength = torch.tanh(self.delta)
        sa = sa + strength * fused.unsqueeze(1)        # [N,V,d]
        # w: [N,V,1]

        with torch.no_grad():
            self.last_entropy = float(entropy.detach().cpu().item())


        with torch.no_grad():
            self.last_delta = float(strength.item())
            self.last_w_mean = w.mean(dim=0).squeeze(-1).detach().cpu().numpy()

        sa = F.leaky_relu(sa, 0.25)
        sa = F.dropout(sa, p=self.dropout, training=self.training)
        return sa.reshape(-1, num_view * num_feat)


def init_model_dict(num_view, num_class, dim_list, dim_gen_list, dim_he_list, model_dopout=0.5, num_heads=4):
    model_dict = {}
    for i in range(num_view):
        model_dict[f"E{i+1}"] = DSOSL(
            in_feats=[dim_list[i], dim_gen_list[i]],
            out_feats=dim_he_list[-1],
            hid_feats=dim_he_list,
            dropout=model_dopout,
            num_heads=num_heads
        )
        model_dict[f"C{i+1}"] = Classifier_1(dim_he_list[-1], num_class)

    model_dict["Fus"] = FusionHead(num_view, [dim_he_list[-1]], num_class, model_dopout)
    return model_dict


def init_optim(num_view, model_dict, lr_e=1e-4):
    optim_dict = {}
    for i in range(num_view):
        optim_dict["C{:}".format(i+1)] = torch.optim.Adam(
                list(model_dict["E{:}".format(i+1)].parameters())+list(model_dict["C{:}".format(i+1)].parameters()),
                lr=lr_e, weight_decay=1e-4)
    optim_dict["Fus"] = torch.optim.Adam(list(model_dict["Fus"].parameters()), lr=lr_e, weight_decay=1e-4)
    return optim_dict