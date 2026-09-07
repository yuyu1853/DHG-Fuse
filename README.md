# DHG-Fuse

#### DHG-Fuse:  A dual-semantic heterogeneous graph learning framework with inter-sample relational modeling and adaptive cross-omics fusion for cancer subtype classification. For each omics modality, DHG-Fuse constructs two complementary graph structures: a homophilic sample similarity graph based on cosine similarity, which captures sample-level similarity semantics, and a feature-sample heterogeneous association graph based on omics feature profiles, which models interaction semantics between samples and molecular features. An omics-specific encoder learns representations from both graphs, followed by a gating mechanism for semantic-level adaptive fusion. The resulting omics-specific representations are further integrated using multi-head self-attention to capture inter-omics dependencies and a mixture-of-experts (MoE) gating strategy to dynamically assign weights to estimate the contribution of each modality for individual samples. The fused representations are then used for subtype classification. An independent post hoc biomarker extraction strategy is additionally introduced to improve biological interpretability.

# Requirment

Python 3.11.4;

Numpy 1.25.2;

Pytorch 2.0.1;

sklearn 1.3.1;

DGL 1.1.2+cu117;



# Files

*main_DHG-Fuse.py*: Examples of DHG-Fuse for classification tasks

*train_test.py*: Training and testing functions

*models.py*: DHG-Fuse models

*utils.py*: Supporting functions

*main_biomarker.py*: Examples for identifying biomarkers

*feat_importance.py*: Feature importance functions