# DHG-Fuse

#### DHG-Fuse: A dual-semantic heterogeneous graph learning framework integrating inter-sample relational modeling and adaptive cross-omics fusion for cancer subtype classification. For each omics modality, DHG-Fuse constructs two complementary graph structures: a homophilic sample similarity graph based on cosine similarity to capture sample-level similarity semantics, and a feature-sample heterogeneous association graph based on omics feature profiles to model interaction semantics between samples and molecular features. An omics-specific encoder learns representations from both graphs, which are adaptively fused through a semantic-level gating mechanism. The resulting omics-specific representations are integrated using multi-head self-attention to capture inter-omics dependencies and a mixture-of-experts (MoE) gating mechanism to dynamically assign modality-specific weights, thereby estimating the contribution of each modality to individual samples. The fused representations are used for cancer subtype classification. An independent post hoc biomarker extraction strategy is employed to enhance biological interpretability. Independent external validation assesses the classification performance of DHG-Fuse across different data sources, demonstrating its potential for cross-cohort generalization.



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


# Input settings in main_DHG-Fuse.py

Edit the input settings at the beginning of the `if __name__ == "__main__"` block:

```python
data_folder = "COADREAD"       # BRCA / COADREAD / STAD / UCEC
data_source = "original"       # original / independent
checkpoint = "1"               # Three-omics checkpoint for original data
testonly = True
```

- `data_folder` selects one of the four cancer datasets.
- `data_source="original"` reads the training/test files from the corresponding dataset directory and uses a three-omics checkpoint.
- `data_source="independent"` reads the external cohort under `independent_validation_csv/<dataset>/` and automatically uses the compatible checkpoint: BRCA and COADREAD use their dual-omics checkpoints, while STAD and UCEC use checkpoint `1` of the three-omics model.
- `checkpoint` is used for original-dataset testing. Available runs are BRCA `1`/`2`, and COADREAD, STAD and UCEC `1`/`2`/`3`.
- Independent cohorts are evaluation-only, so `testonly` must be `True`.

Run from the project root:

```bash
python main_DHG-Fuse.py
```


# external_validation.py

`external_validation.py` evaluates the four independent cohorts with their compatible pretrained checkpoints. It checks input availability, feature dimensions and label ranges before inference. Metrics and confusion matrices are printed to the terminal only; no result files or output directories are created.

Evaluate all independent cohorts once:

```bash
python external_validation.py
```

Evaluate selected cohorts:

```bash
python external_validation.py --datasets BRCA COADREAD
```

Set the number of repeated runs and the initial random seed when required:

```bash
python external_validation.py --datasets STAD UCEC --repeats 3 --seed 20261130
```
