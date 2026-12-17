# Fraud Detection with Graph Neural Networks

Train a GNN fraud classifier on a heterogeneous transaction graph — locally or in Colab (no SageMaker required).

## What

Refactor of [awslabs/sagemaker-graph-fraud-detection](https://github.com/awslabs/sagemaker-graph-fraud-detection) using [DGL](https://github.com/dmlc/dgl) + PyTorch. Builds a heterogeneous graph from [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) data and learns node representations for fraud vs non-fraud.

Also a template for other heterogeneous-graph fraud settings (accounts, orders, devices).

![Graph intro](graph_intro.png)

## Why

Fraud is relational: cards, devices, emails, and addresses form a graph. GNNs capture those links better than tabular models alone — useful for research demos and teaching graph ML for risk.

Reported run (imbalanced data; precision prioritized): **Precision ≈ 0.86**, **ROC ≈ 0.92** on the constructed graph (~726k nodes, ~19.5M edges).

## How to run

**Prereqs:** Python 3 + PyTorch + DGL. CPU training is recommended.

1. **Data** — Download IEEE-CIS CSVs from [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection/data) into `./ieee-data/`.
2. **Prepare** — Run [`10_data_loader.ipynb`](10_data_loader.ipynb) (skip the first Colab-only cells if local). Outputs go to `./data/`.
3. **Train** — Run [`20_modeling.ipynb`](20_modeling.ipynb) or `train.py`. Models land in `./model/`.
4. **Visualize** — [`30_visual.ipynb`](30_visual.ipynb); plots/records in `./output/`.

```bash
git clone https://github.com/salihtutun/fraud-detection-gnn.git
cd fraud-detection-gnn
# place Kaggle CSVs in ieee-data/, then open the notebooks in Jupyter/Colab
```

License: see [LICENSE](LICENSE).

---

> Maintained by [Salih Tutun, PhD](https://github.com/salihtutun) · [Cobsmind](https://cobsmind.com/en/) · [WashU Olin](https://olin.wustl.edu)
