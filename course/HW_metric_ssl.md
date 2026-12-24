# Homework: Open-Set Image Retrieval with Self-Supervised Pretraining and Metric Learning

Covers lectures L1 (Metric Learning) and L2 (Not Exactly Supervised Learning). The homework uses the CUB-200-2011 dataset.

| Item | Value |
| :---- | :---- |
| Format | Individual work |
| Duration | 3 weeks |
| Deliverables | Technical report (PDF), code (notebook or repository), `results.json`, in-person defense |
| Compute | Free Colab or Kaggle GPU (T4 or P100). The required experiments fit in about 6 to 8 GPU-hours |
| AI tools | Allowed, including coding agents. Usage must be disclosed (see Section 7\) |
| Grading | Up to 20 points, based on the defense. Up to 5 bonus points, also based on the defense |

&nbsp;

1\. Problem

You are building an image search system for a field guide in which new bird species are added after the model is trained. The model must embed photos so that photos of the same species are close, including species it has never seen labels for. The differences between species are small (a wing bar, the shape of a beak), while photos of one species vary a lot in pose, background and lighting. You have a pool of unlabeled photos and labels for only some species.

This is an open-set, fine-grained retrieval problem. It combines both lectures:

* **Self-supervised learning (L2):** adapt a representation to the bird domain from unlabeled photos.  
* **Metric learning (L1):** shape that representation with the labels you do have, so that nearest-neighbor search works on unseen species.

The research question for the report is: **does in-domain self-supervised pretraining, starting from ImageNet weights, improve metric learning on unseen species, and under which conditions (loss family, amount of labels)?**

## 2\. Data and protocol

Dataset: CUB-200-2011 (Wah et al., 2011): 11,788 photos of 200 North American bird species, about 59 per species. `download_cub(DATA_ROOT)` in `retrieval_eval.py` downloads it (about 1.1 GB) from the Caltech data repository. Species ids are 0-based in the code (species 1 to 200 in the files are 0 to 199).

| Split | Species | Images | Allowed use |
| :---- | :---- | :---- | :---- |
| `ssl` | 0 to 99 | 5,864 | Self-supervised pretraining, **labels not used** |
| `metric_train` | 0 to 79 | about 4,700 | Metric learning with labels |
| `val` | 80 to 99 | about 1,170 | Model selection only (early stopping, hyperparameters) |
| `test` | 100 to 199 | 5,924 | Final evaluation only |
| `probe_train`, `probe_test` | 0 to 99 | official CUB train/test images | Linear probe in E1 |

The train and test species follow the standard deep-metric-learning split of CUB (Musgrave et al., 2020). The training species are further split into `metric_train` and `val`.

Rules:

1. Use the provided `retrieval_eval.py` without modification. It defines the data loading, the splits (`make_splits`) and the metrics. The metric functions are the same as in the practice notebooks.  
2. No image of species 100 to 199 may be used for training or for any decision (hyperparameters, early stopping, choosing a checkpoint). This includes self-supervised pretraining. Report test numbers once per final model.  
3. Labels of species 80 to 199 may not be used for training. Labels of species 80 to 99 may be used for validation.  
4. Self-supervised pretraining on all images including the test species (`ssl_transductive`) is allowed only as a separately reported ablation (bonus). It must never be used for the main results.

**Metrics.** Leave-one-out retrieval on the 5,924 test images: every image is a query and the gallery is the other 5,923. Embeddings are L2-normalized and compared with cosine similarity.

* **mAP@R** (main metric). For each query, R is the number of same-species images in the gallery (about 58 here). AP@R averages precision at every relevant position within the top R. See Musgrave et al., 2020\.  
* **Recall@K** for K \= 1, 2, 4, 8: the fraction of queries with at least one same-species image in the top K.

**Backbone and inputs.** ResNet-18 from `torchvision` with ImageNet weights (`ResNet18_Weights.IMAGENET1K_V1`) for all core experiments. CUB is too small to train a network from scratch, so every method starts from these weights. Embedding dimension of your choice, at most 512\. Training images: random resized crop to 224 x 224 and horizontal flip. Evaluation: resize the shorter side to 256 and take the central 224 x 224 crop. `load_cub_images` caches all images at 256 px (about 2.3 GB of memory).

## 3\. Required experiments

All runs must log: configuration, seed, number of epochs, wall-clock GPU minutes, and the metrics from `retrieval_eval.py`. Save every scored run with `save_result(...)` into a single `results.json`.

### E0. Baselines

| ID | Model | Training |
| :---- | :---- | :---- |
| B0 | ResNet-18, random initialization | none (sanity check) |
| B1 | ResNet-18 from ImageNet weights, fine-tuned with cross-entropy on `metric_train` | standard classifier, embedding \= penultimate layer |
| B2 | ResNet-18 with ImageNet weights, frozen | none |

B2 shows how far generic ImageNet features go. B1 is the reference that every metric-learning method should beat on unseen species. If one does not, explain why.

### E1. Self-supervised pretraining in the bird domain

Starting from the ImageNet weights, continue training two self-supervised methods from different families on the `ssl` split:

* **Contrastive:** SimCLR or MoCo v2.  
* **Non-contrastive:** BYOL, SimSiam, Barlow Twins, VICReg or DINO.

Use the same epoch budget for both (50 to 100 epochs is a reasonable range on a T4; state your choice). For each method report:

1. Validation mAP@R (frozen backbone, species 80 to 99\) as a training curve. Use it to choose the checkpoint.  
2. Linear-probe accuracy on `probe_test` after training a linear classifier on `probe_train` (100 seen species, frozen backbone).  
3. Open-set retrieval (`retrieval_metrics`) on the `test` split, frozen backbone, no metric fine-tuning. Compare with B2: did in-domain SSL improve on ImageNet features?  
4. Collapse diagnostics (`collapse_stats`) for backbone features and projector outputs.

Use a small learning rate so that SSL adapts the ImageNet features instead of destroying them, and check this with the validation curve. Colab sessions disconnect. Save a checkpoint every few epochs and make training resumable.

### E2. Metric learning

Fine-tune on `metric_train` with two losses from different families:

* **Pair or tuple based, with mining:** contrastive, triplet with batch-hard or semi-hard mining, multi-similarity, or N-pair. Use a P x K sampler (P species, K images per species).  
* **Proxy or classification based:** ArcFace, CosFace, normalized softmax, or Proxy-Anchor.

Run each loss from two initializations: (a) ImageNet weights, (b) your best SSL checkpoint from E1. This gives a 2 x 2 table. Select checkpoints and hyperparameters on `val` only. For the four final cells, report mean and standard deviation over at least 3 seeds.

### E3. Label efficiency

With the better loss from E2, train with `label_fraction` \= 1.0 and 0.1 (optionally 0.3), from ImageNet and from SSL initialization. With 0.1 each species keeps about 6 labeled images. Plot test mAP@R against label fraction. State whether the gap between SSL and ImageNet initialization changes with the number of labels, and give a hypothesis for the trend you observe.

### E4. Retrieval at scale

CUB has only 11,788 images, which exact search handles instantly. Simulate a large catalog instead: embed all 11,788 images with your best model, then add noisy copies (Gaussian noise, re-normalized to unit length) until the catalog holds about 200,000 vectors. Use the real test embeddings as queries. Compare `faiss.IndexFlatIP` (exact) with one approximate index (`IndexHNSWFlat`, `IndexIVFFlat` or `IndexIVFPQ`). Report, for at least three index settings: overlap of the top-10 with exact search, query latency (ms per query, batch size 1 and batch size 1,000), index build time and memory. Plot the accuracy and latency trade-off. Use the starter's noise level (`E4_NOISE = 0.5`: the perturbation has half the length of the unit vector, so a copy keeps a cosine of about 0.89 with its source) or justify another value.

### E5. Analysis

1. Visualize test embeddings of 10 unseen species with t-SNE or UMAP for B2, your best SSL model (frozen) and your best fine-tuned model. Use all images of those species (about 600 points).  
2. Show 5 failure cases (query and top-5 results with wrong species) and give a hypothesis for each. Fine-grained errors often come from similar species, pose or background; say which applies.  
3. Formulate one question of your own and answer it with a controlled experiment. Examples: the effect of the temperature or the margin; embedding dimension; augmentation strength (color jitter can remove plumage color, which identifies many species); projector output versus backbone output for retrieval; input resolution.

## 4\. Bonus

Up to 5 bonus points can be given in addition to the main 20, based on how you present and defend extra work. Possible topics:

* Supervised contrastive loss (SupCon) or a joint SSL \+ metric objective, compared with E2.  
* Transductive ablation: SSL on `ssl_transductive` (including the unlabeled test images), reported separately and compared with the main protocol.  
* Open track: frozen DINOv2 / CLIP / SigLIP features, with and without metric fine-tuning of a small head, compared with your ResNet-18 pipeline (compute cost included).  
* Re-ranking (k-reciprocal) or query expansion, with an analysis of its cost.

## 5\. Deliverables

### 5.1 Technical report

PDF, at most 8 pages for the main text (A4, 11 pt), appendices not limited. Use this structure:

1. **Summary** (half a page): problem, approach, main numbers, main conclusion.

2. **Setup:** protocol, backbone, augmentations, training details. Enough for someone else to reproduce the results.

3. **Methods:** the SSL methods and losses you used, written in your own words with the loss equations. Explain why you chose them.

4. **Results:** tables for E0 to E4. The main table follows this format:

| Init | Loss | Labels | R@1 | R@8 | mAP@R | GPU min |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| ImageNet | triplet (batch-hard) | 100% |  |  |  |  |
| ImageNet \+ SimCLR | triplet (batch-hard) | 100% |  |  |  |  |
| ... |  |  |  |  |  |  |

5. **Analysis:** E5 and a discussion of the research question. Separate observations (what the numbers show) from hypotheses (why).

6. **Limitations:** what you could not test, sources of variance, threats to validity. One to address: ImageNet contains bird classes and may contain some CUB photos, which can favor ImageNet-initialized models.

7. **Appendix A, AI usage log** (Section 6).  
8. **Appendix B, compute log:** each run with GPU type, minutes and purpose.

9. **Appendix C, hyperparameters** for every reported run.

### 5.2 Code

A notebook or a repository with a README. One entry point must reproduce the main table from saved checkpoints. Save checkpoints in the starter's format (`backbone`, optional `head`, ...) so that the grader can reload them with `load_backbone`. Include `results.json` and the training logs (CSV or TensorBoard / W\&B export). Every number in the report must be traceable to a logged run.

### 5.3 Defense

30 minutes per student (but not limited), in person:

* 5 minutes: presentation, at most 5 slides (problem, method, main result, one insight, one failure).  
* 25 minutes: questions. Expect to:  
  * explain any line of your code or any equation in your report;  
  * predict the effect of a change (for example, "what happens to SimCLR if the temperature goes from 0.1 to 1.0?") and justify the prediction;  
  * interpret one of your plots;  
  * answer conceptual questions from both lectures (see the question bank published before the defense).

## 6\. Use of AI tools

AI assistants and coding agents are allowed for writing code, debugging, searching literature and editing text. The following rules apply:

1. **You are accountable for everything you submit.** During the defense you must be able to explain any part of the code or the report. A component you cannot explain is graded as not done.  
2. **Disclose usage in Appendix A.** For each tool, list what you used it for, how you checked its output, and at least one case where its output was wrong or misleading and how you found out.  
3. **Numbers must come from your own runs.** Fabricated or edited results, or citations to papers that do not exist, are treated as academic misconduct.  
4. **Evaluation code stays frozen.** Do not let an agent modify `retrieval_eval.py` or the split logic. The grader re-runs evaluation from your checkpoints.  
5. Sharing code or checkpoints between students is not allowed. Discussing ideas is allowed.

## 7\. Grading

You can earn a maximum of 20 points, based on your defense performance. The report, code and `results.json` are required, and the questions are based on them, but they are not scored on their own.

Up to 5 bonus points can be given in addition, also based on your defense performance (Section 5).

## 8\. Practical notes

* **Compute.** ResNet-18 at 224 x 224 with mixed precision (`torch.autocast`) processes a few hundred images per second on a T4. One SSL epoch on the 5,864 `ssl` images with two views takes roughly 40 to 60 seconds, so 100 epochs take 1 to 1.5 hours. A metric-learning run on `metric_train` (40 to 60 epochs) takes 5 to 10 minutes. Kaggle offers about 30 GPU-hours per week; Colab limits vary.  
* **Augmentation cost.** On a free session the CPU, not the GPU, often limits SSL speed. In a calibration run, SimCLR's default color jitter doubled the epoch time compared with crops and flips only. Measure images per second before a long run.  
* **Data loading.** Decoding JPEGs on the two CPU cores of a free session is slow. Cache the images once with `load_cub_images` and apply the augmentations to the cached arrays. The cache is written next to the data, so `DATA_ROOT` must be writable. On Kaggle the starter uses `/tmp/cub_data`, which keeps the data out of the saved notebook output.  
* **Batch size.** Batches of 128 to 256 images at 224 px fit on a T4 with mixed precision. MoCo (queue of negatives) and the non-contrastive methods depend less on batch size than SimCLR.  
* **Learning rate.** Fine-tuning from ImageNet weights needs a smaller learning rate than training from scratch. A common choice for metric learning is AdamW with about 1e-4 for the backbone and 10 times more for a new head or proxies.  
* **Reference figures.** Musgrave et al. (2020) report test mAP@R of about 0.25 on this CUB split for a 512-dimensional BN-Inception network with ImageNet weights and well-tuned losses. A ResNet-18 at the same resolution is expected to score lower. In a calibration run on a T4 with short, untuned training (30 epochs, P \= 16, K \= 8), ArcFace from ImageNet weights reached about 0.15 test mAP@R and batch-all triplet about 0.12. Use these as a lower reference that a tuned run should beat.  
* **Monitor SSL from epoch 0\.** Continued SSL training on 5,864 images can make the ImageNet features worse for retrieval as well as better. Evaluate validation mAP@R before the first epoch (that is B2 on the validation split) and every few epochs, keep the best checkpoint, and report the curve.  
* **Libraries.** You may use `pytorch-metric-learning`, `lightly` or `solo-learn`. If you do, explain in the report what the library call computes. The defense will check this.

## 9\. References

* Wah, Branson, Welinder, Perona, Belongie. The Caltech-UCSD Birds-200-2011 Dataset. Caltech technical report CNS-TR-2011-001, 2011\.  
* Hadsell, Chopra, LeCun. Dimensionality Reduction by Learning an Invariant Mapping. CVPR 2006\.  
* Schroff, Kalenichenko, Philbin. FaceNet. CVPR 2015\.  
* Hermans, Beyer, Leibe. In Defense of the Triplet Loss for Person Re-Identification. 2017\.  
* Wang et al. Multi-Similarity Loss with General Pair Weighting. CVPR 2019\.  
* Deng et al. ArcFace. CVPR 2019\.  
* Kim et al. Proxy Anchor Loss for Deep Metric Learning. CVPR 2020\.  
* Musgrave, Belongie, Lim. A Metric Learning Reality Check. ECCV 2020\.  
* Chen et al. SimCLR. ICML 2020\. He et al. MoCo. CVPR 2020\. Chen et al. MoCo v2. 2020\.  
* Grill et al. BYOL. NeurIPS 2020\. Chen, He. SimSiam. CVPR 2021\.  
* Zbontar et al. Barlow Twins. ICML 2021\. Bardes, Ponce, LeCun. VICReg. ICLR 2022\.  
* Caron et al. DINO. ICCV 2021\. Oquab et al. DINOv2. TMLR 2024\.  
* Khosla et al. Supervised Contrastive Learning. NeurIPS 2020\.  
* Wang, Isola. Understanding Contrastive Representation Learning through Alignment and Uniformity. ICML 2020\.  
* da Costa et al. solo-learn: A Library of Self-supervised Methods for Visual Representation Learning. JMLR 2022\.  
* Johnson, Douze, Jégou. Billion-scale similarity search with GPUs (FAISS). 2017\.