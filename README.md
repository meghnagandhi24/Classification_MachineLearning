# Classification & Machine Learning — Algorithm Selection & Optimisation

**Meghana Gandhi | AI Architecture · AI Engineering**

Choosing a machine learning model requires more than comparing accuracy. Learning mechanisms, regularisation, data geometry and feature dimensionality all influence which algorithm is appropriate for a given problem.

This project combines mathematical implementation, comparative experimentation and engineering decision-making across supervised and unsupervised learning. It builds on the **IIT Delhi — AI/ML for Industry** programme, including an extended comparison of clustering configurations.

## Key Experimental Outcomes

| Investigation | Recorded outcome |
| --- | --- |
| [Algorithm implementation](#milestone-01--understand-how-algorithms-learn) | Logistic regression loss fell from **0.8898 to 0.2517**; custom and Scikit-learn decision trees both recorded **55.27%** evaluation accuracy at depth 3. |
| [Unsupervised learning](#milestone-03--discover-hidden-data-structures) | Nine clustering configurations compared; Manhattan DBSCAN improved noise-detection F1 from **0.2069 to 0.5405** at the tested settings. |
| [Efficient classification](#milestone-04--engineer-efficient-classification-models) | KNN recorded **88.75%** accuracy with 50 PCA components versus 87.50% with 784 features. Feature count fell by **93.62%**. |

These are recorded experimental results, not production benchmarks. The PCA comparison is exploratory because PCA was fitted before the data split and hyperparameters were explored using evaluation scores.

## Engineering Journey

| Milestone | Engineering focus |
| --- | --- |
| [01 — Understand How Algorithms Learn](#milestone-01--understand-how-algorithms-learn) | Logistic regression and decision tree implementation |
| [02 — Optimise Classification Decisions](#milestone-02--optimise-classification-decisions) | SVM objective and regularisation |
| [03 — Discover Hidden Data Structures](#milestone-03--discover-hidden-data-structures) | Clustering, distance metrics, noise detection and image segmentation |
| [04 — Engineer Efficient Classification Models](#milestone-04--engineer-efficient-classification-models) | PCA and comparative classifier evaluation |

```mermaid
flowchart LR
    A["Understand<br/>Learning mechanisms"] --> B["Optimise<br/>Decision boundaries"]
    B --> C["Discover<br/>Data structure"]
    C --> D["Engineer<br/>Efficient models"]
    classDef stage fill:#ffffff,stroke:#085c49,stroke-width:3px,color:#143d34
    class A,B,C,D stage
    linkStyle default stroke:#085c49,stroke-width:2.5px
```

The milestones are complementary investigations on different datasets, not a single integrated training pipeline.

## Milestone 01 — Understand How Algorithms Learn

### A. Logistic Regression — Synthetic Data

**Objective:** Understand how a binary classifier learns a decision boundary and compare a scratch implementation with Scikit-learn.

**Design rationale:** Use sigmoid probabilities, binary cross-entropy and gradient descent. This exposes the learning mechanism rather than treating a library estimator as a black box.

| Mathematical concept | Formula |
| --- | --- |
| Sigmoid probability | $\hat{y}=\sigma(z)=\frac{1}{1+e^{-z}}$ |
| Binary cross-entropy | $L=-\frac{1}{m}\sum_{i=1}^{m}[y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)]$ |
| Gradient descent | $\theta\leftarrow\theta-\alpha\nabla_\theta L$ |

Here $m$ is the observation count, $y_i$ is the binary label, $\hat{y}_i$ is the predicted probability and $\alpha$ is the learning rate.

**Recorded outcome:** Loss decreased from **0.8898 to 0.2517**, illustrating convergence on the synthetic dataset.

[![Recorded gradient descent loss](docs/images/cls-loss.png)](docs/images/cls-loss.png)

| Custom logistic regression | Scikit-learn logistic regression |
| :---: | :---: |
| [![Custom decision boundary](docs/images/cls-boundary.png)](docs/images/cls-boundary.png) | [![Scikit-learn decision boundary](docs/images/cls-boundary-sk.png)](docs/images/cls-boundary-sk.png) |

<details>
<summary><strong>View Python implementation — Loss and gradient update</strong></summary>

```python
h = calc_h(XX, theta)
loss_ = -((y * np.log(h) + (1 - y) * np.log(1 - h)).mean())
gradient = np.dot(XX.T, (h - y)) / m
theta -= alpha * gradient
```

</details>

### B. Decision Tree — Industrial Fault Classification

**Objective:** Understand how recursive feature splits distinguish industrial fault categories.

**Inputs & assumptions:** 1,941 steel plate observations; maximum tree depth of 3 for the comparison.

**Design rationale:** Implement Gini impurity and recursive splits, then compare the resulting classifier with Scikit-learn.

| Mathematical concept | Formula |
| --- | --- |
| Gini impurity | $G=1-\sum_c p_c^2$ |

Here $p_c$ is the proportion of observations in class $c$ within the node.

**Recorded outcome:** Both implementations achieved **55.27%** evaluation accuracy at the specified depth. The result supports implementation consistency at this setting, not high absolute classification performance.

| Scratch decision tree | Scikit-learn decision tree |
| :---: | :---: |
| [![Scratch tree confusion matrix](docs/images/cls-tree.png)](docs/images/cls-tree.png) | [![Scikit-learn tree confusion matrix](docs/images/cls-tree-sk.png)](docs/images/cls-tree-sk.png) |

<details>
<summary><strong>View Python implementation — Gini impurity</strong></summary>

```python
def gini(y):
    m = len(y)
    sum_pc = 0
    for c in np.unique(y):
        c_count = np.sum(y == c)
        pc = c_count / m
        sum_pc = sum_pc + pc**2
    gini_value_ = 1. - sum_pc
    return gini_value_
```

</details>

**Engineering implications:** Implementing core learning mechanisms makes model behaviour, split decisions and optimisation trade-offs easier to interpret.

## Milestone 02 — Optimise Classification Decisions

### Support Vector Machines

**Objective:** Investigate the balance between classification error and regularisation in a linear SVM.

| Parameter | Experimental setting |
| --- | --- |
| Dataset | Synthetic classification data, 20 features |
| Observations | 1,000 per split |
| Regularisation | Sweep of 100 values |
| Implementation | CVXPY convex optimisation |

**Design rationale:** Formulate a regularised hinge-loss objective using the unsquared L2 norm penalty implemented in the notebook.

| Mathematical concept | Formula |
| --- | --- |
| Hinge loss | $\ell_i=\max(0,1-y_i(x_i^T\beta-v))$ |
| Recorded objective | $\min_{\beta,v}\frac{1}{m}\sum_i\ell_i+\frac{\lambda}{2}\lVert\beta\rVert_2$ |

Here $\beta$ is the weight vector, $v$ the offset subtracted in the decision function, $y_i$ the signed class label and $\lambda$ the regularisation parameter.

**Recorded outcome:** Error curves compare predictions with the underlying noise-free synthetic decision rule across regularisation values.

[![Original SVM regularisation trade-off curve](docs/images/cls-svm.svg)](docs/images/cls-svm.svg)

<details>
<summary><strong>View Python implementation — CVXPY objective</strong></summary>

```python
beta = cp.Variable((n, 1))
v = cp.Variable()
loss = cp.sum(cp.pos(1 - cp.multiply(Y, X @ beta - v)))
reg = 0.5 * cp.norm(beta, 2)
lambd = cp.Parameter(nonneg=True)
prob = cp.Problem(cp.Minimize(loss/m + lambd*reg))
```

</details>

**Engineering implications:** Regularisation controls the balance between fitting the data and controlling weight magnitude. Select it according to the evaluation objective rather than assuming a universally optimal setting.

## Milestone 03 — Discover Hidden Data Structures

### A. K-Means — Algorithm Implementation

**Objective:** Understand how clusters can be discovered without class labels through iterative centroid assignment and recomputation.

| Mathematical concept | Formula |
| --- | --- |
| K-means objective | $J=\sum_{i=1}^{m}\lVert x_i-\mu_{z_i}\rVert_2^2$ |
| Centroid assignment | $z_i=\arg\min_j\lVert x_i-\mu_j\rVert_2^2$ |

Here $z_i$ is the assigned cluster index and $\mu_j$ is the centroid of cluster $j$.

**Recorded outcome:** The original K-means visualisation records eight iterations of the algorithm.

[![Original K-means iterations](docs/images/cls-kmeans.png)](docs/images/cls-kmeans.png)

<details>
<summary><strong>View Python implementation — Centroid assignment</strong></summary>

```python
def find_closest_centroids(X, centroids):
    distances = np.sqrt(((X - centroids[:, np.newaxis])**2).sum(axis=2))
    return np.argmin(distances, axis=0)
```

</details>

### B. Comparative Clustering — Distance, Linkage and Noise

**Objective:** Evaluate how algorithm choice, distance metric and linkage influence cluster structure and noise detection.

| Parameter | Experimental setting |
| --- | --- |
| Dataset | 300 synthetic observations from five clusters and 50 injected noise points |
| Preprocessing | StandardScaler fitted to all 350 observations |
| Agglomerative clustering | Complete and average linkage; Euclidean, Manhattan and cosine distances; five clusters |
| K-means | Five clusters |
| DBSCAN | Euclidean and Manhattan distances; eps = 0.3, min_samples = 5 |
| Evaluation | Silhouette, adjusted Rand index (ARI), noise precision, recall and F1 |

Ground-truth labels were used only for evaluation.

| Reference data | Average-linkage cosine |
| :---: | :---: |
| [![Five generated clusters and noise](docs/images/cls-distance-0.png)](docs/images/cls-distance-0.png) | [![Average linkage cosine clustering](docs/images/cls-distance-6.png)](docs/images/cls-distance-6.png) |

**Recorded comparative results**

| Algorithm / linkage | Distance | Silhouette (own metric) | Silhouette (Euclidean) | ARI | Clusters | Noise |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Complete | Euclidean | 0.4660 | 0.4660 | 0.6329 | 5 | 0 |
| Complete | Manhattan | 0.5558 | 0.5444 | 0.5690 | 5 | 0 |
| Complete | Cosine | 0.8843 | 0.5977 | 0.6682 | 5 | 0 |
| Average | Euclidean | 0.6311 | 0.6311 | **0.6954** | 5 | 0 |
| Average | Manhattan | 0.6145 | 0.6182 | 0.6001 | 5 | 0 |
| Average | Cosine | 0.8843 | 0.5977 | 0.6682 | 5 | 0 |
| DBSCAN | Euclidean | 0.5909 | 0.5909 | 0.6072 | 6 | 8 |
| DBSCAN | Manhattan | 0.5723 | 0.5823 | 0.6834 | 7 | 24 |
| K-means | Euclidean | 0.6352 | **0.6352** | 0.6936 | 5 | 0 |

Silhouette excludes predicted noise, whereas ARI includes all points. Silhouette scores calculated under different distance metrics are not directly comparable; common Euclidean scores can also cover different subsets.

**Noise detection comparison**

| DBSCAN distance | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Euclidean | 0.7500 | 0.1200 | 0.2069 |
| Manhattan | 0.8333 | 0.4000 | **0.5405** |

| DBSCAN — Euclidean | DBSCAN — Manhattan |
| :---: | :---: |
| [![DBSCAN Euclidean clusters](docs/images/cls-distance-7.png)](docs/images/cls-distance-7.png) | [![DBSCAN Manhattan clusters](docs/images/cls-distance-8.png)](docs/images/cls-distance-8.png) |

**Interpretation:**

- Average-linkage Euclidean achieved the highest ARI, 0.6954, while K-means achieved the highest common Euclidean silhouette, 0.6352.
- Cosine linkage achieved 0.8843 under its own metric, but did not achieve the highest agreement with the reference labels.
- Manhattan DBSCAN improved noise F1 from 0.2069 to 0.5405, but returned seven clusters instead of the five generated clusters.
- A fixed epsilon does not describe equivalent neighbourhoods across distance metrics; these findings are specific to the chosen data and settings.

### C. Applied K-Means — Image Segmentation

The clustering mechanism was also applied to pixel-based image segmentation across K = 2, 4, 6, 8, 10, 15, 20 and 40.

[![Original mountain landscape segmentation at different cluster counts](docs/images/cls-mountain-segmentation.png)](docs/images/cls-mountain-segmentation.png)

**Engineering implications:** Distance functions and evaluation criteria should reflect the geometry and purpose of the data. A single clustering score does not establish the best model.

## Milestone 04 — Engineer Efficient Classification Models

### PCA Across Classification Algorithms

**Objective:** Investigate how feature dimensionality influences classification accuracy and recorded computational time.

| Parameter | Experimental setting |
| --- | --- |
| Dataset | 2,000 MNIST images |
| Original representation | 784 flattened features |
| Reduced representations | 500, 250 and 50 PCA components |
| Classifiers | Logistic regression, decision tree, random forest, SVM and KNN |

**Design rationale:** Compare multiple classifiers before and after dimensionality reduction to investigate the trade-off between feature count and recorded classification behaviour.

```mermaid
flowchart LR
    A["MNIST<br/>784 features"] --> B["Original features"]
    A --> C["PCA<br/>500, 250, 50"]
    B --> D["Five classifiers"]
    C --> D
    D --> E["Accuracy &<br/>recorded time"]
    classDef stage fill:#ffffff,stroke:#085c49,stroke-width:3px,color:#143d34
    class A,B,C,D,E stage
    linkStyle default stroke:#085c49,stroke-width:2.5px
```

**Evaluation scope:** PCA was fitted before splitting and hyperparameters were explored using evaluation scores. The results illustrate exploratory trade-offs, not unbiased independent test performance. Recorded timings exclude PCA fitting.

**Recorded classification accuracy**

| Classifier | 784 features | 500 components | 250 components | 50 components |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 87.75% | 87.25% | 87.50% | 87.50% |
| Decision tree | 69.75% | 63.00% | 64.50% | 68.00% |
| Random forest | 89.00% | 83.25% | 83.75% | 86.75% |
| SVM | 90.50% | 90.50% | **90.75%** | 89.50% |
| KNN | 87.50% | 87.75% | 87.75% | **88.75%** |

[![Accuracy across feature representations — reconstructed from recorded experimental results](docs/images/cls-comparison.png)](docs/images/cls-comparison.png)

**Recorded execution time (seconds)**

| Classifier | 784 features | 50 components |
| --- | ---: | ---: |
| Logistic regression | 3.769 | 0.364 |
| Decision tree | 0.389 | 0.104 |
| Random forest | 5.028 | 4.958 |
| SVM | 1.330 | 0.183 |
| KNN | 0.342 | 0.030 |

These are recorded execution times, not controlled end-to-end latency benchmarks.

| SVM — original features | KNN — original features |
| :---: | :---: |
| [![Original SVM baseline confusion matrix](docs/images/cls-svm-matrix.png)](docs/images/cls-svm-matrix.png) | [![Original KNN baseline confusion matrix](docs/images/cls-knn-matrix.png)](docs/images/cls-knn-matrix.png) |

<details>
<summary><strong>View Python implementation — Exploratory PCA helper</strong></summary>

```python
from sklearn.decomposition import PCA

def PCA_variouscomp(percentage, images):
    pca = PCA(percentage)
    pca.fit(images)
    components = pca.transform(images)
    return components
```

This excerpt shows the original explained-variance-based helper. A rigorous evaluation would fit PCA only on training data, transform the held-out data and tune hyperparameters on separate validation data or within cross-validation.

</details>

**Interpretation:** In the recorded comparison, KNN achieved 88.75% with 50 components, a 93.62% reduction in feature count relative to 784 features. SVM achieved its highest recorded accuracy (90.75%) at 250 components. A smaller representation did not benefit all classifiers equally.

**Engineering implications:** Feature compression can offer useful computational trade-offs, but must be evaluated within a leakage-free pipeline before deployment decisions.

## Engineering Conclusion

| Engineering question | Capability demonstrated |
| --- | --- |
| How does an algorithm learn? | Implement and interpret learning mechanisms |
| How should decisions be optimised? | Formulate convex objectives and evaluate regularisation |
| How can hidden patterns be discovered? | Compare clustering geometry, linkage and noise behaviour |
| How can classification become efficient? | Evaluate feature dimensionality and model-specific trade-offs |

These investigations illustrate the engineering reasoning behind algorithm selection for industrial quality control, customer segmentation, pattern discovery and feature compression.

## Technology Stack

Python · NumPy · Scikit-learn · CVXPY · Matplotlib · TensorFlow / Keras

## About This Repository

Public engineering showcase containing selected mathematical formulations, recorded experimental outcomes, notebook excerpts and visual evidence. The classifier comparison chart was reconstructed from recorded values; the other figures are drawn from the existing portfolio evidence. Excerpts illustrate the implementation but are not standalone runnable notebooks. Full notebooks and datasets are not distributed.

[LinkedIn](https://linkedin.com/in/meghana-gandhi24) · [GitHub](https://github.com/meghnagandhi24)
