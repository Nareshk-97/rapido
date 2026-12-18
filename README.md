<div align="center">

# FedGT

### Malicious-Client Classification for Federated Learning Environments

*A Random Forest classifier that labels federated-learning clients as `Normal` or one of five attack categories from six network and resource telemetry features, served through a Flask web application and a Streamlit dashboard.*

<br>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2.3-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26.4-013243?logo=numpy&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-web%20app-000000?logo=flask&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.58.0-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-not%20specified-lightgrey)

![Last commit](https://img.shields.io/github/last-commit/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation)
![Repo size](https://img.shields.io/github/repo-size/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation)

**Domain:** Artificial Intelligence · Machine Learning · Federated Learning · Cybersecurity · Distributed Systems · Intelligent Threat Classification

**Author:** [Naresh Kille](https://github.com/Nareshk-97) · **Repository:** [Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation](https://github.com/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation)

</div>

---

> **Implementation scope, stated up front.** This repository implements a **supervised, centralized classifier** (Random Forest) over a 12,000-row tabular dataset, plus two front ends. It does **not** implement federated training, secure aggregation, cryptographic protection, or group-testing-based identification. Those appear in the project title and in [Section 22](#22-future-engineering-roadmap) as the research context and roadmap, not as completed functionality.

---

## Table of Contents

1. [01. Project Identity](#01-project-identity)
2. [02. Executive Summary](#02-executive-summary)
3. [04. Problem Definition](#04-problem-definition)
4. [05. Project Objectives](#05-project-objectives)
5. [06. Solution Approach](#06-solution-approach)
6. [07. Core Capabilities](#07-core-capabilities)
7. [08. System Architecture](#08-system-architecture)
8. [09. End-to-End Execution Flow](#09-end-to-end-execution-flow)
9. [10. Dataset Engineering](#10-dataset-engineering)
10. [11. Machine Learning Architecture](#11-machine-learning-architecture)
11. [12. Model Evaluation](#12-model-evaluation)
12. [13. Feature Importance Analysis](#13-feature-importance-analysis)
13. [14. Technology Stack](#14-technology-stack)
14. [15. Application Architecture](#15-application-architecture)
15. [16. Project Directory Structure](#16-project-directory-structure)
16. [17. Installation and Environment Setup](#17-installation-and-environment-setup)
17. [18. Application Execution](#18-application-execution)
18. [19. Model Artifacts and Reproducibility](#19-model-artifacts-and-reproducibility)
19. [20. Security Considerations](#20-security-considerations)
20. [21. Limitations and Engineering Considerations](#21-limitations-and-engineering-considerations)
21. [22. Future Engineering Roadmap](#22-future-engineering-roadmap)
22. [23. Testing and Validation](#23-testing-and-validation)
23. [24. Troubleshooting](#24-troubleshooting)
24. [25. Author and Project Information](#25-author-and-project-information)
25. [26. License and Acknowledgements](#26-license-and-acknowledgements)
26. [Appendix A. Technical Evidence Checklist](#appendix-a-technical-evidence-checklist)

---

## 01. Project Identity

| Attribute | Value |
|---|---|
| Project name | FedGT |
| Repository | `Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation` |
| One-line description | Random Forest classification of federated-learning clients into `Normal` and five attack categories from six telemetry features |
| Language / runtime | Python, `runtime.txt` pins `python-3.11` |
| Interfaces | Flask web app (login, predictor, dashboard) and Streamlit app (home, prediction, dashboard) |
| Model | `RandomForestClassifier(n_estimators=100, random_state=42)`, six input features, six output classes |
| Stored result | 99.75% hold-out accuracy on 2,400 test rows (`metrics.json`) |
| Author | Naresh Kille ([@Nareshk-97](https://github.com/Nareshk-97)) |

---

## 02. Executive Summary

**What FedGT is.** FedGT is a machine-learning application that predicts the behavioural category of a client in a federated-learning (FL) deployment. Given six measurements for a client (packet loss rate, latency, upload throughput, download throughput, CPU usage, memory usage), it returns one of six labels: `Normal`, `Eavesdropping`, `Data Poisoning`, `Model Inversion`, `DDoS Participant`, or `Sybil Attack`.

**Why it exists.** FL lets many parties train a shared model without pooling raw data, but it also lets any participant submit arbitrary updates or behave abnormally on the network. Identifying which clients are behaving maliciously is a prerequisite for protecting the global model. FedGT explores the *classification* side of that problem and packages it as a usable application.

**Technical approach.** A tabular dataset of 12,000 labelled client records is split 80/20, a scikit-learn Random Forest is trained on the 80% partition, evaluated on the 20% partition, and serialized with Joblib along with a small `metrics.json` (accuracy, class counts, feature importances). Two applications load these artifacts: a Flask app with session-based login, a six-field prediction form, and a Chart.js dashboard; and a Streamlit app with navigation across Home, Prediction, and Dashboard.

**Intended users.** Students and engineers studying FL security, reviewers evaluating the project as an ML engineering portfolio piece, and researchers who want a baseline classifier to compare against future FL-integrated detection methods.

**Current implementation scope.** Centralized supervised classification and its two front ends. The dataset shows strong signs of being synthetic (see [Section 10](#10-dataset-engineering)), so the reported accuracy measures how well the model learns the dataset's labelling structure, not real-world detection performance.

---

## 04. Problem Definition

### The general security problem

Federated Learning distributes training across many clients that send model updates, not raw data, to an aggregator. This preserves data locality but moves the attack surface to the participants and the channel.

| Threat | Description | Typical effect |
|---|---|---|
| Malicious participants | A client deliberately deviates from the protocol | Degrades or steers the global model |
| Data poisoning | A client trains on manipulated data or labels | Biased or backdoored global model |
| Model inversion | An adversary reconstructs training data or attributes from shared updates or the model | Privacy leakage |
| Eavesdropping | Passive interception of updates in transit | Exposure of update contents |
| Sybil attacks | One adversary registers many fake clients | Disproportionate influence on aggregation |
| DDoS-related behaviour | Clients flood or exhaust the aggregation service | Availability loss, stalled rounds |
| Trust and reliability | The aggregator cannot assume honest, well-provisioned clients | Need for client vetting, robust aggregation, monitoring |

Secure aggregation protocols aim to ensure the server sees only the aggregate of client updates. That protects individual updates but also makes it harder to inspect them for poisoning, which motivates research on identifying malicious clients without seeing individual updates (the setting suggested by the repository title and by group-testing approaches).

### What this repository actually addresses

This repository addresses **one narrow slice**: supervised classification of a client's attack category from six network and resource telemetry features. It does not model FL rounds, gradients, updates, aggregation, or cryptography.

---

## 05. Project Objectives

| Category | Objective | Status |
|---|---|---|
| **Primary** | Classify a client into one of six behavioural categories from telemetry | Implemented |
| **Technical** | Reproducible training script with fixed split and seed; persisted model and metrics | Implemented |
| **Technical** | Pin runtime and dependency versions | Implemented (`requirements.txt`, `runtime.txt`) |
| **Security** | Cover five attack categories relevant to FL: eavesdropping, data poisoning, model inversion, DDoS, Sybil | Implemented as labels in the dataset |
| **Security** | Real FL training with secure aggregation and group-testing identification | Not implemented (roadmap) |
| **Machine learning** | Multiclass Random Forest with accuracy and feature-importance reporting | Implemented |
| **Application** | Interactive single-client prediction and an analytics dashboard in two frameworks | Implemented |
| **Application** | Basic session-gated access in Flask | Implemented (hardcoded demo credentials, see [Section 20](#20-security-considerations)) |

---

## 06. Solution Approach

The implemented lifecycle is a conventional supervised-learning pipeline:

1. **Data.** `malicious_clients.csv` holds 12,000 rows of six numeric features and one string label.
2. **Training.** `train.py` separates `Label` from the features, splits 80/20 with `random_state=42`, and fits a 100-tree Random Forest.
3. **Evaluation.** Hold-out accuracy is computed. A full `classification_report` is computed in memory but is not printed or saved.
4. **Persistence.** The model is written to `model.pkl`; `metrics.json` stores accuracy, total samples, class counts, and feature importances.
5. **Serving.** Flask (`App.py/app.py`) and Streamlit (`streamlit_app.py`) load both artifacts at start-up, accept six numbers, and return the predicted label. Both render the stored metrics on a dashboard.

| Capability | Status |
|---|---|
| Tabular multiclass classification | Implemented |
| Web and dashboard front ends | Implemented |
| Multi-client FL simulation | Proposed |
| Secure aggregation protocol | Proposed |
| Group-testing identification (the "GT" research direction) | Proposed |

---

## 07. Core Capabilities

| Feature | Technical description | Implementation component | Expected output |
|---|---|---|---|
| Model training | 80/20 split, Random Forest fit, accuracy, serialization | `train.py` | Console accuracy line, `model.pkl`, `metrics.json` |
| Single-client prediction (Flask) | Six float form fields posted to `/predict`, `model.predict` on a single row | `App.py/app.py`, `templates/index.html` | Predicted class label on the page, or an error message |
| Single-client prediction (Streamlit) | Six `st.number_input` widgets, Predict button | `streamlit_app.py` | Green success banner: `Prediction: <label>` |
| Session login (Flask) | Form login, session key `user` | `App.py/app.py`, `templates/login.html` | Redirect to `/index` on success, "Invalid credentials" otherwise |
| Route protection (Flask) | `/index` and `/dashboard` redirect unauthenticated users to `/login` | `App.py/app.py` | Redirect (HTTP 302) |
| Analytics dashboard (Flask) | Accuracy, sample count, algorithm name, doughnut chart of class counts, bar chart of feature importances (Chart.js) | `templates/dashboard.html` | Rendered dashboard |
| Analytics dashboard (Streamlit) | Accuracy and sample metrics, bar charts of class counts and feature importances | `streamlit_app.py` | Rendered dashboard |
| Logout (Flask) | Removes `user` from the session | `/logout` route | Redirect to `/login` |

---

## 08. System Architecture

```mermaid
flowchart LR
    subgraph DATA["Data layer"]
        A[("malicious_clients.csv<br/>12,000 rows, 7 columns")]
    end

    subgraph TRAIN["Training pipeline: train.py"]
        B["Load with pandas"]
        C["Feature and label separation<br/>6 features / Label"]
        D["train_test_split<br/>80/20, random_state=42"]
        E["RandomForestClassifier<br/>n_estimators=100, random_state=42"]
        F["Evaluation<br/>accuracy_score, classification_report"]
        B --> C --> D --> E --> F
    end

    subgraph ART["Persisted artifacts"]
        G[["model.pkl<br/>Joblib"]]
        H[["metrics.json<br/>accuracy, counts, importances"]]
    end

    subgraph SERVE["Serving layer"]
        subgraph FL["Flask: App.py/app.py"]
            I["Login and session"]
            J["/predict<br/>prediction engine"]
            K["/dashboard<br/>Chart.js"]
        end
        subgraph ST["Streamlit: streamlit_app.py"]
            L["Home"]
            M["Prediction"]
            N["Dashboard"]
        end
    end

    A --> B
    E --> G
    F --> H
    G --> J
    G --> M
    H --> K
    H --> N
```

| Component | Responsibility | Source |
|---|---|---|
| Dataset | Labelled telemetry records | `malicious_clients.csv/malicious_clients.csv` |
| Data preparation | Column separation; no scaling, encoding, or imputation | `train.py` |
| Feature selection | None. All six columns are used | `train.py` |
| Train-test split | 80/20, `random_state=42`, not stratified | `train.py` |
| Random Forest | Multiclass classifier | `train.py` |
| Evaluation | Accuracy printed and stored; per-class report computed but discarded | `train.py` |
| Model persistence | `joblib.dump` to `model.pkl`; JSON metrics | `train.py` |
| Flask application | Auth, form-based prediction, dashboard | `App.py/app.py`, `templates/` |
| Streamlit application | Navigation, prediction, dashboard | `streamlit_app.py` |
| Prediction engine | `model.predict([[six floats]])[0]` in both apps | Both apps |
| Analytics dashboard | Renders `metrics.json` | `dashboard.html`, `streamlit_app.py` |

**Not shown because not implemented:** federated client simulation, update aggregation, secure aggregation, group testing.

---

## 09. End-to-End Execution Flow

```mermaid
flowchart TD
    S1["1. Dataset ingestion<br/>pd.read_csv"] --> S2["2. Data inspection<br/>none in code"]
    S2 --> S3["3. Feature preparation<br/>X = df.drop Label"]
    S3 --> S4["4. Label separation<br/>y = df Label"]
    S4 --> S5["5. Dataset splitting<br/>test_size 0.2, seed 42"]
    S5 --> S6["6. Model initialization<br/>RandomForestClassifier"]
    S6 --> S7["7. Model training<br/>fit X_train, y_train"]
    S7 --> S8["8. Model evaluation<br/>accuracy on X_test"]
    S8 --> S9["9. Serialization<br/>model.pkl, metrics.json"]
    S9 --> S10["10. Model loading<br/>joblib.load at app start"]
    S10 --> S11["11. User input<br/>six numeric fields"]
    S11 --> S12["12. Prediction<br/>model.predict"]
    S12 --> S13["13. Result visualization<br/>label shown, dashboard charts"]
```

| # | Stage | What happens in the code |
|---|---|---|
| 1 | Dataset ingestion | `pd.read_csv('malicious_clients.csv')` |
| 2 | Data inspection | **Not performed in the repository.** No schema, null, or duplicate checks exist. (Audit run: 0 nulls, 0 duplicate rows; see [Section 10](#10-dataset-engineering).) |
| 3 | Feature preparation | `X = df.drop('Label', axis=1)`; the six columns are passed unmodified |
| 4 | Label separation | `y = df['Label']` |
| 5 | Dataset splitting | `train_test_split(X, y, test_size=0.2, random_state=42)`, yielding 9,600 train and 2,400 test rows |
| 6 | Model initialization | `RandomForestClassifier(n_estimators=100, random_state=42)` |
| 7 | Model training | `model.fit(X_train, y_train)` |
| 8 | Model evaluation | `accuracy_score` printed as `Model Accuracy: xx.xx%`; `classification_report(..., output_dict=True)` is assigned to `report` but never used |
| 9 | Model serialization | `joblib.dump(model, 'model.pkl')`; `metrics.json` written with accuracy, total samples, class counts, feature importances |
| 10 | Model loading | Both apps call `joblib.load('model.pkl')` and read `metrics.json` at start-up, relative to the working directory |
| 11 | User input | Flask: fields `field_0`..`field_5`; Streamlit: six `number_input` widgets |
| 12 | Prediction generation | A plain Python list of six floats is passed to `model.predict` |
| 13 | Result visualization | The label is displayed; the dashboards chart class counts and feature importances |

---

## 10. Dataset Engineering

**Source.** The repository does not document a dataset source or a generation script. See "Provenance" below for what the data itself indicates.

**File.** `malicious_clients.csv/malicious_clients.csv` (1.49 MB). The outer `malicious_clients.csv` is a *directory*; see [Section 16](#16-project-directory-structure).

### Dimensions and schema

| Property | Value |
|---|---|
| Records | 12,000 |
| Columns | 7 (6 features + 1 target) |
| Missing values | 0 in every column |
| Duplicate rows | 0 |
| Target column | `Label` (string) |

| # | Column | Type | Observed range | Mean |
|---|---|---|---|---|
| 1 | `Packet Loss Rate` | float64 | 0.0006 to 99.99 | 50.26 |
| 2 | `Latency (ms)` | float64 | 0.0017 to 99.99 | 49.67 |
| 3 | `Upload Throughput (Mbps)` | float64 | 0.0094 to 100.00 | 50.00 |
| 4 | `Download Throughput (Mbps)` | float64 | 0.0008 to 99.98 | 49.99 |
| 5 | `CPU Usage (%)` | float64 | 0.0012 to 99.95 | 49.92 |
| 6 | `Memory Usage (%)` | float64 | 0.0031 to 99.99 | 50.00 |

### Class distribution (full dataset; matches `metrics.json`)

| Class | Count | Share |
|---|---|---|
| Eavesdropping | 6,075 | 50.6% |
| Data Poisoning | 2,089 | 17.4% |
| Model Inversion | 1,670 | 13.9% |
| DDoS Participant | 1,054 | 8.8% |
| Normal | 681 | 5.7% |
| Sybil Attack | 431 | 3.6% |

The largest class is about 14 times the smallest.

### Observed class-conditional structure

Per-class means (computed from the CSV):

| Class | Packet Loss | Latency | Upload | Download | CPU | Memory |
|---|---|---|---|---|---|---|
| DDoS Participant | 84.56 | 84.84 | 50.20 | 49.00 | 50.28 | 48.70 |
| Data Poisoning | 47.24 | 46.49 | 52.13 | 51.81 | 89.90 | 50.57 |
| Eavesdropping | 50.23 | 49.41 | 51.65 | 51.58 | 39.84 | 40.18 |
| Model Inversion | 47.37 | 46.99 | 51.07 | 51.94 | 40.30 | 90.19 |
| Normal | 15.55 | 14.40 | 51.29 | 52.34 | 40.01 | 39.33 |
| Sybil Attack | 47.55 | 48.80 | 9.78 | 9.98 | 50.25 | 49.99 |

Observed hard bounds that separate classes: DDoS Participant has packet loss and latency of at least 70; Data Poisoning has CPU of at least 80; Model Inversion has memory of at least 80; Sybil Attack has upload and download of at most 20; Normal has packet loss and latency below 30.

### Provenance (an observation, not a repository claim)

- All six features are close to uniform on 0 to 100 (means near 50, standard deviations near 28.9, which is the value for a uniform distribution).
- The first row's first three values, `37.454012`, `95.071431`, `73.199394`, equal the first three outputs of `numpy.random.seed(42); numpy.random.rand(3) * 100` (0.37454012, 0.95071431, 0.73199394).
- Class membership is bounded by simple thresholds, as listed above.

Taken together, this indicates the dataset was **generated programmatically with a seeded NumPy generator and labelled with threshold-style rules**. The generation script is not in the repository, so this is an inference from the data.

### Data preparation

None beyond column separation. No scaling (not needed for tree models), no encoding of features (all numeric), no imputation (no missing values), no outlier handling.

### Data quality considerations and limitations

- Synthetic, rule-labelled data is far easier to separate than real telemetry. Real FL clients with benign congestion, heterogeneous hardware, and adaptive attackers will not partition on clean thresholds.
- Every feature is independently uniform, so there is no correlation structure like that of real network or system metrics.
- Strong class imbalance (see above).
- Units are inconsistent in the interface: the CSV headers carry units for throughput (`Mbps`) and CPU/memory (`%`), but the Flask and Streamlit input labels for throughput omit `Mbps`, and `Packet Loss Rate` has no unit in either place.

---

## 11. Machine Learning Architecture

### Algorithm background

A Random Forest is an ensemble of decision trees trained so that the trees disagree usefully and their combined vote generalizes better than a single tree.

| Concept | How it works |
|---|---|
| Ensemble learning | Many weak-to-moderate learners are combined; averaging reduces variance. |
| Decision tree construction | Each tree recursively splits the data on a feature and threshold chosen to maximize impurity reduction until a stopping rule is met. |
| Bootstrap sampling | Each tree trains on a sample of the training rows drawn with replacement (same size as the training set by default), so each tree sees a different dataset. |
| Feature selection at splits | At every node only a random subset of features is considered. In scikit-learn's classifier the default subset size is the square root of the feature count. |
| Voting mechanism | Each tree outputs class probabilities; scikit-learn averages them across trees and predicts the class with the highest mean probability. |
| Multiclass prediction | Trees handle more than two classes natively; no one-vs-rest wrapper is needed. |

### Actual configuration in this repository

Only two arguments are set in `train.py`; everything else is the scikit-learn 1.3.2 default. The table below was read from the committed `model.pkl` via `get_params()`.

| Parameter | Value | Source |
|---|---|---|
| `n_estimators` | 100 | Explicit in `train.py` |
| `random_state` | 42 | Explicit in `train.py` |
| `criterion` | `gini` | Default |
| `max_depth` | `None` (unbounded) | Default |
| `min_samples_split` | 2 | Default |
| `min_samples_leaf` | 1 | Default |
| `max_features` | `sqrt` (so 2 of 6 features per split) | Default |
| `bootstrap` | `True` | Default |
| `class_weight` | `None` | Default |
| `oob_score` | `False` | Default |
| `n_jobs` | `None` (single core) | Default |

Properties of the trained forest (read from `model.pkl`): 100 trees, deepest tree has depth 24, average of about 163 leaves per tree, 6 input features, 6 classes, and feature names stored on the model.

### Why Random Forest fits this task

- Mixed-scale numeric features with no preprocessing needs.
- Axis-aligned threshold structure, which trees represent directly.
- Multiclass support and built-in impurity-based feature importances.
- Robustness to the irrelevant features per class (for example, upload speed does not matter for Data Poisoning).

### Theory versus this configuration

The configuration is untuned: no hyperparameter search, no cross-validation, no `class_weight` despite imbalance, and no depth limit. Random Forest *can* be regularized and balanced; this project does not do either. Because the dataset is separable by simple thresholds, the untuned default already scores very high, and that result should not be read as evidence the configuration is optimal for real data.

---

## 12. Model Evaluation

### Stored result (`metrics.json`)

| Metric | Value |
|---|---|
| Accuracy (hold-out) | 0.9975 (99.75%) |
| Total samples | 12,000 |

`metrics.json` stores **only** accuracy, sample count, class counts, and feature importances. Precision, recall, F1, and the confusion matrix are **not** persisted by the repository.

### Per-class metrics (reproduced for this documentation)

`train.py` computes a classification report but does not save or print it. To document it, the same split and model were re-run (Python 3.11.x, scikit-learn 1.3.2, pandas 2.2.3, NumPy 1.26.4, same seed). The re-run reproduced `metrics.json` exactly, including accuracy and every feature importance, and produced these values on the 2,400-row test set:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| DDoS Participant | 1.0000 | 1.0000 | 1.0000 | 206 |
| Data Poisoning | 1.0000 | 1.0000 | 1.0000 | 450 |
| Eavesdropping | 0.9950 | 1.0000 | 0.9975 | 1,190 |
| Model Inversion | 1.0000 | 1.0000 | 1.0000 | 311 |
| Normal | 1.0000 | 0.9783 | 0.9890 | 138 |
| Sybil Attack | 1.0000 | 0.9714 | 0.9855 | 105 |
| **Macro average** | 0.9992 | 0.9916 | 0.9953 | 2,400 |
| **Weighted average** | 0.9975 | 0.9975 | 0.9975 | 2,400 |

### Confusion matrix (rows = true, columns = predicted)

| True \ Pred | DDoS | Poisoning | Eavesdrop | Inversion | Normal | Sybil |
|---|---|---|---|---|---|---|
| DDoS Participant | 206 | 0 | 0 | 0 | 0 | 0 |
| Data Poisoning | 0 | 450 | 0 | 0 | 0 | 0 |
| Eavesdropping | 0 | 0 | 1,190 | 0 | 0 | 0 |
| Model Inversion | 0 | 0 | 0 | 311 | 0 | 0 |
| Normal | 0 | 0 | 3 | 0 | 135 | 0 |
| Sybil Attack | 0 | 0 | 3 | 0 | 0 | 102 |

All 6 errors out of 2,400 are minority-class rows (3 `Normal`, 3 `Sybil Attack`) predicted as `Eavesdropping`, the majority class.

### Interpretation

- **Class imbalance.** Accuracy is dominated by `Eavesdropping` (about half of rows). Macro recall (0.9916) is the more informative figure, and the only errors fall on the two smallest classes. The split is not stratified, so minority-class representation in the test set depends on chance.
- **Generalization.** There is one hold-out split, no cross-validation, and no confidence intervals. With only 6 errors, the per-class minority figures are based on 105 and 138 test rows and are noisy.
- **Meaning of 99.75%.** It shows the model recovers the dataset's labelling structure. It is not an estimate of detection accuracy on real FL traffic ([Section 21](#21-limitations-and-engineering-considerations)).

---

## 13. Feature Importance Analysis

Values are the impurity-based importances stored in `metrics.json` (they sum to 1.0).

| Rank | Feature | Importance | Meaning | Role in classification (as observed in the data) |
|---|---|---|---|---|
| 1 | `CPU Usage (%)` | 0.3214 | Client processor utilization | Separates `Data Poisoning` (high), and contributes to `Normal`/`Eavesdropping` (low to moderate) |
| 2 | `Memory Usage (%)` | 0.2637 | Client memory utilization | Separates `Model Inversion` (high) |
| 3 | `Packet Loss Rate` | 0.1712 | Share of lost packets | Separates `DDoS Participant` (high) and `Normal` (low) |
| 4 | `Latency (ms)` | 0.1549 | Network round-trip delay | Same pattern as packet loss |
| 5 | `Upload Throughput (Mbps)` | 0.0452 | Outbound bandwidth | Separates `Sybil Attack` (low) |
| 6 | `Download Throughput (Mbps)` | 0.0435 | Inbound bandwidth | Separates `Sybil Attack` (low) |

The "role" column is read from the class-conditional statistics in [Section 10](#10-dataset-engineering), not from repository documentation.

**Limitations of interpreting these values**

- Impurity-based importance is computed on the training data and is biased toward features with many possible split points. With continuous uniform features that bias is mild here, but it is not zero.
- Importance measures how much a feature helped the forest, not causal influence.
- Correlated features share importance. Packet loss and latency move together for `DDoS Participant` and `Normal`, so their individual scores understate their joint importance.
- Throughput features rank low because they matter for only one class (`Sybil Attack`), not because they are unimportant for that class. Importance is a global average across all classes.
- Permutation importance or SHAP on held-out data would be stronger evidence and are not present.

---

## 14. Technology Stack

| Layer | Technology | Version (repository pin) | Responsibility | Evidence |
|---|---|---|---|---|
| Language | Python | 3.11 (`runtime.txt`) | Core implementation | `runtime.txt` |
| ML framework | scikit-learn | 1.3.2 | Random Forest, split, metrics | `requirements.txt`, `train.py` |
| Data processing | pandas | 2.2.3 | CSV loading, DataFrames | `train.py`, `streamlit_app.py` |
| Numerical computing | NumPy | 1.26.4 | Array backend for pandas and scikit-learn | `requirements.txt`; imported in `App.py/app.py` |
| Backend | Flask | **Not pinned** | Web application, sessions, routing | `App.py/app.py` |
| Dashboard | Streamlit | 1.58.0 | Interactive dashboard | `requirements.txt`, `streamlit_app.py` |
| Serialization | Joblib | 1.3.2 | Persist and load `model.pkl` | `train.py`, both apps |
| Front-end charts (Flask) | Chart.js | Latest, from jsDelivr CDN | Doughnut and bar charts | `templates/dashboard.html` |
| Front-end fonts | Google Fonts (Inter) | CDN | Typography | `templates/index.html`, `dashboard.html` |

**Dependency notes (verified)**

- **Flask is imported but is not listed in `requirements.txt`.** It must be installed separately.
- Pickle is not used directly; the model is stored with `joblib.dump`.
- `requirements.txt` pins direct dependencies only. A transitive dependency of Streamlit, `pyarrow`, is not pinned, and its latest release requires NumPy 2, which conflicts with the pinned NumPy 1.26.4. See [Section 24](#24-troubleshooting).
- The Flask dashboard needs internet access to load Chart.js and the Inter font from CDNs.

---

## 15. Application Architecture

### Flask application (`App.py/app.py`)

| Aspect | Detail |
|---|---|
| Entry point | `python App.py/app.py`, which calls `app.run(debug=True)` |
| Start-up | Loads `model.pkl` and `metrics.json` from the **current working directory** |
| Default URL | `http://127.0.0.1:5000` |
| Authentication | Form login; success sets `session['user']` |
| Templates | `login.html`, `index.html`, `dashboard.html` |

**Routes**

| Route | Methods | Auth required | Behaviour |
|---|---|---|---|
| `/` | GET | No | Redirects to `/login` |
| `/login` | GET, POST | No | Renders login form; on valid credentials sets the session and redirects to `/index`; otherwise re-renders with "Invalid credentials" |
| `/index` | GET | Yes | Renders the six-field predictor form |
| `/predict` | POST | **No** (see below) | Reads `field_0`..`field_5` as floats, predicts, re-renders `index.html` with `prediction` or `error` |
| `/dashboard` | GET | Yes | Renders `dashboard.html` with the stored metrics |
| `/logout` | GET | No | Clears `session['user']`, redirects to `/login` |

**Prediction workflow.** The form's input order is Packet Loss Rate, Latency, Upload Throughput, Download Throughput, CPU Usage, Memory Usage, which matches the training column order. This order is load-bearing, because the model receives a bare list and not named columns.

### Streamlit application (`streamlit_app.py`)

| Aspect | Detail |
|---|---|
| Entry point | `streamlit run streamlit_app.py` |
| Default URL | `http://localhost:8501` |
| Start-up | Loads `model.pkl` and `metrics.json` from the working directory |
| Navigation | Sidebar radio: Home, Prediction, Dashboard |
| Home | Title and a short description |
| Prediction | Six `number_input` widgets with defaults (10.0, 100.0, 25.0, 80.0, 50.0, 60.0); Predict button; result in `st.success` |
| Dashboard | Accuracy and sample metrics; `st.bar_chart` of class counts and feature importances |
| Authentication | None |

### Responsibilities compared

| Concern | Flask | Streamlit |
|---|---|---|
| Login and session | Yes | No |
| Prediction | Yes | Yes |
| Charts | Chart.js (client-side) | `st.bar_chart` (server-rendered) |
| Custom HTML/CSS | Yes (three templates) | No |
| Internet needed at runtime | Yes (CDN assets) | No |

### Screenshots

Screenshots are not committed to the repository. Capture them from a running instance and save them at the paths below, then replace the placeholders.

| Screen | Suggested file | Capture from |
|---|---|---|
| Flask login | `docs/screenshots/flask-login.png` | `http://127.0.0.1:5000/login` |
| Flask predictor with a result | `docs/screenshots/flask-predictor.png` | `/index` after submitting a prediction |
| Flask dashboard | `docs/screenshots/flask-dashboard.png` | `/dashboard` |
| Streamlit prediction | `docs/screenshots/streamlit-prediction.png` | Sidebar, Prediction |
| Streamlit dashboard | `docs/screenshots/streamlit-dashboard.png` | Sidebar, Dashboard |

Once the files exist, add them with, for example:

```markdown
![Flask dashboard](docs/screenshots/flask-dashboard.png)
```

---

## 16. Project Directory Structure

This is the exact tree at commit `2e658af`:

```text
Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation/
├── App.py/                      <- a DIRECTORY named "App.py"
│   ├── Readme                   <- 1-byte placeholder
│   └── app.py                   <- Flask application
├── malicious_clients.csv/       <- a DIRECTORY named "malicious_clients.csv"
│   ├── Readme                   <- 1-byte placeholder
│   └── malicious_clients.csv    <- dataset (12,000 x 7)
├── templates/
│   ├── Readme                   <- 1-byte placeholder
│   ├── dashboard.html           <- Flask dashboard (Chart.js)
│   ├── index.html               <- Flask predictor form
│   └── login.html               <- Flask login page
├── metrics.json                 <- stored accuracy, class counts, importances
├── model.pkl                    <- serialized RandomForestClassifier (about 3.7 MB)
├── requirements.txt             <- pinned dependencies (Flask missing)
├── runtime.txt                  <- python-3.11
├── streamlit_app.py             <- Streamlit application
└── train.py                     <- training and evaluation script
```

| Path | Purpose |
|---|---|
| `train.py` | Loads data, splits, trains, evaluates, writes `model.pkl` and `metrics.json` |
| `model.pkl` | Trained Random Forest (Joblib format) |
| `metrics.json` | Dashboard data: accuracy, `total_samples`, `label_counts`, `feature_importance` |
| `App.py/app.py` | Flask routes, session login, prediction, dashboard |
| `templates/*.html` | Flask views |
| `streamlit_app.py` | Streamlit multi-page app |
| `requirements.txt` | Pins streamlit, pandas, numpy, scikit-learn, joblib |
| `runtime.txt` | Declares `python-3.11` |

**Layout caveat that affects execution.** `App.py` and `malicious_clients.csv` are directories, not files. This is probably the result of creating them through the GitHub web UI, which makes a folder when a name contains a path separator or a placeholder file is added. As committed:

- `train.py` reads `'malicious_clients.csv'`, which resolves to the directory, so a direct run fails with `IsADirectoryError`.
- Flask resolves its `templates/` folder relative to `app.py`'s own directory (`App.py/`), so launching `App.py/app.py` returns `TemplateNotFound: login.html` unless `templates` also exists inside `App.py/`.

[Section 17](#17-installation-and-environment-setup) gives workarounds that need no source edits. The durable fix (move the files to the repository root) is listed in the [roadmap](#22-future-engineering-roadmap). There is no `.gitignore`, `Procfile`, `Dockerfile`, or CI configuration.

---

## 17. Installation and Environment Setup

All commands are for **Windows PowerShell** and are run from the repository root unless stated.

### Prerequisites

- Python **3.11** (the version declared in `runtime.txt`; the pinned `numpy==1.26.4` and `scikit-learn==1.3.2` have no wheels for Python 3.13, so installation fails there)
- Git
- Internet access during setup and, for the Flask dashboard, at runtime (Chart.js and fonts load from CDNs)

### 1. Clone

```powershell
git clone https://github.com/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation.git
cd Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation
```

### 2. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is blocked by execution policy, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install flask "pyarrow<21"
```

`flask` is required by `App.py/app.py` but is absent from `requirements.txt`. `pyarrow<21` avoids a NumPy incompatibility in the Streamlit charts (see [Section 24](#24-troubleshooting)).

### 4. Environment configuration

The project reads **no environment variables**. All configuration is in source (see [Section 20](#20-security-considerations) for the hardcoded values). Both applications and the training script rely on relative paths, so **always run them from the repository root**.

### 5. Verify the dataset

```powershell
Test-Path .\malicious_clients.csv\malicious_clients.csv      # expect: True
(Import-Csv .\malicious_clients.csv\malicious_clients.csv).Count   # expect: 12000
```

### 6. (Optional) Retrain the model

The repository already contains a trained `model.pkl` and `metrics.json`, so this step is optional. Because of the directory layout described above, `python train.py` from the root fails. Run it from inside the dataset folder instead, then copy the outputs to the root:

```powershell
cd .\malicious_clients.csv
python ..\train.py
Copy-Item model.pkl, metrics.json .. -Force
Remove-Item model.pkl, metrics.json
cd ..
```

Expected console output:

```text
Model Accuracy: 99.75%
Model and metrics saved.
```

This sequence was executed in a Python 3.11 environment with the pinned versions and reproduced the committed `metrics.json` exactly.

---

## 18. Application Execution

### Flask application

Because Flask looks for templates next to `app.py`, make the templates visible there once (this copies files and leaves source code untouched):

```powershell
Copy-Item -Recurse .\templates .\App.py\templates
python .\App.py\app.py
```

Open **http://127.0.0.1:5000**. You are redirected to `/login`.

| Step | Expected behaviour |
|---|---|
| Sign in | Demo credentials in `App.py/app.py`: username `fedgt`, password `Secure@3` (username is case-insensitive). Success redirects to `/index`. |
| Predict | Enter six numbers and press **Analyze Client**. Example: `84, 85, 50, 49, 50, 48` returns `DDoS Participant`. |
| Dashboard | `/dashboard` shows Model Accuracy 99.75%, Total Samples 12000, Algorithm Random Forest, plus the two charts. |
| Sign out | `/logout` |

The Flask app runs with `debug=True` (auto-reloader and interactive debugger). Do not expose it beyond localhost.

### Streamlit dashboard

```powershell
streamlit run streamlit_app.py
```

Open **http://localhost:8501**.

| Page | Expected behaviour |
|---|---|
| Home | Title, subtitle, and feature list |
| Prediction | Six inputs with defaults; **Predict** shows `Prediction: <label>` (the defaults return `Eavesdropping`) |
| Dashboard | Metrics `99.75%` and `12000`, then bar charts of class counts and feature importances |

To use another port: `streamlit run streamlit_app.py --server.port 8599`.

Troubleshooting for both applications is in [Section 24](#24-troubleshooting).

---

## 19. Model Artifacts and Reproducibility

| Artifact | Format | Produced by | Consumed by | Contents |
|---|---|---|---|---|
| `model.pkl` | Joblib (pickle) | `train.py` | Flask, Streamlit | Fitted `RandomForestClassifier` (100 trees, 6 features, 6 classes) |
| `metrics.json` | JSON | `train.py` | Flask, Streamlit dashboards | `accuracy`, `total_samples`, `label_counts`, `feature_importance` |

**Dataset dependency.** Regeneration requires `malicious_clients.csv/malicious_clients.csv` with a `Label` column and the six feature columns in the same order. The apps depend on this column order.

**Regeneration.** Follow [Section 17, step 6](#17-installation-and-environment-setup). Re-running with the pinned versions reproduced the committed `metrics.json` exactly (accuracy 0.9975 and every importance value), and the retrained model's parameters matched the committed model's.

**Randomness.** `random_state=42` is set in both `train_test_split` and the classifier, so the split and the forest are deterministic for a given library version. No global NumPy or Python seed is set, and none is needed.

**Version compatibility.**

- Pickled scikit-learn models are version-specific. `model.pkl` was produced with scikit-learn 1.3.2 and should be loaded with 1.3.2. Loading in another version may warn or fail, and unpickling executes arbitrary code, so load only trusted files.
- The model was fitted on a DataFrame, so it stores feature names. Both apps then predict from a plain list, which triggers the scikit-learn warning `X does not have valid feature names`. Predictions are correct because the input order matches; the warning is cosmetic.
- Python 3.11 is required in practice for the pinned scientific stack.

---

## 20. Security Considerations

### The research domain

| Topic | Relevance to FL |
|---|---|
| Malicious-client behaviour | Clients may poison data, flood the server, or impersonate many identities (Sybil) |
| Privacy | Model updates can leak training data (inversion) and can be intercepted (eavesdropping) |
| Secure aggregation | Cryptographic protocols that let the server learn only the sum of client updates, hiding individual updates |
| Model poisoning | Crafted updates that implant backdoors or degrade accuracy; harder to detect when individual updates are hidden |
| Threat detection | Classifying or scoring clients from behavioural signals, update statistics, or group-level tests |

### What this repository does and does not provide

**It does not implement or guarantee** privacy, secure aggregation, encryption, differential privacy, or protection of any model update. Despite the repository title, no cryptographic mechanism exists in the code.

**It classifies** a single record of six telemetry values. Limits of that approach:

- Telemetry-only features can be spoofed or mimicked by an adaptive attacker.
- Several attacks (poisoning, inversion) are not directly observable from network or resource metrics in practice; here the link exists only because of how the dataset was built.
- One record per client ignores time, update content, and cross-client behaviour.
- Misclassification has asymmetric cost: a false `Normal` admits an attacker; a false attack label excludes an honest client.

### Application-level security findings (from code review)

| Finding | Location | Impact |
|---|---|---|
| Hardcoded credentials (`fedgt` / `Secure@3`) compared in source | `App.py/app.py` login route | Anyone with repository access has valid credentials |
| Hardcoded Flask `secret_key` (`"fedgt_secret_key"`) | `App.py/app.py` | Session cookies can be forged by anyone who reads the source |
| `/predict` has no login check | `App.py/app.py` | The model can be queried without authenticating; `/index` and `/dashboard` are protected, `/predict` is not |
| `debug=True` | `App.py/app.py` | Exposes the Werkzeug debugger if bound to a public interface |
| Exception text returned to the page | `/predict` | Leaks internal error messages |
| No CSRF protection, no rate limiting, no password hashing | Flask app | Not suitable for any deployment beyond local demonstration |
| Pickle deserialization of `model.pkl` | Both apps | Safe only for trusted files |
| Streamlit app has no authentication | `streamlit_app.py` | Open to anyone who can reach the port |

These are documented as demo-grade behaviours, appropriate for a local portfolio project and inappropriate for production. Production use would need secrets from environment variables, hashed credentials, and an authenticated API.

---

## 21. Limitations and Engineering Considerations

| Area | Assessment |
|---|---|
| Dataset dependency | The model is only as meaningful as `malicious_clients.csv`, whose generation process is undocumented |
| Synthetic versus real data | The evidence in [Section 10](#10-dataset-engineering) (uniform features, NumPy seed-42 sequence, threshold-bounded classes) indicates synthetic, rule-labelled data. Reported accuracy therefore reflects learning of those rules, not real-world detection |
| Class imbalance | Ratio of about 14:1 between largest and smallest class; no stratified split, no `class_weight`, no resampling. All observed test errors fall on the two smallest classes |
| Generalization | Single hold-out split, no cross-validation, no external dataset, no distribution-shift test |
| False negatives | No attack row was predicted as `Normal` in the test split (the confusion matrix shows 0), but the sample is small (105 to 450 rows per attack class except `Eavesdropping`). The 3 `Sybil Attack` rows predicted as `Eavesdropping` are still flagged as malicious, with the wrong category |
| False positives | 3 of 138 `Normal` test rows were labelled `Eavesdropping`; the cost of excluding an honest client depends on the FL deployment |
| Evaluation depth | Per-class metrics are computed but discarded by `train.py`; no ROC/PR curves, no calibration |
| Federated training | None. Training is centralized on pooled data, which is the opposite of an FL setting |
| Secure aggregation | Not implemented. No cryptographic code exists |
| Group testing | Not implemented |
| Engineering hygiene | No automated tests, no CI, no `.gitignore`, Flask missing from `requirements.txt`, directory names that break the documented entry points, hardcoded secrets |

---

## 22. Future Engineering Roadmap

Everything below is **proposed, not implemented**.

| Phase | Enhancement | Description |
|---|---|---|
| 0. Hygiene | Repository layout fix | Move `app.py` and the CSV to real files; make paths robust with `pathlib`; add Flask to `requirements.txt`; add `.gitignore` |
| 0. Hygiene | Persist full evaluation | Save classification report and confusion matrix; add stratified split and cross-validation |
| 0. Hygiene | Secrets handling | Move credentials and `secret_key` to environment variables; protect `/predict`; disable debug |
| 1. Data | Realistic data | Replace or supplement synthetic data with realistic telemetry and attack simulations; document generation |
| 2. Federated learning | Real multi-client FL | Simulate clients and rounds (for example with Flower or a custom FedAvg loop) |
| 2. Federated learning | Model poisoning simulations | Inject malicious updates and measure impact |
| 3. Security | Secure aggregation protocol | Pairwise-masking-based aggregation so the server sees only sums |
| 3. Security | Group-testing identification | Identify malicious clients by testing aggregates of client groups |
| 3. Security | Byzantine-robust aggregation | Krum, trimmed mean, or median aggregation as baselines |
| 3. Security | Client trust scoring | Persistent per-client reputation from predictions and update behaviour |
| 4. Operations | Real-time monitoring | Streaming ingestion and alerting |
| 4. Operations | Advanced evaluation | Permutation importance or SHAP, calibration, robustness to adaptive attackers |
| 4. Operations | REST API | A documented prediction endpoint with authentication |
| 4. Operations | Containerization and cloud deployment | Dockerfile, CI, hosted deployment |

---

## 23. Testing and Validation

**Repository tests.** None. There are no test files, no test framework in `requirements.txt`, and no CI configuration. No test results are claimed.

**Validation present in the code**

| Mechanism | Detail |
|---|---|
| Hold-out evaluation | 80/20 split, accuracy reported by `train.py` |
| Input type checking | Flask casts form fields with `float(...)` and shows the exception text on failure; HTML inputs are `type="number"` and `required` |
| Reproducibility | Fixed seeds in `train.py` |

**Documentation audit (performed while writing this README; not part of the repository)**

These checks were executed once on Linux with Python 3.11 and the pinned dependencies. They are reported as observations, not as an automated test suite.

| Check | Result |
|---|---|
| Retrain with `train.py` logic (CSV path adjusted) | Accuracy 99.75%; `metrics.json` identical to the committed file |
| Retrained model parameters versus committed `model.pkl` | Identical |
| `python train.py` from the root, as committed | Fails with `IsADirectoryError` |
| Flask launched as committed from the root | `GET /login` returns HTTP 500 (`TemplateNotFound`) |
| Flask with `templates` copied into `App.py/` | Login (200), POST login (302), `/index` (200), `/dashboard` (200), `/predict` returns a label |
| `/predict` without logging in | Returns HTTP 200 |
| Streamlit headless start | HTTP 200, health endpoint `ok` |
| Streamlit Home, Prediction, Dashboard pages (Streamlit's `AppTest`) | Prediction returned a label; Dashboard failed with the `pyarrow`/NumPy error when only `requirements.txt` was installed, and succeeded after `pip install "pyarrow<21"` |
| Windows PowerShell commands | **Not executed** (no Windows environment); they are standard equivalents of the Linux steps above |

---

## 24. Troubleshooting

| Symptom | Likely cause | Resolution |
|---|---|---|
| `ModuleNotFoundError: No module named 'flask'` | Flask is not in `requirements.txt` | `pip install flask` |
| `pip install -r requirements.txt` fails building NumPy or scikit-learn | Python 3.13 or newer in use (verified failure on 3.13); the pins target 3.11 | Create the venv with `py -3.11 -m venv .venv` |
| `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4` when opening the Streamlit Dashboard | Unpinned transitive `pyarrow` resolves to a release built for NumPy 2 | `pip install "pyarrow<21"` (verified with `pyarrow` 20.0.0) |
| `FileNotFoundError: model.pkl` or `metrics.json` | Working directory is not the repository root | `cd` to the root, then run the app |
| `IsADirectoryError: ... 'malicious_clients.csv'` when training | The CSV path is a directory | Use the procedure in [Section 17, step 6](#17-installation-and-environment-setup) |
| Flask returns "Internal Server Error", log shows `TemplateNotFound: login.html` | Templates are not beside `app.py` | `Copy-Item -Recurse .\templates .\App.py\templates` |
| Sklearn warning `X does not have valid feature names` | Apps predict from a list; the model was fitted on a DataFrame | Harmless; input order matches training order |
| `InconsistentVersionWarning` or unpickling errors | scikit-learn differs from 1.3.2 | Install the pinned version or retrain |
| `OSError: [WinError 10048]` or "Address already in use" (Flask) | Port 5000 is occupied | Stop the other process, or change `app.run(...)` to use `port=5001` |
| Streamlit "Port 8501 is already in use" | Another Streamlit instance | `streamlit run streamlit_app.py --server.port 8502` |
| Flask dashboard charts are empty | Chart.js CDN blocked or offline | Allow `cdn.jsdelivr.net` or open the dashboard with internet access |
| Clicking "Back to Predictor" on the Flask dashboard lands on the login page | The link targets `/`, which redirects to `/login` | Navigate to `/index` manually; the session remains valid |
| `405 Method Not Allowed` when opening `/predict` in the browser | `/predict` accepts POST only | Submit the form from `/index` |
| `.\.venv\Scripts\Activate.ps1 cannot be loaded` | PowerShell execution policy | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |

---

## 25. Author and Project Information

**Author:** Naresh Kille
**GitHub:** [github.com/Nareshk-97](https://github.com/Nareshk-97)

**Professional interests:** Python Development | Artificial Intelligence | Machine Learning | Computer Vision | Software Engineering

**Repository:** [github.com/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation](https://github.com/Nareshk-97/Identification-Of-Malicious-Clients-In-Federated-Learning-With-Secure-Aggregation)

---

## 26. License and Acknowledgements

**License status.** The repository contains **no `LICENSE` file**. No open-source license is declared, so by default all rights are reserved by the author and no permission to copy, modify, or redistribute is granted. If the project is meant to be open source, add a license file (for example MIT or Apache-2.0) and update the badge at the top of this README.

**Acknowledgements.** The project builds on [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Joblib](https://joblib.readthedocs.io/), [Flask](https://flask.palletsprojects.com/), [Streamlit](https://streamlit.io/), and [Chart.js](https://www.chartjs.org/). Secure aggregation and group-testing ideas referenced in the title are research concepts from the FL literature; this repository does not reproduce any specific published implementation.

---

## Appendix A. Technical Evidence Checklist

| # | Claim | Evidence | Verified |
|---|---|---|---|
| 1 | 12,000 rows, 7 columns | `pd.read_csv` shape; `metrics.json` `total_samples` | Yes |
| 2 | Six classes with the stated counts | `value_counts()` equals `metrics.json` `label_counts` | Yes |
| 3 | No missing values, no duplicate rows | `isna().sum()`, `duplicated().sum()` | Yes |
| 4 | 80/20 split, seed 42, not stratified | `train.py` | Yes (code) |
| 5 | 9,600 train / 2,400 test rows | Computed split sizes | Yes |
| 6 | `n_estimators=100`, `random_state=42`, other defaults | `train.py`; `model.pkl` `get_params()` | Yes |
| 7 | Accuracy 0.9975 | `metrics.json`; retraining reproduced it | Yes |
| 8 | Feature importances | `metrics.json`; retraining reproduced them; sum is 1.0 | Yes |
| 9 | Per-class precision, recall, F1, confusion matrix | Retraining with the same split and seed | Yes (not stored in repo) |
| 10 | Flask routes and credentials | `App.py/app.py` | Yes (code and HTTP test) |
| 11 | Flask fails from root as committed | HTTP 500 `TemplateNotFound` | Yes |
| 12 | `train.py` fails from root as committed | `IsADirectoryError` | Yes |
| 13 | Streamlit pages and metrics render | `AppTest`, headless start | Yes |
| 14 | `pyarrow` incompatibility and `<21` workaround | Reproduced error; fixed after downgrade | Yes |
| 15 | Flask not in `requirements.txt` | File contents | Yes |
| 16 | No `LICENSE`, tests, CI, Dockerfile, `.gitignore` | Repository listing | Yes |
| 17 | Dataset appears synthetic | Uniform marginals; first row equals NumPy seed-42 draws | Inference, labelled as such |
| 18 | Federated training, secure aggregation, group testing absent | No such code in any source file | Yes |
| 19 | Windows PowerShell commands | Not run on Windows | Not executed |
| 20 | Dataset source and generation method | Not documented in the repository | Unknown |
