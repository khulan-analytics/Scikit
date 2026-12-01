"""scikit-learn live demo (Streamlit): classification, evaluation, tuning, regression, clustering.

Run with:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score,
                             roc_curve, silhouette_score)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="scikit-learn Demo", page_icon="🔬", layout="wide")
st.title("🔬 scikit-learn Live Demo")
st.caption("Classification · Evaluation · Tuning · Regression · Clustering")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)
    st.markdown("---")
    st.markdown(
        "**Datasets (built into scikit-learn)**\n"
        "- Breast cancer (classification)\n"
        "- Diabetes (regression)\n"
        "- Iris (clustering)"
    )


# ---------------------------------------------------------------- data loaders
@st.cache_data
def get_cancer():
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    return X, y


@st.cache_data
def get_diabetes():
    data = load_diabetes(as_frame=True)
    return data.data, data.target


@st.cache_data
def get_iris():
    data = load_iris(as_frame=True)
    return data.data, data.target, list(data.target_names)


def make_logit():
    return Pipeline([("scale", StandardScaler()),
                     ("model", LogisticRegression(max_iter=1000))])


tab1, tab2, tab3 = st.tabs(["1. Classification", "2. Regression", "3. Clustering"])

# ================================================================ 1. CLASSIFICATION
with tab1:
    st.subheader("Predict malignant vs. benign tumors")
    X, y = get_cancer()
    c1, c2 = st.columns([1, 3])
    with c1:
        test_size = st.slider("Test size", 0.10, 0.50, 0.25, 0.05)
        model_name = st.radio("Model", ["Logistic Regression", "Random Forest"])
        n_trees = 200
        if model_name == "Random Forest":
            n_trees = st.slider("n_estimators", 50, 500, 200, 50)
        st.caption(f"{X.shape[0]} rows · {X.shape[1]} features · "
                   f"{int((y == 0).sum())} malignant / {int((y == 1).sum())} benign")
        with st.expander("Preview data"):
            st.dataframe(X.head(), use_container_width=True)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=int(seed))

    if model_name == "Logistic Regression":
        model = make_logit()
    else:
        model = RandomForestClassifier(n_estimators=n_trees, random_state=int(seed))
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    prob = model.predict_proba(X_te)[:, 1]

    with c2:
        m = st.columns(4)
        m[0].metric("Accuracy", f"{accuracy_score(y_te, pred):.3f}")
        m[1].metric("Precision", f"{precision_score(y_te, pred):.3f}")
        m[2].metric("Recall", f"{recall_score(y_te, pred):.3f}")
        m[3].metric("ROC AUC", f"{roc_auc_score(y_te, prob):.3f}")

        p1, p2 = st.columns(2)
        with p1:
            cm = confusion_matrix(y_te, pred)
            fig, ax = plt.subplots(figsize=(4, 3.5))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1], ["Malignant", "Benign"])
            ax.set_yticks([0, 1], ["Malignant", "Benign"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Confusion matrix")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black",
                            fontsize=14)
            st.pyplot(fig)
        with p2:
            fpr, tpr, _ = roc_curve(y_te, prob)
            fig, ax = plt.subplots(figsize=(4, 3.5))
            ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_te, prob):.3f}")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title("ROC curve")
            ax.legend(loc="lower right")
            st.pyplot(fig)

    st.markdown("---")
    st.subheader("Cross-validation: Logistic Regression vs. Random Forest")
    cv_folds = st.slider("Folds", 3, 10, 5)
    if st.button("Run cross-validation"):
        with st.spinner("Cross-validating..."):
            cv_logit = cross_val_score(make_logit(), X, y, cv=cv_folds)
            cv_rf = cross_val_score(
                RandomForestClassifier(n_estimators=200, random_state=int(seed)),
                X, y, cv=cv_folds)
        r1, r2 = st.columns(2)
        r1.metric("Logistic CV accuracy", f"{cv_logit.mean():.3f}",
                  f"± {cv_logit.std():.3f}", delta_color="off")
        r2.metric("Random Forest CV accuracy", f"{cv_rf.mean():.3f}",
                  f"± {cv_rf.std():.3f}", delta_color="off")
        st.bar_chart(pd.DataFrame({"Logistic": cv_logit, "Random Forest": cv_rf},
                                  index=[f"Fold {i + 1}" for i in range(cv_folds)]))

    st.markdown("---")
    st.subheader("Hyperparameter tuning: GridSearchCV on C")
    c_values = st.multiselect("C values to try", [0.001, 0.01, 0.1, 1, 10, 100],
                              default=[0.01, 0.1, 1, 10])
    if st.button("Run grid search"):
        if not c_values:
            st.warning("Pick at least one value of C.")
        else:
            with st.spinner("Searching..."):
                grid = GridSearchCV(make_logit(), {"model__C": sorted(c_values)}, cv=5)
                grid.fit(X_tr, y_tr)
            g1, g2, g3 = st.columns(3)
            g1.metric("Best C", grid.best_params_["model__C"])
            g2.metric("CV score", f"{grid.best_score_:.3f}")
            g3.metric("Test score", f"{grid.score(X_te, y_te):.3f}")
            res = pd.DataFrame({"C": sorted(c_values),
                                "mean CV accuracy": grid.cv_results_["mean_test_score"]})
            st.dataframe(res, use_container_width=True, hide_index=True)

# ================================================================ 2. REGRESSION
with tab2:
    st.subheader("Predict disease progression (diabetes dataset)")
    Xd, yd = get_diabetes()
    r_test = st.slider("Test size ", 0.10, 0.50, 0.25, 0.05)
    a, b, c, d = train_test_split(Xd, yd, test_size=r_test, random_state=int(seed))
    lr = LinearRegression().fit(a, c)
    yhat = lr.predict(b)

    m1, m2, m3 = st.columns(3)
    m1.metric("R²", f"{r2_score(d, yhat):.3f}")
    m2.metric("RMSE", f"{mean_squared_error(d, yhat) ** 0.5:.1f}")
    m3.metric("Test rows", len(d))

    q1, q2 = st.columns(2)
    with q1:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.scatter(d, yhat, alpha=0.6)
        lims = [min(d.min(), yhat.min()), max(d.max(), yhat.max())]
        ax.plot(lims, lims, "k--", alpha=0.5)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title("Actual vs. predicted")
        st.pyplot(fig)
    with q2:
        coefs = pd.Series(lr.coef_, index=Xd.columns).sort_values()
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.barh(coefs.index, coefs.values)
        ax.set_title("Coefficients")
        st.pyplot(fig)

# ================================================================ 3. CLUSTERING
with tab3:
    st.subheader("K-Means on the Iris dataset")
    Xi_raw, yi, species = get_iris()
    Xi = StandardScaler().fit_transform(Xi_raw)

    k = st.slider("Number of clusters (k)", 2, 6, 3)
    km = KMeans(n_clusters=k, n_init=10, random_state=int(seed)).fit(Xi)
    st.metric("Silhouette score", f"{silhouette_score(Xi, km.labels_):.3f}")

    k1, k2 = st.columns(2)
    with k1:
        pcs = PCA(n_components=2, random_state=int(seed)).fit_transform(Xi)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        sc = ax.scatter(pcs[:, 0], pcs[:, 1], c=km.labels_, cmap="viridis", alpha=0.8)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_title(f"Clusters (k={k}) in PCA space")
        ax.legend(*sc.legend_elements(), title="Cluster", loc="best")
        st.pyplot(fig)
    with k2:
        ks = list(range(2, 7))
        sils = [silhouette_score(
            Xi, KMeans(n_clusters=kk, n_init=10, random_state=int(seed)).fit_predict(Xi))
            for kk in ks]
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot(ks, sils, marker="o")
        ax.axvline(k, color="gray", linestyle="--", alpha=0.6)
        ax.set_xlabel("k")
        ax.set_ylabel("Silhouette score")
        ax.set_title("Silhouette vs. k")
        st.pyplot(fig)

    with st.expander("Clusters vs. true species"):
        st.dataframe(pd.crosstab(pd.Series(yi).map(dict(enumerate(species))).rename("Species"),
                                 pd.Series(km.labels_, name="Cluster")),
                     use_container_width=True)
