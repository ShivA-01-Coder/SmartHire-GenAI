# Machine Learning & Data Scientist Roadmap

## Path to Data Scientist & ML Engineer Roles
ML and Data Science roles blend statistics, programming, experimentation, and the ability to ship models reliably.

### Learning Sequence
1. **Python & Math Foundations:** NumPy, Pandas, probability, distributions, descriptive/inferential statistics, linear algebra vectors/matrices, and gradient descent intuition.
2. **Exploratory Data Analysis & Feature Engineering:** Detecting missingness, handling imbalanced classes (SMOTE/class weights), encoding categoricals, scaling features, and avoiding data leakage.
3. **Classical Machine Learning (`scikit-learn` / `XGBoost`):** Linear/logistic regression, decision trees, random forests, gradient boosting, k-means clustering, cross-validation, and hyperparameter tuning.
4. **Evaluation Metrics:** Accuracy vs precision/recall/F1, ROC-AUC, PR-AUC for imbalanced data, RMSE/MAE for regression, and confusion matrix interpretation.
5. **Deep Learning & NLP Basics:** PyTorch or TensorFlow fundamentals, embeddings, transfer learning, transformers overview, and prompt/LLM integration.
6. **Deployment & MLOps Basics:** Saving artifacts, FastAPI inference endpoint, Docker, MLflow experiment tracking, and monitoring data drift.

### Common Interview Traps to Avoid
- Using accuracy alone on an imbalanced fraud or churn dataset.
- Scaling/fitting imputers *before* train-test split (data leakage).
- Building a complex deep learning model when a well-tuned XGBoost or logistic regression baseline outperforms it.
- Being unable to tie a model metric (e.g., +6% recall) to a real business outcome.

### Role Distinction
- **Data Scientist:** Focuses on modeling, experimentation, statistical analysis, and business insight.
- **ML Engineer:** Focuses on optimizing, serving, automating, and monitoring models in production.
