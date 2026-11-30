import os
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # 后台生成图片，不弹窗阻塞终端
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def main():
    os.makedirs("outputs", exist_ok=True)

    # 1. 加载数据与基础清洗
    data_path = os.path.join("data", "calories.csv")
    df = pd.read_csv(data_path)
    print(f"原始数据维度: {df.shape}")
    print(f"缺失值统计:\n{df.isnull().sum()}\n")

    # 删除无预测意义的 ID 列与重复行
    if "User_ID" in df.columns:
        df = df.drop(columns=["User_ID"])
    df = df.drop_duplicates().dropna()
    print(f"清洗后数据维度: {df.shape}\n")

    # 2. 探索性数据分析 (EDA) - 生成相关性热力图（报告 2.3 用）
    numeric_cols_all = ["Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp", "Calories"]
    plt.figure(figsize=(8, 6))
    corr = df[numeric_cols_all].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "eda_heatmap.png"), dpi=150)
    plt.close()

    # 3. 划分特征与目标值
    feature_cols = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]
    target_col = "Calories"

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    categorical_features = ["Gender"]
    numeric_features = ["Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )

    # 4. 多算法基准对比（报告 2.4 & 2.5 用）
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }

    results = []
    print("=== 基准模型测试集性能对比 ===")
    for name, regressor in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", regressor)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        r2 = r2_score(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = mean_absolute_error(y_test, preds)
        results.append({"Model": name, "R2": r2, "RMSE": rmse, "MAE": mae})
        print(f"{name:<18} | R2: {r2:.4f} | RMSE: {rmse:.2f} | MAE: {mae:.2f}")

    # 5. 对 GradientBoosting 进行超参数调优（体积小、精度高）
    print("\n=== 正在进行 GradientBoosting 超参数调优 (GridSearchCV) ===")
    gbr_pipe = Pipeline(
        [("prep", preprocessor), ("model", GradientBoostingRegressor(random_state=42))]
    )
    param_grid = {
        "model__n_estimators": [150, 250],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [3, 5],
    }

    grid = GridSearchCV(
        gbr_pipe,
        param_grid=param_grid,
        cv=3,
        scoring="r2",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_preds = best_model.predict(X_test)
    best_r2 = r2_score(y_test, best_preds)
    best_rmse = float(np.sqrt(mean_squared_error(y_test, best_preds)))
    best_mae = mean_absolute_error(y_test, best_preds)

    print(f"最优参数: {grid.best_params_}")
    print(f"Tuned GBR          | R2: {best_r2:.4f} | RMSE: {best_rmse:.2f} | MAE: {best_mae:.2f}")

    results.append(
        {"Model": "Tuned_GBR", "R2": best_r2, "RMSE": best_rmse, "MAE": best_mae}
    )
    results_df = pd.DataFrame(results)

    # 6. 生成模型评估图（报告 2.5 用）
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 左图：各模型 R2 对比
    sns.barplot(data=results_df, x="Model", y="R2", ax=axes[0], palette="viridis", hue="Model", legend=False)
    axes[0].set_ylim(0.90, 1.005)
    axes[0].set_title("Model Comparison (R2 Score)")
    axes[0].tick_params(axis="x", rotation=20)
    for idx, row in results_df.iterrows():
        axes[0].text(idx, row["R2"] + 0.002, f"{row['R2']:.4f}", ha="center", fontsize=9)

    # 右图：真实值 vs 预测值散点图
    axes[1].scatter(y_test, best_preds, alpha=0.35, s=12, color="#2b6cb0")
    min_val, max_val = y_test.min(), y_test.max()
    axes[1].plot([min_val, max_val], [min_val, max_val], "r--", lw=1.5, label="Ideal Fit")
    axes[1].set_xlabel("Actual Calories (kcal)")
    axes[1].set_ylabel("Predicted Calories (kcal)")
    axes[1].set_title(f"Tuned GBR: Actual vs Predicted (R2 = {best_r2:.4f})")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "model_eval.png"), dpi=150)
    plt.close()

    # 7. 保存完整 Pipeline（含预处理 + 模型）
    model_path = "calorie_model.joblib"
    joblib.dump(best_model, model_path)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"\n模型已保存至 {model_path} ({size_mb:.2f} MB)")
    print("报告用图表已生成至 outputs/eda_heatmap.png 和 outputs/model_eval.png")


if __name__ == "__main__":
    main()