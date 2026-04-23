from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib
import io

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

DATA_ID = 42876


def percentage_error(y_real, y_pred):
    # Средняя абсолютная процентная ошибка MAPE
    y_real_arr = np.array(y_real)
    y_pred_arr = np.array(y_pred)
    nonzero = y_real_arr != 0
    if nonzero.sum() == 0:
        return float('inf')
    return np.mean(np.abs((y_real_arr[nonzero] - y_pred_arr[nonzero]) / y_real_arr[nonzero])) * 100


@st.cache_data(show_spinner=False)
def get_data_from_openml():
    # Получение данных из репозитория OpenML
    dataset = fetch_openml(data_id=DATA_ID, as_frame=True, parser="auto")
    return dataset.frame.copy()


def find_date_columns(table):
    # Поиск колонок с датами
    result = table.copy()
    date_cols_list = []
    for column in result.columns:
        if any(word in str(column).lower() for word in ["date", "time", "datetime"]):
            try:
                parsed = pd.to_datetime(result[column], errors="coerce", infer_datetime_format=True)
                if parsed.notna().mean() >= 0.5:
                    result[column] = parsed
                    date_cols_list.append(column)
            except Exception:
                continue
    return result, date_cols_list


def create_time_features(dataframe, date_columns):
    # Создание производных признаков из дат
    output = dataframe.copy()
    for col in date_columns:
        series = output[col]
        output[f"{col}_year"] = series.dt.year
        output[f"{col}_month"] = series.dt.month
        output[f"{col}_day"] = series.dt.day
        output[f"{col}_hour"] = series.dt.hour
        output[f"{col}_weekday"] = series.dt.dayofweek
    return output


def auto_detect_target(data):
    # Автоматическое определение целевой переменной
    priority = [
        "UltimateIncurredClaimCost",
        "TotalClaimCost",
        "ClaimCost", 
        "IncurredClaimCost",
        "Settlement"
    ]
    for name in priority:
        if name in data.columns:
            return name
    
    numeric_cols = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
    if numeric_cols:
        return numeric_cols[-1]
    return data.columns[-1]


def prepare_data(dataframe, target_field):
    # Подготовка данных: разделение на X и y, обработка пропусков
    df = dataframe.copy()
    
    # Обработка дат
    df, date_cols = find_date_columns(df)
    df = create_time_features(df, date_cols)
    df = df.drop(columns=date_cols, errors="ignore")
    
    # Целевая переменная
    y_values = pd.to_numeric(df[target_field], errors="coerce")
    X_matrix = df.drop(columns=[target_field])
    
    # Удаление строк с пустыми целевыми значениями
    valid_rows = y_values.notna()
    X_matrix = X_matrix.loc[valid_rows].copy()
    y_values = y_values.loc[valid_rows].copy()
    
    # Определение типов колонок
    categorical = [c for c in X_matrix.columns if (X_matrix[c].dtype == "object") or str(X_matrix[c].dtype).startswith("category")]
    numerical = [c for c in X_matrix.columns if c not in categorical]
    
    # Приведение числовых к float
    for col in numerical:
        X_matrix[col] = pd.to_numeric(X_matrix[col], errors="coerce")
    
    # Заполнение пропусков в числовых
    for col in numerical:
        if X_matrix[col].isna().any():
            X_matrix[col] = X_matrix[col].fillna(X_matrix[col].median())
    
    # Заполнение пропусков в категориальных
    for col in categorical:
        X_matrix[col] = X_matrix[col].astype(str)
        if X_matrix[col].isna().any():
            mode_val = X_matrix[col].mode(dropna=True)
            fill_with = mode_val.iloc[0] if not mode_val.empty else "unknown"
            X_matrix[col] = X_matrix[col].fillna(fill_with)
    
    column_types = {"cat": categorical, "num": numerical}
    return X_matrix, y_values, column_types


def apply_encoding_scaling(X_train, X_test, cat_cols, num_cols):
    # OneHotEncoding и стандартизация
    train = X_train.copy()
    test = X_test.copy()
    
    for col in cat_cols:
        train[col] = train[col].astype(str).fillna("unknown")
        test[col] = test[col].astype(str).fillna("unknown")
    
    # OneHotEncoder
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    train_cat = ohe.fit_transform(train[cat_cols]) if cat_cols else np.empty((len(train), 0))
    test_cat = ohe.transform(test[cat_cols]) if cat_cols else np.empty((len(test), 0))
    
    # StandardScaler
    scaler = StandardScaler()
    train_num = scaler.fit_transform(train[num_cols]) if num_cols else np.empty((len(train), 0))
    test_num = scaler.transform(test[num_cols]) if num_cols else np.empty((len(test), 0))
    
    # Объединение
    X_train_final = np.hstack([train_num, train_cat])
    X_test_final = np.hstack([test_num, test_cat])
    
    # Формирование названий
    encoded_names = []
    if cat_cols:
        for i, col in enumerate(cat_cols):
            for category in ohe.categories_[i]:
                encoded_names.append(f"{col}_{category}")
    
    all_features = num_cols + encoded_names
    
    return X_train_final, X_test_final, ohe, scaler, all_features, num_cols, cat_cols


def get_model_by_name(name):
    # Создание модели по названию
    if name == "Линейная регрессия":
        return LinearRegression()
    if name == "Ridge":
        return Ridge(alpha=1.0, random_state=42)
    if name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError("Неизвестная модель")


def draw_scatter_plot(actual, predicted):
    # График сравнения фактических и предсказанных значений
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(actual, predicted, s=12, alpha=0.5)
    
    min_val = min(actual.min(), predicted.min())
    max_val = max(actual.max(), predicted.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Идеал')
    
    ax.set_xlabel("Факт")
    ax.set_ylabel("Прогноз")
    ax.set_title("Прогноз vs Факт")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig, clear_figure=True)


def draw_residual_histogram(actual, predicted):
    # Гистограмма остатков
    residuals = np.asarray(actual) - np.asarray(predicted)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].hist(residuals, bins=40, edgecolor='black', alpha=0.7, density=True)
    axes[0].axvline(x=0, color='r', linestyle='--', lw=2, label='Ноль')
    axes[0].set_xlabel("Остаток")
    axes[0].set_ylabel("Плотность")
    axes[0].set_title("Распределение остатков")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].scatter(predicted, residuals, s=12, alpha=0.5)
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel("Прогноз")
    axes[1].set_ylabel("Остаток")
    axes[1].set_title("Остатки vs Прогноз")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)


def analysis_and_model_page():
    st.title("Анализ и модель")
    
    with st.expander("Загрузка датасета", expanded=True):
        col_a, col_b = st.columns([1, 1])
        with col_a:
            source_type = st.radio(
                "Источник",
                ["OpenML (Workers Compensation)", "CSV"],
                horizontal=True,
                index=0,
            )
        with col_b:
            if st.button("Сбросить данные"):
                for key in ["df", "artifacts"]:
                    st.session_state.pop(key, None)
                st.rerun()
    
    df = st.session_state.get("df")
    if df is None:
        if source_type == "OpenML (Workers Compensation)":
            with st.spinner("Загрузка..."):
                df = get_data_from_openml()
            st.session_state["df"] = df
        else:
            uploaded_file = st.file_uploader("CSV файл", type=["csv"])
            if uploaded_file is None:
                st.info("Загрузите CSV или используйте OpenML")
                return
            try:
                df = pd.read_csv(uploaded_file)
            except Exception:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, sep=";")
            st.session_state["df"] = df
    
    st.subheader("Просмотр данных")
    st.dataframe(df.head(30), use_container_width=True)
    st.caption(f"Строк: {len(df):,} | Столбцов: {df.shape[1]}")
    
    default_target = auto_detect_target(df)
    target_var = st.selectbox("Целевая переменная", options=list(df.columns), index=list(df.columns).index(default_target))
    
    X_clean, y_clean, type_info = prepare_data(df, target_var)
    
    if len(X_clean) < 200:
        st.warning(f"Мало данных: {len(X_clean)} строк")
    
    with st.expander("Параметры", expanded=True):
        model_choice = st.selectbox("Модель", ["Линейная регрессия", "Ridge", "RandomForest"], index=2)
        test_ratio = st.slider("Доля теста", 0.1, 0.5, 0.2, 0.05)
        random_seed = st.number_input("random_state", min_value=0, max_value=10000, value=42, step=1)
    
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_clean, y_clean, test_size=float(test_ratio), random_state=int(random_seed)
    )
    
    if st.button("Обучить", type="primary"):
        with st.spinner("Обучение..."):
            X_tr_enc, X_te_enc, ohe, scaler, feat_names, num_cols, cat_cols = apply_encoding_scaling(
                X_tr, X_te, type_info["cat"], type_info["num"]
            )
            
            model = get_model_by_name(model_choice)
            model.fit(X_tr_enc, y_tr)
            y_pred = model.predict(X_te_enc)
        
        # Метрики
        mae = float(mean_absolute_error(y_te, y_pred))
        mse = float(mean_squared_error(y_te, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_te, y_pred))
        mape_val = float(percentage_error(y_te.values, y_pred))
        
        # Сохранение
        st.session_state["artifacts"] = {
            "model_name": model_choice,
            "model": model,
            "ohe": ohe,
            "scaler": scaler,
            "feature_names": feat_names,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "target": target_var,
        }
        
        st.success("Модель обучена")
        
        # Показ метрик
        cols = st.columns(5)
        cols[0].metric("MAE", f"{mae:,.2f}")
        cols[1].metric("MSE", f"{mse:,.2f}")
        cols[2].metric("RMSE", f"{rmse:,.2f}")
        cols[3].metric("R²", f"{r2:.4f}")
        cols[4].metric("MAPE", f"{mape_val:.2f}%")
        
        # Графики
        st.subheader("Графики")
        draw_scatter_plot(y_te, y_pred)
        draw_residual_histogram(y_te, y_pred)
        
        # Кнопка сохранения
        model_buffer = io.BytesIO()
        joblib.dump({
            "model": model,
            "ohe": ohe,
            "scaler": scaler,
            "features": feat_names,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "target": target_var
        }, model_buffer)
        st.download_button(
            label="Сохранить модель",
            data=model_buffer.getvalue(),
            file_name=f"{model_choice.lower().replace(' ', '_')}.pkl",
            mime="application/octet-stream"
        )
        
        # Важность признаков
        st.subheader("Важность признаков")
        
        try:
            def predict_wrapper(X_df):
                X_df = X_df.copy()
                for c in num_cols:
                    X_df[c] = pd.to_numeric(X_df[c], errors="coerce")
                    X_df[c] = X_df[c].fillna(X_tr[c].median() if c in X_tr.columns else 0)
                for c in cat_cols:
                    X_df[c] = X_df[c].astype(str).fillna("unknown")
                
                X_num = scaler.transform(X_df[num_cols]) if num_cols else np.empty((len(X_df), 0))
                X_cat = ohe.transform(X_df[cat_cols]) if cat_cols else np.empty((len(X_df), 0))
                X_final = np.hstack([X_num, X_cat])
                return model.predict(X_final)
            
            class ModelWrapper:
                def __init__(self, fn):
                    self._fn = fn
                def fit(self, X, y):
                    return self
                def predict(self, X):
                    return self._fn(X)
            
            wrapper = ModelWrapper(predict_wrapper)
            perm_imp = permutation_importance(
                wrapper, X_te, y_te, n_repeats=5, random_state=42, scoring="neg_mean_absolute_error"
            )
            
            importance_df = pd.DataFrame({
                "Признак": feat_names,
                "Важность": perm_imp.importances_mean
            }).sort_values("Важность", ascending=False)
            
            st.dataframe(importance_df.head(30), use_container_width=True)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            top_features = importance_df.head(20).iloc[::-1]
            ax.barh(top_features["Признак"], top_features["Важность"])
            ax.set_xlabel("Важность")
            ax.set_title("Топ-20 признаков")
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True)
            
        except Exception as e:
            st.warning(f"Ошибка важности: {e}")
    
    # Блок прогноза
    artifacts = st.session_state.get("artifacts")
    if artifacts:
        st.divider()
        st.subheader("Прогноз по одной записи")
        
        num_cols = artifacts["num_cols"]
        cat_cols = artifacts["cat_cols"]
        
        default_vals = {}
        if 'X_tr' in locals():
            for col in num_cols + cat_cols:
                if col in X_tr.columns and X_tr[col].notna().any():
                    default_vals[col] = X_tr[col].dropna().iloc[0]
                else:
                    default_vals[col] = ""
        
        with st.form("single_predict"):
            input_row = {}
            col_pair = st.columns(2)
            for i, col in enumerate(num_cols + cat_cols):
                with col_pair[i % 2]:
                    input_row[col] = st.text_input(col, value=str(default_vals.get(col, "")))
            submitted = st.form_submit_button("Прогноз")
        
        if submitted:
            try:
                x_df = pd.DataFrame([input_row])
                for c in num_cols:
                    x_df[c] = pd.to_numeric(x_df[c], errors="coerce").fillna(0)
                for c in cat_cols:
                    x_df[c] = x_df[c].astype(str).fillna("unknown")
                
                X_num_pred = artifacts["scaler"].transform(x_df[num_cols]) if num_cols else np.empty((1, 0))
                X_cat_pred = artifacts["ohe"].transform(x_df[cat_cols]) if cat_cols else np.empty((1, 0))
                X_final_pred = np.hstack([X_num_pred, X_cat_pred])
                
                result = float(artifacts["model"].predict(X_final_pred)[0])
                st.success(f"Прогноз: {result:,.2f}")
            except Exception as e:
                st.error(f"Ошибка: {e}")


if __name__ == "__main__":
    analysis_and_model_page()