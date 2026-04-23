import streamlit as st
import reveal_slides as rs

def show_presentation():
    st.title("Презентация")

    slides_content = r'''
# Прогнозирование страховых выплат
---
## Цель работы
- Предсказание итоговой стоимости страхового случая
- Датасет: Workers Compensation (OpenML)
- Реализация: Streamlit-приложение
---
## Данные
- 14 признаков + целевая переменная
- Числовые и категориальные поля
- Временные признаки (дата инцидента и регистрации)
---
## Предобработка
- Заполнение пропусков: медиана (числовые), мода (категории)
- Извлечение признаков из дат
- One-Hot Encoding + StandardScaler
---
## Модели
- Linear Regression (базовая)
- Ridge (L2-регуляризация)
- Random Forest (ансамбль деревьев)
---
## Результаты
Наилучшая модель: **Ridge**
- MAE: ~16014
- RMSE: ~46960
- R²: ~0.093
---
## Интерфейс
- Загрузка данных (OpenML / CSV)
- Выбор целевой переменной
- Обучение модели
- Метрики и графики
- Прогноз для нового случая
---
## Выводы
- Построен полный пайплайн данных
- Реализовано интерактивное приложение
- Возможно расширение на другие датасеты
'''

    with st.sidebar:
        theme_choice = st.selectbox("Тема", ["black", "white", "league", "beige", "sky", "night"], index=0)
        slide_height = st.number_input("Высота", value=540)
        transition_effect = st.selectbox("Переход", ["slide", "convex", "concave", "zoom"], index=0)

    rs.slides(
        slides_content,
        height=slide_height,
        theme=theme_choice,
        config={"transition": transition_effect},
    )

show_presentation()