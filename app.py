import streamlit as st

main_screen = st.Page("analysis_and_model.py", title="Анализ и модель")
slides_screen = st.Page("presentation.py", title="Презентация")

menu_items = {
    "Разделы": [main_screen, slides_screen],   
}

current = st.navigation(menu_items, position="sidebar", expanded=True)
current.run()