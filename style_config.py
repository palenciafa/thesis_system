import streamlit as st

def load_styles():
    st.markdown("""
        <style>
        .stApp {
            background-color: #0e1117;
            color: #e0e0e0;
            font-family: 'Inter', sans-serif;
        }
        .title {
            text-align: center;
            font-size: 2.2rem;
            color: #00eff7;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            text-align: center;
            font-size: 1.1rem;
            color: #9aa0a6;
            margin-bottom: 1.5rem;
        }
        .footer {
            text-align: center;
            color: #6e6e6e;
            font-size: 0.9rem;
            margin-top: 3rem;
        }
        </style>
    """, unsafe_allow_html=True)
