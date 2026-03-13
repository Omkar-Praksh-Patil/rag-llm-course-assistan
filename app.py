"""
Main Streamlit Application for NeuralDesk Course AI.
Handles the UI, user interactions, chat history, and orchestrates the RAG pipeline
by retrieving relevant chunks from the vector database and sending them to the LLM.
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import json
import os
import base64
from sklearn.metrics.pairwise import cosine_similarity
from model_router import model_selector
from utils import create_embedding
from datetime import datetime
import streamlit.components.v1 as components
from dotenv import load_dotenv

load_dotenv()

# ══════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="NeuralDesk · Course AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════
# COMPLETE CSS — CYBERPUNK NEON GLASS THEME
# ══════════════════════════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap');

    :root {
        --bg-primary: #06080d;
        --bg-secondary: #0d1117;
        --bg-card: rgba(13, 17, 23, 0.7);
        --glass: rgba(22, 27, 45, 0.55);
        --glass-border: rgba(0, 212, 255, 0.12);
        --neon-cyan: #00d4ff;
        --neon-green: #00f5a0;
        --neon-purple: #bf5af2;
        --neon-orange: #ff9f43;
        --text-primary: #e6edf3;
        --text-secondary: #8b949e;
        --text-dim: #484f58;
        --danger: #f85149;
    }

    * { font-family: 'Inter', -apple-system, sans-serif; }
    
    /* ── GLOBAL RESET ── */
    .main { background: var(--bg-primary) !important; }
    .stApp { background: var(--bg-primary) !important; }
    
    .main::before {
        content: '';
        position: fixed;
        top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: 
            radial-gradient(ellipse at 20% 50%, rgba(0, 212, 255, 0.03) 0%, transparent 50%),
            radial-gradient(ellipse at 80% 20%, rgba(191, 90, 242, 0.03) 0%, transparent 50%),
            radial-gradient(ellipse at 50% 80%, rgba(0, 245, 160, 0.02) 0%, transparent 50%);
        animation: auroraShift 20s ease-in-out infinite alternate;
        pointer-events: none;
        z-index: 0;
    }
    
    @keyframes auroraShift {
        0% { transform: translate(0, 0) rotate(0deg); }
        33% { transform: translate(2%, -1%) rotate(1deg); }
        66% { transform: translate(-1%, 2%) rotate(-1deg); }
        100% { transform: translate(1%, -2%) rotate(0.5deg); }
    }

    @keyframes neonPulse {
        0%, 100% { box-shadow: 0 0 5px rgba(0,212,255,0.2), 0 0 20px rgba(0,212,255,0.05); }
        50% { box-shadow: 0 0 10px rgba(0,212,255,0.3), 0 0 40px rgba(0,212,255,0.08); }
    }

    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes shimmer {
        0% { background-position: -200% center; }
        100% { background-position: 200% center; }
    }

    @keyframes borderGlow {
        0%, 100% { border-color: rgba(0,212,255,0.15); }
        50% { border-color: rgba(0,212,255,0.35); }
    }
    
    @keyframes dotBounce {
        0%, 80%, 100% { transform: scale(0); }
        40% { transform: scale(1); }
    }

    html, body, [class*="css"] { font-size: 15px !important; color: var(--text-primary) !important; }

    /* ── SCROLLBAR ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: var(--bg-primary); }
    ::-webkit-scrollbar-thumb { background: rgba(0,212,255,0.2); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(0,212,255,0.4); }

    /* ── HERO HEADER ── */
    .hero-bar {
        background: var(--glass);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.8rem;
        position: relative;
        overflow: hidden;
        animation: fadeSlideUp 0.6s ease-out;
    }

    .hero-bar::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--neon-cyan), var(--neon-green), var(--neon-purple), transparent);
        animation: shimmer 4s linear infinite;
        background-size: 200% 100%;
    }

    .hero-bar::after {
        content: '';
        position: absolute;
        top: -80px; right: -80px;
        width: 200px; height: 200px;
        background: radial-gradient(circle, rgba(0,212,255,0.06) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -1px;
        background: linear-gradient(135deg, var(--neon-cyan), var(--neon-green));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        line-height: 1.2;
    }

    .hero-desc {
        color: var(--text-secondary);
        font-size: 0.95rem;
        margin-top: 0.4rem;
        font-weight: 400;
    }

    .hero-badge {
        position: absolute;
        bottom: 12px; right: 20px;
        font-size: 0.7rem;
        color: var(--text-dim);
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 1px;
    }

    .hero-stats {
        display: flex;
        gap: 1.5rem;
        margin-top: 1.2rem;
    }

    .hero-stat {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        background: rgba(0,212,255,0.06);
        border: 1px solid rgba(0,212,255,0.1);
        border-radius: 10px;
        padding: 0.45rem 1rem;
        font-size: 0.82rem;
        color: var(--text-secondary);
    }

    .hero-stat-value {
        color: var(--neon-cyan);
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.95rem;
    }

    /* ── SIDEBAR ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0e18 0%, #0d1220 50%, #0a0e18 100%) !important;
        border-right: 1px solid rgba(0,212,255,0.08) !important;
    }

    [data-testid="stSidebar"]::before {
        content: '';
        position: absolute;
        top: 0; right: 0;
        width: 1px; height: 100%;
        background: linear-gradient(180deg, transparent, rgba(0,212,255,0.2), transparent);
    }

    [data-testid="stSidebar"] * { color: var(--text-primary) !important; }

    .sidebar-brand {
        text-align: center;
        padding: 1rem 0 1.5rem;
        border-bottom: 1px solid rgba(0,212,255,0.08);
        margin-bottom: 1.2rem;
    }

    .sidebar-brand-icon {
        font-size: 2.2rem;
        display: block;
        margin-bottom: 0.3rem;
        filter: drop-shadow(0 0 8px rgba(0,212,255,0.4));
    }

    .sidebar-brand-text {
        font-size: 1.1rem;
        font-weight: 700;
        background: linear-gradient(135deg, var(--neon-cyan), var(--neon-green));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: 0.5px;
    }

    .sidebar-section-label {
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: var(--text-dim) !important;
        margin: 1.4rem 0 0.6rem;
        padding-left: 2px;
    }

    [data-testid="stSidebar"] label {
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        color: var(--text-secondary) !important;
    }

    [data-testid="stSidebar"] .stSelectbox > div > div {
        background: rgba(0,212,255,0.04) !important;
        border: 1px solid rgba(0,212,255,0.1) !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
    }

    [data-testid="stSidebar"] .stSlider > div > div > div {
        background: rgba(0,212,255,0.15) !important;
    }

    [data-testid="stSidebar"] .stSlider > div > div > div > div {
        background: var(--neon-cyan) !important;
    }

    [data-testid="stSidebar"] .stButton button {
        width: 100%;
        background: rgba(0,212,255,0.08) !important;
        color: var(--neon-cyan) !important;
        border: 1px solid rgba(0,212,255,0.2) !important;
        padding: 0.6rem 1rem !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        transition: all 0.25s ease !important;
        margin-bottom: 0.4rem !important;
        letter-spacing: 0.3px !important;
    }

    [data-testid="stSidebar"] .stButton button:hover {
        background: rgba(0,212,255,0.15) !important;
        border-color: rgba(0,212,255,0.4) !important;
        box-shadow: 0 0 20px rgba(0,212,255,0.1) !important;
        transform: translateY(-1px) !important;
    }

    [data-testid="stSidebar"] hr {
        margin: 1.2rem 0 !important;
        border: none !important;
        border-top: 1px solid rgba(0,212,255,0.06) !important;
    }

    .sidebar-stat-card {
        background: rgba(0,212,255,0.04);
        border: 1px solid rgba(0,212,255,0.1);
        border-radius: 12px;
        padding: 0.8rem;
        text-align: center;
        transition: all 0.3s;
    }

    .sidebar-stat-card:hover {
        border-color: rgba(0,212,255,0.25);
        box-shadow: 0 0 15px rgba(0,212,255,0.05);
    }

    .sidebar-stat-number {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.8rem;
        font-weight: 700;
        color: var(--neon-cyan);
        display: block;
        line-height: 1;
    }

    .sidebar-stat-label {
        font-size: 0.7rem;
        color: var(--text-dim);
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 0.3rem;
    }

    .chat-history-item {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.04);
        border-radius: 10px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.4rem;
        transition: all 0.2s;
        cursor: pointer;
    }

    .chat-history-item:hover {
        background: rgba(0,212,255,0.04);
        border-color: rgba(0,212,255,0.12);
    }

    /* ── CHAT MESSAGES ── */
    .stChatMessage {
        padding: 1.2rem 1.5rem !important;
        margin-bottom: 0.8rem !important;
        border-radius: 14px !important;
        animation: fadeSlideUp 0.35s ease-out !important;
        border: none !important;
        max-width: 100% !important;
    }

    /* User messages */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: linear-gradient(135deg, rgba(0,212,255,0.08), rgba(0,245,160,0.05)) !important;
        border: 1px solid rgba(0,212,255,0.12) !important;
    }

    /* Assistant messages */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background: var(--glass) !important;
        border: 1px solid rgba(255,255,255,0.05) !important;
        backdrop-filter: blur(10px) !important;
    }

    .stChatMessage p, .stChatMessage li {
        font-size: 0.95rem !important;
        line-height: 1.7 !important;
        color: var(--text-primary) !important;
    }

    /* Chat input */
    .stChatInput {
        background: transparent !important;
    }

    .stChatInput textarea {
        font-size: 0.95rem !important;
        padding: 1rem 1.2rem !important;
        background: var(--glass) !important;
        border: 1px solid rgba(0,212,255,0.12) !important;
        border-radius: 14px !important;
        color: var(--text-primary) !important;
        transition: all 0.3s !important;
    }

    .stChatInput textarea:focus {
        border-color: var(--neon-cyan) !important;
        box-shadow: 0 0 0 2px rgba(0,212,255,0.08), 0 0 30px rgba(0,212,255,0.05) !important;
    }

    .stChatInput button {
        background: linear-gradient(135deg, var(--neon-cyan), var(--neon-green)) !important;
        border: none !important;
        border-radius: 12px !important;
    }

    /* ── MODEL BADGE ── */
    .model-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.3rem 0.9rem;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        margin-top: 0.8rem;
        letter-spacing: 0.5px;
    }

    .model-badge.gemini {
        background: rgba(66,133,244,0.1);
        border: 1px solid rgba(66,133,244,0.2);
        color: #4285f4;
    }
    .model-badge.mistral {
        background: rgba(255,159,67,0.1);
        border: 1px solid rgba(255,159,67,0.2);
        color: var(--neon-orange);
    }
    .model-badge.deepseek {
        background: rgba(0,245,160,0.1);
        border: 1px solid rgba(0,245,160,0.2);
        color: var(--neon-green);
    }
    .model-badge.auto {
        background: rgba(191,90,242,0.1);
        border: 1px solid rgba(191,90,242,0.2);
        color: var(--neon-purple);
    }

    /* ── COPY BUTTON ── */
    .copy-btn {
        background: rgba(0,212,255,0.06);
        border: 1px solid rgba(0,212,255,0.12);
        color: var(--neon-cyan);
        padding: 0.35rem 0.9rem;
        border-radius: 8px;
        cursor: pointer;
        font-size: 0.78rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        transition: all 0.25s;
        letter-spacing: 0.3px;
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
    }
    .copy-btn:hover {
        background: rgba(0,212,255,0.12);
        border-color: rgba(0,212,255,0.3);
        box-shadow: 0 0 15px rgba(0,212,255,0.1);
    }

    /* ── SOURCE CARDS ── */
    .source-card {
        background: var(--glass);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 14px;
        padding: 1.3rem;
        margin-bottom: 1rem;
        transition: all 0.3s;
        animation: fadeSlideUp 0.4s ease-out;
        position: relative;
        overflow: hidden;
    }

    .source-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 3px; height: 100%;
        background: linear-gradient(180deg, var(--neon-cyan), var(--neon-green));
        border-radius: 3px 0 0 3px;
        opacity: 0;
        transition: opacity 0.3s;
    }

    .source-card:hover {
        border-color: rgba(0,212,255,0.15);
        box-shadow: 0 4px 30px rgba(0,212,255,0.04);
        transform: translateY(-2px);
    }

    .source-card:hover::before { opacity: 1; }

    .source-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.7rem;
    }

    .source-rank {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 600;
        color: var(--neon-cyan);
        background: rgba(0,212,255,0.08);
        border: 1px solid rgba(0,212,255,0.15);
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        letter-spacing: 1px;
    }

    .source-score {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
    }

    .score-high { color: var(--neon-green); background: rgba(0,245,160,0.08); border: 1px solid rgba(0,245,160,0.15); }
    .score-mid { color: var(--neon-orange); background: rgba(255,159,67,0.08); border: 1px solid rgba(255,159,67,0.15); }
    .score-low { color: var(--danger); background: rgba(248,81,73,0.08); border: 1px solid rgba(248,81,73,0.15); }

    .source-video-name {
        font-size: 0.92rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 0.3rem;
        line-height: 1.4;
    }

    .source-timestamp {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: var(--neon-cyan);
        opacity: 0.8;
        margin-bottom: 0.8rem;
    }

    .source-transcript-text {
        font-size: 0.82rem;
        color: var(--text-secondary);
        line-height: 1.65;
        background: rgba(0,0,0,0.2);
        padding: 0.8rem 1rem;
        border-radius: 8px;
        border-left: 2px solid rgba(0,212,255,0.15);
        max-height: 120px;
        overflow-y: auto;
    }

    /* ── CONFIDENCE BAR ── */
    .confidence-bar-wrap {
        background: var(--glass);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
        animation: fadeSlideUp 0.3s ease-out;
    }

    .confidence-bar-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: var(--text-dim);
        margin-bottom: 0.5rem;
    }

    .confidence-bar-track {
        width: 100%;
        height: 6px;
        background: rgba(255,255,255,0.04);
        border-radius: 3px;
        overflow: hidden;
    }

    .confidence-bar-fill {
        height: 100%;
        border-radius: 3px;
        transition: width 1s ease-out;
    }

    .confidence-bar-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.3rem;
        font-weight: 700;
        margin-top: 0.4rem;
    }

    /* ── RELATED QUESTIONS ── */
    .related-chip {
        display: inline-block;
        background: rgba(191,90,242,0.06);
        border: 1px solid rgba(191,90,242,0.15);
        border-radius: 20px;
        padding: 0.35rem 1rem;
        font-size: 0.8rem;
        color: var(--neon-purple);
        margin: 0.2rem;
        cursor: pointer;
        transition: all 0.25s;
    }

    .related-chip:hover {
        background: rgba(191,90,242,0.12);
        border-color: rgba(191,90,242,0.3);
        box-shadow: 0 0 15px rgba(191,90,242,0.08);
    }

    /* ── COLUMN HEADERS ── */
    .col-header {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: var(--text-dim);
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(255,255,255,0.04);
    }

    /* ── WELCOME SCREEN ── */
    .welcome-container {
        text-align: center;
        padding: 3rem 1rem;
        animation: fadeSlideUp 0.6s ease-out;
    }

    .welcome-icon {
        font-size: 3.5rem;
        margin-bottom: 1rem;
        filter: drop-shadow(0 0 20px rgba(0,212,255,0.3));
        animation: neonPulse 3s ease-in-out infinite;
    }

    .welcome-heading {
        font-size: 1.6rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 0.5rem;
    }

    .welcome-sub {
        font-size: 0.9rem;
        color: var(--text-secondary);
        margin-bottom: 2rem;
        max-width: 400px;
        margin-left: auto;
        margin-right: auto;
        line-height: 1.6;
    }

    .starter-card {
        background: var(--glass);
        border: 1px solid rgba(0,212,255,0.08);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: left;
        cursor: pointer;
        transition: all 0.25s;
        margin-bottom: 0.5rem;
    }

    .starter-card:hover {
        border-color: rgba(0,212,255,0.2);
        background: rgba(0,212,255,0.04);
        box-shadow: 0 0 25px rgba(0,212,255,0.04);
        transform: translateY(-1px);
    }

    .starter-card-emoji { font-size: 1.2rem; margin-right: 0.5rem; }

    .starter-card-text {
        font-size: 0.88rem;
        color: var(--text-secondary);
        font-weight: 500;
    }

    /* ── TYPING INDICATOR ── */
    .typing-dots {
        display: inline-flex;
        gap: 4px;
        align-items: center;
        padding: 0.5rem 0;
    }
    .typing-dots span {
        width: 7px; height: 7px;
        border-radius: 50%;
        background: var(--neon-cyan);
        opacity: 0.4;
        animation: dotBounce 1.4s infinite ease-in-out both;
    }
    .typing-dots span:nth-child(1) { animation-delay: -0.32s; }
    .typing-dots span:nth-child(2) { animation-delay: -0.16s; }
    .typing-dots span:nth-child(3) { animation-delay: 0s; }

    /* ── WARNING BOX ── */
    [data-testid="stSidebar"] .stAlert {
        background: rgba(255,159,67,0.06) !important;
        border: 1px solid rgba(255,159,67,0.15) !important;
        border-radius: 10px !important;
        color: var(--neon-orange) !important;
    }

    /* ── LOADING ANIMATION ── */
    .loading-box {
        background: var(--glass);
        border: 1px solid rgba(0,212,255,0.15);
        border-radius: 14px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
        display: flex;
        align-items: center;
        gap: 1rem;
        animation: borderGlow 2s ease-in-out infinite;
    }
    .loading-box .typing-dots { display: inline-flex; }
    .loading-text {
        font-size: 0.9rem;
        color: var(--neon-cyan);
        font-weight: 500;
    }

    /* ── FLOATING NEW CHAT BUTTON ── */
    .new-chat-float {
        position: fixed;
        bottom: 90px;
        right: 30px;
        z-index: 99999;
        background: linear-gradient(135deg, var(--neon-cyan), var(--neon-green));
        color: #000 !important;
        border: none;
        border-radius: 50px;
        padding: 12px 22px;
        font-size: 0.85rem;
        font-weight: 700;
        font-family: 'Inter', sans-serif;
        cursor: pointer;
        box-shadow: 0 4px 25px rgba(0,212,255,0.3);
        transition: all 0.3s;
        letter-spacing: 0.3px;
    }
    .new-chat-float:hover {
        transform: translateY(-2px) scale(1.03);
        box-shadow: 0 6px 35px rgba(0,212,255,0.4);
    }

    /* ── HIDE STREAMLIT DEFAULTS ── */
    #MainMenu {visibility: hidden;}
    /* Make the native sidebar toggle highly visible */
    [data-testid="collapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        color: #ffdf00 !important; /* Golden */
        background: linear-gradient(135deg, rgba(255, 215, 0, 0.2), rgba(255, 140, 0, 0.1)) !important;
        border: 2px solid rgba(255, 215, 0, 0.5) !important;
        border-radius: 0 12px 12px 0 !important;
        box-shadow: 0 0 20px rgba(255, 215, 0, 0.3) !important;
        transition: all 0.3s !important;
        top: 20px !important;
        left: 0 !important;
        padding: 0.6rem !important;
        width: 45px !important;
        height: 45px !important;
        z-index: 999999 !important;
    }
    [data-testid="collapsedControl"]:hover {
        background: linear-gradient(135deg, rgba(255, 215, 0, 0.3), rgba(255, 140, 0, 0.2)) !important;
        box-shadow: 0 0 35px rgba(255, 215, 0, 0.5) !important;
        transform: scale(1.05);
    }
    [data-testid="collapsedControl"] svg {
        color: #ffdf00 !important;
        fill: #ffdf00 !important;
        width: 28px !important;
        height: 28px !important;
    }

</style>
""", unsafe_allow_html=True)

# ── Additional CSS (metrics, info box, download button, divider) ──
st.markdown("""
<style>
    [data-testid="stMetric"] {
        background: rgba(0,212,255,0.04) !important;
        border: 1px solid rgba(0,212,255,0.08) !important;
        border-radius: 12px !important;
        padding: 0.8rem !important;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        color: var(--neon-cyan) !important;
        font-size: 1.5rem !important;
    }
    [data-testid="stMetric"] [data-testid="stMetricLabel"] {
        color: var(--text-dim) !important;
        font-size: 0.7rem !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
    }

    /* ── INFO BOX ── */
    .stAlert[data-baseweb] {
        background: rgba(0,212,255,0.04) !important;
        border: 1px solid rgba(0,212,255,0.1) !important;
        border-radius: 12px !important;
        color: var(--text-secondary) !important;
    }

    /* ── DOWNLOAD BUTTON ── */
    .stDownloadButton button {
        background: rgba(0,245,160,0.06) !important;
        border: 1px solid rgba(0,245,160,0.15) !important;
        color: var(--neon-green) !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.25s !important;
    }
    .stDownloadButton button:hover {
        background: rgba(0,245,160,0.12) !important;
        border-color: rgba(0,245,160,0.3) !important;
        box-shadow: 0 0 20px rgba(0,245,160,0.08) !important;
    }

    /* ── DIVIDER ── */
    .stDivider {
        border-color: rgba(0,212,255,0.06) !important;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# CONSTANTS & BACKEND FUNCTIONS (unchanged logic)
# ══════════════════════════════════════════════════════════
CHAT_HISTORY_FILE = "chat_history.json"

def load_all_chats():
    if os.path.exists(CHAT_HISTORY_FILE):
        try:
            with open(CHAT_HISTORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_all_chats(chats):
    try:
        with open(CHAT_HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(chats, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def create_new_chat():
    chat_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    st.session_state.current_chat_id = chat_id
    st.session_state.messages = []
    st.session_state.last_sources = []
    st.session_state.last_confidence = 0.0
    if 'editing_chat' in st.session_state:
        del st.session_state.editing_chat

def save_current_chat():
    if st.session_state.messages and st.session_state.get('current_chat_id'):
        all_chats = load_all_chats()
        first_question = "New Chat"
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                first_question = msg["content"][:50] + ("..." if len(msg["content"]) > 50 else "")
                break
        all_chats[st.session_state.current_chat_id] = {
            "title": first_question,
            "timestamp": datetime.now().isoformat(),
            "messages": st.session_state.messages
        }
        save_all_chats(all_chats)

def load_chat(chat_id):
    all_chats = load_all_chats()
    if chat_id in all_chats:
        st.session_state.current_chat_id = chat_id
        st.session_state.messages = all_chats[chat_id]["messages"]
        for msg in reversed(st.session_state.messages):
            if msg["role"] == "assistant" and "sources" in msg:
                st.session_state.last_sources = msg["sources"]
                break
        else:
            st.session_state.last_sources = []
        if 'editing_chat' in st.session_state:
            del st.session_state.editing_chat

def delete_chat(chat_id):
    all_chats = load_all_chats()
    if chat_id in all_chats:
        del all_chats[chat_id]
        save_all_chats(all_chats)
        if st.session_state.current_chat_id == chat_id:
            create_new_chat()

def rename_chat(chat_id, new_title):
    if new_title and new_title.strip():
        all_chats = load_all_chats()
        if chat_id in all_chats:
            all_chats[chat_id]["title"] = new_title.strip()
            save_all_chats(all_chats)

@st.cache_resource(show_spinner=False)
def load_embeddings():
    try:
        return joblib.load("embeddings.joblib")
    except Exception as e:
        st.error(f"❌ embeddings.joblib not found: {e}")
        st.stop()

def create_embedding_safe(text_list):
    try:
        return create_embedding(text_list)
    except Exception as e:
        st.error(f"❌ Ollama error: {e}")
        return []

def stream_ollama_response(prompt, model_name="mistral:7b"):
    try:
        timeout = 180 if "deepseek" in model_name.lower() else 60
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model_name, "prompt": prompt, "stream": True},
            timeout=timeout,
            stream=True
        )
        response.raise_for_status()
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line)
                if "response" in chunk:
                    yield chunk["response"]
    except Exception as e:
        yield f"❌ Streaming error: {e}"

def get_top_chunks(question, df, top_k=3):
    if df.empty:
        return pd.DataFrame(), 0.0
    q_emb = create_embedding_safe([question])
    if not q_emb:
        return pd.DataFrame(), 0.0
    emb_matrix = np.vstack(df["embedding"].values)
    sims = cosine_similarity(emb_matrix, [q_emb[0]]).flatten()
    idx = sims.argsort()[::-1][:top_k]
    result = df.iloc[idx].copy()
    result['similarity'] = sims[idx]
    avg_confidence = float(sims[idx].mean() * 100)
    return result, avg_confidence

def build_prompt(question, chunks_df):
    context = ""
    for _, row in chunks_df.iterrows():
        context += f"""
Video {row['video_number']}: {row['video_title']}
Time: {row['start']:.1f}s - {row['end']:.1f}s
Content: {row['text']}

"""
    return f"""You are a teaching assistant for a course on Large Language Models.

Question: {question}

Course content:
{context}

Instructions:
- Answer using ONLY the course content above
- Mention video numbers and timestamps
- Be clear and educational

Answer:"""

def generate_related_questions(chunks_df):
    if chunks_df.empty:
        return []
    questions = []
    for _, row in chunks_df.head(2).iterrows():
        questions.append(f"Tell me more about {row['video_title']}")
        questions.append(f"What else is covered in Video {row['video_number']}?")
    return questions[:3]

def generate_study_notes():
    if not st.session_state.messages:
        return "No chat history to export."
    notes = f"# Study Notes — {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
    notes += "Generated by NeuralDesk · Course AI\n\n"
    notes += "=" * 60 + "\n\n"
    q_count = 1
    for i in range(0, len(st.session_state.messages), 2):
        if i+1 < len(st.session_state.messages):
            user_msg = st.session_state.messages[i]
            assistant_msg = st.session_state.messages[i+1]
            notes += f"## Question {q_count}\n"
            notes += f"**Q:** {user_msg['content']}\n\n"
            notes += f"**A:** {assistant_msg['content']}\n\n"
            if 'sources' in assistant_msg:
                notes += "**Sources:**\n"
                for src in assistant_msg.get('sources', []):
                    notes += f"- Video {src.get('video_number', '?')}: {src.get('video_title', '')} "
                    notes += f"({src.get('start', 0):.1f}s - {src.get('end', 0):.1f}s)\n"
                notes += "\n"
            notes += "-" * 60 + "\n\n"
            q_count += 1
    return notes

def get_model_badge_class(model_name):
    if not model_name:
        return "auto"
    mn = model_name.lower()
    if "gemini" in mn:
        return "gemini"
    if "mistral" in mn:
        return "mistral"
    if "deepseek" in mn:
        return "deepseek"
    return "auto"

# ══════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════
df = load_embeddings()
all_videos = sorted(df['video_title'].unique())

if "current_chat_id" not in st.session_state:
    create_new_chat()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []
if "last_confidence" not in st.session_state:
    st.session_state.last_confidence = 0.0

# ══════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <span class="sidebar-brand-icon">⚡</span>
        <span class="sidebar-brand-text">NeuralDesk</span>
    </div>
    """, unsafe_allow_html=True)

    # ── New Chat ──
    if st.button("＋  New Conversation", use_container_width=True, type="primary", key="new_chat_btn"):
        save_current_chat()
        create_new_chat()
        st.rerun()

    st.divider()

    # ── Controls ──
    st.markdown('<div class="sidebar-section-label">⚙ Controls</div>', unsafe_allow_html=True)

    video_filter = st.selectbox(
        "📂 Video Filter",
        ["All Videos"] + all_videos,
        key="video_filter"
    )

    model_choice = st.selectbox(
        "🧠 Model",
        ["Auto Select", "Llama 3.2", "Llama 3", "Gemini 2.5 Flash"],
        key="model_choice"
    )

    top_k = st.slider("📊 Context Chunks", 1, 5, 3, key="top_k")

    st.divider()

    # ── Stats ──
    st.markdown('<div class="sidebar-section-label">📈 Database</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Videos", len(df['video_title'].unique()))
    with c2:
        st.metric("Chunks", len(df))

    st.divider()

    # ── Export ──
    if st.session_state.get('messages'):
        st.markdown('<div class="sidebar-section-label">📤 Export</div>', unsafe_allow_html=True)
        notes = generate_study_notes()
        st.download_button(
            "⬇  Download Study Notes",
            notes,
            file_name=f"notes_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
            use_container_width=True
        )
        st.divider()

    # ── Chat History ──
    st.markdown('<div class="sidebar-section-label">🕘 Recent</div>', unsafe_allow_html=True)

    all_chats = load_all_chats()
    if all_chats:
        # Gemini-style CSS for history buttons
        st.markdown("""
        <style>
            /* Base style for all sidebar string buttons */
            [data-testid="stSidebar"] [data-testid="baseButton-secondary"] {
                border: none !important;
                background: transparent !important;
                box-shadow: none !important;
                justify-content: flex-start !important;
                padding: 0.4rem 0.8rem !important;
                border-radius: 20px !important;
                color: var(--text-primary) !important;
                transition: background-color 0.2s !important;
                font-weight: 400 !important;
            }
            [data-testid="stSidebar"] [data-testid="baseButton-secondary"]:hover {
                background: rgba(255,255,255,0.08) !important;
            }
            
            /* Target the delete button (second column) */
            [data-testid="stSidebar"] [data-testid="column"]:nth-of-type(2) [data-testid="baseButton-secondary"] {
                justify-content: center !important;
                color: var(--text-dim) !important;
                padding: 0.4rem 0 !important;
            }
            [data-testid="stSidebar"] [data-testid="column"]:nth-of-type(2) [data-testid="baseButton-secondary"]:hover {
                color: #ff4b4b !important;
                background: rgba(255, 75, 75, 0.15) !important;
            }
            
            /* Reduce gap between history item and delete button */
            [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
                gap: 0 !important;
                align-items: center !important;
            }
        </style>
        """, unsafe_allow_html=True)

        sorted_chats = sorted(
            all_chats.items(),
            key=lambda x: x[1].get("timestamp", ""),
            reverse=True
        )

        for chat_id, chat_data in sorted_chats[:15]:
            is_active = chat_id == st.session_state.get('current_chat_id')
            col1, col2 = st.columns([6, 1])
            with col1:
                # Use a filled circle for active, empty for inactive (Gemini-like)
                icon = "●" if is_active else "○"
                title = chat_data['title']
                # Truncate title if too long
                display_title = (title[:25] + '..') if len(title) > 25 else title
                
                if st.button(f"{icon}  {display_title}", key=f"load_{chat_id}", use_container_width=True):
                    save_current_chat()
                    load_chat(chat_id)
                    st.rerun()
            with col2:
                if st.button("⋮", key=f"del_{chat_id}", help="Delete chat"):
                    delete_chat(chat_id)
                    st.rerun()
                    
        st.divider()
        if st.button("🗑 Clear All History", key="clear_all", use_container_width=True):
            save_all_chats({})
            create_new_chat()
            st.rerun()
    else:
        st.caption("No conversations yet")

# ══════════════════════════════════════════════════════════
# MAIN CONTENT
# ══════════════════════════════════════════════════════════

# ── Hero Header ──
num_videos = len(df['video_title'].unique())
num_chunks = len(df)
st.markdown(f"""
<div class="hero-bar">
    <div class="hero-title">NeuralDesk</div>
    <div class="hero-desc">AI-powered course companion · Ask anything, get answers with video timestamps</div>
    <div class="hero-stats">
        <div class="hero-stat">📼 <span class="hero-stat-value">{num_videos}</span> videos indexed</div>
        <div class="hero-stat">🧩 <span class="hero-stat-value">{num_chunks}</span> knowledge chunks</div>
        <div class="hero-stat">🧠 <span class="hero-stat-value">{"●" if model_selector.gemini_available else "○"}</span> Gemini</div>
    </div>
    <div class="hero-badge">built by omkar ⚡</div>
</div>
""", unsafe_allow_html=True)

# ── Floating New Chat button (always visible) ──
components.html("""
<button class="new-chat-float" onclick="window.parent.document.querySelector('[data-testid=stSidebar] button').click()" 
    style="position:fixed;bottom:90px;right:30px;z-index:99999;
    background:linear-gradient(135deg,#00d4ff,#00f5a0);color:#000;border:none;border-radius:50px;
    padding:12px 22px;font-size:14px;font-weight:700;font-family:Inter,sans-serif;cursor:pointer;
    box-shadow:0 4px 25px rgba(0,212,255,0.3);transition:all 0.3s;letter-spacing:0.3px;">
    ＋ New Chat
</button>
<script>
document.querySelector('button').addEventListener('click', function() {
    // Trigger Streamlit rerun by dispatching to the sidebar new chat button
    const buttons = window.parent.document.querySelectorAll('button');
    for (const btn of buttons) {
        if (btn.innerText.includes('New Conversation')) {
            btn.click();
            break;
        }
    }
});
</script>
""", height=0)

# ── Main two-column layout ──
col_chat, col_sources = st.columns([1.8, 1.2])

with col_chat:
    st.markdown('<div class="col-header">💬 Conversation</div>', unsafe_allow_html=True)

    # Welcome screen if no messages
    if not st.session_state.messages:
        st.markdown("""
        <div class="welcome-container">
            <div class="welcome-icon">⚡</div>
            <div class="welcome-heading">What would you like to learn?</div>
            <div class="welcome-sub">Ask any question about the course. I'll find the exact video moments and explain the concepts.</div>
        </div>
        """, unsafe_allow_html=True)

        # Starter questions
        starters = [
            ("🎯", "What topics are covered in this course?"),
            ("🧠", "Explain how LLMs work in simple terms"),
            ("🔧", "What practical projects are taught?"),
        ]
        for emoji, question in starters:
            if st.button(f"{emoji}  {question}", key=f"starter_{question[:20]}", use_container_width=True):
                st.session_state.pending_question = question
                st.rerun()

    # Display chat messages
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                model_name = msg.get("model", "")
                badge_class = get_model_badge_class(model_name)
                st.markdown(f'<div class="model-badge {badge_class}">⚡ {model_name}</div>', unsafe_allow_html=True)

                encoded_text = base64.b64encode(msg["content"].encode('utf-8')).decode('utf-8')
                components.html(f"""
                <button class="copy-btn"
                    onclick="navigator.clipboard.writeText(atob('{encoded_text}')).then(() => {{
                        this.innerHTML='✓ Copied'; 
                        setTimeout(() => this.innerHTML='📋 Copy', 1500);
                    }})"
                    style="background:rgba(0,212,255,0.06);border:1px solid rgba(0,212,255,0.12);color:#00d4ff;
                    padding:6px 14px;border-radius:8px;cursor:pointer;font-size:12px;font-weight:600;
                    font-family:Inter,sans-serif;transition:all 0.25s;letter-spacing:0.3px;">
                    📋 Copy
                </button>
                """, height=45)

                if "related_questions" in msg and msg["related_questions"]:
                    for rq_idx, rq in enumerate(msg["related_questions"]):
                        if st.button(f"💡 {rq}", key=f"rq_hist_{idx}_{rq_idx}"):
                            st.session_state.pending_question = rq
                            st.rerun()

    # Chat input
    user_input = st.chat_input("Ask anything about the course...")
    if hasattr(st.session_state, 'pending_question'):
        user_input = st.session_state.pending_question
        del st.session_state.pending_question

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            filtered_df = df if video_filter == "All Videos" else df[df['video_title'] == video_filter]

            # Show loading animation
            loading_placeholder = st.empty()
            loading_placeholder.markdown("""
            <div class="loading-box">
                <div class="typing-dots"><span></span><span></span><span></span></div>
                <span class="loading-text">Searching knowledge base...</span>
            </div>
            """, unsafe_allow_html=True)

            chunks, confidence = get_top_chunks(user_input, filtered_df, top_k)

            if chunks.empty:
                loading_placeholder.empty()
                answer = "No relevant information found in the course materials."
                model_used = "N/A"
                related_questions = []
                sources_list = []
                st.markdown(answer)
            else:
                # Update loading text
                loading_placeholder.markdown(f"""
                <div class="loading-box">
                    <div class="typing-dots"><span></span><span></span><span></span></div>
                    <span class="loading-text">Generating answer with {model_choice}...</span>
                </div>
                """, unsafe_allow_html=True)

                prompt = build_prompt(user_input, chunks)
                model_map = {
                    "Gemini 2.5 Flash": "gemini",
                    "Llama 3.2": "llama3.2:latest",
                    "Llama 3": "llama3:latest"
                }

                try:
                    loading_placeholder.empty()
                    if model_choice == "Auto Select":
                        if model_selector.gemini_available:
                            response, model_used = model_selector.inference(prompt)
                            answer = response.get("response", "").strip() or "No response generated."
                            st.markdown(answer)
                        else:
                            answer = st.write_stream(stream_ollama_response(prompt, "llama3.2:latest"))
                            model_used = "Llama 3.2"
                    elif model_choice == "Gemini 2.5 Flash":
                        response, model_used = model_selector.inference(prompt, "gemini")
                        answer = response.get("response", "").strip() or "No response generated."
                        st.markdown(answer)
                    else:
                        selected_model = model_map.get(model_choice, "llama3.2:latest")
                        model_display = {"llama3.2:latest": "Llama 3.2", "llama3:latest": "Llama 3"}.get(selected_model, selected_model)
                        answer = st.write_stream(stream_ollama_response(prompt, selected_model))
                        model_used = model_display
                except Exception as e:
                    answer = f"Error generating response: {str(e)}"
                    model_used = "Error"
                    st.markdown(answer)

                sources_list = chunks.to_dict("records")
                st.session_state.last_sources = sources_list
                st.session_state.last_confidence = confidence
                related_questions = generate_related_questions(chunks)

            # Model badge
            badge_class = get_model_badge_class(model_used)
            st.markdown(f'<div class="model-badge {badge_class}">⚡ {model_used}</div>', unsafe_allow_html=True)

            # Copy button
            encoded_answer = base64.b64encode(answer.encode('utf-8')).decode('utf-8')
            components.html(f"""
            <button onclick="navigator.clipboard.writeText(atob('{encoded_answer}')).then(() => {{
                        this.innerHTML='✓ Copied'; 
                        setTimeout(() => this.innerHTML='📋 Copy', 1500);
                    }})"
                style="background:rgba(0,212,255,0.06);border:1px solid rgba(0,212,255,0.12);color:#00d4ff;
                padding:6px 14px;border-radius:8px;cursor:pointer;font-size:12px;font-weight:600;
                font-family:Inter,sans-serif;transition:all 0.25s;letter-spacing:0.3px;">
                📋 Copy
            </button>
            """, height=45)

            # Related questions
            if related_questions:
                for rq_idx, rq in enumerate(related_questions):
                    if st.button(f"💡 {rq}", key=f"rq_new_{len(st.session_state.messages)}_{rq_idx}"):
                        st.session_state.pending_question = rq
                        st.rerun()

            # Save message
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "model": model_used,
                "sources": sources_list,
                "related_questions": related_questions,
                "timestamp": datetime.now().timestamp()
            })
            save_current_chat()

# ── Sources Panel ──
with col_sources:
    st.markdown('<div class="col-header">📡 Sources & Context</div>', unsafe_allow_html=True)

    if st.session_state.last_sources:
        # Confidence bar
        conf = st.session_state.get('last_confidence', 0)
        if conf > 70:
            conf_color = "var(--neon-green)"
        elif conf > 45:
            conf_color = "var(--neon-orange)"
        else:
            conf_color = "var(--danger)"

        st.markdown(f"""
        <div class="confidence-bar-wrap">
            <div class="confidence-bar-label">Match Confidence</div>
            <div class="confidence-bar-track">
                <div class="confidence-bar-fill" style="width:{min(conf, 100):.0f}%;background:{conf_color};"></div>
            </div>
            <div class="confidence-bar-value" style="color:{conf_color};">{conf:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

        # Source cards
        for i, src in enumerate(st.session_state.last_sources, 1):
            sim_pct = src.get('similarity', 0) * 100
            if sim_pct > 70:
                score_class = "score-high"
            elif sim_pct > 45:
                score_class = "score-mid"
            else:
                score_class = "score-low"

            transcript = src.get('text', '').replace('<', '&lt;').replace('>', '&gt;')

            st.markdown(f"""
            <div class="source-card">
                <div class="source-header">
                    <span class="source-rank">#{i}</span>
                    <span class="source-score {score_class}">{sim_pct:.0f}%</span>
                </div>
                <div class="source-video-name">Video {src.get('video_number', '?')}: {src.get('video_title', 'Unknown')}</div>
                <div class="source-timestamp">⏱ {src.get('start', 0):.1f}s → {src.get('end', 0):.1f}s</div>
                <div class="source-transcript-text">{transcript}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="welcome-container" style="padding: 2rem 1rem;">
            <div style="font-size:2rem; margin-bottom:0.6rem; opacity:0.3;">📡</div>
            <div style="font-size:0.85rem; color:var(--text-dim);">Ask a question to see relevant video sources</div>
        </div>
        """, unsafe_allow_html=True)