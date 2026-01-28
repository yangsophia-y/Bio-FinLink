import streamlit as st
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from biofinlink import BioFinDatabase

# --- 页面配置 ---
st.set_page_config(page_title="Bio-FinLink Pro", layout="wide", page_icon="🧬")

# --- 预设映射表 ---
COMPANY_MAPPING = {
    "Akeso (康方生物)": {"ticker": "9926.HK", "name": "Akeso"},
    "Innovent (信达生物)": {"ticker": "1801.HK", "name": "Innovent"},
    "Beigene (百济神州-港)": {"ticker": "6160.HK", "name": "BeiGene"},
    "Junshi (君实生物-科)": {"ticker": "688180.SS", "name": "Shanghai Junshi Biosciences"},
    "Zai Lab (再鼎医药)": {"ticker": "9688.HK", "name": "Zai Lab"},
    "Hengrui (恒瑞医药)": {"ticker": "600276.SS", "name": "Jiangsu HengRui Medicine"}
}

BENCHMARK_MAPPING = {"HK": "^HSI", "SS": "000001.SS", "US": "^GSPC"}

@st.cache_resource
def get_db():
    return BioFinDatabase("bio_fin_data.db")
db = get_db()

# --- 侧边栏 ---
st.sidebar.title("🧬 Bio-FinLink")
st.sidebar.header("Target Selector")

input_mode = st.sidebar.radio("Input Mode", ["Select from List", "Custom Input"])

if input_mode == "Select from List":
    selected_option = st.sidebar.selectbox("Choose Company", options=list(COMPANY_MAPPING.keys()))
    ticker = st.sidebar.text_input("Ticker", value=COMPANY_MAPPING[selected_option]["ticker"])
    company_name = st.sidebar.text_input("Company Name", value=COMPANY_MAPPING[selected_option]["name"])
else:
    st.sidebar.info("Enter any valid Ticker (e.g. AZN)")
    ticker = st.sidebar.text_input("Ticker", value="9926.HK")
    company_name = st.sidebar.text_input("Company Name", value="Akeso")

market_ticker = "^HSI"
if ".SS" in ticker or ".SZ" in ticker: market_ticker = "000001.SS"
elif ".HK" not in ticker and len(ticker) < 6: market_ticker = "^GSPC"

st.sidebar.caption(f"Benchmark: {market_ticker}")

# --- 主界面 Tabs ---
tab1, tab2, tab3 = st.tabs(["📊 Single Event Analysis", "📈 Global Factor Mining", "🗄️ Database"])

# ==============================================================================
# TAB 1: 整合分析 (临床 + CAR)
# ==============================================================================
with tab1:
    st.header(f"Deep Dive: {company_name} ({ticker})")
    
    # --- 模块 A: 临床情报 ---
    st.subheader("1. Clinical Intelligence")
    col1, col2 = st.columns([3, 1])
    
    # 读取数据
    query = f"SELECT nct_id, event_date as 'Est_Completion', phase, status, description FROM clinical_events WHERE ticker='{ticker}' ORDER BY event_date DESC"
    try:
        df_trials = pd.read_sql_query(query, db.conn)
    except:
        df_trials = pd.DataFrame()

    with col1:
        if st.button("🔄 Update Clinical Records"):
            with st.spinner(f"Scanning for {company_name}..."):
                db.fetch_clinical_api_data(ticker, company_name)
                st.rerun()
        
        if not df_trials.empty:
            st.dataframe(df_trials, height=250, use_container_width=True)
        else:
            st.info("No clinical data found. Click Update button.")

    with col2:
        st.markdown("#### Gap Solver")
        if not df_trials.empty:
            df_trials['display'] = df_trials['nct_id'] + " (" + df_trials['phase'] + ")"
            selected_trial_str = st.selectbox("Select Trial:", options=df_trials['display'].tolist())
            selected_row = df_trials[df_trials['display'] == selected_trial_str].iloc[0]
            
            search_keywords = f"{company_name} {selected_row['nct_id']} results press release"
            search_url = f"https://www.google.com/search?q={search_keywords.replace(' ', '+')}"
            st.link_button(f"🔎 Search News", search_url)
        else:
            st.warning("No trials available.")

    st.markdown("---")

    # --- 模块 B: 量化事件研究 ---
    st.subheader("2. Market Impact (Price & Volume)")
    
    col_d, col_btn = st.columns([1, 4])
    with col_d:
        event_date = st.date_input("Event Date", value=pd.to_datetime("2024-05-31"))
    with col_btn:
        st.write("")
        st.write("")
        run_btn = st.button("🚀 Run CAR Analysis", type="primary")

    if run_btn:
        with st.spinner("Analyzing Market Data..."):
            db.fetch_and_store_stock_data([ticker, market_ticker])
            alpha, beta, results = db.calculate_event_car(ticker, event_date.strftime('%Y-%m-%d'))
            
            if results is not None:
                # 成交量倍数计算
                vol_ratio = 0
                if 'volume_stock' in results.columns:
                    vol_avg = results['volume_stock'].iloc[:30].mean()
                    try:
                        idx = results.index.get_loc(pd.to_datetime(event_date))
                        vol_now = results['volume_stock'].iloc[idx]
                        if isinstance(vol_now, pd.Series): vol_now = vol_now.iloc[0] # Handle duplicates
                        vol_ratio = vol_now / vol_avg if vol_avg > 0 else 0
                    except:
                        vol_ratio = 0

                # 指标展示
                c1, c2, c3, c4 = st.columns(4)
                final_car = results['CAR'].iloc[-1] * 100
                c1.metric("CAR", f"{final_car:.2f}%", delta=f"{final_car:.2f}%")
                c2.metric("Vol. Ratio", f"{vol_ratio:.1f}x", delta="High Interest" if vol_ratio>2 else "Normal")
                c3.metric("Alpha", f"{alpha:.4f}")
                c4.metric("Beta", f"{beta:.2f}")
                
                # 双轴绘图
                fig, ax1 = plt.subplots(figsize=(12, 6))
                
                if 'volume_stock' in results.columns:
                    ax2 = ax1.twinx()
                    ax2.bar(results.index, results['volume_stock'], color='#95a5a6', alpha=0.2, label='Volume')
                    ax2.set_ylabel("Volume", color='gray')
                    ax2.grid(False)
                
                ax1.plot(results.index, results['CAR']*100, color='#2980b9', linewidth=2.5, marker='o', label='CAR %')
                ax1.axvline(pd.to_datetime(event_date), color='#c0392b', linestyle='--', label='Event')
                ax1.axhline(0, color='black', linewidth=0.8)
                ax1.set_ylabel("CAR (%)", color='#2980b9')
                ax1.set_title(f"Market Reaction: {ticker}", fontsize=14)
                
                # 图例合并
                lines, labels = ax1.get_legend_handles_labels()
                if 'volume_stock' in results.columns:
                    lines2, labels2 = ax2.get_legend_handles_labels()
                    ax1.legend(lines + lines2, labels + labels2, loc='upper left')
                else:
                    ax1.legend(loc='upper left')
                
                st.pyplot(fig)
            else:
                st.error("Data analysis failed. Check data availability.")

# ==============================================================================
# TAB 2: 全局因子挖掘 (散点图)
# ==============================================================================
with tab2:
    st.header("Global Factor Analysis: Size vs. Stage")
    st.markdown("Analyze the relationship between **Trial Scale** (Enrollment) and **Clinical Phase** across all companies in your database.")
    
    # 获取全部数据
    try:
        all_trials = pd.read_sql_query("SELECT ticker, phase, enrollment FROM clinical_events WHERE enrollment > 0", db.conn)
    except:
        all_trials = pd.DataFrame()
        
    if not all_trials.empty:
        col_chart, col_stats = st.columns([3, 1])
        
        with col_chart:
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            
            # 数据清洗
            phase_map = {'PHASE1': 1, 'PHASE2': 2, 'PHASE3': 3, 'PHASE4': 4, 'UNKNOWN': 0}
            all_trials['phase_clean'] = all_trials['phase'].apply(lambda x: str(x).upper().split('/')[0])
            all_trials['phase_num'] = all_trials['phase_clean'].map(phase_map).fillna(0)
            
            # 散点图
            scatter = ax2.scatter(
                all_trials['enrollment'], 
                all_trials['phase_num'], # Y轴直接用 Phase Number 展示阶段
                c=all_trials['phase_num'], 
                cmap='viridis', 
                s=100, 
                alpha=0.6,
                edgecolors='w'
            )
            
            # 美化 Y 轴刻度
            ax2.set_yticks([1, 2, 3, 4])
            ax2.set_yticklabels(['Phase 1', 'Phase 2', 'Phase 3', 'Phase 4'])
            ax2.set_xlabel("Enrollment Count (Log Scale recommended for view)")
            ax2.set_ylabel("Clinical Phase")
            ax2.set_title("Pipeline Landscape: Do Later Phases Have Larger Trials?")
            ax2.grid(True, linestyle=':', alpha=0.5)
            
            st.pyplot(fig2)
            
        with col_stats:
            st.write("### Database Stats")
            st.metric("Total Trials", len(all_trials))
            st.metric("Companies Tracked", all_trials['ticker'].nunique())
            
            # 阶段分布
            phase_counts = all_trials['phase_clean'].value_counts()
            st.bar_chart(phase_counts)
    else:
        st.warning("No data found. Please go to Tab 1 and fetch data for some companies first.")

# ==============================================================================
# TAB 3: 数据库查看
# ==============================================================================
with tab3:
    st.write("Raw Clinical Data")
    st.dataframe(pd.read_sql_query("SELECT * FROM clinical_events", db.conn), use_container_width=True)