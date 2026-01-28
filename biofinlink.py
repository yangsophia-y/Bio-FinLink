import sqlite3
import yfinance as yf
import pandas as pd
import numpy as np
import datetime
import requests
import os
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
import time 
import random

# --- 数据库配置 ---
DB_NAME = "bio_fin_data.db"

# 18A 公司代码映射表
TICKER_MAP = {
    "Akeso": "9926.HK",
    "Innovent": "1801.HK",
    "Beigene": "6160.HK",
    "Junshi": "688180.SS",
    "Zai Lab": "9688.HK"
}

class BioFinDatabase:
    def __init__(self, db_name=DB_NAME):
        self.conn = sqlite3.connect(db_name, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self._create_tables()

    def _create_tables(self):
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS market_data (
            ticker TEXT, date DATE, open REAL, high REAL, low REAL, 
            close REAL, adj_close REAL, volume INTEGER, PRIMARY KEY (ticker, date)
        )
        ''')
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS clinical_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT, nct_id TEXT UNIQUE, event_date DATE, 
            phase TEXT, status TEXT, description TEXT, enrollment INTEGER
        )
        ''')
        self.conn.commit()

    def fetch_and_store_stock_data(self, tickers, default_start="2021-01-01"):
        """智能增量更新"""
        for env_var in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"]:
            os.environ.pop(env_var, None)
            
        for ticker in tickers:
            try:
                self.cursor.execute("SELECT MAX(date) FROM market_data WHERE ticker=?", (ticker,))
                last_date_str = self.cursor.fetchone()[0]
            except:
                last_date_str = None

            if last_date_str:
                last_date = pd.to_datetime(last_date_str).date()
                if last_date >= datetime.date.today():
                    print(f">>> {ticker} is up-to-date. Skipping.")
                    continue
                start_date = (last_date + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
                print(f">>> Updating {ticker} from {start_date}...")
            else:
                start_date = default_start
                print(f">>> Fetching NEW data for {ticker} from {start_date}...")

            max_retries = 3
            for attempt in range(max_retries):
                try:
                    time.sleep(random.uniform(2, 5))
                    t_obj = yf.Ticker(ticker)
                    stock = t_obj.history(start=start_date, interval="1d")
                    
                    if not stock.empty:
                        stock.reset_index(inplace=True)
                        stock.columns = [col.lower() for col in stock.columns]
                        if 'date' not in stock.columns: stock.rename(columns={'index': 'date'}, inplace=True)
                        if 'adj close' in stock.columns: stock['adj_close'] = stock['adj close']
                        else: stock['adj_close'] = stock['close']
                        
                        records = []
                        for _, row in stock.iterrows():
                            d_str = row['date'].strftime('%Y-%m-%d') if hasattr(row['date'], 'strftime') else str(row['date'])[:10]
                            records.append((
                                ticker, d_str, float(row['open']), float(row['high']), 
                                float(row['low']), float(row['close']), 
                                float(row['adj_close']), int(row['volume'])
                            ))
                        self.cursor.executemany('INSERT OR IGNORE INTO market_data VALUES (?,?,?,?,?,?,?,?)', records)
                        self.conn.commit()
                        print(f">>> {ticker}: Added {len(records)} new records.")
                        break 
                    else:
                        print(f"!!! {ticker}: No data found since {start_date}.")
                        break
                except Exception as e:
                    print(f"!!! Error on {ticker} (Attempt {attempt+1}): {e}")
                    time.sleep(10)

    def fetch_clinical_api_data(self, ticker, company_name):
        """抓取 ClinicalTrials.gov 数据 (使用 REPLACE 更新状态)"""
        print(f"\n>>> Checking ClinicalTrials.gov for {company_name}...")
        base_url = "https://clinicaltrials.gov/api/v2/studies"
        params = {
            "query.term": company_name, 
            "pageSize": 20, 
            "fields": "NCTId,BriefTitle,Phase,OverallStatus,EnrollmentCount,PrimaryCompletionDate,StudyFirstPostDate"
        }
        try:
            response = requests.get(base_url, params=params, timeout=15)
            data = response.json()
            studies = data.get('studies', [])
            print(f"DEBUG: API returned {len(studies)} studies for query '{company_name}'")
            
            updated_count = 0
            for study in studies:
                protocol = study.get('protocolSection', {})
                id_mod = protocol.get('identificationModule', {})
                status_mod = protocol.get('statusModule', {})
                design_mod = protocol.get('designModule', {})
                
                nct_id = id_mod.get('nctId')
                title = id_mod.get('briefTitle')
                status = status_mod.get('overallStatus')
                enrollment = design_mod.get('enrollmentInfo', {}).get('count', 0)
                phase_list = design_mod.get('phases', ["Unknown"])
                phase = phase_list[0] if phase_list else "Unknown"
                
                comp_date = status_mod.get('primaryCompletionDateStruct', {}).get('date', datetime.date.today().strftime('%Y-%m-%d'))
                start_date = status_mod.get('studyFirstPostDateStruct', {}).get('date', 'N/A')
                full_desc = f"Started: {start_date} | {title}"

                self.cursor.execute('''
                    INSERT OR REPLACE INTO clinical_events (ticker, nct_id, event_date, phase, status, description, enrollment)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (ticker, nct_id, comp_date, phase, status, full_desc, enrollment))
                updated_count += 1
            self.conn.commit()
            print(f">>> Successfully processed {updated_count} records for {company_name}.")
        except Exception as e:
            print(f">>> API Error: {e}")

    def calculate_event_car(self, ticker, event_date):
        """计算 CAR (修复：增加 volume 读取)"""
        # --- 修复点：这里增加了 , volume ---
        stock_df = pd.read_sql_query(f"SELECT date, adj_close, volume FROM market_data WHERE ticker='{ticker}'", self.conn)
        mkt_df = pd.read_sql_query(f"SELECT date, adj_close FROM market_data WHERE ticker='^HSI'", self.conn)
        
        if stock_df.empty or mkt_df.empty:
            print(f">>> Error: Missing data for {ticker} or ^HSI")
            return None, None, None
            
        stock_df['date'] = pd.to_datetime(stock_df['date'])
        mkt_df['date'] = pd.to_datetime(mkt_df['date'])
        
        # 合并 (volume 列会自动保留)
        data = pd.merge(stock_df, mkt_df, on='date', suffixes=('_stock', '_mkt')).sort_values('date')
        if len(data) < 30: return None, None, None
        
        data.set_index('date', inplace=True)
        data['stock_ret'] = data['adj_close_stock'].pct_change()
        data['mkt_ret'] = data['adj_close_mkt'].pct_change()
        data.dropna(inplace=True)
        
        event_dt = pd.to_datetime(event_date)
        est_start = event_dt - pd.Timedelta(days=150)
        est_end = event_dt - pd.Timedelta(days=2)
        estimation_data = data[(data.index >= est_start) & (data.index <= est_end)]
        
        if len(estimation_data) < 20: return None, None, None
        
        X = sm.add_constant(estimation_data['mkt_ret'])
        model = sm.OLS(estimation_data['stock_ret'], X).fit()
        alpha, beta = model.params.iloc[0], model.params.iloc[1]
        
        win_start = event_dt - pd.Timedelta(days=2)
        win_end = event_dt + pd.Timedelta(days=10)
        event_window = data[(data.index >= win_start) & (data.index <= win_end)].copy()
        
        if event_window.empty: return None, None, None
        
        event_window['expected_ret'] = alpha + beta * event_window['mkt_ret']
        event_window['AR'] = event_window['stock_ret'] - event_window['expected_ret']
        event_window['CAR'] = event_window['AR'].cumsum()
        
        return alpha, beta, event_window

if __name__ == "__main__":
    db = BioFinDatabase()
    # 测试代码保持精简，主要功能在 Dashboard
    print("Database ready.")