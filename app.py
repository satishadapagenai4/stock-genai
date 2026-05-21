# app.py

import ssl
ssl._create_default_https_context = (
    ssl._create_unverified_context
)

import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import ollama
import logging

# ---------------------------------------------------
# LOGGING
# ---------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="GenAI Stock Analyzer",
    layout="wide"
)

# ---------------------------------------------------
# LIGHT UI
# ---------------------------------------------------

st.markdown(
    """
    <style>

    .stApp {
        background-color: #f8fafc;
    }

    h1, h2, h3 {
        color: #0f172a !important;
    }

    .main-card {
        background: white;
        padding: 25px;
        border-radius: 20px;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
        margin-bottom: 20px;
    }

    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 16px;
        text-align: center;
        border: 1px solid #e2e8f0;
        box-shadow: 0px 2px 10px rgba(0,0,0,0.05);
    }

    .stButton>button {
        width: 100%;
        background: linear-gradient(
            90deg,
            #2563eb,
            #3b82f6
        );
        color: white;
        border-radius: 12px;
        height: 3em;
        font-size: 18px;
        font-weight: bold;
        border: none;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.markdown(
    """
    <div class="main-card">
        <h1>📈 GenAI Stock Market Analyzer</h1>
        <p>
            AI-powered stock analysis using
            Ollama + Yahoo Finance
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------
# INPUTS
# ---------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    symbol = st.text_input(
        "Enter Stock Symbol",
        value="TCS"
    )

with col2:

    timeframe = st.selectbox(
        "Select Timeframe",
        [
            "1d",
            "5d",
            "1mo",
            "3mo",
            "6mo",
            "1y"
        ],
        index=0
    )

# ---------------------------------------------------
# AUTO APPEND .NS
# ---------------------------------------------------

symbol = symbol.strip().upper()

if not symbol.endswith(".NS"):

    symbol = symbol + ".NS"

st.write(f"Using Symbol: {symbol}")

# ---------------------------------------------------
# INTERVAL LOGIC
# ---------------------------------------------------

if timeframe == "1d":

    interval = "1m"

else:

    interval = "1d"

# ---------------------------------------------------
# ANALYZE BUTTON
# ---------------------------------------------------

if st.button("Analyze Stock"):

    try:

        logger.info(
            f"Fetching stock data for: {symbol}"
        )

        logger.info(
            f"Timeframe: {timeframe}"
        )

        logger.info(
            f"Interval: {interval}"
        )

        # ---------------------------------------------------
        # FETCH STOCK DATA
        # ---------------------------------------------------

        df = yf.download(
            symbol,
            period=timeframe,
            interval=interval,
            auto_adjust=True,
            progress=False
        )

        logger.info(df.head())

        if df.empty:

            st.error(
                "No stock data found"
            )

            st.stop()

        # ---------------------------------------------------
        # RESET INDEX
        # ---------------------------------------------------

        df = df.reset_index()

        # ---------------------------------------------------
        # FIX MULTIINDEX
        # ---------------------------------------------------

        if isinstance(df.columns, pd.MultiIndex):

            df.columns = [
                col[0]
                for col in df.columns
            ]

        # ---------------------------------------------------
        # FIX NUMERIC TYPES
        # ---------------------------------------------------

        numeric_cols = [
            "Open",
            "High",
            "Low",
            "Close"
        ]

        for col in numeric_cols:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        df = df.dropna()

        # ---------------------------------------------------
        # STOCK INFO
        # ---------------------------------------------------

        stock = yf.Ticker(symbol)

        info = stock.info

        company_name = info.get(
            "longName",
            symbol
        )

        # ---------------------------------------------------
        # METRICS
        # ---------------------------------------------------

        latest_close = float(
            df["Close"].iloc[-1]
        )

        first_close = float(
            df["Close"].iloc[0]
        )

        total_change = (
            latest_close - first_close
        )

        percent_change = (
            (total_change / first_close)
            * 100
        )

        # ---------------------------------------------------
        # COMPANY CARD
        # ---------------------------------------------------

        st.markdown(
            f"""
            <div class="main-card">
                <h2>🏢 {company_name}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

        # ---------------------------------------------------
        # METRIC CARDS
        # ---------------------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown(
                f"""
                <div class="metric-card">
                    <h3>💰 Current Price</h3>
                    <h2>₹{latest_close:.2f}</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                f"""
                <div class="metric-card">
                    <h3>📊 Total Change</h3>
                    <h2>{total_change:.2f}</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:

            st.markdown(
                f"""
                <div class="metric-card">
                    <h3>📈 Percent Change</h3>
                    <h2>{percent_change:.2f}%</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.write("")

        # ---------------------------------------------------
        # HISTORICAL DATA
        # ---------------------------------------------------

        st.subheader("📊 Historical Data")

        st.dataframe(
            df.tail(10),
            use_container_width=True
        )

        # ---------------------------------------------------
        # CANDLESTICK CHART
        # ---------------------------------------------------

        st.subheader("📈 Candlestick Chart")

        x_col = (
            "Datetime"
            if "Datetime" in df.columns
            else "Date"
        )

        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=df[x_col],
                    open=df["Open"],
                    high=df["High"],
                    low=df["Low"],
                    close=df["Close"]
                )
            ]
        )

        fig.update_layout(
            height=600
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ---------------------------------------------------
        # MOVING AVERAGE
        # ---------------------------------------------------

        st.subheader("📉 Moving Average")

        df["MA20"] = (
            df["Close"]
            .rolling(window=20)
            .mean()
        )

        ma_fig = go.Figure()

        ma_fig.add_trace(
            go.Scatter(
                x=df[x_col],
                y=df["Close"],
                mode='lines',
                name='Close Price'
            )
        )

        ma_fig.add_trace(
            go.Scatter(
                x=df[x_col],
                y=df["MA20"],
                mode='lines',
                name='20-Day MA'
            )
        )

        ma_fig.update_layout(
            height=500
        )

        st.plotly_chart(
            ma_fig,
            use_container_width=True
        )

        # ---------------------------------------------------
        # AI ANALYSIS
        # ---------------------------------------------------

        st.markdown(
            """
            <div class="main-card">
                <h2>🤖 AI Stock Analysis</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

        prompt = f"""
        Analyze this stock.

        Company: {company_name}

        Symbol: {symbol}

        Current Price: {latest_close}

        Total Change: {total_change}

        Percent Change: {percent_change:.2f}%

        Timeframe: {timeframe}

        Give:
        1. Trend
        2. Risk level
        3. Short-term outlook
        4. Simple recommendation
        """

        logger.info(
            "Generating AI analysis"
        )

        response = ollama.chat(
            model='llama3',
            messages=[
                {
                    'role': 'user',
                    'content': prompt
                }
            ]
        )

        ai_output = (
            response['message']['content']
        )

        st.write(ai_output)

        logger.info(
            "AI analysis completed"
        )

    except Exception as e:

        logger.exception(e)

        st.error(f"Error: {e}")