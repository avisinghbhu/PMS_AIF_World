import streamlit as st
import pdfplumber
import pandas as pd
import matplotlib.pyplot as plt
from processor import FactsheetProcessor
from ai_processor import GeminiExtractor
import base64

# --- Page Config ---
st.set_page_config(
    page_title="PMS AIF World | Partner Portal",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Load CSS ---
def load_css(file_name):
    with open(file_name) as f:
        return f.read()

css = load_css("styles.css")

# --- Custom CSS Injection ---
st.markdown(f"""
    <style>
        {css}
        
        /* Streamlit Overrides */
        .stApp {{
            background-color: var(--bg-deep);
            font-family: var(--font-main);
        }}
        
        /* Remove default top padding */
        .block-container {{
            padding-top: 1rem !important;
            padding-bottom: 1rem !important;
        }}
        
        #MainMenu {{visibility: hidden;}}
        header {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        
        [data-testid="stSidebar"] {{
            background-color: var(--bg-card);
            border-right: 1px solid var(--border-subtle);
        }}
        
        .stTextInput input, .stSelectbox div[data-baseweb="select"] > div, .stTextArea textarea {{
            background-color: rgba(0, 0, 0, 0.2) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 8px !important;
        }}
        
        .stTextInput input:focus, .stTextArea textarea:focus {{
            border-color: var(--accent-gold) !important;
            box-shadow: none !important;
        }}
        
        [data-testid="stFileUploader"] {{
            border: 2px dashed var(--border-subtle);
            border-radius: 10px;
            padding: 2rem;
            background: rgba(255, 255, 255, 0.02);
            transition: 0.3s;
        }}
        
        [data-testid="stFileUploader"]:hover {{
            border-color: var(--accent-gold);
            background: rgba(197, 160, 101, 0.05);
        }}
        
        .stButton button {{
            width: 100%;
            background: linear-gradient(135deg, var(--accent-gold), #9e7f4e) !important;
            color: #1a120b !important;
            border: none !important;
            font-weight: 700 !important;
            padding: 0.8rem !important;
            transition: transform 0.2s !important;
        }}
        
        .stButton button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(197, 160, 101, 0.3);
        }}
        
        h1, h2, h3, h4, h5, h6, p, span, div {{
            color: var(--text-primary);
        }}
        
        .gold-text {{
            color: transparent;
            background: linear-gradient(to right, var(--accent-gold-bright), var(--accent-gold));
            -webkit-background-clip: text;
            background-clip: text;
        }}
        
        [data-testid="stDataFrame"] {{
            background-color: rgba(0,0,0,0.2);
            border-radius: 10px;
            padding: 10px;
        }}
    </style>
""", unsafe_allow_html=True)

# --- Helper Functions ---
def clean_percentage(val):
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, str):
        return float(val.replace('%', '').replace(',', '').strip())
    return 0.0

def render_metric_card(label, value):
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """

def create_donut_chart(data_dict, title):
    if not data_dict:
        return None
    
    # Clean data
    labels = list(data_dict.keys())
    sizes = [clean_percentage(v) for v in data_dict.values()]
    
    # Theme colors
    colors = ['#C5A065', '#E5C585', '#A69B8F', '#8a6e43', '#5c4d3c']
    
    fig, ax = plt.subplots(figsize=(4, 4))
    fig.patch.set_facecolor('#19120F') # bg-deep
    ax.set_facecolor('#19120F')
    
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors[:len(labels)])
    
    # Style text
    for text in texts:
        text.set_color('#F0E6D2')
    for autotext in autotexts:
        autotext.set_color('#19120F')
        
    ax.axis('equal')  
    plt.title(title, color='#F0E6D2')
    return fig

def create_bar_chart(data_list, title):
    if not data_list:
        return None
    df = pd.DataFrame(data_list)
    if df.empty: return None
    
    cat_col = df.columns[0]
    val_col = df.columns[1]
    
    # Clean data
    df['clean_val'] = df[val_col].apply(clean_percentage)
    df = df.sort_values('clean_val', ascending=True) # Sort ascending for barh (bottom to top)
    
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor('#19120F')
    ax.set_facecolor('#19120F')
    
    y_pos = range(len(df))
    ax.barh(y_pos, df['clean_val'], color='#C5A065')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df[cat_col], color='#F0E6D2')
    ax.tick_params(axis='x', colors='#F0E6D2')
    
    # Remove spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#A69B8F')
    ax.spines['left'].set_color('#A69B8F')
    
    plt.title(title, color='#F0E6D2')
    plt.tight_layout()
    return fig

# --- Navbar ---
st.markdown("""
    <nav class="navbar">
        <div class="logo">PMS AIF <span class="thin">WORLD</span></div>
        <div class="user-profile">
            <span class="user-name">AMC Partner Portal</span>
            <div class="avatar-circle"></div>
        </div>
    </nav>
""", unsafe_allow_html=True)

# --- State Management ---
if 'results' not in st.session_state:
    st.session_state.results = None

# --- Main Layout ---
col_left, col_right = st.columns([1.2, 0.8], gap="large")

# --- Left Column: Hero OR Dashboard ---
with col_left:
    if st.session_state.results is None:
        # HERO STATE
        st.markdown("""
            <div class="hero-text animate-enter" style="margin-top: 10vh; margin-left: 5%;">
                <h4>Monthly Data Submission</h4>
                <h1>Elevating <br> <span class="gold-text">Investments.</span></h1>
                <p>Welcome to the <b>PMS AIF World</b> partner gateway. Please submit your monthly factsheets to update your fund performance and attribution data.</p>
            </div>
        """, unsafe_allow_html=True)

    else:
        # DASHBOARD STATE
        results = st.session_state.results
        
        # Use a container for the dashboard style
        with st.container():
            st.markdown(f'<h2 style="margin-top:0;">{results.get("strategy_name", "Strategy Dashboard")}</h2>', unsafe_allow_html=True)
            if results.get("reporting_date"):
                 st.caption(f"Reporting Date: {results['reporting_date']}")
            
            # General Info Table
            st.markdown('<div class="section-title">General Information</div>', unsafe_allow_html=True)
            gen_info = {
                "Strategy Name": results.get("strategy_name", "N/A"),
                "Benchmark": results.get("benchmark_name", "N/A"),
                "Fund Manager": results.get("fund_manager", "N/A"),
                "AUM": results.get("aum", "N/A"),
                "Classification": results.get("classification", "N/A")
            }
            st.dataframe(pd.DataFrame([gen_info]), hide_index=True, use_container_width=True)
            
            # Tabs for detailed view
            tab1, tab2, tab3 = st.tabs(["Performance", "Portfolio", "Raw Data"])
            
            with tab1:
                st.markdown('<div class="section-title">Return Analysis</div>', unsafe_allow_html=True)
                if "strategy_returns" in results:
                    data = []
                    if results.get('strategy_returns'):
                        row = {'Entity': 'Strategy'}
                        row.update(results['strategy_returns'])
                        data.append(row)
                    if results.get('benchmark_returns'):
                        row = {'Entity': 'Benchmark'}
                        row.update(results['benchmark_returns'])
                        data.append(row)
                    
                    if data:
                        df = pd.DataFrame(data).set_index('Entity')
                        # Custom sort for columns
                        cols = sorted(df.columns, key=lambda x: {'1M':1, '3M':2, '6M':3, '1Y':4, '2Y':5, '3Y':6, '5Y':7, '10Y':8, 'SI':9, 'Inception':9}.get(x, 99))
                        st.dataframe(df[cols], use_container_width=True)
                
                if results.get("sub_year_methodology"):
                     st.caption(f"Methodology: {results['sub_year_methodology']}")

            with tab2:
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown('<div class="section-title">Sector Allocation</div>', unsafe_allow_html=True)
                    sectors = results.get("sector_allocation", [])
                    if sectors:
                        # Table First
                        df_sectors = pd.DataFrame(sectors)
                        st.dataframe(df_sectors, hide_index=True, use_container_width=True)
                        
                        # Chart Second
                        chart = create_bar_chart(sectors, "")
                        if chart:
                            st.pyplot(chart)
                            plt.close(chart)
                    else:
                        st.write("No sector data found.")
                
                with c2:
                    st.markdown('<div class="section-title">Market Cap</div>', unsafe_allow_html=True)
                    mcap = results.get("market_cap_allocation", {})
                    if mcap:
                        # Table First
                        df_mcap = pd.DataFrame(list(mcap.items()), columns=["Cap", "%"])
                        st.dataframe(df_mcap, hide_index=True, use_container_width=True)
                        
                        # Chart Second
                        chart = create_donut_chart(mcap, "")
                        if chart:
                            st.pyplot(chart)
                            plt.close(chart)
                    else:
                        st.write("No market cap data found.")
                
                st.markdown('<div class="section-title">Top Holdings</div>', unsafe_allow_html=True)
                holdings = results.get("top_holdings", [])
                if holdings:
                    st.dataframe(pd.DataFrame(holdings), use_container_width=True, hide_index=True)

            with tab3:
                st.json(results)
                
                # Download Button
                json_str = str(results)
                b64 = base64.b64encode(json_str.encode()).decode()
                href = f'<a href="data:file/txt;base64,{b64}" download="factsheet_data.json" class="submit-btn" style="text-decoration:none; color:black;">Download JSON Report</a>'
                st.markdown(href, unsafe_allow_html=True)

# --- Right Column: Upload Module ---
with col_right:
    # Use standard container to avoid "empty box" issues
    with st.container():
        st.markdown("""
            <div class="panel-header">
                <h3><i class="fa-solid fa-cloud-arrow-up"></i> Upload Factsheet</h3>
                <span class="status-dot"></span>
            </div>
        """, unsafe_allow_html=True)
        
        # API Key Input (Mandatory)
        api_key = st.text_input("Google AI Studio API Key", type="password", help="Required for AI Extraction")
        
        if not api_key:
            st.warning("⚠️ Please enter your API Key to proceed.")
        
        # Form
        input_method = st.radio("Input Source", ["Upload PDF", "Paste Text"], horizontal=True, label_visibility="collapsed")
        
        factsheet_text = ""
        process_clicked = False
        
        if input_method == "Upload PDF":
            uploaded_file = st.file_uploader("Upload Factsheet PDF", type=["pdf"], label_visibility="collapsed")
            if uploaded_file:
                # Only show submit if API key is present
                if api_key:
                    process_clicked = st.button("Submit Data")
                else:
                    st.button("Submit Data", disabled=True, help="Enter API Key first")
                    
                if process_clicked:
                     with st.spinner("Processing PDF..."):
                        try:
                            with pdfplumber.open(uploaded_file) as pdf:
                                text_pages = []
                                for page in pdf.pages:
                                    text_pages.append(page.extract_text() or "")
                                factsheet_text = "\\n".join(text_pages)
                        except Exception as e:
                            st.error(f"Error processing PDF: {e}")
        else:
            factsheet_text = st.text_area("Paste Text", height=150, placeholder="Paste factsheet content here...")
            if factsheet_text:
                if api_key:
                    process_clicked = st.button("Submit Data")
                else:
                    st.button("Submit Data", disabled=True, help="Enter API Key first")

# --- Processing Logic ---
if process_clicked and factsheet_text and api_key:
    # Initialize Processors
    ai_extractor = GeminiExtractor(api_key)
        
    with st.spinner("Analyzing Data with Gemini 1.5 Flash..."):
        results = ai_extractor.analyze_factsheet(factsheet_text)
        results['mode'] = 'AI (Gemini 1.5 Flash)'
            
    # Update Session State to trigger re-render of Left Column
    st.session_state.results = results
    
    if "error" in results:
        st.error(f"Extraction Failed: {results['error']}")
    else:
        st.rerun()

# --- Ambient Glow ---
st.markdown('<div class="ambient-glow"></div>', unsafe_allow_html=True)
