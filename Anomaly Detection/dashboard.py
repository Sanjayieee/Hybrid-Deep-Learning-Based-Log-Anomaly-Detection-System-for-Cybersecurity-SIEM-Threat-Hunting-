"""
Streamlit Dashboard for Log Anomaly Detection
Interactive web interface for real-time anomaly visualization
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import os

from preprocessing import LogPreprocessor
from models import AnomalyDetector

# Page configuration
st.set_page_config(
    page_title="Log Anomaly Detection Dashboard",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .anomaly-alert {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #f44336;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load and cache the log data"""
    try:
        df = pd.read_csv('logs.csv')
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except FileNotFoundError:
        return None


@st.cache_resource
def train_model(X_train, contamination=0.1):
    """Train and cache the anomaly detection model"""
    detector = AnomalyDetector(contamination=contamination)
    detector.train_isolation_forest(X_train)
    return detector


def create_gauge_chart(value, title, max_value=100):
    """Create a gauge chart for metrics"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20}},
        gauge={
            'axis': {'range': [None, max_value], 'tickwidth': 1},
            'bar': {'color': "darkred" if value > max_value * 0.7 else "orange" if value > max_value * 0.4 else "green"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, max_value * 0.4], 'color': '#e8f5e9'},
                {'range': [max_value * 0.4, max_value * 0.7], 'color': '#fff3e0'},
                {'range': [max_value * 0.7, max_value], 'color': '#ffebee'}
            ],
        }
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def main():
    # Header
    st.markdown('<div class="main-header">🔒 AI-Powered Log Anomaly Detection Dashboard</div>', 
                unsafe_allow_html=True)
    st.markdown("### SIEM / Threat Hunting System")
    st.markdown("---")
    
    # Load data
    df = load_data()
    
    if df is None:
        st.error("❌ Error: logs.csv not found!")
        st.info("Please generate the dataset first by running: `python data_generator.py`")
        return
    
    # Sidebar
    st.sidebar.title("🎛️ Dashboard Controls")
    st.sidebar.markdown("---")
    
    # Model selection
    st.sidebar.subheader("Model Configuration")
    contamination = st.sidebar.slider(
        "Expected Anomaly Rate (%)",
        min_value=1,
        max_value=50,
        value=10,
        help="Expected percentage of anomalies in the data"
    ) / 100
    
    model_choice = st.sidebar.selectbox(
        "Select Detection Model",
        ["Isolation Forest", "One-Class SVM"],
        help="Choose the anomaly detection algorithm"
    )
    
    # Filters
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔍 Filters")
    
    # Date range filter
    min_date = df['timestamp'].min().date()
    max_date = df['timestamp'].max().date()
    
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # User filter
    all_users = ['All'] + sorted(df['user'].unique().tolist())
    selected_user = st.sidebar.selectbox("User", all_users)
    
    # IP filter
    all_ips = ['All'] + sorted(df['source_ip'].unique().tolist())
    selected_ip = st.sidebar.selectbox("Source IP", all_ips)
    
    # Status code filter
    all_status = ['All'] + sorted(df['status_code'].unique().astype(str).tolist())
    selected_status = st.sidebar.selectbox("Status Code", all_status)
    
    # Apply filters
    filtered_df = df.copy()
    
    if len(date_range) == 2:
        start_date, end_date = date_range
        filtered_df = filtered_df[
            (filtered_df['timestamp'].dt.date >= start_date) & 
            (filtered_df['timestamp'].dt.date <= end_date)
        ]
    
    if selected_user != 'All':
        filtered_df = filtered_df[filtered_df['user'] == selected_user]
    
    if selected_ip != 'All':
        filtered_df = filtered_df[filtered_df['source_ip'] == selected_ip]
    
    if selected_status != 'All':
        filtered_df = filtered_df[filtered_df['status_code'] == int(selected_status)]
    
    # Run analysis button
    st.sidebar.markdown("---")
    analyze_button = st.sidebar.button("🚀 Run Analysis", type="primary", use_container_width=True)
    
    # Main content
    if analyze_button or 'analyzed' not in st.session_state:
        with st.spinner("🔄 Analyzing logs... This may take a moment..."):
            # Preprocess data
            preprocessor = LogPreprocessor()
            df_processed, X, feature_names = preprocessor.preprocess(filtered_df, fit=True)
            
            # Train model
            detector = train_model(X, contamination)
            
            # Get predictions
            if model_choice == "Isolation Forest":
                results = detector.results['isolation_forest']
            else:
                detector.train_one_class_svm(X)
                results = detector.results['one_class_svm']
            
            predictions = results['train_predictions']
            scores = results['train_scores']
            
            # Store in session state
            st.session_state['analyzed'] = True
            st.session_state['predictions'] = predictions
            st.session_state['scores'] = scores
            st.session_state['filtered_df'] = filtered_df
            st.session_state['model_name'] = results['model_name']
    
    if 'analyzed' in st.session_state:
        predictions = st.session_state['predictions']
        scores = st.session_state['scores']
        filtered_df = st.session_state['filtered_df']
        model_name = st.session_state['model_name']
        
        # Add predictions to dataframe
        result_df = filtered_df.copy()
        result_df['anomaly'] = predictions
        result_df['anomaly_score'] = scores
        
        # Key Metrics
        st.markdown("## 📊 Key Metrics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Total Logs Analyzed",
                value=f"{len(result_df):,}",
                delta=None
            )
        
        with col2:
            anomaly_count = predictions.sum()
            st.metric(
                label="Anomalies Detected",
                value=f"{anomaly_count:,}",
                delta=f"{(anomaly_count/len(predictions)*100):.1f}%"
            )
        
        with col3:
            st.metric(
                label="Unique Users",
                value=f"{result_df['user'].nunique():,}",
                delta=None
            )
        
        with col4:
            st.metric(
                label="Unique IPs",
                value=f"{result_df['source_ip'].nunique():,}",
                delta=None
            )
        
        st.markdown("---")
        
        # Gauge Charts
        st.markdown("## 🎯 Threat Level Indicators")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            anomaly_rate = (predictions.sum() / len(predictions)) * 100
            fig = create_gauge_chart(anomaly_rate, "Anomaly Rate (%)", max_value=50)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            high_risk_count = (result_df[result_df['anomaly'] == 1]['login_attempts'] > 5).sum()
            fig = create_gauge_chart(high_risk_count, "High-Risk Events", max_value=anomaly_count if anomaly_count > 0 else 1)
            st.plotly_chart(fig, use_container_width=True)
        
        with col3:
            suspicious_ips = result_df[result_df['anomaly'] == 1]['source_ip'].nunique()
            fig = create_gauge_chart(suspicious_ips, "Suspicious IPs", max_value=result_df['source_ip'].nunique())
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Visualizations
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Timeline", "👥 User Analysis", "🌐 IP Analysis", "📋 Anomaly Details"])
        
        with tab1:
            st.markdown("### Anomaly Detection Timeline")
            
            # Timeline plot
            fig = px.scatter(
                result_df,
                x='timestamp',
                y='anomaly_score',
                color='anomaly',
                color_discrete_map={0: 'green', 1: 'red'},
                labels={'anomaly': 'Type'},
                title=f'{model_name} - Anomaly Timeline',
                hover_data=['user', 'source_ip', 'status_code']
            )
            fig.update_traces(marker=dict(size=6))
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Hourly distribution
            result_df['hour'] = result_df['timestamp'].dt.hour
            hourly_counts = result_df.groupby(['hour', 'anomaly']).size().reset_index(name='count')
            
            fig = px.bar(
                hourly_counts,
                x='hour',
                y='count',
                color='anomaly',
                color_discrete_map={0: 'green', 1: 'red'},
                title='Hourly Distribution of Logs',
                labels={'hour': 'Hour of Day', 'count': 'Number of Logs', 'anomaly': 'Type'},
                barmode='stack'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.markdown("### User Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Top users with anomalies
                user_anomalies = result_df[result_df['anomaly'] == 1].groupby('user').size().sort_values(ascending=False).head(10)
                
                fig = px.bar(
                    x=user_anomalies.values,
                    y=user_anomalies.index,
                    orientation='h',
                    title='Top 10 Users by Anomaly Count',
                    labels={'x': 'Anomaly Count', 'y': 'User'},
                    color=user_anomalies.values,
                    color_continuous_scale='Reds'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # User activity heatmap
                result_df['day_of_week'] = result_df['timestamp'].dt.day_name()
                heatmap_data = result_df[result_df['anomaly'] == 1].groupby(['day_of_week', 'hour']).size().reset_index(name='count')
                
                # Pivot for heatmap
                heatmap_pivot = heatmap_data.pivot(index='day_of_week', columns='hour', values='count').fillna(0)
                
                fig = px.imshow(
                    heatmap_pivot,
                    title='Anomaly Heatmap (Day vs Hour)',
                    labels=dict(x="Hour of Day", y="Day of Week", color="Count"),
                    color_continuous_scale='Reds',
                    aspect='auto'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.markdown("### IP Address Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Top IPs with anomalies
                ip_anomalies = result_df[result_df['anomaly'] == 1].groupby('source_ip').size().sort_values(ascending=False).head(10)
                
                fig = px.bar(
                    x=ip_anomalies.values,
                    y=ip_anomalies.index,
                    orientation='h',
                    title='Top 10 IPs by Anomaly Count',
                    labels={'x': 'Anomaly Count', 'y': 'Source IP'},
                    color=ip_anomalies.values,
                    color_continuous_scale='Reds'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Status code distribution in anomalies
                status_dist = result_df[result_df['anomaly'] == 1]['status_code'].value_counts()
                
                fig = px.pie(
                    values=status_dist.values,
                    names=status_dist.index,
                    title='Status Code Distribution (Anomalies)',
                    color_discrete_sequence=px.colors.sequential.Reds
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            st.markdown("### Detected Anomalies")
            
            # Show anomalies table
            anomaly_df = result_df[result_df['anomaly'] == 1].sort_values('anomaly_score', ascending=False)
            
            st.markdown(f"**Total Anomalies: {len(anomaly_df)}**")
            
            # Display options
            col1, col2 = st.columns(2)
            with col1:
                rows_to_show = st.selectbox("Rows to display", [10, 25, 50, 100, "All"])
            with col2:
                sort_by = st.selectbox("Sort by", ['anomaly_score', 'timestamp', 'user', 'source_ip'])
            
            # Prepare display dataframe
            display_cols = ['timestamp', 'source_ip', 'user', 'response_time', 'bytes_sent', 
                          'login_attempts', 'status_code', 'anomaly_score']
            display_df = anomaly_df[display_cols].sort_values(sort_by, ascending=False)
            
            if rows_to_show != "All":
                display_df = display_df.head(rows_to_show)
            
            # Color code based on severity
            def highlight_severity(row):
                if row['anomaly_score'] > scores.mean() + 2 * scores.std():
                    return ['background-color: #ffcdd2'] * len(row)
                elif row['anomaly_score'] > scores.mean() + scores.std():
                    return ['background-color: #ffe0b2'] * len(row)
                else:
                    return ['background-color: #fff9c4'] * len(row)
            
            styled_df = display_df.style.apply(highlight_severity, axis=1)
            st.dataframe(styled_df, use_container_width=True, height=400)
            
            # Download button
            csv = anomaly_df[display_cols].to_csv(index=False)
            st.download_button(
                label="📥 Download Anomalies as CSV",
                data=csv,
                file_name=f"anomalies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; color: gray;'>
            <p>🔒 AI-Powered Log Anomaly Detection System | Powered by Machine Learning</p>
            <p>For security operations, threat hunting, and compliance monitoring</p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
