import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import time
import os

# Import custom modules
from data_generator import SmartCityDataGenerator, generate_all_data
from ml_models import SmartCityPredictor, train_all_models
from report_generator import generate_report

# Page configuration
st.set_page_config(
    page_title="SmartCity Pulse",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data(city_name):
    """Load all datasets with caching based on city"""
    try:
        city_prefix = city_name.lower().replace(" ", "_")
        env_data = pd.read_csv(f'data/{city_prefix}_environment_data.csv')
        traffic_data = pd.read_csv(f'data/{city_prefix}_traffic_data.csv')
        energy_data = pd.read_csv(f'data/{city_prefix}_energy_data.csv')
        population_data = pd.read_csv(f'data/{city_prefix}_population_data.csv')
        return env_data, traffic_data, energy_data, population_data
    except FileNotFoundError:
        return None, None, None, None

def initialize_data(city_name="Smart City"):
    """Initialize data and models if not present"""
    if not os.path.exists('data'):
        os.makedirs('data', exist_ok=True)
    
    # Check if city-specific data exists
    city_file = f'data/{city_name.lower().replace(" ", "_")}_environment_data.csv'
    if not os.path.exists(city_file):
        with st.spinner(f'Generating data for {city_name}...'):
            generate_city_data(city_name)
    
    if not os.path.exists('models'):
        with st.spinner('Training ML models...'):
            os.makedirs('models', exist_ok=True)
            # Use default city data for training models
            if not os.path.exists('data/environment_data.csv'):
                generate_all_data("Smart City")
            train_all_models()

def generate_city_data(city_name):
    """Generate data for a specific city"""
    generator = SmartCityDataGenerator(city_name)
    
    # Generate data
    env_data = generator.generate_environment_data()
    traffic_data = generator.generate_traffic_data()
    energy_data = generator.generate_energy_data()
    population_data = generator.generate_population_data()
    
    # Save with city-specific filenames
    city_prefix = city_name.lower().replace(" ", "_")
    env_data.to_csv(f'data/{city_prefix}_environment_data.csv', index=False)
    traffic_data.to_csv(f'data/{city_prefix}_traffic_data.csv', index=False)
    energy_data.to_csv(f'data/{city_prefix}_energy_data.csv', index=False)
    population_data.to_csv(f'data/{city_prefix}_population_data.csv', index=False)

def main():
    # Header
    st.markdown('<h1 class="main-header">🏙️ SmartCity Pulse</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">AI-Driven Urban Analytics Dashboard</p>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🎛️ Dashboard Controls")
    
    # City selector with suggestions
    suggested_cities = ["Smart City", "New York", "Tokyo", "London", "Mumbai", "Singapore", "Dubai", "Berlin"]
    city_name = st.sidebar.selectbox("Select City", suggested_cities, key="city_input")
    
    # Initialize data for selected city
    initialize_data(city_name)
    
    # Load data for selected city
    env_data, traffic_data, energy_data, population_data = load_data(city_name)
    
    if env_data is None:
        st.error("Failed to load data. Please check data files.")
        return
    
    # Show city info
    st.sidebar.success(f"📍 Analyzing: **{city_name}**")
    if st.sidebar.button("🔄 Regenerate City Data"):
        st.cache_data.clear()
        generate_city_data(city_name)
        st.rerun()
    
    # Page selector
    page = st.sidebar.selectbox(
        "Select Dashboard Page",
        ["🏠 Overview", "🌍 Environment", "🚗 Traffic", "⚡ Energy", "👥 Population", "🤖 AI Predictions", "📊 Reports"]
    )
    
    # Auto-refresh toggle
    auto_refresh = st.sidebar.checkbox("Auto Refresh (30s)", value=False)
    
    if auto_refresh:
        time.sleep(30)
        st.rerun()
    
    # Manual refresh button
    if st.sidebar.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()
    
    # Main content based on selected page
    if page == "🏠 Overview":
        show_overview(city_name, env_data, traffic_data, energy_data, population_data)
    elif page == "🌍 Environment":
        show_environment_dashboard(env_data)
    elif page == "🚗 Traffic":
        show_traffic_dashboard(traffic_data)
    elif page == "⚡ Energy":
        show_energy_dashboard(energy_data, city_name)
    elif page == "👥 Population":
        show_population_dashboard(population_data)
    elif page == "🤖 AI Predictions":
        show_ai_predictions(env_data, traffic_data, energy_data)
    elif page == "📊 Reports":
        show_reports_page(city_name)

def show_overview(city_name, env_data, traffic_data, energy_data, population_data):
    """Display overview dashboard"""
    st.header(f"📊 {city_name} Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    # Latest metrics
    latest_env = env_data[env_data['date'] == env_data['date'].max()]
    latest_traffic = traffic_data.tail(24 * len(traffic_data['area'].unique()))
    latest_energy = energy_data[energy_data['date'] == energy_data['date'].max()]
    latest_pop = population_data[population_data['year'] == population_data['year'].max()]
    
    with col1:
        avg_aqi = latest_env['aqi'].mean()
        st.metric("Average AQI", f"{avg_aqi:.1f}", 
                 delta=f"{avg_aqi - 50:.1f}" if avg_aqi > 50 else None)
    
    with col2:
        avg_congestion = latest_traffic['congestion_level'].mean()
        st.metric("Traffic Congestion", f"{avg_congestion:.1f}%",
                 delta=f"{avg_congestion - 60:.1f}%" if avg_congestion > 60 else None)
    
    with col3:
        total_energy = latest_energy['consumption_mwh'].sum()
        st.metric("Energy Consumption", f"{total_energy:.0f} MWh",
                 delta=f"{total_energy - 500:.0f}" if total_energy > 500 else None)
    
    with col4:
        total_population = latest_pop['population'].sum()
        st.metric("Total Population", f"{total_population:,}",
                 delta=f"+{latest_pop['inflow'].sum() - latest_pop['outflow'].sum():,}")
    
    st.divider()
    
    # Charts row 1
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌡️ Temperature & AQI Trend")
        env_daily = env_data.groupby('date').agg({
            'temperature': 'mean',
            'aqi': 'mean'
        }).reset_index()
        env_daily['date'] = pd.to_datetime(env_daily['date'])
        recent_env = env_daily.tail(30)
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(x=recent_env['date'], y=recent_env['temperature'], 
                      name="Temperature (°C)", line=dict(color='red')),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(x=recent_env['date'], y=recent_env['aqi'], 
                      name="AQI", line=dict(color='orange')),
            secondary_y=True,
        )
        fig.update_xaxes(title_text="Date")
        fig.update_yaxes(title_text="Temperature (°C)", secondary_y=False)
        fig.update_yaxes(title_text="AQI", secondary_y=True)
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🚦 Traffic Heatmap by Hour")
        traffic_hourly = traffic_data.copy()
        traffic_hourly['datetime'] = pd.to_datetime(traffic_hourly['datetime'])
        traffic_hourly['hour'] = traffic_hourly['datetime'].dt.hour
        traffic_pivot = traffic_hourly.groupby(['area', 'hour'])['congestion_level'].mean().reset_index()
        traffic_pivot = traffic_pivot.pivot(index='area', columns='hour', values='congestion_level')
        
        fig = px.imshow(traffic_pivot, 
                       labels=dict(x="Hour of Day", y="Area", color="Congestion %"),
                       color_continuous_scale="Reds")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Charts row 2
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⚡ Energy Consumption by Sector")
        energy_sector = energy_data.groupby('sector')['consumption_mwh'].sum().reset_index()
        fig = px.pie(energy_sector, values='consumption_mwh', names='sector',
                    title="Energy Distribution")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Population Growth Trend")
        pop_trend = population_data.groupby('year')['population'].sum().reset_index()
        fig = px.line(pop_trend, x='year', y='population',
                     title="Total Population Over Years")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def show_environment_dashboard(env_data):
    """Display environment monitoring dashboard"""
    st.header("🌍 Smart Environment Monitor")
    
    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        selected_areas = st.multiselect("Select Areas", 
                                       options=env_data['area'].unique(),
                                       default=env_data['area'].unique())
    with col2:
        date_range = st.date_input("Date Range", 
                                  value=[pd.to_datetime(env_data['date']).min().date(),
                                        pd.to_datetime(env_data['date']).max().date()])
    with col3:
        metric_type = st.selectbox("Primary Metric", ["aqi", "temperature", "humidity", "pm25"])
    
    # Filter data
    filtered_data = env_data[env_data['area'].isin(selected_areas)]
    if len(date_range) == 2:
        filtered_data = filtered_data[
            (pd.to_datetime(filtered_data['date']).dt.date >= date_range[0]) &
            (pd.to_datetime(filtered_data['date']).dt.date <= date_range[1])
        ]
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Avg AQI", f"{filtered_data['aqi'].mean():.1f}")
    with col2:
        st.metric("Avg Temperature", f"{filtered_data['temperature'].mean():.1f}°C")
    with col3:
        st.metric("Avg Humidity", f"{filtered_data['humidity'].mean():.1f}%")
    with col4:
        st.metric("Avg PM2.5", f"{filtered_data['pm25'].mean():.1f}")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Time Series Analysis")
        daily_avg = filtered_data.groupby(['date', 'area'])[metric_type].mean().reset_index()
        fig = px.line(daily_avg, x='date', y=metric_type, color='area',
                     title=f"{metric_type.upper()} Trend by Area")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🗺️ Area Comparison")
        area_avg = filtered_data.groupby('area')[metric_type].mean().reset_index()
        fig = px.bar(area_avg, x='area', y=metric_type,
                    title=f"Average {metric_type.upper()} by Area")
        st.plotly_chart(fig, use_container_width=True)
    
    # AQI Heatmap
    st.subheader("🌡️ AQI Heatmap")
    env_data['date'] = pd.to_datetime(env_data['date'])
    env_data['month'] = env_data['date'].dt.month
    aqi_pivot = env_data.groupby(['area', 'month'])['aqi'].mean().reset_index()
    aqi_pivot = aqi_pivot.pivot(index='area', columns='month', values='aqi')
    
    fig = px.imshow(aqi_pivot, 
                   labels=dict(x="Month", y="Area", color="AQI"),
                   color_continuous_scale="RdYlGn_r")
    st.plotly_chart(fig, use_container_width=True)

def show_traffic_dashboard(traffic_data):
    """Display traffic flow analyzer dashboard"""
    st.header("🚗 Traffic Flow Analyzer")
    
    # Convert datetime
    traffic_data['datetime'] = pd.to_datetime(traffic_data['datetime'])
    traffic_data['hour'] = traffic_data['datetime'].dt.hour
    traffic_data['day'] = traffic_data['datetime'].dt.date
    
    # Filters
    col1, col2 = st.columns(2)
    with col1:
        selected_areas = st.multiselect("Select Areas", 
                                       options=traffic_data['area'].unique(),
                                       default=traffic_data['area'].unique())
    with col2:
        date_filter = st.date_input("Select Date", 
                                   value=traffic_data['day'].max())
    
    # Filter data
    filtered_traffic = traffic_data[
        (traffic_data['area'].isin(selected_areas)) &
        (traffic_data['day'] == date_filter)
    ]
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Avg Congestion", f"{filtered_traffic['congestion_level'].mean():.1f}%")
    with col2:
        st.metric("Avg Speed", f"{filtered_traffic['avg_speed'].mean():.1f} km/h")
    with col3:
        st.metric("Peak Hour", f"{filtered_traffic.groupby('hour')['congestion_level'].mean().idxmax()}:00")
    with col4:
        st.metric("Busiest Area", filtered_traffic.groupby('area')['congestion_level'].mean().idxmax())
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Hourly Traffic Pattern")
        hourly_traffic = filtered_traffic.groupby('hour')['congestion_level'].mean().reset_index()
        fig = px.line(hourly_traffic, x='hour', y='congestion_level',
                     title="Average Congestion by Hour")
        fig.update_xaxes(title="Hour of Day")
        fig.update_yaxes(title="Congestion Level (%)")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🏁 Speed vs Congestion")
        fig = px.scatter(filtered_traffic, x='congestion_level', y='avg_speed', 
                        color='area', title="Speed vs Congestion Level")
        st.plotly_chart(fig, use_container_width=True)
    
    # Weekly pattern
    st.subheader("📅 Weekly Traffic Pattern")
    weekly_data = traffic_data.copy()
    weekly_data['weekday'] = weekly_data['datetime'].dt.day_name()
    weekly_pattern = weekly_data.groupby(['weekday', 'hour'])['congestion_level'].mean().reset_index()
    weekly_pivot = weekly_pattern.pivot(index='weekday', columns='hour', values='congestion_level')
    
    # Reorder weekdays
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    weekly_pivot = weekly_pivot.reindex(day_order)
    
    fig = px.imshow(weekly_pivot, 
                   labels=dict(x="Hour", y="Day", color="Congestion %"),
                   color_continuous_scale="Reds")
    st.plotly_chart(fig, use_container_width=True)

def show_energy_dashboard(energy_data, city_name="Smart City"):
    """Display energy consumption dashboard"""
    st.header("⚡ Energy Consumption Dashboard")
    
    # Convert date
    energy_data['date'] = pd.to_datetime(energy_data['date'])
    energy_data['month'] = energy_data['date'].dt.month
    energy_data['year'] = energy_data['date'].dt.year
    
    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        selected_sectors = st.multiselect("Select Sectors", 
                                         options=energy_data['sector'].unique(),
                                         default=energy_data['sector'].unique())
    with col2:
        selected_year = st.selectbox("Select Year", 
                                    options=sorted(energy_data['year'].unique()),
                                    index=len(energy_data['year'].unique())-1)
    with col3:
        metric_view = st.selectbox("View", ["Consumption (MWh)", "Cost (USD)", "Renewable %"])
    
    # Filter data
    filtered_energy = energy_data[
        (energy_data['sector'].isin(selected_sectors)) &
        (energy_data['year'] == selected_year)
    ]
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Consumption", f"{filtered_energy['consumption_mwh'].sum():.0f} MWh")
    with col2:
        st.metric("Total Cost", f"${filtered_energy['cost_usd'].sum():.0f}")
    with col3:
        st.metric("Avg Renewable %", f"{filtered_energy['renewable_percentage'].mean():.1f}%")
    with col4:
        highest_sector = filtered_energy.groupby('sector')['consumption_mwh'].sum().idxmax()
        st.metric("Highest Consumer", highest_sector)
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Consumption by Sector")
        sector_consumption = filtered_energy.groupby('sector')['consumption_mwh'].sum().reset_index()
        fig = px.pie(sector_consumption, values='consumption_mwh', names='sector',
                    title="Energy Distribution by Sector")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Monthly Trend")
        monthly_trend = filtered_energy.groupby('month')['consumption_mwh'].sum().reset_index()
        fig = px.line(monthly_trend, x='month', y='consumption_mwh',
                     title="Monthly Energy Consumption")
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation analysis
    st.subheader("🔗 Energy-Temperature Correlation")
    # Merge with environment data for correlation
    city_prefix = city_name.lower().replace(" ", "_")
    try:
        env_monthly = pd.read_csv(f'data/{city_prefix}_environment_data.csv')
    except:
        env_monthly = pd.read_csv('data/environment_data.csv')
    env_monthly['date'] = pd.to_datetime(env_monthly['date'])
    env_monthly['month'] = env_monthly['date'].dt.month
    env_monthly['year'] = env_monthly['date'].dt.year
    
    temp_monthly = env_monthly.groupby(['year', 'month'])['temperature'].mean().reset_index()
    energy_monthly = energy_data.groupby(['year', 'month'])['consumption_mwh'].sum().reset_index()
    
    correlation_data = pd.merge(temp_monthly, energy_monthly, on=['year', 'month'])
    
    fig = px.scatter(correlation_data, x='temperature', y='consumption_mwh',
                    title="Energy Consumption vs Temperature",
                    trendline="ols")
    st.plotly_chart(fig, use_container_width=True)

def show_population_dashboard(population_data):
    """Display population and migration insights"""
    st.header("👥 Population & Migration Insights")
    
    # Filters
    col1, col2 = st.columns(2)
    with col1:
        selected_areas = st.multiselect("Select Areas", 
                                       options=population_data['area'].unique(),
                                       default=population_data['area'].unique())
    with col2:
        year_range = st.slider("Year Range", 
                              min_value=int(population_data['year'].min()),
                              max_value=int(population_data['year'].max()),
                              value=(int(population_data['year'].min()), int(population_data['year'].max())))
    
    # Filter data
    filtered_pop = population_data[
        (population_data['area'].isin(selected_areas)) &
        (population_data['year'] >= year_range[0]) &
        (population_data['year'] <= year_range[1])
    ]
    
    # Metrics
    latest_year = filtered_pop['year'].max()
    latest_data = filtered_pop[filtered_pop['year'] == latest_year]
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Population", f"{latest_data['population'].sum():,}")
    with col2:
        st.metric("Net Migration", f"{latest_data['inflow'].sum() - latest_data['outflow'].sum():,}")
    with col3:
        st.metric("Avg Employment Rate", f"{latest_data['employment_rate'].mean():.1f}%")
    with col4:
        st.metric("Avg Income", f"${latest_data['avg_income'].mean():.0f}")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Population Growth")
        pop_trend = filtered_pop.groupby(['year', 'area'])['population'].sum().reset_index()
        fig = px.line(pop_trend, x='year', y='population', color='area',
                     title="Population Trend by Area")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🔄 Migration Flow")
        migration_data = latest_data[['area', 'inflow', 'outflow']].melt(
            id_vars='area', var_name='flow_type', value_name='count')
        fig = px.bar(migration_data, x='area', y='count', color='flow_type',
                    title="Inflow vs Outflow by Area", barmode='group')
        st.plotly_chart(fig, use_container_width=True)
    
    # Economic indicators
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💼 Employment vs Income")
        fig = px.scatter(latest_data, x='employment_rate', y='avg_income', 
                        size='population', color='area',
                        title="Employment Rate vs Average Income")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("💰 Living Cost Index")
        fig = px.bar(latest_data, x='area', y='living_cost_index',
                    title="Living Cost Index by Area")
        st.plotly_chart(fig, use_container_width=True)

def show_ai_predictions(env_data, traffic_data, energy_data):
    """Display AI predictions dashboard"""
    st.header("🤖 AI Predictions")
    
    # Load ML models
    predictor = SmartCityPredictor()
    model_loaded = predictor.load_models()
    
    if not model_loaded:
        st.warning("ML models not found. Training new models...")
        with st.spinner("Training models..."):
            predictor = train_all_models()
    
    # Model performance
    st.subheader("📊 Model Performance")
    performance = predictor.get_model_performance()
    
    col1, col2, col3 = st.columns(3)
    for i, (model_name, metrics) in enumerate(performance.items()):
        with [col1, col2, col3][i]:
            st.metric(f"{model_name.upper()} Model", 
                     f"R² = {metrics['R²']}", 
                     f"MAE = {metrics['MAE']}")
    
    st.divider()
    
    # Prediction interfaces
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌍 AQI Prediction")
        temp_input = st.slider("Temperature (°C)", -10, 40, 25)
        humidity_input = st.slider("Humidity (%)", 20, 100, 60)
        month_input = st.selectbox("Month", range(1, 13), index=5)
        dayofweek_input = st.selectbox("Day of Week", range(7), index=1)
        quarter_input = st.selectbox("Quarter", range(1, 5), index=1)
        
        if st.button("Predict AQI"):
            predicted_aqi = predictor.predict_future_aqi(
                temp_input, humidity_input, month_input, dayofweek_input, quarter_input)
            if predicted_aqi:
                st.success(f"Predicted AQI: {predicted_aqi:.1f}")
                if predicted_aqi < 50:
                    st.info("🟢 Good air quality")
                elif predicted_aqi < 100:
                    st.warning("🟡 Moderate air quality")
                else:
                    st.error("🔴 Unhealthy air quality")
    
    with col2:
        st.subheader("🚗 Traffic Prediction")
        hour_input = st.slider("Hour of Day", 0, 23, 8)
        dow_input = st.selectbox("Day of Week (Traffic)", range(7), index=1, key="traffic_dow")
        month_traffic = st.selectbox("Month (Traffic)", range(1, 13), index=5, key="traffic_month")
        
        if st.button("Predict Traffic"):
            predicted_congestion = predictor.predict_traffic_congestion(
                hour_input, dow_input, month_traffic)
            if predicted_congestion:
                st.success(f"Predicted Congestion: {predicted_congestion:.1f}%")
                if predicted_congestion < 30:
                    st.info("🟢 Light traffic")
                elif predicted_congestion < 70:
                    st.warning("🟡 Moderate traffic")
                else:
                    st.error("🔴 Heavy traffic")
    
    # Future predictions visualization
    st.subheader("📈 Future Trends")
    
    # Generate predictions for next 30 days
    future_dates = pd.date_range(start=datetime.now(), periods=30, freq='D')
    predictions = []
    
    for date in future_dates:
        # Sample predictions (simplified)
        temp = 25 + 5 * np.sin(2 * np.pi * date.dayofyear / 365)
        humidity = 60 + 10 * np.sin(2 * np.pi * date.dayofyear / 365 + np.pi/4)
        
        pred_aqi = predictor.predict_future_aqi(
            temp, humidity, date.month, date.weekday(), (date.month-1)//3 + 1)
        
        predictions.append({
            'date': date,
            'predicted_aqi': pred_aqi,
            'temperature': temp
        })
    
    pred_df = pd.DataFrame(predictions)
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=pred_df['date'], y=pred_df['predicted_aqi'], 
                  name="Predicted AQI", line=dict(color='red')),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=pred_df['date'], y=pred_df['temperature'], 
                  name="Temperature", line=dict(color='blue')),
        secondary_y=True,
    )
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="AQI", secondary_y=False)
    fig.update_yaxes(title_text="Temperature (°C)", secondary_y=True)
    fig.update_layout(title="30-Day AQI & Temperature Forecast")
    st.plotly_chart(fig, use_container_width=True)
    
    # AI Insights
    st.subheader("🧠 AI Insights")
    
    # Calculate insights
    env_data['date'] = pd.to_datetime(env_data['date'])
    env_data['month'] = env_data['date'].dt.month
    
    worst_aqi_month = env_data.groupby('month')['aqi'].mean().idxmax()
    worst_aqi_area = env_data.groupby('area')['aqi'].mean().idxmax()
    
    traffic_data['datetime'] = pd.to_datetime(traffic_data['datetime'])
    traffic_data['hour'] = traffic_data['datetime'].dt.hour
    peak_hour = traffic_data.groupby('hour')['congestion_level'].mean().idxmax()
    worst_traffic_area = traffic_data.groupby('area')['congestion_level'].mean().idxmax()
    
    insights = f"""
    **🔍 Key Insights:**
    
    • **Most Polluted Month:** {worst_aqi_month} (Month {worst_aqi_month})
    • **Most Polluted Area:** {worst_aqi_area}
    • **Peak Traffic Hour:** {peak_hour}:00
    • **Most Congested Area:** {worst_traffic_area}
    • **Energy Risk:** {'High' if energy_data['consumption_mwh'].mean() > 150 else 'Low'} consumption detected
    """
    
    st.markdown(insights)

def show_reports_page(city_name):
    """Display reports generation page"""
    st.header("📊 Report Generator")
    
    st.subheader("📋 Generate Daily Report")
    
    col1, col2 = st.columns(2)
    
    with col1:
        report_city = st.text_input("City Name for Report", value=city_name)
        report_type = st.selectbox("Report Type", ["Daily Summary", "Weekly Analysis", "Monthly Overview"])
        
    with col2:
        include_charts = st.checkbox("Include Charts", value=True)
        include_predictions = st.checkbox("Include AI Predictions", value=True)
    
    if st.button("🔄 Generate Report", type="primary"):
        with st.spinner("Generating report..."):
            try:
                report_path = generate_report(report_city)
                if report_path:
                    st.success(f"✅ Report generated successfully!")
                    st.info(f"📁 Report saved to: {report_path}")
                    
                    # Provide download link
                    with open(report_path, "rb") as file:
                        st.download_button(
                            label="📥 Download Report",
                            data=file.read(),
                            file_name=f"SmartCity_Report_{datetime.now().strftime('%Y%m%d')}.pdf",
                            mime="application/pdf"
                        )
                else:
                    st.error("❌ Failed to generate report")
            except Exception as e:
                st.error(f"❌ Error generating report: {str(e)}")
    
    st.divider()
    
    # Report preview/summary
    st.subheader("📈 Report Preview")
    
    # Load recent data for preview
    try:
        city_prefix = city_name.lower().replace(" ", "_")
        try:
            env_data = pd.read_csv(f'data/{city_prefix}_environment_data.csv')
            traffic_data = pd.read_csv(f'data/{city_prefix}_traffic_data.csv')
            energy_data = pd.read_csv(f'data/{city_prefix}_energy_data.csv')
        except FileNotFoundError:
            env_data = pd.read_csv('data/environment_data.csv')
            traffic_data = pd.read_csv('data/traffic_data.csv')
            energy_data = pd.read_csv('data/energy_data.csv')
        
        # Summary metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Data Points", f"{len(env_data) + len(traffic_data) + len(energy_data):,}")
        
        with col2:
            latest_date = pd.to_datetime(env_data['date']).max()
            st.metric("Latest Data", latest_date.strftime('%Y-%m-%d'))
        
        with col3:
            areas_count = env_data['area'].nunique()
            st.metric("Areas Monitored", areas_count)
        
        # Quick insights
        st.subheader("🔍 Quick Insights")
        
        latest_env = env_data[env_data['date'] == env_data['date'].max()]
        avg_aqi = latest_env['aqi'].mean()
        
        insights_text = f"""
        • Average AQI today: **{avg_aqi:.1f}** ({'Good' if avg_aqi < 50 else 'Moderate' if avg_aqi < 100 else 'Unhealthy'})
        • Cleanest area: **{latest_env.loc[latest_env['aqi'].idxmin(), 'area']}** (AQI: {latest_env['aqi'].min():.1f})
        • Most polluted area: **{latest_env.loc[latest_env['aqi'].idxmax(), 'area']}** (AQI: {latest_env['aqi'].max():.1f})
        • Temperature range: **{latest_env['temperature'].min():.1f}°C - {latest_env['temperature'].max():.1f}°C**
        """
        
        st.markdown(insights_text)
        
    except Exception as e:
        st.error(f"Error loading data for preview: {str(e)}")

if __name__ == "__main__":
    main()