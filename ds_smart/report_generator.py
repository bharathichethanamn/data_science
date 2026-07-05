import pandas as pd
from datetime import datetime
import os

def generate_report(city_name="Smart City"):
    """Generate a simple text report for the city"""
    city_prefix = city_name.lower().replace(" ", "_")
    
    try:
        env_data = pd.read_csv(f'data/{city_prefix}_environment_data.csv')
        traffic_data = pd.read_csv(f'data/{city_prefix}_traffic_data.csv')
        energy_data = pd.read_csv(f'data/{city_prefix}_energy_data.csv')
    except FileNotFoundError:
        env_data = pd.read_csv('data/environment_data.csv')
        traffic_data = pd.read_csv('data/traffic_data.csv')
        energy_data = pd.read_csv('data/energy_data.csv')

    os.makedirs('reports', exist_ok=True)
    report_path = f"reports/SmartCity_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

    latest_env = env_data[env_data['date'] == env_data['date'].max()]
    avg_aqi = latest_env['aqi'].mean()
    avg_temp = latest_env['temperature'].mean()
    avg_congestion = pd.to_numeric(traffic_data['congestion_level'], errors='coerce').mean()
    total_energy = energy_data['consumption_mwh'].sum()

    with open(report_path, 'w') as f:
        f.write(f"SmartCity Pulse - Report for {city_name}\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Average AQI: {avg_aqi:.1f}\n")
        f.write(f"Average Temperature: {avg_temp:.1f}°C\n")
        f.write(f"Average Traffic Congestion: {avg_congestion:.1f}%\n")
        f.write(f"Total Energy Consumption: {total_energy:.0f} MWh\n")

    return report_path
