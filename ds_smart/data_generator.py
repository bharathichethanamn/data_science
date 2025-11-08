import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

class SmartCityDataGenerator:
    def __init__(self, city_name="Smart City"):
        self.city_name = city_name
        self.city_profiles = self._get_city_profiles()
        self.areas = self.city_profiles.get(city_name, self.city_profiles["Smart City"])["areas"]
        self.climate_factor = self.city_profiles.get(city_name, self.city_profiles["Smart City"])["climate"]
        self.pollution_factor = self.city_profiles.get(city_name, self.city_profiles["Smart City"])["pollution"]
        self.traffic_factor = self.city_profiles.get(city_name, self.city_profiles["Smart City"])["traffic"]
        self.energy_factor = self.city_profiles.get(city_name, self.city_profiles["Smart City"])["energy"]
    
    def _get_city_profiles(self):
        return {
            "Smart City": {
                "areas": ["Downtown", "Residential North", "Industrial South", "Commercial East", "Suburban West"],
                "climate": 1.0, "pollution": 1.0, "traffic": 1.0, "energy": 1.0
            },
            "New York": {
                "areas": ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"],
                "climate": 0.9, "pollution": 1.4, "traffic": 1.6, "energy": 1.3
            },
            "Tokyo": {
                "areas": ["Shibuya", "Shinjuku", "Ginza", "Harajuku", "Akihabara"],
                "climate": 1.1, "pollution": 1.2, "traffic": 1.8, "energy": 1.1
            },
            "London": {
                "areas": ["Westminster", "Camden", "Tower Hamlets", "Kensington", "Greenwich"],
                "climate": 0.8, "pollution": 1.1, "traffic": 1.3, "energy": 0.9
            },
            "Mumbai": {
                "areas": ["South Mumbai", "Western Suburbs", "Central Mumbai", "Eastern Suburbs", "Navi Mumbai"],
                "climate": 1.4, "pollution": 1.8, "traffic": 2.0, "energy": 1.2
            },
            "Singapore": {
                "areas": ["Central Business District", "Orchard", "Marina Bay", "Jurong", "Tampines"],
                "climate": 1.3, "pollution": 0.6, "traffic": 0.8, "energy": 1.1
            },
            "Dubai": {
                "areas": ["Downtown Dubai", "Dubai Marina", "Jumeirah", "Deira", "Business Bay"],
                "climate": 1.6, "pollution": 1.0, "traffic": 1.2, "energy": 1.8
            },
            "Berlin": {
                "areas": ["Mitte", "Kreuzberg", "Charlottenburg", "Prenzlauer Berg", "Friedrichshain"],
                "climate": 0.7, "pollution": 0.8, "traffic": 1.0, "energy": 0.8
            }
        }
        
    def generate_environment_data(self, days=365):
        """Generate air quality, temperature, humidity data"""
        dates = pd.date_range(start=datetime.now() - timedelta(days=days), periods=days, freq='D')
        data = []
        
        for date in dates:
            for area in self.areas:
                # Seasonal patterns with city-specific factors
                month = date.month
                base_temp = (20 + 10 * np.sin(2 * np.pi * (month - 3) / 12)) * self.climate_factor
                base_aqi = (50 + 30 * np.sin(2 * np.pi * (month - 6) / 12) + random.uniform(-10, 10)) * self.pollution_factor
                
                data.append({
                    'date': date,
                    'area': area,
                    'temperature': base_temp + random.uniform(-5, 5),
                    'humidity': 60 + random.uniform(-20, 20),
                    'aqi': max(0, base_aqi + (20 if area == "Industrial South" else 0)),
                    'pm25': max(0, base_aqi * 0.8 + random.uniform(-5, 5)),
                    'co2': 400 + random.uniform(-50, 100)
                })
        
        return pd.DataFrame(data)
    
    def generate_traffic_data(self, days=365):
        """Generate traffic flow data"""
        dates = pd.date_range(start=datetime.now() - timedelta(days=days), periods=days, freq='D')
        data = []
        
        for date in dates:
            for hour in range(24):
                for area in self.areas:
                    # Peak hours pattern with city-specific traffic factor
                    if hour in [8, 9, 17, 18, 19]:  # Rush hours
                        base_traffic = (80 + random.uniform(-10, 20)) * self.traffic_factor
                    elif hour in [10, 11, 12, 13, 14, 15, 16]:  # Day hours
                        base_traffic = (60 + random.uniform(-15, 15)) * self.traffic_factor
                    else:  # Night hours
                        base_traffic = (30 + random.uniform(-10, 10)) * self.traffic_factor
                    
                    # Weekend adjustment
                    if date.weekday() >= 5:
                        base_traffic *= 0.7
                    
                    data.append({
                        'datetime': datetime.combine(date, datetime.min.time()) + timedelta(hours=hour),
                        'area': area,
                        'traffic_volume': max(0, base_traffic + (10 if area == "Downtown" else 0)),
                        'avg_speed': max(10, 50 - base_traffic * 0.3 + random.uniform(-5, 5)),
                        'congestion_level': min(100, base_traffic + random.uniform(-5, 5))
                    })
        
        return pd.DataFrame(data)
    
    def generate_energy_data(self, days=365):
        """Generate energy consumption data"""
        dates = pd.date_range(start=datetime.now() - timedelta(days=days), periods=days, freq='D')
        sectors = ["Residential", "Industrial", "Commercial", "Public"]
        data = []
        
        for date in dates:
            for sector in sectors:
                # Seasonal and sector-based patterns with city-specific energy factor
                month = date.month
                if sector == "Residential":
                    base_consumption = (100 + 30 * (abs(month - 6) / 6)) * self.energy_factor  # Higher in winter/summer
                elif sector == "Industrial":
                    base_consumption = (200 + random.uniform(-20, 20)) * self.energy_factor
                elif sector == "Commercial":
                    base_consumption = (150 + random.uniform(-15, 15)) * self.energy_factor
                else:  # Public
                    base_consumption = (80 + random.uniform(-10, 10)) * self.energy_factor
                
                data.append({
                    'date': date,
                    'sector': sector,
                    'consumption_mwh': base_consumption + random.uniform(-10, 10),
                    'cost_usd': (base_consumption + random.uniform(-10, 10)) * 0.12,
                    'renewable_percentage': random.uniform(20, 60)
                })
        
        return pd.DataFrame(data)
    
    def generate_population_data(self, years=10):
        """Generate population and migration data"""
        start_year = datetime.now().year - years
        data = []
        
        for year in range(start_year, datetime.now().year + 1):
            for area in self.areas:
                # Dynamic population based on city and area
                if self.city_name == "New York":
                    base_pop = {"Manhattan": 1600000, "Brooklyn": 2600000, "Queens": 2300000, "Bronx": 1400000, "Staten Island": 500000}[area]
                elif self.city_name == "Tokyo":
                    base_pop = {"Shibuya": 230000, "Shinjuku": 350000, "Ginza": 180000, "Harajuku": 200000, "Akihabara": 150000}[area]
                elif self.city_name == "London":
                    base_pop = {"Westminster": 250000, "Camden": 270000, "Tower Hamlets": 320000, "Kensington": 160000, "Greenwich": 290000}[area]
                elif self.city_name == "Mumbai":
                    base_pop = {"South Mumbai": 800000, "Western Suburbs": 3500000, "Central Mumbai": 2200000, "Eastern Suburbs": 2800000, "Navi Mumbai": 1200000}[area]
                elif self.city_name == "Singapore":
                    base_pop = {"Central Business District": 180000, "Orchard": 220000, "Marina Bay": 150000, "Jurong": 400000, "Tampines": 280000}[area]
                elif self.city_name == "Dubai":
                    base_pop = {"Downtown Dubai": 200000, "Dubai Marina": 180000, "Jumeirah": 150000, "Deira": 300000, "Business Bay": 120000}[area]
                elif self.city_name == "Berlin":
                    base_pop = {"Mitte": 380000, "Kreuzberg": 290000, "Charlottenburg": 330000, "Prenzlauer Berg": 170000, "Friedrichshain": 290000}[area]
                else:
                    base_pop = {"Downtown": 50000, "Residential North": 80000, "Industrial South": 30000, "Commercial East": 45000, "Suburban West": 60000}.get(area, 50000)
                
                # Growth trend
                growth_rate = random.uniform(0.01, 0.03)
                current_pop = int(base_pop * (1 + growth_rate) ** (year - start_year))
                
                data.append({
                    'year': year,
                    'area': area,
                    'population': current_pop,
                    'inflow': random.randint(1000, 5000),
                    'outflow': random.randint(800, 4000),
                    'employment_rate': random.uniform(70, 90),
                    'avg_income': random.uniform(40000, 80000),
                    'living_cost_index': random.uniform(80, 120)
                })
        
        return pd.DataFrame(data)

def generate_all_data(city_name="Smart City"):
    """Generate all datasets and save to CSV files"""
    generator = SmartCityDataGenerator(city_name)
    
    # Generate data
    env_data = generator.generate_environment_data()
    traffic_data = generator.generate_traffic_data()
    energy_data = generator.generate_energy_data()
    population_data = generator.generate_population_data()
    
    # Save to CSV
    env_data.to_csv('data/environment_data.csv', index=False)
    traffic_data.to_csv('data/traffic_data.csv', index=False)
    energy_data.to_csv('data/energy_data.csv', index=False)
    population_data.to_csv('data/population_data.csv', index=False)
    
    print("All data generated and saved successfully!")
    return env_data, traffic_data, energy_data, population_data

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    generate_all_data()