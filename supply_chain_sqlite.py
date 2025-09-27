import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Time series forecasting libraries
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

class SupplyChainForecastingSQLite:
    def __init__(self, db_path='supply_chain_erp.db'):
        """
        Initialize the Supply Chain Forecasting system with SQLite
        
        Args:
            db_path (str): Path to SQLite database file
        """
        self.db_path = db_path
        self.connection = None
        
    def connect_database(self):
        """Establish database connection"""
        try:
            self.connection = sqlite3.connect(self.db_path)
            print("SQLite database connected successfully")
        except sqlite3.Error as err:
            print(f"Database connection error: {err}")
            
    def close_connection(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()
            
    def get_demand_data(self, ingredient_id, warehouse_id, days=365):
        """
        Fetch historical demand data for forecasting
        
        Args:
            ingredient_id (int): Ingredient ID
            warehouse_id (int): Warehouse ID
            days (int): Number of days of historical data
            
        Returns:
            pd.DataFrame: Historical demand data
        """
        query = """
        SELECT 
            demand_date,
            quantity_demanded,
            CAST(strftime('%w', demand_date) AS INTEGER) as day_of_week,
            CAST(strftime('%m', demand_date) AS INTEGER) as month,
            CAST(strftime('%Q', demand_date) AS INTEGER) as quarter
        FROM demand_history 
        WHERE ingredient_id = ? AND warehouse_id = ?
        AND demand_date >= date('now', '-{} days')
        ORDER BY demand_date
        """.format(days)
        
        df = pd.read_sql(query, self.connection, 
                        params=[ingredient_id, warehouse_id])
        
        if df.empty:
            print(f"No demand data found for ingredient {ingredient_id}")
            return None
            
        df['demand_date'] = pd.to_datetime(df['demand_date'])
        df.set_index('demand_date', inplace=True)
        
        # Fill missing dates with 0 demand
        date_range = pd.date_range(start=df.index.min(), 
                                 end=df.index.max(), freq='D')
        df = df.reindex(date_range, fill_value=0)
        
        return df
    
    def get_supplier_performance(self, supplier_id, days=90):
        """
        Get supplier performance metrics
        
        Args:
            supplier_id (int): Supplier ID
            days (int): Number of days of performance data
            
        Returns:
            pd.DataFrame: Supplier performance data
        """
        query = """
        SELECT 
            metric_date,
            on_time_delivery_rate,
            quality_score,
            cost_efficiency_score,
            communication_score,
            overall_score
        FROM supplier_performance 
        WHERE supplier_id = ? 
        AND metric_date >= date('now', '-{} days')
        ORDER BY metric_date
        """.format(days)
        
        df = pd.read_sql(query, self.connection, 
                        params=[supplier_id, days])
        
        if not df.empty:
            df['metric_date'] = pd.to_datetime(df['metric_date'])
            df.set_index('metric_date', inplace=True)
            
        return df
    
    def forecast_demand_arima(self, demand_data, forecast_days=30):
        """
        Forecast demand using ARIMA model
        
        Args:
            demand_data (pd.DataFrame): Historical demand data
            forecast_days (int): Number of days to forecast
            
        Returns:
            dict: Forecast results with predictions and confidence intervals
        """
        try:
            # Prepare data
            ts_data = demand_data['quantity_demanded'].fillna(0)
            
            # Fit ARIMA model
            model = ARIMA(ts_data, order=(1, 1, 1))
            fitted_model = model.fit()
            
            # Generate forecast
            forecast = fitted_model.forecast(steps=forecast_days)
            conf_int = fitted_model.get_forecast(steps=forecast_days).conf_int()
            
            # Calculate confidence level
            confidence_level = 95.0
            
            return {
                'forecast': forecast.values,
                'confidence_intervals': conf_int.values,
                'confidence_level': confidence_level,
                'model_used': 'ARIMA',
                'mae': mean_absolute_error(ts_data[-30:], fitted_model.fittedvalues[-30:]) if len(ts_data) > 30 else 0
            }
            
        except Exception as e:
            print(f"ARIMA forecasting error: {e}")
            return None
    
    def forecast_demand_ml(self, demand_data, forecast_days=30):
        """
        Forecast demand using Machine Learning (Random Forest)
        
        Args:
            demand_data (pd.DataFrame): Historical demand data
            forecast_days (int): Number of days to forecast
            
        Returns:
            dict: Forecast results
        """
        try:
            # Feature engineering
            df = demand_data.copy()
            df['lag_1'] = df['quantity_demanded'].shift(1)
            df['lag_7'] = df['quantity_demanded'].shift(7)
            df['lag_30'] = df['quantity_demanded'].shift(30)
            df['rolling_mean_7'] = df['quantity_demanded'].rolling(window=7).mean()
            df['rolling_std_7'] = df['quantity_demanded'].rolling(window=7).std()
            
            # Remove NaN values
            df = df.dropna()
            
            if len(df) < 50:
                print("Insufficient data for ML forecasting")
                return None
            
            # Prepare features and target
            feature_cols = ['day_of_week', 'month', 'quarter', 'lag_1', 'lag_7', 'lag_30', 
                          'rolling_mean_7', 'rolling_std_7']
            X = df[feature_cols]
            y = df['quantity_demanded']
            
            # Train model
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X, y)
            
            # Generate forecast
            last_date = df.index[-1]
            forecast_dates = pd.date_range(start=last_date + timedelta(days=1), 
                                         periods=forecast_days, freq='D')
            
            predictions = []
            current_data = df.iloc[-1].copy()
            
            for i in range(forecast_days):
                # Prepare features for next day
                next_date = forecast_dates[i]
                features = [
                    next_date.weekday() + 1,  # day_of_week
                    next_date.month,          # month
                    next_date.quarter,        # quarter
                    current_data['quantity_demanded'],  # lag_1
                    df['quantity_demanded'].iloc[-7] if len(df) >= 7 else 0,  # lag_7
                    df['quantity_demanded'].iloc[-30] if len(df) >= 30 else 0,  # lag_30
                    df['quantity_demanded'].tail(7).mean(),  # rolling_mean_7
                    df['quantity_demanded'].tail(7).std()    # rolling_std_7
                ]
                
                # Make prediction
                pred = model.predict([features])[0]
                predictions.append(max(0, pred))  # Ensure non-negative
                
                # Update current_data for next iteration
                current_data['quantity_demanded'] = pred
            
            # Calculate confidence level based on model performance
            train_pred = model.predict(X)
            mae = mean_absolute_error(y, train_pred)
            confidence_level = max(70, 100 - (mae / y.mean() * 100))
            
            return {
                'forecast': predictions,
                'confidence_level': min(95, confidence_level),
                'model_used': 'RandomForest',
                'mae': mae
            }
            
        except Exception as e:
            print(f"ML forecasting error: {e}")
            return None
    
    def calculate_reorder_points(self, ingredient_id, warehouse_id):
        """
        Calculate optimal reorder points based on demand patterns
        
        Args:
            ingredient_id (int): Ingredient ID
            warehouse_id (int): Warehouse ID
            
        Returns:
            dict: Reorder point recommendations
        """
        demand_data = self.get_demand_data(ingredient_id, warehouse_id, 90)
        
        if demand_data is None or demand_data.empty:
            return None
        
        # Calculate demand statistics
        daily_demand = demand_data['quantity_demanded']
        avg_daily_demand = daily_demand.mean()
        demand_std = daily_demand.std()
        
        # Calculate lead time (simplified - in real scenario, get from supplier data)
        lead_time_days = 7  # Default lead time
        
        # Safety stock calculation (2 standard deviations for 95% service level)
        safety_stock = 2 * demand_std * np.sqrt(lead_time_days)
        
        # Reorder point = (Average daily demand × Lead time) + Safety stock
        reorder_point = (avg_daily_demand * lead_time_days) + safety_stock
        
        # Maximum stock level (reorder point + economic order quantity)
        eoq = np.sqrt(2 * avg_daily_demand * 30)  # Simplified EOQ
        max_stock = reorder_point + eoq
        
        return {
            'reorder_point': round(reorder_point, 2),
            'safety_stock': round(safety_stock, 2),
            'max_stock': round(max_stock, 2),
            'avg_daily_demand': round(avg_daily_demand, 2),
            'lead_time_days': lead_time_days,
            'current_stock': round(daily_demand.iloc[-1], 2)  # Use last demand as current stock proxy
        }
    
    def save_forecast_results(self, ingredient_id, warehouse_id, forecast_results, forecast_days=30):
        """
        Save forecast results to database
        
        Args:
            ingredient_id (int): Ingredient ID
            warehouse_id (int): Warehouse ID
            forecast_results (dict): Forecast results
            forecast_days (int): Number of forecast days
        """
        if not forecast_results:
            return
        
        cursor = self.connection.cursor()
        
        try:
            # Clear existing forecasts for this ingredient/warehouse
            delete_query = """
            DELETE FROM forecast_results 
            WHERE ingredient_id = ? AND warehouse_id = ?
            """
            cursor.execute(delete_query, (ingredient_id, warehouse_id))
            
            # Insert new forecasts
            insert_query = """
            INSERT INTO forecast_results 
            (ingredient_id, warehouse_id, forecast_date, forecast_period_start, 
             forecast_period_end, predicted_demand, confidence_level, model_used)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            forecast_date = datetime.now().date()
            start_date = datetime.now().date() + timedelta(days=1)
            end_date = start_date + timedelta(days=forecast_days-1)
            
            for i, prediction in enumerate(forecast_results['forecast']):
                period_start = start_date + timedelta(days=i)
                period_end = period_start
                
                cursor.execute(insert_query, (
                    ingredient_id, warehouse_id, forecast_date,
                    period_start, period_end, prediction,
                    forecast_results['confidence_level'],
                    forecast_results['model_used']
                ))
            
            self.connection.commit()
            print(f"Forecast results saved for ingredient {ingredient_id}")
            
        except Exception as e:
            print(f"Error saving forecast results: {e}")
            self.connection.rollback()
        finally:
            cursor.close()
    
    def generate_supply_chain_report(self, warehouse_id):
        """
        Generate comprehensive supply chain forecasting report
        
        Args:
            warehouse_id (int): Warehouse ID
            
        Returns:
            dict: Supply chain report
        """
        # Get all ingredients for this warehouse
        query = """
        SELECT DISTINCT i.ingredient_id, i.ingredient_name, i.category
        FROM ingredients i
        JOIN inventory inv ON i.ingredient_id = inv.ingredient_id
        WHERE inv.warehouse_id = ?
        """
        
        ingredients_df = pd.read_sql(query, self.connection, params=[warehouse_id])
        
        report = {
            'warehouse_id': warehouse_id,
            'report_date': datetime.now().strftime('%Y-%m-%d'),
            'ingredients': []
        }
        
        for _, ingredient in ingredients_df.iterrows():
            ingredient_id = ingredient['ingredient_id']
            
            # Get demand data
            demand_data = self.get_demand_data(ingredient_id, warehouse_id)
            
            if demand_data is not None and not demand_data.empty:
                # Generate forecasts
                arima_forecast = self.forecast_demand_arima(demand_data)
                ml_forecast = self.forecast_demand_ml(demand_data)
                
                # Calculate reorder points
                reorder_info = self.calculate_reorder_points(ingredient_id, warehouse_id)
                
                # Choose best forecast (lower MAE)
                best_forecast = None
                if arima_forecast and ml_forecast:
                    if arima_forecast['mae'] < ml_forecast['mae']:
                        best_forecast = arima_forecast
                    else:
                        best_forecast = ml_forecast
                elif arima_forecast:
                    best_forecast = arima_forecast
                elif ml_forecast:
                    best_forecast = ml_forecast
                
                ingredient_report = {
                    'ingredient_id': ingredient_id,
                    'ingredient_name': ingredient['ingredient_name'],
                    'category': ingredient['category'],
                    'forecast': best_forecast,
                    'reorder_info': reorder_info,
                    'current_stock': demand_data['quantity_demanded'].iloc[-1] if not demand_data.empty else 0
                }
                
                report['ingredients'].append(ingredient_report)
        
        return report

# Example usage
if __name__ == "__main__":
    # Initialize forecasting system
    sc_forecasting = SupplyChainForecastingSQLite()
    sc_forecasting.connect_database()
    
    # Generate report for warehouse 1
    report = sc_forecasting.generate_supply_chain_report(warehouse_id=1)
    
    # Print report summary
    print(f"Supply Chain Report for Warehouse {report['warehouse_id']}")
    print(f"Report Date: {report['report_date']}")
    print(f"Number of Ingredients: {len(report['ingredients'])}")
    
    sc_forecasting.close_connection()
