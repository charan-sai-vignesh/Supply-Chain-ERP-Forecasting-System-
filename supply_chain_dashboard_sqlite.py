import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sqlite3
from supply_chain_sqlite import SupplyChainForecastingSQLite
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Supply Chain ERP Forecasting",
    page_icon="📊",
    layout="wide"
)

# Database path
DB_PATH = 'supply_chain_erp.db'

@st.cache_data
def load_warehouse_data():
    """Load warehouse information"""
    try:
        conn = sqlite3.connect(DB_PATH)
        query = "SELECT warehouse_id, warehouse_name, city FROM warehouses"
        df = pd.read_sql(query, conn)
        conn.close()
        return df
    except Exception as e:
        st.error(f"Database connection error: {e}")
        return pd.DataFrame()

@st.cache_data
def load_ingredient_data():
    """Load ingredient information"""
    try:
        conn = sqlite3.connect(DB_PATH)
        query = "SELECT ingredient_id, ingredient_name, category FROM ingredients"
        df = pd.read_sql(query, conn)
        conn.close()
        return df
    except Exception as e:
        st.error(f"Database connection error: {e}")
        return pd.DataFrame()

def main():
    st.title("📊 Supply Chain ERP Forecasting Dashboard")
    st.markdown("---")
    
    # Sidebar for filters
    st.sidebar.header("Filters")
    
    # Load data
    warehouses_df = load_warehouse_data()
    ingredients_df = load_ingredient_data()
    
    if warehouses_df.empty or ingredients_df.empty:
        st.error("Unable to load data. Please check database connection.")
        return
    
    # Warehouse selection
    warehouse_options = {f"{row['warehouse_name']} ({row['city']})": row['warehouse_id'] 
                       for _, row in warehouses_df.iterrows()}
    selected_warehouse = st.sidebar.selectbox("Select Warehouse", list(warehouse_options.keys()))
    warehouse_id = warehouse_options[selected_warehouse]
    
    # Ingredient selection
    ingredient_options = {f"{row['ingredient_name']} ({row['category']})": row['ingredient_id'] 
                         for _, row in ingredients_df.iterrows()}
    selected_ingredient = st.sidebar.selectbox("Select Ingredient", list(ingredient_options.keys()))
    ingredient_id = ingredient_options[selected_ingredient]
    
    # Forecast period
    forecast_days = st.sidebar.slider("Forecast Period (days)", 7, 90, 30)
    
    # Initialize forecasting system
    sc_forecasting = SupplyChainForecastingSQLite(DB_PATH)
    
    try:
        sc_forecasting.connect_database()
        
        # Main content tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Demand Forecasting", "📦 Inventory Management", "🏭 Supplier Performance", "📊 Analytics"])
        
        with tab1:
            st.header("Demand Forecasting")
            
            # Get demand data
            demand_data = sc_forecasting.get_demand_data(ingredient_id, warehouse_id)
            
            if demand_data is not None and not demand_data.empty:
                # Generate forecasts
                with st.spinner("Generating forecasts..."):
                    arima_forecast = sc_forecasting.forecast_demand_arima(demand_data, forecast_days)
                    ml_forecast = sc_forecasting.forecast_demand_ml(demand_data, forecast_days)
                
                # Choose best forecast
                best_forecast = None
                forecast_name = ""
                if arima_forecast and ml_forecast:
                    if arima_forecast['mae'] < ml_forecast['mae']:
                        best_forecast = arima_forecast
                        forecast_name = "ARIMA"
                    else:
                        best_forecast = ml_forecast
                        forecast_name = "Random Forest"
                elif arima_forecast:
                    best_forecast = arima_forecast
                    forecast_name = "ARIMA"
                elif ml_forecast:
                    best_forecast = ml_forecast
                    forecast_name = "Random Forest"
                
                if best_forecast:
                    # Create forecast visualization
                    historical_data = demand_data['quantity_demanded'].tail(90)  # Last 90 days
                    forecast_dates = pd.date_range(start=historical_data.index[-1] + timedelta(days=1), 
                                                 periods=forecast_days, freq='D')
                    
                    # Create plot
                    fig = go.Figure()
                    
                    # Historical data
                    fig.add_trace(go.Scatter(
                        x=historical_data.index,
                        y=historical_data.values,
                        mode='lines',
                        name='Historical Demand',
                        line=dict(color='blue', width=2)
                    ))
                    
                    # Forecast
                    fig.add_trace(go.Scatter(
                        x=forecast_dates,
                        y=best_forecast['forecast'],
                        mode='lines',
                        name=f'Forecast ({forecast_name})',
                        line=dict(color='red', width=2, dash='dash')
                    ))
                    
                    # Confidence intervals if available
                    if 'confidence_intervals' in best_forecast:
                        conf_int = best_forecast['confidence_intervals']
                        fig.add_trace(go.Scatter(
                            x=forecast_dates,
                            y=conf_int[:, 1],
                            mode='lines',
                            line=dict(width=0),
                            showlegend=False,
                            hoverinfo='skip'
                        ))
                        fig.add_trace(go.Scatter(
                            x=forecast_dates,
                            y=conf_int[:, 0],
                            mode='lines',
                            line=dict(width=0),
                            fill='tonexty',
                            fillcolor='rgba(255,0,0,0.2)',
                            name='Confidence Interval',
                            hoverinfo='skip'
                        ))
                    
                    fig.update_layout(
                        title=f"Demand Forecast for {selected_ingredient}",
                        xaxis_title="Date",
                        yaxis_title="Quantity Demanded",
                        hovermode='x unified'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Forecast metrics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Model Used", forecast_name)
                    with col2:
                        st.metric("Confidence Level", f"{best_forecast['confidence_level']:.1f}%")
                    with col3:
                        st.metric("MAE", f"{best_forecast['mae']:.2f}")
                    with col4:
                        avg_forecast = np.mean(best_forecast['forecast'])
                        st.metric("Avg Forecast", f"{avg_forecast:.2f}")
                else:
                    st.error("Unable to generate forecast. Please check data availability.")
            else:
                st.warning("No demand data available for the selected ingredient and warehouse.")
        
        with tab2:
            st.header("Inventory Management")
            
            # Get reorder point calculations
            reorder_info = sc_forecasting.calculate_reorder_points(ingredient_id, warehouse_id)
            
            if reorder_info:
                # Current inventory status
                st.subheader("Current Inventory Status")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Current Stock", f"{reorder_info['current_stock']:.2f}")
                with col2:
                    st.metric("Reorder Point", f"{reorder_info['reorder_point']:.2f}")
                with col3:
                    st.metric("Safety Stock", f"{reorder_info['safety_stock']:.2f}")
                with col4:
                    st.metric("Max Stock", f"{reorder_info['max_stock']:.2f}")
                
                # Stock status indicator
                current_stock = reorder_info['current_stock']
                reorder_point = reorder_info['reorder_point']
                
                if current_stock <= reorder_point:
                    st.error("⚠️ REORDER REQUIRED - Stock is at or below reorder point!")
                elif current_stock <= reorder_point * 1.2:
                    st.warning("⚠️ LOW STOCK - Consider reordering soon")
                else:
                    st.success("✅ Stock levels are adequate")
                
                # Inventory level visualization
                fig = go.Figure()
                
                # Add horizontal lines for key levels
                fig.add_hline(y=reorder_info['reorder_point'], line_dash="dash", 
                             line_color="orange", annotation_text="Reorder Point")
                fig.add_hline(y=reorder_info['safety_stock'], line_dash="dot", 
                             line_color="red", annotation_text="Safety Stock")
                fig.add_hline(y=reorder_info['max_stock'], line_dash="dash", 
                             line_color="green", annotation_text="Max Stock")
                
                # Current stock bar
                fig.add_trace(go.Bar(
                    x=['Current Stock'],
                    y=[current_stock],
                    name='Current Stock',
                    marker_color='blue'
                ))
                
                fig.update_layout(
                    title="Inventory Level Status",
                    yaxis_title="Quantity",
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Unable to calculate reorder points. Please check data availability.")
        
        with tab3:
            st.header("Supplier Performance")
            
            # Get supplier performance data
            try:
                conn = sqlite3.connect(DB_PATH)
                
                # Get suppliers for this ingredient
                supplier_query = """
                SELECT DISTINCT s.supplier_id, s.supplier_name, si.quality_score, si.lead_time_days
                FROM suppliers s
                JOIN supplier_ingredients si ON s.supplier_id = si.supplier_id
                WHERE si.ingredient_id = ? AND s.is_active = 1
                ORDER BY si.quality_score DESC
                """
                suppliers_df = pd.read_sql(supplier_query, conn, params=[ingredient_id])
                
                if not suppliers_df.empty:
                    st.subheader("Available Suppliers")
                    
                    # Display supplier performance table
                    st.dataframe(suppliers_df, use_container_width=True)
                    
                    # Performance metrics over time
                    performance_query = """
                    SELECT sp.metric_date, sp.overall_score, s.supplier_name
                    FROM supplier_performance sp
                    JOIN suppliers s ON sp.supplier_id = s.supplier_id
                    JOIN supplier_ingredients si ON s.supplier_id = si.supplier_id
                    WHERE si.ingredient_id = ?
                    AND sp.metric_date >= date('now', '-90 days')
                    ORDER BY sp.metric_date
                    """
                    performance_df = pd.read_sql(performance_query, conn, params=[ingredient_id])
                    
                    if not performance_df.empty:
                        # Performance trend chart
                        fig = px.line(performance_df, x='metric_date', y='overall_score', 
                                    color='supplier_name', title='Supplier Performance Over Time')
                        fig.update_layout(xaxis_title="Date", yaxis_title="Overall Score")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No performance data available for the selected ingredient.")
                else:
                    st.warning("No suppliers found for the selected ingredient.")
                
                conn.close()
                
            except Exception as e:
                st.error(f"Error loading supplier data: {e}")
        
        with tab4:
            st.header("Analytics & Insights")
            
            try:
                conn = sqlite3.connect(DB_PATH)
                
                # Demand trends by category
                category_query = """
                SELECT i.category, AVG(dh.quantity_demanded) as avg_demand
                FROM demand_history dh
                JOIN ingredients i ON dh.ingredient_id = i.ingredient_id
                WHERE dh.warehouse_id = ?
                AND dh.demand_date >= date('now', '-30 days')
                GROUP BY i.category
                ORDER BY avg_demand DESC
                """
                category_df = pd.read_sql(category_query, conn, params=[warehouse_id])
                
                if not category_df.empty:
                    st.subheader("Demand by Category (Last 30 Days)")
                    fig = px.bar(category_df, x='category', y='avg_demand', 
                               title='Average Daily Demand by Ingredient Category')
                    fig.update_layout(xaxis_title="Category", yaxis_title="Average Demand")
                    st.plotly_chart(fig, use_container_width=True)
                
                # Top ingredients by demand
                top_ingredients_query = """
                SELECT i.ingredient_name, SUM(dh.quantity_demanded) as total_demand
                FROM demand_history dh
                JOIN ingredients i ON dh.ingredient_id = i.ingredient_id
                WHERE dh.warehouse_id = ?
                AND dh.demand_date >= date('now', '-30 days')
                GROUP BY i.ingredient_name
                ORDER BY total_demand DESC
                LIMIT 10
                """
                top_ingredients_df = pd.read_sql(top_ingredients_query, conn, params=[warehouse_id])
                
                if not top_ingredients_df.empty:
                    st.subheader("Top 10 Ingredients by Demand (Last 30 Days)")
                    fig = px.bar(top_ingredients_df, x='total_demand', y='ingredient_name', 
                               orientation='h', title='Total Demand by Ingredient')
                    fig.update_layout(xaxis_title="Total Demand", yaxis_title="Ingredient")
                    st.plotly_chart(fig, use_container_width=True)
                
                conn.close()
                
            except Exception as e:
                st.error(f"Error loading analytics data: {e}")
        
        sc_forecasting.close_connection()
        
    except Exception as e:
        st.error(f"Error connecting to database: {e}")

if __name__ == "__main__":
    main()
