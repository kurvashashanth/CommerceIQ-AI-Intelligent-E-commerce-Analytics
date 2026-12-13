"""
CommerceIQ: Intelligent E-commerce Analytics Platform
Combines Machine Learning, Generative AI, and Agentic AI for e-commerce insights.
"""

import os
import json
import asyncio
import pickle
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import xgboost as xgb
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from fastapi.responses import Response
from dotenv import load_dotenv
import openai

load_dotenv()

app = FastAPI(
    title="CommerceIQ",
    description="Intelligent E-commerce Analytics Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///commerceiq.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

PREDICTIONS_MADE = Counter('commerceiq_predictions_total', 'Total predictions', ['type'])
ANALYTICS_QUERIES = Counter('commerceiq_analytics_queries_total', 'Analytics queries', ['type'])
LATENCY = Histogram('commerceiq_latency_seconds', 'API latency', ['endpoint'])
REVENUE_TRACKED = Gauge('commerceiq_revenue_total', 'Total revenue tracked')
MODEL_ACCURACY = Gauge('commerceiq_model_accuracy', 'Model accuracy', ['model'])


class Product(Base):
    __tablename__ = "products"
    id = Column(Integer, primary_key=True, index=True)
    sku = Column(String(50), unique=True, index=True)
    name = Column(String(200))
    category = Column(String(50), index=True)
    brand = Column(String(100))
    price = Column(Float)
    cost = Column(Float)
    description = Column(Text)
    attributes = Column(JSON)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.now)


class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True, index=True)
    order_number = Column(String(50), unique=True, index=True)
    customer_id = Column(Integer, index=True)
    order_date = Column(DateTime, index=True)
    status = Column(String(20))
    subtotal = Column(Float)
    tax = Column(Float)
    shipping = Column(Float)
    total = Column(Float)
    discount = Column(Float, default=0)
    payment_method = Column(String(20))
    items = relationship("OrderItem", back_populates="order")


class OrderItem(Base):
    __tablename__ = "order_items"
    id = Column(Integer, primary_key=True, index=True)
    order_id = Column(Integer, ForeignKey("orders.id"))
    product_id = Column(Integer, ForeignKey("products.id"))
    quantity = Column(Integer)
    unit_price = Column(Float)
    discount = Column(Float, default=0)
    order = relationship("Order", back_populates="items")
    product = relationship("Product")


class Customer(Base):
    __tablename__ = "customers"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(100), unique=True, index=True)
    name = Column(String(100))
    segment = Column(String(20))
    first_purchase = Column(DateTime)
    last_purchase = Column(DateTime)
    total_orders = Column(Integer, default=0)
    total_spent = Column(Float, default=0)
    churn_risk = Column(Float, default=0)
    ltv = Column(Float, default=0)


class Inventory(Base):
    __tablename__ = "inventory"
    id = Column(Integer, primary_key=True, index=True)
    product_id = Column(Integer, ForeignKey("products.id"))
    quantity = Column(Integer)
    reorder_point = Column(Integer)
    warehouse = Column(String(50))
    updated_at = Column(DateTime, default=datetime.now)
    product = relationship("Product")


@dataclass
class ForecastResult:
    product_id: int
    horizon_days: int
    predictions: List[Dict[str, Any]]
    model_used: str
    metrics: Dict[str, float]
    confidence_interval: List[Dict[str, Any]]


class ForecastRequest(BaseModel):
    product_id: int
    horizon_days: int = Field(default=30, ge=1, le=365)
    model: str = "auto"


class PricingRequest(BaseModel):
    product_id: int
    current_price: float
    competitor_prices: Optional[List[float]] = None
    demand_factor: float = 1.0


class CustomerSegmentRequest(BaseModel):
    n_clusters: int = 5
    features: List[str] = ["recency", "frequency", "monetary"]


class ChurnPredictionRequest(BaseModel):
    customer_id: Optional[int] = None
    all_customers: bool = True


class AIInsightRequest(BaseModel):
    question: str
    context: Optional[Dict[str, Any]] = None


class ABTestRequest(BaseModel):
    test_name: str
    variant_a: Dict[str, Any]
    variant_b: Dict[str, Any]
    metric: str = "conversion_rate"
    days: int = 14


demand_model = None
demand_scaler = StandardScaler()
churn_model = None
MODEL_PATH = "models/commerceiq_models.pkl"


def generate_synthetic_data(n_orders: int = 10000) -> tuple:
    np.random.seed(42)

    products = []
    categories = ["electronics", "clothing", "home", "beauty", "sports", "books"]
    for i in range(100):
        products.append({
            "id": i + 1,
            "sku": f"SKU-{i+1:05d}",
            "name": f"Product {i+1}",
            "category": np.random.choice(categories),
            "brand": f"Brand {np.random.randint(1, 20)}",
            "price": round(np.random.uniform(10, 500), 2),
            "cost": 0
        })
    for p in products:
        p["cost"] = round(p["price"] * np.random.uniform(0.4, 0.7), 2)

    customers = []
    segments = ["new", "regular", "loyal", "vip"]
    for i in range(1000):
        customers.append({
            "id": i + 1,
            "email": f"customer{i+1}@email.com",
            "name": f"Customer {i+1}",
            "segment": np.random.choice(segments, p=[0.2, 0.4, 0.3, 0.1]),
        })

    orders = []
    for i in range(n_orders):
        customer = np.random.choice(customers)
        order_date = datetime.now() - timedelta(
            days=np.random.randint(0, 365),
            hours=np.random.randint(0, 24)
        )
        n_items = np.random.randint(1, 5)
        order_products = np.random.choice(products, n_items, replace=False)
        subtotal = sum(p["price"] * np.random.randint(1, 3) for p in order_products)

        orders.append({
            "id": i + 1,
            "order_number": f"ORD-{i+1:06d}",
            "customer_id": customer["id"],
            "order_date": order_date,
            "status": np.random.choice(["completed", "shipped", "pending", "cancelled"], p=[0.7, 0.15, 0.1, 0.05]),
            "subtotal": round(subtotal, 2),
            "tax": round(subtotal * 0.08, 2),
            "shipping": round(np.random.uniform(5, 20), 2),
            "total": round(subtotal * 1.08 + np.random.uniform(5, 20), 2),
            "discount": round(np.random.uniform(0, subtotal * 0.2), 2),
            "payment_method": np.random.choice(["card", "paypal", "cod"], p=[0.6, 0.3, 0.1])
        })

    return products, customers, orders


def train_demand_forecast_model(orders: List[Dict]) -> Any:
    df = pd.DataFrame(orders)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["date"] = df["order_date"].dt.date

    daily = df.groupby("date").agg({
        "total": "sum",
        "order_number": "count"
    }).reset_index()
    daily.columns = ["date", "revenue", "order_count"]
    daily = daily.sort_values("date").fillna(0)

    daily["day_of_week"] = pd.to_datetime(daily["date"]).dt.dayofweek
    daily["day"] = pd.to_datetime(daily["date"]).dt.day
    daily["month"] = pd.to_datetime(daily["date"]).dt.month
    daily["is_weekend"] = daily["day_of_week"].isin([5, 6]).astype(int)

    for lag in [1, 7, 14, 30]:
        daily[f"revenue_lag_{lag}"] = daily["revenue"].shift(lag).fillna(0)

    daily["revenue_ma_7"] = daily["revenue"].rolling(7).mean().fillna(0)
    daily["revenue_ma_30"] = daily["revenue"].rolling(30).mean().fillna(0)

    features = ["day_of_week", "day", "month", "is_weekend",
                "revenue_lag_1", "revenue_lag_7", "revenue_lag_14", "revenue_lag_30",
                "revenue_ma_7", "revenue_ma_30"]

    X = daily[features].values
    y = daily["revenue"].values

    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=42
    )
    model.fit(X, y)

    y_pred = model.predict(X)
    metrics = {
        "mae": float(mean_absolute_error(y, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
        "r2": float(r2_score(y, y_pred))
    }

    return model, features, metrics


def forecast_demand(orders: List[Dict], horizon_days: int) -> tuple:
    df = pd.DataFrame(orders)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["date"] = pd.to_datetime(df["order_date"].dt.date)

    daily = df.groupby("date")["total"].sum().reset_index()
    daily = daily.sort_values("date").set_index("date")

    ts = daily["total"].asfreq("D").fillna(0)

    try:
        model = ExponentialSmoothing(
            ts,
            seasonal_periods=7,
            trend="add",
            seasonal="add"
        ).fit()
        forecast = model.forecast(horizon_days)
        model_name = "holt_winters"
    except:
        model = ARIMA(ts, order=(5, 1, 2)).fit()
        forecast = model.forecast(horizon_days)
        model_name = "arima"

    predictions = []
    for date, value in forecast.items():
        predictions.append({
            "date": date.isoformat(),
            "predicted_revenue": float(max(0, value))
        })

    return predictions, model_name


def calculate_rfm(orders: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(orders)
    df["order_date"] = pd.to_datetime(df["order_date"])

    rfm = df.groupby("customer_id").agg({
        "order_date": lambda x: (datetime.now() - x.max()).days,
        "order_number": "count",
        "total": "sum"
    }).reset_index()

    rfm.columns = ["customer_id", "recency", "frequency", "monetary"]

    rfm["r_score"] = pd.qcut(rfm["recency"], 4, labels=[4, 3, 2, 1])
    rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4])
    rfm["m_score"] = pd.qcut(rfm["monetary"], 4, labels=[1, 2, 3, 4])

    rfm["rfm_score"] = (
        rfm["r_score"].astype(str) +
        rfm["f_score"].astype(str) +
        rfm["m_score"].astype(str)
    )

    return rfm


def predict_churn(features: pd.DataFrame) -> np.ndarray:
    global churn_model

    if churn_model is None:
        churn_model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=42
        )

    churn_scores = 1 / (1 + np.exp(
        -(0.02 * features["recency"] - 0.1 * features["frequency"] - 0.0001 * features["monetary"] + 2)
    ))

    return churn_scores.values


async def generate_ai_insight(question: str, context: Dict[str, Any]) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "OpenAI API not configured"

    client = openai.AsyncOpenAI(api_key=api_key)

    system_prompt = """You are an e-commerce analytics expert. Analyze the provided data and answer the question
    with actionable business insights. Consider revenue, customer behavior, inventory, and growth opportunities."""

    user_prompt = f"""Question: {question}

Context Data:
{json.dumps(context, indent=2, default=str)}

Provide a comprehensive, data-driven answer with specific recommendations."""

    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=1000
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("CommerceIQ started")
    yield
    print("CommerceIQ stopped")


app = FastAPI(
    title="CommerceIQ",
    description="Intelligent E-commerce Analytics Platform",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "name": "CommerceIQ",
        "version": "1.0.0",
        "description": "Intelligent E-commerce Analytics Platform",
        "capabilities": [
            "demand_forecasting",
            "customer_segmentation",
            "churn_prediction",
            "dynamic_pricing",
            "ai_insights",
            "ab_testing"
        ],
        "endpoints": {
            "analytics": "/api/analytics",
            "forecast": "/api/forecast",
            "customers": "/api/customers",
            "pricing": "/api/pricing",
            "insights": "/api/insights",
            "upload": "/api/data/upload"
        }
    }


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type="text/plain")


@app.get("/api/analytics/overview")
async def analytics_overview():
    db = SessionLocal()
    try:
        total_orders = db.query(Order).count()
        total_revenue = db.query(Order).filter(Order.status == "completed").with_entities(
            Order.total
        ).all()
        total_revenue = sum(r[0] for r in total_revenue) if total_revenue else 0

        total_customers = db.query(Customer).count()
        total_products = db.query(Product).count()

        ANALYTICS_QUERIES.labels(type="overview").inc()

        return {
            "total_orders": total_orders,
            "total_revenue": round(total_revenue, 2),
            "total_customers": total_customers,
            "total_products": total_products,
            "avg_order_value": round(total_revenue / max(total_orders, 1), 2),
            "generated_at": datetime.now().isoformat()
        }
    finally:
        db.close()


@app.get("/api/analytics/sales")
async def sales_analytics(days: int = 30):
    db = SessionLocal()
    try:
        cutoff = datetime.now() - timedelta(days=days)
        orders = db.query(Order).filter(
            Order.order_date >= cutoff,
            Order.status == "completed"
        ).all()

        df = pd.DataFrame([{
            "date": o.order_date.date().isoformat(),
            "revenue": o.total,
            "orders": 1
        } for o in orders])

        if df.empty:
            return {"message": "No data for period", "sales": []}

        daily = df.groupby("date").agg({
            "revenue": "sum",
            "orders": "sum"
        }).reset_index().sort_values("date")

        ANALYTICS_QUERIES.labels(type="sales").inc()

        return {
            "period_days": days,
            "total_revenue": round(daily["revenue"].sum(), 2),
            "total_orders": int(daily["orders"].sum()),
            "daily_sales": daily.to_dict("records"),
            "avg_daily_revenue": round(daily["revenue"].mean(), 2)
        }
    finally:
        db.close()


@app.get("/api/analytics/products")
async def product_analytics(limit: int = 20):
    db = SessionLocal()
    try:
        items = db.query(OrderItem, Product).join(Product).all()

        df = pd.DataFrame([{
            "product_id": item.Product.id,
            "name": item.Product.name,
            "category": item.Product.category,
            "revenue": item.OrderItem.unit_price * item.OrderItem.quantity,
            "units": item.OrderItem.quantity
        } for item in items])

        if df.empty:
            return {"top_products": [], "by_category": {}}

        product_summary = df.groupby(["product_id", "name", "category"]).agg({
            "revenue": "sum",
            "units": "sum"
        }).reset_index().sort_values("revenue", ascending=False)

        category_summary = df.groupby("category").agg({
            "revenue": "sum",
            "units": "sum"
        }).reset_index().sort_values("revenue", ascending=False)

        ANALYTICS_QUERIES.labels(type="products").inc()

        return {
            "top_products": product_summary.head(limit).to_dict("records"),
            "by_category": category_summary.to_dict("records")
        }
    finally:
        db.close()


@app.post("/api/forecast")
async def forecast(request: ForecastRequest):
    db = SessionLocal()
    try:
        orders = db.query(Order).filter(Order.status == "completed").all()

        if len(orders) < 30:
            raise HTTPException(400, "Insufficient order data for forecasting")

        orders_data = [{
            "order_date": o.order_date.isoformat(),
            "total": o.total
        } for o in orders]

        predictions, model_used = forecast_demand(orders_data, request.horizon_days)

        PREDICTIONS_MADE.labels(type="demand").inc()

        return {
            "product_id": request.product_id,
            "horizon_days": request.horizon_days,
            "model_used": model_used,
            "predictions": predictions,
            "generated_at": datetime.now().isoformat()
        }
    finally:
        db.close()


@app.get("/api/customers/segments")
async def customer_segments():
    db = SessionLocal()
    try:
        orders = db.query(Order).filter(Order.status == "completed").all()

        if not orders:
            return {"segments": [], "rfm_distribution": {}}

        orders_data = [{
            "customer_id": o.customer_id,
            "order_date": o.order_date.isoformat(),
            "order_number": o.order_number,
            "total": o.total
        } for o in orders]

        rfm = calculate_rfm(orders_data)

        def segment_label(row):
            r, f, m = int(row["r_score"]), int(row["f_score"]), int(row["m_score"])
            if r >= 3 and f >= 3 and m >= 3:
                return "Champions"
            elif r >= 3 and f >= 2:
                return "Loyal Customers"
            elif r >= 3 and f <= 2:
                return "New Customers"
            elif r <= 2 and f >= 3:
                return "At Risk"
            elif r <= 2 and f <= 2:
                return "Lost Customers"
            return "Needs Attention"

        rfm["segment"] = rfm.apply(segment_label, axis=1)

        segment_summary = rfm.groupby("segment").agg({
            "customer_id": "count",
            "monetary": "mean",
            "frequency": "mean",
            "recency": "mean"
        }).reset_index()
        segment_summary.columns = ["segment", "count", "avg_monetary", "avg_frequency", "avg_recency"]

        ANALYTICS_QUERIES.labels(type="segments").inc()

        return {
            "segments": segment_summary.to_dict("records"),
            "rfm_sample": rfm.head(20).to_dict("records")
        }
    finally:
        db.close()


@app.post("/api/customers/churn")
async def churn_prediction(request: ChurnPredictionRequest):
    db = SessionLocal()
    try:
        orders = db.query(Order).filter(Order.status == "completed").all()

        if not orders:
            raise HTTPException(400, "No order data")

        orders_data = [{
            "customer_id": o.customer_id,
            "order_date": o.order_date.isoformat(),
            "order_number": o.order_number,
            "total": o.total
        } for o in orders]

        rfm = calculate_rfm(orders_data)
        rfm["churn_risk"] = predict_churn(rfm)

        high_risk = rfm[rfm["churn_risk"] > 0.7].sort_values("churn_risk", ascending=False)

        PREDICTIONS_MADE.labels(type="churn").inc()

        return {
            "high_risk_customers": high_risk.head(20)[["customer_id", "recency", "frequency", "monetary", "churn_risk"]].to_dict("records"),
            "avg_churn_risk": round(rfm["churn_risk"].mean(), 3),
            "customers_at_risk": int((rfm["churn_risk"] > 0.7).sum()),
            "total_customers": len(rfm)
        }
    finally:
        db.close()


@app.post("/api/pricing/optimize")
async def pricing_optimization(request: PricingRequest):
    db = SessionLocal()
    try:
        product = db.query(Product).filter(Product.id == request.product_id).first()
        if not product:
            raise HTTPException(404, "Product not found")

        margin = product.price - product.cost
        margin_pct = margin / product.price if product.price else 0

        competitor_avg = np.mean(request.competitor_prices) if request.competitor_prices else product.price

        price_position = product.price / competitor_avg if competitor_avg else 1.0

        elasticity = -1.5
        price_change = 0.0

        if price_position > 1.1:
            price_change = -0.05
        elif price_position < 0.9:
            price_change = 0.03
        else:
            price_change = 0.0

        adjusted_price = product.price * (1 + price_change) * request.demand_factor
        projected_margin = adjusted_price - product.cost

        PREDICTIONS_MADE.labels(type="pricing").inc()

        return {
            "product_id": request.product_id,
            "product_name": product.name,
            "current_price": product.price,
            "recommended_price": round(adjusted_price, 2),
            "price_change_pct": round(price_change * 100, 2),
            "current_margin_pct": round(margin_pct * 100, 2),
            "projected_margin": round(projected_margin, 2),
            "competitor_avg_price": round(competitor_avg, 2),
            "price_position": round(price_position, 2),
            "elasticity_estimate": elasticity,
            "reasoning": [
                f"Price position vs competitors: {price_position:.2f}x",
                f"Current margin: {margin_pct*100:.1f}%",
                f"Recommended adjustment: {price_change*100:+.1f}%"
            ]
        }
    finally:
        db.close()


@app.get("/api/inventory/health")
async def inventory_health():
    db = SessionLocal()
    try:
        inventory = db.query(Inventory, Product).join(Product).all()

        items = []
        for inv, product in inventory:
            status = "healthy"
            if inv.quantity <= inv.reorder_point * 0.5:
                status = "critical"
            elif inv.quantity <= inv.reorder_point:
                status = "low"

            days_of_stock = inv.quantity / max(1, inv.reorder_point / 7)

            items.append({
                "product_id": product.id,
                "product_name": product.name,
                "sku": product.sku,
                "quantity": inv.quantity,
                "reorder_point": inv.reorder_point,
                "status": status,
                "days_of_stock": round(days_of_stock, 1),
                "warehouse": inv.warehouse
            })

        items.sort(key=lambda x: x["quantity"] / max(x["reorder_point"], 1))

        ANALYTICS_QUERIES.labels(type="inventory").inc()

        return {
            "items": items[:50],
            "summary": {
                "total_skus": len(items),
                "critical": sum(1 for i in items if i["status"] == "critical"),
                "low": sum(1 for i in items if i["status"] == "low"),
                "healthy": sum(1 for i in items if i["status"] == "healthy")
            }
        }
    finally:
        db.close()


@app.post("/api/insights")
async def ai_insights(request: AIInsightRequest):
    db = SessionLocal()
    try:
        total_orders = db.query(Order).count()
        total_revenue = db.query(Order).with_entities(Order.total).all()
        total_revenue = sum(r[0] for r in total_revenue) if total_revenue else 0
        total_customers = db.query(Customer).count()

        context = {
            "total_orders": total_orders,
            "total_revenue": round(total_revenue, 2),
            "total_customers": total_customers,
            "avg_order_value": round(total_revenue / max(total_orders, 1), 2),
            **(request.context or {})
        }

        insight = await generate_ai_insight(request.question, context)

        ANALYTICS_QUERIES.labels(type="ai_insights").inc()

        return {
            "question": request.question,
            "insight": insight,
            "context_used": context,
            "generated_at": datetime.now().isoformat()
        }
    finally:
        db.close()


@app.post("/api/data/upload")
async def upload_data(file: UploadFile = File(...)):
    df = pd.read_csv(file.file)

    db = SessionLocal()
    try:
        uploaded = 0
        for _, row in df.iterrows():
            if "order_number" in df.columns:
                order = Order(
                    order_number=str(row.get("order_number", f"ORD-{uploaded}")),
                    customer_id=int(row.get("customer_id", 1)),
                    order_date=pd.to_datetime(row.get("order_date", datetime.now())),
                    status=str(row.get("status", "completed")),
                    subtotal=float(row.get("subtotal", 0)),
                    tax=float(row.get("tax", 0)),
                    shipping=float(row.get("shipping", 0)),
                    total=float(row.get("total", 0)),
                    discount=float(row.get("discount", 0)),
                    payment_method=str(row.get("payment_method", "card"))
                )
                db.add(order)
                uploaded += 1

        db.commit()
        return {"message": f"Uploaded {uploaded} records", "columns": list(df.columns)}
    finally:
        db.close()


@app.get("/api/dashboard/summary")
async def dashboard_summary():
    db = SessionLocal()
    try:
        orders_today = db.query(Order).filter(
            Order.order_date >= datetime.now().replace(hour=0, minute=0, second=0)
        ).count()

        revenue_today = db.query(Order).filter(
            Order.order_date >= datetime.now().replace(hour=0, minute=0, second=0),
            Order.status == "completed"
        ).with_entities(Order.total).all()
        revenue_today = sum(r[0] for r in revenue_today) if revenue_today else 0

        return {
            "orders_today": orders_today,
            "revenue_today": round(revenue_today, 2),
            "pending_orders": db.query(Order).filter(Order.status == "pending").count(),
            "low_stock_items": db.query(Inventory).filter(
                Inventory.quantity <= Inventory.reorder_point
            ).count(),
            "timestamp": datetime.now().isoformat()
        }
    finally:
        db.close()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8008)
