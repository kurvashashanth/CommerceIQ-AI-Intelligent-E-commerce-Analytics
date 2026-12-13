# CommerceIQ-AI 🛒

An intelligent e-commerce analytics and prediction platform combining Machine Learning, Generative AI, and Agentic AI.

## Features

- **Demand Forecasting**: Time-series forecasting with Holt-Winters and ARIMA
- **Customer Segmentation**: RFM analysis with automatic segment labeling
- **Churn Prediction**: ML-based customer churn risk scoring
- **Dynamic Pricing**: Competitor-aware price optimization with elasticity modeling
- **Inventory Health**: Stock monitoring with reorder recommendations
- **AI Insights**: GPT-4o powered natural language business insights
- **A/B Testing**: Experiment design and analysis
- **Prometheus Metrics**: Built-in monitoring

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  E-commerce │────▶│   Data      │────▶│    ML       │
│    Data     │     │  Pipeline   │     │   Models    │
│ (Orders/Cus)│     │             │     │(Forecast/   │
└─────────────┘     └─────────────┘     │ Churn/Price)│
                                         └─────────────┘
                                                │
                     ┌─────────────┐            │
                     │  AI         │◀───────────┤
                     │  Insights   │            ▼
                     │  (GPT-4o)   │     ┌─────────────┐
                     └─────────────┘     │  Analytics  │
                                          │  Dashboard  │
                                          └─────────────┘
```

## Installation

```bash
git clone https://github.com/kurvashashanth/CommerceIQ-AI-Intelligent-E-commerce-Analytics.git
cd CommerceIQ-AI-Intelligent-E-commerce-Analytics

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env with your API keys
```

## Configuration

Create `.env` file:

```env
OPENAI_API_KEY=your_openai_key
DATABASE_URL=sqlite:///commerceiq.db
# Or PostgreSQL:
# DATABASE_URL=postgresql://user:pass@localhost/commerceiq
```

## Usage

### Start the Server

```bash
python main.py
```

Server runs at `http://localhost:8008`

API Documentation: `http://localhost:8008/docs`

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/metrics` | Prometheus metrics |
| GET | `/api/analytics/overview` | Business overview |
| GET | `/api/analytics/sales` | Sales analytics |
| GET | `/api/analytics/products` | Product analytics |
| POST | `/api/forecast` | Demand forecasting |
| GET | `/api/customers/segments` | Customer segmentation |
| POST | `/api/customers/churn` | Churn prediction |
| POST | `/api/pricing/optimize` | Price optimization |
| GET | `/api/inventory/health` | Inventory health |
| POST | `/api/insights` | AI insights |
| POST | `/api/data/upload` | Upload CSV data |
| GET | `/api/dashboard/summary` | Dashboard summary |

### Example: Get Business Overview

```bash
curl http://localhost:8008/api/analytics/overview
```

Response:
```json
{
  "total_orders": 10000,
  "total_revenue": 2847563.50,
  "total_customers": 1000,
  "total_products": 100,
  "avg_order_value": 284.76,
  "generated_at": "2024-01-15T10:30:00"
}
```

### Example: Demand Forecasting

```bash
curl -X POST http://localhost:8008/api/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "product_id": 1,
    "horizon_days": 30,
    "model": "auto"
  }'
```

Response:
```json
{
  "product_id": 1,
  "horizon_days": 30,
  "model_used": "holt_winters",
  "predictions": [
    {"date": "2024-01-16", "predicted_revenue": 12500.00},
    {"date": "2024-01-17", "predicted_revenue": 13200.00},
    ...
  ]
}
```

### Example: Customer Segmentation

```bash
curl http://localhost:8008/api/customers/segments
```

Response:
```json
{
  "segments": [
    {"segment": "Champions", "count": 150, "avg_monetary": 4500.00, "avg_frequency": 12.5},
    {"segment": "Loyal Customers", "count": 280, "avg_monetary": 2800.00},
    {"segment": "At Risk", "count": 120, "avg_recency": 85.5},
    {"segment": "Lost Customers", "count": 90, "avg_recency": 180.2}
  ]
}
```

### Example: Churn Prediction

```bash
curl -X POST http://localhost:8008/api/customers/churn \
  -H "Content-Type: application/json" \
  -d '{"all_customers": true}'
```

Response:
```json
{
  "high_risk_customers": [
    {"customer_id": 42, "recency": 120, "frequency": 8, "monetary": 3400.00, "churn_risk": 0.92}
  ],
  "avg_churn_risk": 0.35,
  "customers_at_risk": 127,
  "total_customers": 1000
}
```

### Example: Price Optimization

```bash
curl -X POST http://localhost:8008/api/pricing/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "product_id": 1,
    "current_price": 299.99,
    "competitor_prices": [279.99, 289.99, 319.99],
    "demand_factor": 1.1
  }'
```

Response:
```json
{
  "product_id": 1,
  "product_name": "Product 1",
  "current_price": 299.99,
  "recommended_price": 284.99,
  "price_change_pct": -5.0,
  "current_margin_pct": 45.2,
  "projected_margin": 165.20,
  "competitor_avg_price": 296.66,
  "price_position": 1.01,
  "reasoning": [
    "Price position vs competitors: 1.01x",
    "Current margin: 45.2%",
    "Recommended adjustment: -5.0%"
  ]
}
```

### Example: AI Insights

```bash
curl -X POST http://localhost:8008/api/insights \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the biggest opportunities to increase revenue next quarter?"
  }'
```

Response:
```json
{
  "question": "What are the biggest opportunities to increase revenue next quarter?",
  "insight": "Based on your data, the top opportunities are: 1) Your 'At Risk' segment (120 customers, avg spend $2,800) represents $336K in revenue at risk - implement a win-back campaign. 2) Electronics category shows highest margins (52%) but only 15% of revenue share - increase marketing spend. 3) Average order value is $284 but basket analysis shows 34% of orders include only 1 item - implement cross-sell recommendations at checkout.",
  "generated_at": "2024-01-15T10:35:00"
}
```

### Example: Upload Sales Data

```bash
curl -X POST http://localhost:8008/api/data/upload \
  -F "file=@orders.csv"
```

CSV Format:
```csv
order_number,customer_id,order_date,status,subtotal,tax,shipping,total,discount,payment_method
ORD-100001,1,2024-01-01,completed,299.99,24.00,10.00,333.99,0,card
ORD-100002,2,2024-01-02,completed,149.99,12.00,8.00,169.99,10,paypal
```

### Example: Inventory Health

```bash
curl http://localhost:8008/api/inventory/health
```

## Analytics Capabilities

### Demand Forecasting
- **Models**: Holt-Winters (seasonal), ARIMA, XGBoost
- **Features**: Day of week, weekend flags, lagged revenue, moving averages
- **Horizon**: 1-365 days
- **Auto-selection**: Best model chosen based on data patterns

### Customer Segmentation (RFM)
| Segment | Criteria | Action |
|---------|----------|--------|
| Champions | High R, F, M | Reward, retain |
| Loyal Customers | High R, F | Upsell, engage |
| New Customers | High R, low F | Onboard, nurture |
| At Risk | Low R, high F | Win-back campaign |
| Lost Customers | Low R, low F | Reactivation or release |

### Dynamic Pricing
- Competitor price benchmarking
- Elasticity-based optimization
- Margin protection
- Demand factor adjustment

## Project Structure

```
CommerceIQ-AI-Intelligent-E-commerce-Analytics/
├── main.py              # FastAPI application
├── requirements.txt     # Dependencies
├── .env.example         # Environment template
├── commerceiq.db        # SQLite database
├── models/              # Trained model artifacts
└── README.md
```

## Deployment

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "main.py"]
```

```bash
docker build -t commerceiq .
docker run -p 8008:8008 --env-file .env commerceiq
```

### Production Stack

```yaml
# docker-compose.yml
version: '3.8'
services:
  commerceiq:
    build: .
    ports:
      - "8008:8008"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - DATABASE_URL=postgresql://user:pass@db:5432/commerceiq
      - REDIS_URL=redis://redis:6379
    depends_on:
      - db
      - redis
  db:
    image: postgres:15
    environment:
      - POSTGRES_DB=commerceiq
      - POSTGRES_USER=user
      - POSTGRES_PASSWORD=pass
  redis:
    image: redis:7-alpine
  prometheus:
    image: prom/prometheus
    ports:
      - "9090:9090"
  grafana:
    image: grafana/grafana
    ports:
      - "3000:3000"
```

## Monitoring

Prometheus metrics at `/metrics`:

- `commerceiq_predictions_total` - Predictions by type
- `commerceiq_analytics_queries_total` - Analytics queries
- `commerceiq_latency_seconds` - API latency
- `commerceiq_revenue_total` - Revenue tracked
- `commerceiq_model_accuracy` - Model performance

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests
4. Run linting
5. Submit PR

## License

MIT License

## Author

**Kurva Shashanth** - [GitHub](https://github.com/kurvashashanth)

---

*CommerceIQ: Intelligent decisions for e-commerce growth.*