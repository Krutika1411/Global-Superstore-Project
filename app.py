from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
from datetime import datetime
import json

app = Flask(__name__)

# ---------- Models Load ----------
sales_model = joblib.load("models/Sales_Prediction_Model_Final.pkl")
sales_columns = joblib.load("models/sales_model_columns.pkl")

profit_model = joblib.load("models/Profit_Prediction_Model_Final.pkl")
profit_columns = joblib.load("models/profit_model_columns.pkl")

quantity_model = joblib.load("models/Quantity_Prediction.pkl")
quantity_columns = joblib.load("models/quantity_model_columns.pkl")

discount_model = joblib.load("models/Discount_Prediction_Model_Final.pkl")
discount_columns = joblib.load("models/discount_model_columns.pkl")

# ---------- Model Confidence (R2 scores from testing) ----------
MODEL_CONFIDENCE = {
    "sales": 65,
    "profit": 50,
    "quantity": 32,
    "discount": 32
}

# ---------- Home page साठी summary stats ----------
raw_df = pd.read_csv("Raw_Data/Superstore.csv", encoding="latin1")
raw_df = raw_df.drop_duplicates()

total_sales = round(raw_df["Sales"].sum(), 0)
total_profit = round(raw_df["Profit"].sum(), 0)
total_orders = raw_df["Order.ID"].nunique()
total_customers = raw_df["Customer.ID"].nunique()

avg_sales = raw_df["Sales"].mean()
avg_profit = raw_df["Profit"].mean()


# ---------- Helper functions ----------
def prepare_input(data, columns):
    df = pd.DataFrame([data])
    df_encoded = pd.get_dummies(df)
    df_encoded = df_encoded.reindex(columns=columns, fill_value=0)
    return df_encoded


def add_derived_fields(data):
    order_date = datetime.strptime(data["Order.Date"], "%Y-%m-%d")
    ship_date = datetime.strptime(data["Ship.Date"], "%Y-%m-%d")

    data["Delivery_Days"] = (ship_date - order_date).days
    data["Order_Year"] = order_date.year
    data["Order_Month"] = order_date.month
    data["Order_Day"] = order_date.day
    data["Year"] = order_date.year
    data["weeknum"] = order_date.isocalendar()[1]
    data["Weekend"] = order_date.weekday() >= 5
    data["Weekday"] = order_date.strftime("%A")

    data["Row.ID"] = 1
    data["è®°å½æ°"] = 1

    del data["Order.Date"]
    del data["Ship.Date"]
    return data


def get_sales_suggestion(value):
    if value >= avg_sales:
        return {
            "type": "positive",
            "heading": "Strong Sales Signal",
            "points": [
                "Predicted sales is above the average order value",
                "Consider increasing stock for this product line",
                "Current pricing and channel mix look effective"
            ]
        }
    else:
        return {
            "type": "warning",
            "heading": "Below-Average Sales Signal",
            "points": [
                "Predicted sales is below the average order value",
                "Consider reducing the discount to boost conversion",
                "A marketing push in this region/category could help"
            ]
        }


def get_profit_suggestion(value):
    if value < 0:
        return {
            "type": "danger",
            "heading": "Potential Loss on this Order",
            "points": [
                "Predicted profit is negative",
                "Reassess the discount level applied",
                "Review shipping cost efficiency for this route"
            ]
        }
    elif value >= avg_profit:
        return {
            "type": "positive",
            "heading": "Healthy Profit Margin",
            "points": [
                "Predicted profit is above the average",
                "Good candidate to promote or bundle",
                "Consider maintaining current discount strategy"
            ]
        }
    else:
        return {
            "type": "warning",
            "heading": "Thin Profit Margin",
            "points": [
                "Predicted profit is below the average",
                "Consider reducing discount slightly",
                "Watch shipping cost on this order type"
            ]
        }


# ---------- Routes ----------
@app.route("/")
def home():
    return render_template(
        "index.html",
        total_sales=f"{total_sales:,.0f}",
        total_profit=f"{total_profit:,.0f}",
        total_orders=f"{total_orders:,}",
        total_customers=f"{total_customers:,}"
    )


@app.route("/sales", methods=["GET", "POST"])
def sales_page():
    prediction = None
    suggestion = None
    if request.method == "POST":
        data = request.form.to_dict()
        data["Quantity"] = int(data["Quantity"])
        data["Discount"] = float(data["Discount"])
        data["Shipping.Cost"] = float(data["Shipping.Cost"])
        data = add_derived_fields(data)
        X = prepare_input(data, sales_columns)
        prediction = round(float(sales_model.predict(X)[0]), 2)
        suggestion = get_sales_suggestion(prediction)
    return render_template(
        "sales.html",
        prediction=prediction,
        suggestion=suggestion,
        confidence=MODEL_CONFIDENCE["sales"]
    )


@app.route("/profit", methods=["GET", "POST"])
def profit_page():
    prediction = None
    suggestion = None
    if request.method == "POST":
        data = request.form.to_dict()
        data["Quantity"] = int(data["Quantity"])
        data["Discount"] = float(data["Discount"])
        data["Shipping.Cost"] = float(data["Shipping.Cost"])
        data = add_derived_fields(data)
        X = prepare_input(data, profit_columns)
        prediction = round(float(profit_model.predict(X)[0]), 2)
        suggestion = get_profit_suggestion(prediction)
    return render_template(
        "profit.html",
        prediction=prediction,
        suggestion=suggestion,
        confidence=MODEL_CONFIDENCE["profit"]
    )


@app.route("/quantity", methods=["GET", "POST"])
def quantity_page():
    prediction = None
    if request.method == "POST":
        data = request.form.to_dict()
        data["Discount"] = float(data["Discount"])
        data["Shipping.Cost"] = float(data["Shipping.Cost"])
        data = add_derived_fields(data)
        X = prepare_input(data, quantity_columns)
        prediction = round(float(quantity_model.predict(X)[0]), 2)
    return render_template(
        "quantity.html",
        prediction=prediction,
        confidence=MODEL_CONFIDENCE["quantity"]
    )


@app.route("/discount", methods=["GET", "POST"])
def discount_page():
    prediction = None
    if request.method == "POST":
        data = request.form.to_dict()
        data["Quantity"] = int(data["Quantity"])
        data["Shipping.Cost"] = float(data["Shipping.Cost"])
        data = add_derived_fields(data)
        X = prepare_input(data, discount_columns)
        prediction = round(float(discount_model.predict(X)[0]), 2)
    return render_template(
        "discount.html",
        prediction=prediction,
        confidence=MODEL_CONFIDENCE["discount"]
    )


@app.route("/analysis")
def analysis_page():
    category_sales = raw_df.groupby("Category")["Sales"].sum().round(0).to_dict()

    region_sales = raw_df.groupby("Region")["Sales"].sum().round(0).sort_values(ascending=False).to_dict()

    raw_df["Order.Date"] = pd.to_datetime(raw_df["Order.Date"])
    monthly = raw_df.groupby(raw_df["Order.Date"].dt.to_period("M"))["Sales"].sum().round(0)
    monthly_labels = [str(p) for p in monthly.index]
    monthly_values = monthly.values.tolist()

    top_products = (
        raw_df.groupby("Product.Name")["Sales"].sum()
        .sort_values(ascending=False).head(10).round(0)
    )

    top_customers = (
        raw_df.groupby("Customer.Name")["Sales"].sum()
        .sort_values(ascending=False).head(10).round(0)
    )

    segment_sales = raw_df.groupby("Segment")["Sales"].sum().round(0).to_dict()

    return render_template(
        "analysis.html",
        category_labels=json.dumps(list(category_sales.keys())),
        category_values=json.dumps(list(category_sales.values())),
        region_labels=json.dumps(list(region_sales.keys())),
        region_values=json.dumps(list(region_sales.values())),
        monthly_labels=json.dumps(monthly_labels),
        monthly_values=json.dumps(monthly_values),
        product_labels=json.dumps(top_products.index.tolist()),
        product_values=json.dumps(top_products.values.tolist()),
        customer_labels=json.dumps(top_customers.index.tolist()),
        customer_values=json.dumps(top_customers.values.tolist()),
        segment_labels=json.dumps(list(segment_sales.keys())),
        segment_values=json.dumps(list(segment_sales.values())),
    )


if __name__ == "__main__":
    app.run(debug=True)