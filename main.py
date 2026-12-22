
from fastapi import FastAPI
from pydantic import BaseModel
import sqlite3

app = FastAPI(title="Transaction AI Backend")

DB_NAME = "transactions_clean_20261222.db"


# Database connection
def get_connection():
    conn = sqlite3.connect(DB_NAME, timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


# Create database table
def initialize_db():
    conn = get_connection()
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                description TEXT,
                amount REAL,
                transaction_type TEXT,
                category TEXT
            )
        """)
        conn.commit()
    finally:
        conn.close()


initialize_db()


# Input format
class Transaction(BaseModel):
    description: str
    amount: float
    transaction_type: str


# Simple classification
def classify_transaction(description, transaction_type):
    text = description.lower()

    if transaction_type.upper() == "DEBIT":
        return "EXPENSE"

    if "పాల డబ్బులు" in description:
        return "AGRICULTURE_OR_LIVELIHOOD_RECEIPT"

    if any(word in text for word in [
        "unknown", "teliyadu", "not written",
        "purpose not known"
    ]):
        return "UNKNOWN"

    return "UNKNOWN"


@app.get("/")
def home():
    return {"message": "Transaction AI Backend Running"}


@app.post("/predict")
def predict(data: Transaction):
    category = classify_transaction(
        data.description,
        data.transaction_type
    )

    conn = get_connection()

    try:
        conn.execute("""
            INSERT INTO transactions
            (description, amount, transaction_type, category)
            VALUES (?, ?, ?, ?)
        """, (
            data.description,
            data.amount,
            data.transaction_type.upper(),
            category
        ))

        conn.commit()

        return {
            "description": data.description,
            "amount": data.amount,
            "transaction_type": data.transaction_type.upper(),
            "category": category,
            "message": "Transaction saved successfully"
        }

    finally:
        conn.close()


@app.get("/transactions")
def get_transactions():
    conn = get_connection()

    try:
        rows = conn.execute("""
            SELECT * FROM transactions ORDER BY id DESC
        """).fetchall()

        return {"transactions": rows}

    finally:
        conn.close()


@app.get("/summary")
def summary():
    conn = get_connection()

    try:
        rows = conn.execute("""
            SELECT transaction_type, category, SUM(amount)
            FROM transactions
            GROUP BY transaction_type, category
        """).fetchall()

        credit = 0
        debit = 0
        categories = {}

        for transaction_type, category, amount in rows:
            amount = amount or 0

            if transaction_type == "CREDIT":
                credit += amount
            elif transaction_type == "DEBIT":
                debit += amount

            categories[category] = categories.get(category, 0) + amount

        return {
            "total_credit": credit,
            "total_debit": debit,
            "balance": credit - debit,
            "category_totals": categories
        }

    finally:
        conn.close()
