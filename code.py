# HYBRID AI TRANSACTION CLASSIFICATION MODEL

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# STEP 1: Training dataset
training_data = {
    "description": [
        "పాల డబ్బులు వచ్చాయి",
        "milk money received",
        "milk sales income",
        "Tractor rental",
        "vehicle rental payment",
        "equipment repair expense",
        "business sales",
        "customer payment received",
        "shop income",
        "government subsidy received",
        "welfare benefit",
        "UPI credit purpose unknown",
        "cash received purpose not written",
        "unknown bank credit"
    ],

    "category": [
        "AGRICULTURE_OR_LIVELIHOOD_RECEIPT",
        "AGRICULTURE_OR_LIVELIHOOD_RECEIPT",
        "AGRICULTURE_OR_LIVELIHOOD_RECEIPT",
        "EXPENSE",
        "EXPENSE",
        "EXPENSE",
        "BUSINESS_REVENUE",
        "BUSINESS_REVENUE",
        "BUSINESS_REVENUE",
        "SUBSIDY_OR_BENEFIT",
        "SUBSIDY_OR_BENEFIT",
        "UNKNOWN",
        "UNKNOWN",
        "UNKNOWN"
    ]
}

df = pd.DataFrame(training_data)

# STEP 2: Create ML model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5)
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

# STEP 3: Train model
X_train = df["description"]
y_train = df["category"]

model.fit(X_train, y_train)

# STEP 4: Rule-based fallback
def rule_based(description, direction):

    text = description.lower()

    if direction == "DEBIT":
        return "EXPENSE"

    if "పాల డబ్బులు" in text:
        return "AGRICULTURE_OR_LIVELIHOOD_RECEIPT"

    if "purpose unknown" in text:
        return "UNKNOWN"

    if "purpose not written" in text:
        return "UNKNOWN"

    return None


# STEP 5: Hybrid prediction
def hybrid_predict(description, direction):

    rule_result = rule_based(description, direction)

    if rule_result is not None:
        return rule_result

    text = description

    prediction = model.predict([text])[0]

    # Avoid unsupported automatic classifications
    if direction == "CREDIT" and prediction in [
        "BUSINESS_REVENUE",
        "SUBSIDY_OR_BENEFIT"
    ]:
        return "UNKNOWN"

    return prediction


# STEP 6: Test transactions
transactions = [
    ("పాల డబ్బులు వచ్చాయి", "CREDIT", 6800),
    ("UPI credit - purpose teliyadu", "CREDIT", 4200),
    ("Tractor rental", "DEBIT", 4500),
    ("Cash received - purpose not written", "CREDIT", 2500)
]

# STEP 7: Display final output
print("\nHYBRID AI MODEL RESULTS\n")

for description, direction, amount in transactions:

    result = hybrid_predict(description, direction)

    print("Transaction:", description)
    print("Amount: Rs.", amount)
    print("Predicted Category:", result)
    print("-" * 60)
