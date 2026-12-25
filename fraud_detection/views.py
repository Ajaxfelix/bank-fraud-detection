from django.shortcuts import render, redirect
from pathlib import Path
import pandas as pd
import joblib

from .models import Transaction, ActivityLog
from .forms import TransactionForm


# Load trained machine learning model
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "ml_model"

model = joblib.load(MODEL_DIR / "fraud_model.pkl")
model_columns = joblib.load(MODEL_DIR / "model_columns.pkl")
def landing(request):
    return render(request, 'landing.html')


def dashboard(request):
    transactions = Transaction.objects.all().order_by('-transaction_time')

    context = {
        'total_transactions': transactions.count(),
        'fraudulent': transactions.filter(
            fraud_prediction__iexact='Fraud'
        ).count(),
        'legitimate': transactions.filter(
            fraud_prediction__iexact='Legitimate'
        ).count(),
        'pending': transactions.filter(
            fraud_prediction__iexact='Pending'
        ).count(),
        'recent_transactions': transactions[:5],
    }

    return render(request, 'dashboard.html', context)
def activity_logs(request):
    logs = ActivityLog.objects.all().order_by('-timestamp')
    return render(request, 'activity_logs.html', {'logs': logs})   


def add_transaction(request):
    if request.method == 'POST':
        form = TransactionForm(request.POST)

        if form.is_valid():
            transaction = form.save(commit=False)

            transaction_type = transaction.transaction_type.upper()

            features = pd.DataFrame([{
                'step': 1,
                'type': transaction_type,
                'amount': float(transaction.amount),
                'oldbalanceOrg': 0,
                'newbalanceOrig': 0,
                'oldbalanceDest': 0,
                'newbalanceDest': 0,
            }])

            features = pd.get_dummies(features, columns=['type'])
            features = features.reindex(
                columns=model_columns,
                fill_value=0
            )

            probability = model.predict_proba(features)[0][1]

            transaction.fraud_prediction = (
                'Fraud' if probability >= 0.5 else 'Legitimate'
            )

            transaction.fraud_probability = float(probability)
            transaction.save()

            ActivityLog.objects.create(
                action="Transaction Added",
                details=f"Transaction {transaction.transaction_id} was added. Detection result: {transaction.fraud_prediction}"
            )

            return redirect('dashboard')

    else:
        form = TransactionForm()

    return render(request, 'add_transaction.html', {'form': form})