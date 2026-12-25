from django.db import models


class Transaction(models.Model):
    transaction_id = models.CharField(max_length=100, unique=True)
    sender_account = models.CharField(max_length=50)
    receiver_account = models.CharField(max_length=50)
    amount = models.DecimalField(max_digits=15, decimal_places=2)
    transaction_type = models.CharField(max_length=50)
    payment_channel = models.CharField(max_length=50)
    location = models.CharField(max_length=100)
    transaction_time = models.DateTimeField(auto_now_add=True)

    fraud_prediction = models.CharField(
        max_length=20,
        default="Pending"
    )
    fraud_probability = models.FloatField(default=0.0)

    def __str__(self):
        return self.transaction_id


class ActivityLog(models.Model):
    action = models.CharField(max_length=100)
    details = models.TextField()
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.action