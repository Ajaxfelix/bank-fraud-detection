from django.contrib import admin
from .models import Transaction, ActivityLog

admin.site.register(ActivityLog)

@admin.register(Transaction)
class TransactionAdmin(admin.ModelAdmin):
    list_display = (
        'transaction_id',
        'sender_account',
        'receiver_account',
        'amount',
        'fraud_prediction',
        'fraud_probability',
    )

    search_fields = (
        'transaction_id',
        'sender_account',
        'receiver_account',
    )

    list_filter = ('fraud_prediction', 'transaction_type')