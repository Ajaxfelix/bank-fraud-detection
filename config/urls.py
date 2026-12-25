from django.contrib import admin
from django.urls import path
from fraud_detection import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.landing, name='landing'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('add-transaction/', views.add_transaction, name='add_transaction'),
    path('activity-logs/', views.activity_logs, name='activity_logs'),
]