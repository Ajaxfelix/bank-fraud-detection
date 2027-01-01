SecureBank – Machine Learning-Based Bank Transfer Fraud Detection System

Project Overview

SecureBank is a web-based bank transfer fraud detection system developed using Django and Machine Learning.
The system is designed to analyse bank transaction information and identify potentially fraudulent transactions. It provides a dashboard where users can submit transactions, view prediction results and monitor transaction activities.
This project was developed for academic purposes to demonstrate how machine learning can be integrated into a web application to support bank transfer fraud detection.

Project Objectives

To develop a web-based bank transfer fraud detection system.

To integrate a machine learning model for transaction classification.

To identify potentially fraudulent bank transfers.

To provide a dashboard for monitoring transactions.

To maintain activity logs of transaction operations.

Key Features

Landing Page: Introduces the SecureBank system.

Transaction Management: Allows users to submit bank transfer information.

Fraud Detection: Uses a trained machine learning model to classify transactions.

Dashboard: Displays transaction information and prediction results.

Activity Logs: Records important system activities.

Admin Interface: Provides administrative access to application records.

Technologies Used

Python

Django

Machine Learning

Scikit-learn

Pandas

NumPy

HTML

CSS

SQLite

Git and GitHub

Render (Deployment)

Project Structure

bank fraud detection/ │ ├── config/ │ ├── settings.py │ ├── urls.py │ ├── asgi.py │ └── wsgi.py │ ├── fraud_detection/ │ ├── migrations/ │ ├── ml_model/ │ ├── templates/ │ ├── admin.py │ ├── forms.py │ ├── models.py │ ├── views.py │ └── tests.py │ ├── manage.py ├── requirements.txt ├── runtime.txt └── README.md 

Installation and Setup

Clone the repository:

git clone https://github.com/Ajaxfelix/bank-fraud-detection.git 

Enter the project directory:

cd bank-fraud-detection 

Create a virtual environment:

python -m venv .venv 

Activate the virtual environment on Windows:

.venv\Scripts\activate 

Install the dependencies:

pip install -r requirements.txt 

Apply database migrations:

python manage.py migrate 

Start the development server:

python manage.py runserver 

Open the application in your browser:

http://127.0.0.1:8000/ 

Live Demo

https://securebank-b4ot.onrender.com

GitHub Repository

https://github.com/Ajaxfelix/bank-fraud-detection

Academic Purpose

SecureBank is an academic demonstration project. Its machine learning predictions are intended for educational purposes and should not be treated as verified real-world banking fraud decisions.

Author

Ajayi Felix