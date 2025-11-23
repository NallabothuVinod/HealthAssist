import pandas as pd
from sklearn import preprocessing
from sklearn.tree import DecisionTreeClassifier
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
import csv
import warnings
import joblib
import logging
import tkinter as tk
from tkinter import messagebox

warnings.filterwarnings("ignore", category=DeprecationWarning)

# Set up logging
logging.basicConfig(
    filename='chatbot.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Dictionaries
severityDictionary = {}
description_list = {}
precautionDictionary = {}

def load_data():
    """Load and prepare the training and testing data."""
    try:
        training = pd.read_csv('Training.csv')
        testing = pd.read_csv('Testing.csv')
    except FileNotFoundError as e:
        error_msg = f"Error: {e}. Please ensure 'Training.csv' and 'Testing.csv' are in the same directory."
        root = tk.Tk()
        root.withdraw()  # Hide the main window
        tk.messagebox.showerror("File Error", error_msg)
        root.destroy()
        logging.error(error_msg)
        exit(1)
    return training, testing

def prepare_model(training):
    """Prepare and train the decision tree model."""
    cols = training.columns[:-1]
    x = training[cols]
    y = training['prognosis']

    le = preprocessing.LabelEncoder()
    le.fit(y)
    y = le.transform(y)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)

    # Load or train the model
    model_file = 'decision_tree_model.joblib'
    le_file = 'label_encoder.joblib'
    try:
        clf = joblib.load(model_file)
        le = joblib.load(le_file)
        logging.info("Model and label encoder loaded successfully.")
    except FileNotFoundError:
        logging.info("Model file not found. Training new model...")
        clf = DecisionTreeClassifier().fit(x_train, y_train)
        # Perform cross-validation
        scores = cross_val_score(clf, x, y, cv=5)
        logging.info(f"Cross-validation accuracy: {scores.mean():.2f} (+/- {scores.std() * 2:.2f})")
        joblib.dump(clf, model_file)
        joblib.dump(le, le_file)
        logging.info("Model and label encoder saved successfully.")
    
    symptoms_dict = {symptom: index for index, symptom in enumerate(x)}
    return clf, le, cols, symptoms_dict

def getSeverityDict():
    """Load symptom severity data from CSV."""
    try:
        with open('Symptom_severity.csv') as csv_file:
            for row in csv.reader(csv_file, delimiter=','):
                if row and len(row) > 1:
                    severityDictionary[row[0]] = int(row[1])
    except FileNotFoundError:
        logging.error("Symptom_severity.csv not found.")
        return

def getDescription():
    """Load disease descriptions from CSV."""
    try:
        with open('symptom_Description.csv') as csv_file:
            for row in csv.reader(csv_file, delimiter=','):
                if row:
                    description_list[row[0]] = row[1]
    except FileNotFoundError:
        logging.error("symptom_Description.csv not found.")
        return

def getprecautionDict():
    """Load precaution data from CSV."""
    try:
        with open('symptom_precaution.csv') as csv_file:
            for row in csv.reader(csv_file, delimiter=','):
                if row and len(row) > 4:
                    precautionDictionary[row[0]] = [row[1], row[2], row[3], row[4]]
    except FileNotFoundError:
        logging.error("symptom_precaution.csv not found.")
        return

def get_dictionaries():
    """Return the loaded dictionaries."""
    return severityDictionary, description_list, precautionDictionary