import tkinter as tk
from data_processing import load_data, prepare_model, getSeverityDict, getDescription, getprecautionDict
from gui import HealthChatBot

if __name__ == "__main__":
    # Load data
    training, testing = load_data()
    
    # Prepare model and related data
    clf, le, cols, symptoms_dict = prepare_model(training)
    
    # Load dictionaries
    getSeverityDict()
    getDescription()
    getprecautionDict()
    
    # Compute reduced data
    reduced_data = training.groupby(training['prognosis']).max()
    
    # Initialize GUI
    root = tk.Tk()
    app = HealthChatBot(root, reduced_data, clf, le, cols, symptoms_dict)
    root.mainloop()