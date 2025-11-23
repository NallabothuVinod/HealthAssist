import re
import pandas as pd
import pyttsx3
from sklearn.tree import DecisionTreeClassifier, _tree
import numpy as np
from sklearn.model_selection import train_test_split
import tkinter as tk
from tkinter import scrolledtext, Entry, Button, Label, Frame, messagebox
from tkinter import filedialog
import speech_recognition as sr
import logging
import threading
import os
from data_processing import get_dictionaries, prepare_model
from medical_report import analyze_medical_report

# Set up logging
logging.basicConfig(
    filename='chatbot.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class HealthChatBot:
    def __init__(self, root, reduced_data, clf, le, cols, symptoms_dict):
        """Initialize the HealthCare ChatBot GUI."""
        self.root = root
        self.root.title("HealthCare ChatBot")
        self.root.geometry("700x800")
        self.root.configure(bg='#e8f0f2')
        self.reduced_data = reduced_data
        self.clf = clf
        self.le = le
        self.cols = cols
        self.symptoms_dict = symptoms_dict
        self.severityDictionary, self.description_list, self.precautionDictionary = get_dictionaries()

        # Initialize text-to-speech engine
        self.engine = pyttsx3.init()
        self.engine.setProperty('voice', "com.apple.speech.synthesis.voice.samantha")  # macOS-specific voice
        self.engine.setProperty('rate', 150)
        self.tts_enabled = True  # TTS is enabled by default

        # Initialize speech recognizer
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()

        # Header
        header_frame = Frame(root, bg="#2196F3")
        header_frame.pack(fill="x", pady=10)
        header = Label(header_frame, text="HealthCare ChatBot", font=("Arial", 24, "bold"), 
                       bg="#2196F3", fg="white", pady=15)
        header.pack()

        # Chat Area Frame
        chat_frame = Frame(root, bg='#e8f0f2', bd=2, relief="groove")
        chat_frame.pack(pady=10, padx=20, fill="both", expand=True)

        self.chat_area = scrolledtext.ScrolledText(chat_frame, wrap=tk.WORD, width=60, height=30, 
                                                  font=("Arial", 14), bg="white", bd=0)
        self.chat_area.pack(pady=10, padx=10)
        self.chat_area.tag_config('user', foreground="#00796B")
        self.chat_area.tag_config('bot', foreground="#D81B60")

        # Input Frame
        input_frame = Frame(root, bg='#e8f0f2')
        input_frame.pack(pady=10, padx=20, fill="x")

        self.entry = Entry(input_frame, width=40, font=("Arial", 12), bd=2, relief="flat")
        self.entry.grid(row=0, column=0, padx=5, pady=5, sticky="ew")
        self.entry.bind("<Return>", self.process_text_input)

        send_btn = Button(input_frame, text="Send", command=self.process_text_input, 
                          bg="#2196F3", fg="white", font=("Arial", 12, "bold"), 
                          relief="flat", padx=10, pady=5)
        send_btn.grid(row=0, column=1, padx=5, pady=5)

        speak_btn = Button(input_frame, text="Speak", command=self.start_speech_thread, 
                           bg="#4CAF50", fg="white", font=("Arial", 12, "bold"), 
                           relief="flat", padx=10, pady=5)
        speak_btn.grid(row=0, column=2, padx=5, pady=5)

        clear_btn = Button(input_frame, text="Clear Chat", command=self.clear_chat, 
                           bg="#FF5722", fg="white", font=("Arial", 12, "bold"), 
                           relief="flat", padx=10, pady=5)
        clear_btn.grid(row=0, column=3, padx=5, pady=5)

        # Add TTS Toggle Button
        self.tts_btn = Button(input_frame, text="TTS On", command=self.toggle_tts, 
                              bg="#FFC107", fg="white", font=("Arial", 12, "bold"), 
                              relief="flat", padx=10, pady=5)
        self.tts_btn.grid(row=0, column=4, padx=5, pady=5)

        input_frame.grid_columnconfigure(0, weight=1)

        # Status Bar
        status_frame = Frame(root, bg='#e8f0f2')
        status_frame.pack(side="bottom", fill="x")
        self.status_label = Label(status_frame, text="Ready", font=("Arial", 10), bg='#e8f0f2', fg="gray")
        self.status_label.pack(side="left", padx=10, pady=5)

        # Keyboard Shortcuts
        self.root.bind('<Control-s>', lambda event: self.start_speech_thread())  # Ctrl+S to speak
        self.root.bind('<Control-c>', lambda event: self.clear_chat())  # Ctrl+C to clear chat

        # Initialize
        self.state = "initial"
        self.symptoms_exp = []
        self.symptoms_present = []
        self.symptoms_given = []
        self.present_disease = []
        # Load API key from environment variable (recommended for security)
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            self.api_key = "AIzaSyA5Jhh5Hyox11SBPnC2JuwEVQSlOEKr4XQ"  # Replace with your actual API key if not using env variable
            logging.warning("API key not found in environment variables. Using hardcoded key (not recommended).")
        
        self.display_message("-----------------------------------\nWelcome to HealthCare ChatBot!\nPlease select an option:\n1) Analyze a medical report\n2) Check symptoms\n3) Exit\nType or speak '1', '2', or '3' (or 'exit' to quit):", 'bot')

    def toggle_tts(self):
        """Toggle the text-to-speech feature on or off."""
        self.tts_enabled = not self.tts_enabled
        self.tts_btn.config(text="TTS On" if self.tts_enabled else "TTS Off")
        self.status_label.config(text=f"TTS {'Enabled' if self.tts_enabled else 'Disabled'}")
        logging.info(f"TTS {'enabled' if self.tts_enabled else 'disabled'} by user.")

    def display_message(self, message, tag='bot'):
        """Display a message in the chat area and log it, initiating speech if TTS is enabled."""
        self.chat_area.insert(tk.END, message + "\n", tag)
        self.chat_area.see(tk.END)
        logging.info(f"{tag.upper()}: {message}")
        if tag == 'bot' and self.tts_enabled:
            self.root.update()
            # Start speech in a separate thread to avoid blocking
            threading.Thread(target=self.speak, args=(message,), daemon=True).start()

    def speak(self, text):
        """Convert text to speech in a non-blocking manner."""
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as e:
            logging.error(f"Text-to-speech error: {e}")
            # Update the status label in the main thread
            self.root.after(0, lambda: self.status_label.config(text="TTS Error"))

    def start_speech_thread(self):
        """Start a new thread for speech processing to prevent GUI freezing."""
        self.status_label.config(text="Processing speech...")
        threading.Thread(target=self.process_speech_input, daemon=True).start()

    def process_speech_input(self):
        """Process speech input asynchronously."""
        try:
            with self.microphone as source:
                self.display_message("Listening... Speak now.", 'bot')
                self.root.update()
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
                audio = self.recognizer.listen(source, timeout=6, phrase_time_limit=6)
                user_input = self.recognizer.recognize_google(audio, language="en-US").strip().lower()
                self.display_message(f"You said: {user_input}\nIs this correct? (Type or say 'yes' or 'no'):", 'bot')
                self.temp_input = user_input
                self.state = "confirm_speech"
        except sr.WaitTimeoutError:
            self.display_message("No speech detected within 5 seconds. Please try again or type your input.", 'bot')
        except sr.UnknownValueError:
            self.display_message("Sorry, I couldn't understand your speech. Try speaking more clearly or typing your input.", 'bot')
        except sr.RequestError as e:
            self.display_message(f"Speech recognition error: {e}. Ensure you have an active internet connection or try typing instead.", 'bot')
        except sr.MicrophoneError:
            self.display_message("Microphone not detected. Please check your microphone settings or type your input.", 'bot')
        except Exception as e:
            self.display_message(f"An unexpected error occurred: {e}. Please try again or contact support.", 'bot')
        finally:
            self.root.after(0, lambda: self.status_label.config(text="Ready"))

    def process_text_input(self, event=None):
        """Process text input from the entry field."""
        user_input = self.entry.get().strip().lower()
        if not user_input:
            self.display_message("Please provide a valid input (or 'exit' to quit):", 'bot')
            return
        self.display_message(f"You: {user_input}", 'user')
        self.entry.delete(0, tk.END)
        self.process_input(user_input)

    def clear_chat(self):
        """Clear the chat area and reset the conversation."""
        self.chat_area.delete(1.0, tk.END)
        self.display_message("Chat cleared.\nWelcome to HealthCare ChatBot!\nPlease select an option:\n1) Analyze a medical report\n2) Check symptoms\n3) Exit\nType or speak '1', '2', or '3' (or 'exit' to quit):", 'bot')
        self.state = "initial"
        self.symptoms_exp = []
        self.symptoms_present = []
        self.symptoms_given = []
        self.present_disease = []

    def process_input(self, user_input):
        """Process user input based on the current state."""
        if user_input == "exit":
            self.display_message("Thank you for using HealthCare ChatBot. Goodbye!", 'bot')
            self.root.quit()
            return

        if self.state == "initial":
            if user_input in ["1", "option 1", "option one"]:
                self.state = "medical_report"
                self.upload_and_analyze_report()
            elif user_input in ["2", "option 2", "option two"]:
                self.state = "name"
                self.display_message("Please type or say your name (or 'exit' to quit):", 'bot')
            elif user_input in ["3", "option 3", "option three"]:
                self.display_message("Thank you for using HealthCare ChatBot. Goodbye!", 'bot')
                self.root.quit()
            else:
                self.display_message("Please type or say '1', '2', or '3' (or 'exit' to quit):", 'bot')

        elif self.state == "confirm_speech":
            if user_input == "yes":
                self.process_input(self.temp_input)
            else:
                self.display_message("Please try speaking again or type your input.", 'bot')
                self.state = "initial"

        elif self.state == "medical_report":
            self.display_message("Analysis complete.\nPlease select an option:\n1) Analyze another report\n2) Check symptoms\n3) Exit\nType or speak '1', '2', or '3' (or 'exit' to quit):", 'bot')
            self.state = "initial"

        elif self.state == "name":
            self.name = user_input
            self.display_message(f"Hello, {self.name}!\nPlease type or say the symptom you are experiencing (or 'exit' to quit):", 'bot')
            self.state = "symptom"

        elif self.state == "symptom":
            conf, cnf_dis = self.check_pattern(list(self.cols), user_input)
            if conf == 1:
                if len(cnf_dis) > 1:
                    self.display_message("Searches related to input:", 'bot')
                    for num, it in enumerate(cnf_dis):
                        self.display_message(f"{num}) {it}", 'bot')
                    self.display_message(f"Please type or say the number of the symptom you meant (0 to {len(cnf_dis)-1}) (or 'exit' to quit):", 'bot')
                    self.state = "symptom_select"
                    self.cnf_dis = cnf_dis
                else:
                    self.disease_input = cnf_dis[0]
                    self.display_message("Okay. How many days have you had this symptom? Please type or say a number (or 'exit' to quit):", 'bot')
                    self.state = "days"
            else:
                self.display_message("Please type or say a valid symptom (or 'exit' to quit):", 'bot')

        elif self.state == "symptom_select":
            try:
                conf_inp = int(user_input)
                if 0 <= conf_inp < len(self.cnf_dis):
                    self.disease_input = self.cnf_dis[conf_inp]
                    self.display_message("Okay. How many days have you had this symptom? Please type or say a number (or 'exit' to quit):", 'bot')
                    self.state = "days"
                else:
                    self.display_message(f"Invalid selection. Please type or say a number between 0 and {len(self.cnf_dis)-1} (or 'exit' to quit):", 'bot')
            except ValueError:
                self.display_message("Please type or say a valid number (or 'exit' to quit):", 'bot')

        elif self.state == "days":
            try:
                self.num_days = int(user_input)
                self.process_symptoms()
            except ValueError:
                self.display_message("Please type or say a valid number of days (or 'exit' to quit):", 'bot')

        elif self.state == "additional_symptoms":
            if user_input in ["yes", "no"]:
                if user_input == "yes":
                    self.symptoms_exp.append(self.current_symptom)
                if self.symptoms_given_index < len(self.symptoms_given) - 1:
                    self.symptoms_given_index += 1
                    self.current_symptom = self.symptoms_given[self.symptoms_given_index]
                    self.display_message(f"{self.current_symptom}? Type or say 'yes' or 'no' (or 'exit' to quit):", 'bot')
                else:
                    self.final_diagnosis()
                    self.state = "return_to_initial"
            else:
                self.display_message("Please type or say 'yes' or 'no' (or 'exit' to quit):", 'bot')

        elif self.state == "return_to_initial":
            self.display_message("Diagnosis complete.\nPlease select an option:\n1) Analyze a medical report\n2) Check symptoms again\n3) Exit\nType or say '1', '2', or '3' (or 'exit' to quit):", 'bot')
            self.state = "initial"
            self.symptoms_exp = []
            self.symptoms_present = []
            self.symptoms_given = []
            self.present_disease = []

    def upload_and_analyze_report(self):
        """Prompt the user to upload a medical report and analyze it."""
        file_path = filedialog.askopenfilename(
            title="Select Medical Report",
            filetypes=(("Text files", "*.txt"), ("PDF files", "*.pdf"), 
                       ("Image files", "*.png *.jpg *.jpeg"), ("All files", "*.*"))
        )
        if file_path:
            self.display_message(f"Selected file: {file_path}", 'bot')
            analysis = analyze_medical_report(self.api_key, file_path)
            self.display_message("\nMedical Report Analysis:", 'bot')
            self.display_message(analysis, 'bot')
        else:
            self.display_message("No file selected. Returning to main menu.", 'bot')
            self.state = "initial"

    def check_pattern(self, dis_list, inp):
        """Check if the input matches any known symptoms."""
        inp = inp.replace(' ', '_')
        patt = f"{inp}"
        regexp = re.compile(patt, re.IGNORECASE)
        pred_list = [item for item in dis_list if regexp.search(item)]
        return (1, pred_list) if len(pred_list) > 0 else (0, [])

    def process_symptoms(self):
        """Process symptoms and traverse the decision tree to predict a disease."""
        tree_ = self.clf.tree_
        feature_name = [self.cols[i] if i != _tree.TREE_UNDEFINED else "undefined!" 
                        for i in tree_.feature]
        
        node = 0
        while tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            val = 1 if name == self.disease_input else 0
            
            if val <= threshold:
                node = tree_.children_left[node]
            else:
                self.symptoms_present.append(name)
                node = tree_.children_right[node]

        self.present_disease = self.le.inverse_transform(np.nonzero(tree_.value[node][0])[0])
        red_cols = self.reduced_data.columns
        self.symptoms_given = red_cols[self.reduced_data.loc[self.present_disease].values[0].nonzero()]
        
        self.display_message("Are you experiencing any of these symptoms:", 'bot')
        self.symptoms_given_index = 0
        if len(self.symptoms_given) > 0:
            self.current_symptom = self.symptoms_given[self.symptoms_given_index]
            self.display_message(f"{self.current_symptom}? Type or say 'yes' or 'no' (or 'exit' to quit):", 'bot')
            self.state = "additional_symptoms"
        else:
            self.final_diagnosis()
            self.state = "return_to_initial"

    def final_diagnosis(self):
        """Provide the final diagnosis and suggestions based on symptoms."""
        second_prediction = self.sec_predict(self.symptoms_exp)
        self.display_message(f"\nDiagnosis based on your symptoms:", 'bot')
        
        severity_scores = [self.severityDictionary.get(item, 0) for item in self.symptoms_exp]
        total_severity = sum(severity_scores)
        
        if total_severity > 20 and self.num_days > 3:
            self.display_message("You should consult a doctor immediately.", 'bot')
        elif total_severity > 10 and self.num_days > 2:
            self.display_message("You should consult a doctor soon.", 'bot')
        else:
            self.display_message("It might not be serious, but take precautions.", 'bot')
        
        if self.present_disease[0] == second_prediction[0]:
            self.display_message(f"You may have {self.present_disease[0]}", 'bot')
            self.display_message(self.description_list.get(self.present_disease[0], "No description available."), 'bot')
        else:
            self.display_message(f"You may have {self.present_disease[0]} or {second_prediction[0]}", 'bot')
            self.display_message(self.description_list.get(self.present_disease[0], "No description available."), 'bot')
            self.display_message(self.description_list.get(second_prediction[0], "No description available."), 'bot')
        
        self.display_message("Take following measures:", 'bot')
        precautions = self.precautionDictionary.get(self.present_disease[0], ["No precautions available."])
        for i, precaution in enumerate(precautions, 1):
            self.display_message(f"{i}) {precaution}", 'bot')

    def sec_predict(self, symptoms_exp):
        """Perform a secondary prediction for validation."""
        df = pd.read_csv('Training.csv')
        X = df.iloc[:, :-1]
        y = df['prognosis']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=20)
        rf_clf = DecisionTreeClassifier().fit(X_train, y_train)
        
        input_vector = np.zeros(len(self.symptoms_dict))
        for item in symptoms_exp:
            if item in self.symptoms_dict:
                input_vector[self.symptoms_dict[item]] = 1
        return rf_clf.predict([input_vector])