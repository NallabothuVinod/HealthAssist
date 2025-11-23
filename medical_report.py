import logging
from cryptography.fernet import Fernet
import PyPDF2
from PIL import Image
import pytesseract
import os
import google.generativeai as genai

# Set up logging
logging.basicConfig(
    filename='chatbot.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Load encryption key (generate if not exists)
def load_encryption_key():
    key_file = 'encryption_key.key'
    if os.path.exists(key_file):
        with open(key_file, 'rb') as file:
            key = file.read()
    else:
        key = Fernet.generate_key()
        with open(key_file, 'wb') as file:
            file.write(key)
    return Fernet(key)

cipher = load_encryption_key()

def extract_text_from_file(file_path):
    """Extract text from various file formats (txt, pdf, image)."""
    try:
        if file_path.endswith('.pdf'):
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text()
                return text
        elif file_path.endswith(('.png', '.jpg', '.jpeg')):
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image)
            return text
        else:
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()
    except Exception as e:
        logging.error(f"Error extracting text from file {file_path}: {e}")
        return None

def analyze_medical_report(api_key, medical_report_path):
    """Analyze a medical report using Google Gemini API and return a summary."""
    try:
        # Configure the Gemini API
        genai.configure(api_key=api_key)

        # Extract text from the file
        text = extract_text_from_file(medical_report_path)
        if text is None:
            return "Error: Unable to extract text from the file."

        # Encrypt the report text before processing
        encrypted_text = cipher.encrypt(text.encode())
        # Decrypt for analysis (in a real scenario, send encrypted data to API)
        decrypted_text = cipher.decrypt(encrypted_text).decode()

        # Initialize the Gemini model (using Gemini 1.5 Flash as an example)
        model = genai.GenerativeModel('gemini-1.5-flash')

        # Create a prompt for analysis
        prompt = f"Analyze the following medical report and provide a summary, identify key findings, and potential concerns:\n\n{decrypted_text}"

        # Generate content
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        logging.error(f"Error analyzing medical report with Google Gemini: {e}")
        return f"An error occurred: {e}"