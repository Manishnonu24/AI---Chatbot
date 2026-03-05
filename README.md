# AI Chatbot — Intent Classification using Machine Learning

This is an intent-based conversational chatbot built using Python and Machine Learning. It uses FastAPI for the web framework, TensorFlow/Keras for the neural network, NLTK for NLP preprocessing, and Scikit-learn for utilities.

## Tech Stack
- **Backend**: Python, FastAPI, TensorFlow/Keras, NLTK, Scikit-learn, NumPy
- **Frontend**: HTML, CSS, JavaScript

## Features
- Classifies user input into intent categories
- Generates context-appropriate responses
- Real-time interaction via API
- Custom dataset of conversational intents
- NLP preprocessing: tokenization, lemmatization
- Neural network model with text embeddings
- Saved models for efficient inference

## Setup
1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Train the model:
   ```
   python train.py
   ```
   Note: This may take some time. The model files (chatbot_model.h5, words.pkl, classes.pkl) will be created.

3. Run the FastAPI server:
   ```
   python app.py
   ```

   Or with uvicorn:
   ```
   uvicorn app:app --reload
   ```

4. Access the application:
   - **Web Interface**: http://localhost:8000/web
   - **API Documentation**: http://localhost:8000/docs
   - **API Root**: http://localhost:8000/

## Frontend
The project includes a modern web interface built with HTML, CSS, and JavaScript:
- **index.html**: Main chat interface
- **style.css**: Responsive styling with modern design
- **script.js**: Handles real-time messaging with the backend API

The frontend communicates with the FastAPI backend via AJAX requests to provide a seamless chat experience.

## API Usage
- GET / : Welcome message
- POST /chat : Send a message and get a response
  - Body: {"message": "Hello"}

## Applications
- Automated customer support
- FAQ systems
- Conversational assistants