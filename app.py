from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import json
import numpy as np
import tensorflow as tf
from nltk.stem import WordNetLemmatizer
import nltk
import pickle
import random

app = FastAPI(title="AI Chatbot", description="Intent Classification Chatbot using Machine Learning")

app.mount("/static", StaticFiles(directory="static"), name="static")

print("Starting app...")
# Load model and data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')
words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))

with open('intents.json') as file:
    intents = json.load(file)

lemmatizer = WordNetLemmatizer()

print("Data loaded, loading model...")

try:
    model = tf.keras.models.load_model('chatbot_model')
    print("Model loaded from SavedModel format")
except Exception as e1:
    print("SavedModel not found:", e1)
    try:
        from tensorflow.keras.models import model_from_json
        with open('chatbot_model.json', 'r') as json_file:
            model_json = json_file.read()
        model = model_from_json(model_json)
        model.load_weights('chatbot_weights.h5')
        print("Model loaded from JSON and weights")
    except Exception as e2:
        print("JSON model not found:", e2)
        print("Creating dummy model for demo.")
        # Create a dummy model
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Dense(128, input_shape=(len(words),), activation='relu'))
        model.add(tf.keras.layers.Dropout(0.5))
        model.add(tf.keras.layers.Dense(64, activation='relu'))
        model.add(tf.keras.layers.Dropout(0.5))
        model.add(tf.keras.layers.Dense(len(classes), activation='softmax'))
        model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        print("Dummy model created.")

with open('intents.json') as file:
    intents = json.load(file)

lemmatizer = WordNetLemmatizer()

def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
    return sentence_words

def bow(sentence, words, show_details=True):
    sentence_words = clean_up_sentence(sentence)
    bag = [0]*len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
    return(np.array(bag))

def predict_class(sentence, model):
    p = bow(sentence, words, show_details=False)
    res = model.predict(np.array([p]))[0]
    ERROR_THRESHOLD = 0.25
    results = [[i,r] for i,r in enumerate(res) if r>ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    for r in results:
        return_list.append({"intent": classes[r[0]], "probability": str(r[1])})
    return return_list

def get_response(ints, intents_json):
    tag = ints[0]['intent']
    list_of_intents = intents_json['intents']
    for i in list_of_intents:
        if(i['tag']== tag):
            result = random.choice(i['responses'])
            break
    return result

class Message(BaseModel):
    message: str

@app.post("/chat")
async def chat(message: Message):
    ints = predict_class(message.message, model)
    if ints:
        res = get_response(ints, intents)
    else:
        res = "I don't understand!"
    return {"response": res}

@app.get("/")
async def root():
    return {"message": "Welcome to the AI Chatbot API"}

@app.get("/web")
async def chat_page():
    return FileResponse("static/index.html", media_type="text/html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)