from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from transformers import pipeline
from PyPDF2 import PdfReader

app = FastAPI()

# Allow React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pretrained Model
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

# Categories
labels = [
    "Data Science",
    "Web Development",
    "Java Developer",
    "DevOps",
    "Cyber Security",
    "Android Development"
]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read PDF
    reader = PdfReader(file.file)

    text = ""

    for page in reader.pages:
        extracted = page.extract_text()

        if extracted:
            text += extracted

    # Limit text size
    text = text[:1000]

    # AI Prediction
    result = classifier(text, labels)

    return {
        "role": result["labels"][0],
        "confidence": round(result["scores"][0] * 100, 2)
    }