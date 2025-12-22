# 🔁 LLM Transform: Context-Aware Text Reframing System

An **LLM-powered, research-oriented text transformation system** for **sentence, paragraph, and question reframing**, integrating **transformer models with symbolic NLP techniques** to preserve **semantic integrity, grammatical correctness, and contextual meaning**.

This repository accompanies the IEEE research paper  
**“LLM Transform: A Unified Pipeline for Semantic Rewriting of Sentences, Paragraphs, and Questions.”**

---

## 📌 Research Motivation

While modern paraphrasing systems focus primarily on surface-level rewriting, they often fail to:
- Preserve deep semantic meaning
- Handle idioms and multi-word expressions
- Maintain grammatical correctness during verb transformation
- Provide deterministic, evaluation-ready outputs

This project addresses these gaps through a **modular LLM-based pipeline** that combines **neural and rule-based NLP**.

---

## 🧠 Core Contributions

- 🔹 Unified framework for **sentence, question, and paragraph reframing**
- 🔹 **Context-aware synonym replacement** using WordNet + SBERT
- 🔹 **Verb extraction and transformation** via SpaCy + PyInflect
- 🔹 **Idiom detection and interpretation**
- 🔹 Grammar correction using **LanguageTool**
- 🔹 Deterministic outputs suitable for **academic evaluation**
- 🔹 Real-time **Flask web application**

---

## 🏗️ System Architecture

**Input Types**
- Sentences
- Questions
- Paragraphs

**Transformation Pipeline**
1. Input preprocessing & sentence segmentation  
2. Transformer-based reframing (PEGASUS / T5 / FLAN-T5 / GPT-2)  
3. Semantic similarity validation using **Sentence-BERT**  
4. Verb extraction & morphological inflection  
5. Context-aware synonym replacement  
6. Idiom detection & interpretation  
7. Grammar and fluency correction  
8. Output ranking and selection  

---

## 🛠️ Tech Stack

- **Python**
- **Flask**
- **Hugging Face Transformers**
  - PEGASUS
  - T5 / FLAN-T5
  - GPT-2
- **SpaCy**
- **WordNet (NLTK)**
- **Sentence-BERT (SBERT)**
- **PyInflect**
- **LanguageTool**
- **Pandas / Excel (.xlsx)**

---

## 📁 Project Structure

```
LLM-Reframing/
├── backend/
│   ├── templates/           
│   ├── app.py               
│   ├── download_model.py    
│   ├── requirements.txt     
│   └── .env                 
├── colab/                   
├── research/               
├── static/                  
├── output_sentences.xlsx    
├── output_paragraph.xlsx    
├── question1111.xlsx        
└── README.md
```

---

## ▶️ How to Run the Project Locally

### 1️⃣ Clone the repository

```bash
git clone https://github.com/kamakshibhat14/LLM-Reframing.git
cd LLM-Reframing/backend
```

### 2️⃣ Create virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Flask app

```bash
python app.py
```

### 5️⃣ Open in browser

```
http://127.0.0.1:5000
```

---

## 📊 Evaluation & Results
```
*Semantic preservation: up to 94%
*Verb replacement accuracy: ~85%
*Idiom detection accuracy: 85–87%
*End-to-end output validity: ~90%
*Metrics used
*ROUGE-1 / ROUGE-2 / ROUGE-L
*BLEU
*BERTScore (F1)
*SBERT cosine similarity
*Human evaluation (3 evaluators)
```
---

## 🎓 Applications

- Academic writing assistants
- Educational NLP tools
- Grammar and style improvement systems
- Sentence simplification & paraphrasing
- Intelligent tutoring systems




