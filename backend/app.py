from flask import Flask, render_template, request
import torch
import nltk
import spacy
import pyinflect
import re
import language_tool_python
from nltk.corpus import wordnet
from transformers import (
    PegasusForConditionalGeneration,
    PegasusTokenizer,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    T5Tokenizer, 
    T5ForConditionalGeneration
)
from sentence_transformers import SentenceTransformer, util
from nltk.tokenize import sent_tokenize

# --- Setup ---
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

app = Flask(__name__)

# --- Load Models ---
pegasus_tokenizer = PegasusTokenizer.from_pretrained("tuner007/pegasus_paraphrase")
pegasus_model = PegasusForConditionalGeneration.from_pretrained("tuner007/pegasus_paraphrase")

# We will use this for the primary rephrasing, as it is a good general-purpose paraphraser.
q_tokenizer = T5Tokenizer.from_pretrained("ramsrigouthamg/t5_paraphraser")
q_model = T5ForConditionalGeneration.from_pretrained("ramsrigouthamg/t5_paraphraser").to('cuda' if torch.cuda.is_available() else 'cpu')

# We will use FLAN-T5 specifically for generating multiple, diverse variants.
flan_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
flan_model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base").to('cuda' if torch.cuda.is_available() else 'cpu')

sbert_model = SentenceTransformer('all-mpnet-base-v2')
nlp = spacy.load("en_core_web_sm")
tool = language_tool_python.LanguageTool('en-US')
gpt2_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2")

# --- Utilities ---
# The rest of your utility functions remain unchanged
def extract_idioms_from_text(text: str) -> str:
    doc = nlp(text)
    idioms = set()
    for token in doc:
        if token.pos_ == "VERB":
            for child in token.children:
                if child.dep_ in {"prt", "prep"}:
                    idioms.add(f"{token.text.lower()} {child.text.lower()}")
            for child in token.children:
                if child.dep_ == "dobj":
                    idioms.add(f"{token.text.lower()} {child.text.lower()}")
    for chunk in doc.noun_chunks:
        chunk_text = chunk.text.strip().lower()
        if len(chunk_text.split()) >= 2:
            if not any(w in chunk_text for w in ["opinion", "something", "nothing", "way"]):
                idioms.add(chunk_text)
    return ", ".join(sorted(idioms)) if idioms else "No idioms found"

def reframe_para(text):
    inputs = pegasus_tokenizer(text, truncation=True, padding="longest", return_tensors="pt")
    outputs = pegasus_model.generate(
        **inputs,
        max_length=256,
        num_beams=5,
        num_return_sequences=1,
        early_stopping=True
    )
    return pegasus_tokenizer.decode(outputs[0], skip_special_tokens=True)

def extract_verbs(text: str) -> list[str]:
    doc = nlp(text)
    verbs = []
    for token in doc:
        if token.pos_ == "VERB" and token.tag_ not in {"MD"}:
            if token.dep_ not in {"aux", "auxpass"}:
                verbs.append(token.lemma_.lower())
    return sorted(set(verbs)) if verbs else ["No verbs found"]

def best_synonym_for(verb, context):
    syns = set(lemma.name().replace("_", " ") for syn in wordnet.synsets(verb, pos=wordnet.VERB)
               for lemma in syn.lemmas() if lemma.name().lower() != verb.lower())
    if not syns:
        return verb
    original_embedding = sbert_model.encode(context, convert_to_tensor=True)
    best_syn = verb
    best_score = -1
    for s in syns:
        test_sentence = context.replace(verb, s)
        test_score = util.pytorch_cos_sim(original_embedding, sbert_model.encode(test_sentence, convert_to_tensor=True)).item()
        if test_score > best_score:
            best_score = test_score
            best_syn = s
    return best_syn

def replace_verbs(text, verbs):
    doc = nlp(text)
    result = []
    for token in doc:
        if token.lemma_ in verbs and token.pos_ == "VERB":
            syn = best_synonym_for(token.lemma_, text)
            try:
                inflected = nlp(syn)[0]._.inflect(token.tag_)
                if inflected and inflected.lower() not in ["make", "palm", "learn"]:
                    result.append(inflected)
                else:
                    result.append(token.text)
            except:
                result.append(token.text)
        else:
            result.append(token.text)
    sentence = " ".join(result)
    return re.sub(r'\s([?.!,"](?:\s|$))', r'\1', sentence)

# We will keep this function for single, quick rephrasing
def rephrase_question(question: str) -> str:
    question = question.strip()
    if not question.endswith("?"):
        question += "?"
    question = question[0].upper() + question[1:]

    input_text = f"paraphrase: {question} </s>"
    encoding = q_tokenizer.encode_plus(
        input_text,
        padding="longest",
        return_tensors="pt"
    ).to(q_model.device)

    outputs = q_model.generate(
        input_ids=encoding["input_ids"],
        attention_mask=encoding["attention_mask"],
        max_length=64,
        num_beams=5,
        num_return_sequences=3,
        temperature=1.5,
        do_sample=True,
        early_stopping=True
    )

    # Pick the first output that is meaningfully different
    for out in outputs:
        generated = q_tokenizer.decode(out, skip_special_tokens=True).strip()
        if generated.lower() != question.lower():
            if not generated.endswith("?"):
                generated += "?"
            return generated[0].upper() + generated[1:]

    # Fallback to FLAN-T5 if all outputs are too similar
    prompt = f"Rephrase the question professionally: {question}"
    inputs = flan_tokenizer(prompt, return_tensors="pt", padding=True, truncation=True).to(flan_model.device)
    outputs = flan_model.generate(**inputs, max_new_tokens=64, num_return_sequences=1, do_sample=True, temperature=0.9)
    fallback = flan_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    if not fallback.endswith("?"):
        fallback += "?"
    return fallback[0].upper() + fallback[1:]


# This is the updated function for generating multiple variants
def rephrase_question_variants(question: str, n_variants=3) -> list[str]:
    question = question.strip()
    if not question.endswith("?"):
        question += "?"
    question = question[0].upper() + question[1:]

    input_text = f"paraphrase: {question} </s>"
    encoding = q_tokenizer.encode_plus(
        input_text,
        padding="longest",
        return_tensors="pt"
    ).to(q_model.device)

    outputs = q_model.generate(
        input_ids=encoding["input_ids"],
        attention_mask=encoding["attention_mask"],
        max_length=64,
        num_beams=5,
        num_return_sequences=n_variants,
        temperature=1.5,
        early_stopping=True
    )

    variants = []
    for out in outputs:
        q = q_tokenizer.decode(out, skip_special_tokens=True).strip()
        if not q.endswith("?"):
            q += "?"
        variants.append(q[0].upper() + q[1:])
    return list(sorted(set(variants)))

# --- Main route ---
@app.route("/", methods=["GET", "POST"])
def index():
    multi_results = []
    if request.method == "POST":
        orig = request.form.get("sentence", "").strip()
        if orig:
            lines = [s.strip() for s in orig.split("\n") if s.strip()]
            for i, line in enumerate(lines):
                print(f"\rProcessing line {i + 1}: {line[:50]}...", end="", flush=True)
                is_question = line.endswith("?")

                if is_question:
                    # Use the single rephrased version for the 'Reframed' column
                    reframed = rephrase_question(line)
                    # Use the new, improved function for the synonym sentence
                    # It's better to use a dedicated paraphrasing model for the 'Reframed' column.
                    syn_replaced = reframe_para(line)
                    
                    # Get the variants for a new 'Synonym Sentence' column or a variant list
                    # I will add a new column for the multiple variants.
                    variants = rephrase_question_variants(line, n_variants=3)

                    extracted_verbs = extract_verbs(line)
                    idioms = extract_idioms_from_text(line)

                # The rest of the logic remains the same for non-question sentences
                elif len(sent_tokenize(line)) <= 2:
                    reframed = reframe_para(line)
                    variants = []  # No variants for statements
                    extracted_verbs = extract_verbs(line)
                    syn_replaced = replace_verbs(line, extracted_verbs)
                    idioms = extract_idioms_from_text(line)
                else: # For paragraphs
                    para_sentences = sent_tokenize(line)
                    reframed_sentences = [reframe_para(sent) for sent in para_sentences]
                    reframed = " ".join(reframed_sentences)
                    variants = []
                    extracted_verbs = extract_verbs(line)
                    syn_replaced_sentences = [replace_verbs(sent, extract_verbs(sent)) for sent in para_sentences]
                    syn_replaced = " ".join(syn_replaced_sentences)
                    idioms = extract_idioms_from_text(line)

                multi_results.append({
                    "original": line,
                    "reframed": reframed,
                    "synonym_sentence": syn_replaced,
                    "verbs": ", ".join(extracted_verbs),
                    "idioms": idioms,
                    # Add the new variants to the results
                    "variants": variants,
                })
            print("\rAll lines processed ✅                     ")
    return render_template("index.html", results=multi_results)

if __name__ == "__main__":
    app.run(debug=True)