# 🧠 Medical Literature RAG Chatbot

A retrieval-augmented generation (RAG) chatbot that answers questions from **Parkinson's disease / neuromelanin MRI research papers** using a **small language model**, with a **safety guardrail** that refuses to answer when no relevant source is found.

Built by **Balaji Bhookya** (MSc AI in Healthcare, Yuan Ze University) as a self-directed project to learn RAG for healthcare AI.

---

## 🎯 Why this project

In healthcare, an AI that **makes up answers** is dangerous. This project explores how to build a small, local question-answering system that:

- answers **only from trusted documents** (research papers)
- shows **which source** each answer came from
- **refuses** questions it cannot answer from the documents

---

## ⚙️ How it works

```
PDF papers → text chunks → embeddings → FAISS search → top-k chunks → small LLM → answer + sources
                                              ↓
                                 guardrail: if best match score < 0.30 → refuse
```

1. **Load & chunk:** PDF text is split into ~200-word chunks with 40-word overlap (111 chunks from 2 papers)
2. **Embed:** each chunk is converted to a 384-dimensional vector with `all-MiniLM-L6-v2`
3. **Retrieve:** FAISS finds the 4 most similar chunks to the question (cosine similarity)
4. **Generate:** `Qwen2.5-1.5B-Instruct` (small language model, ~3 GB GPU memory) answers using only the retrieved chunks
5. **Guardrail:** if the best retrieval score is below 0.30, the system refuses instead of calling the model

---

## 🛠️ Tech stack

Python · PyTorch · Hugging Face Transformers · Sentence-Transformers · FAISS · pypdf · Google Colab (T4 GPU)

---

## 📊 Evaluation

I tested the system with questions where I knew the correct answer from the papers, plus questions outside the papers' scope.

| Test | Result |
|---|---|
| In-scope questions answered correctly | **4 / 5 (80%)** |
| Out-of-scope questions correctly refused | **3 / 3 (100%)** |

**Example:**
> **Q:** What Dice score did the CNN achieve for substantia nigra segmentation?
> **A:** 0.83 ± 0.04 in the principal dataset and 0.79 ± 0.04 in the external validation dataset.

---

## 🔍 What I learned (problems found and fixed)

- **Hallucination:** In early tests, the small model answered "What is the capital of France?" from its own memory, even though the prompt told it to use only the sources. **Fix:** I added a code-level guardrail using the retrieval confidence score (best score 0.08 vs. ~0.5 for real matches), so off-topic questions are blocked before reaching the model.
- **Vague questions:** With several papers loaded, a question like "How many participants were in the study?" retrieved the wrong paper. Making the question specific improved retrieval.
- **Format instructions:** The small model does not always follow output-format instructions (e.g., listing source numbers), so the code always prints the retrieved sources separately.

---

## ⚠️ Limitations

- Small test set (8 questions); results are a first check, not a full benchmark
- Only 2 papers loaded; accuracy may change with more documents
- Research/learning project only, **not for clinical use**

---

## 🚀 How to run

1. Open the notebook in **Google Colab** and select **Runtime → T4 GPU**
2. Run the cells in order
3. Upload your own research-paper PDFs when asked
4. Use `ask("your question")` to query the papers

> Note: Research papers are **not included** in this repository because they belong to their publishers. Use your own PDFs.

---

## 🔭 Next steps

- Evaluate on a larger question set
- Add more papers and compare retrieval settings (chunk size, top-k)
- Try model compression (quantization) for edge / low-memory devices

---

## 👤 Author

**Balaji Bhookya** · MSc AI in Healthcare, Yuan Ze University, Taiwan

Research: deep learning segmentation of the substantia nigra on neuromelanin MRI

[LinkedIn](https://linkedin.com/in/balaji-rathod-47b510364) · bhukyabalaji174@gmail.com
