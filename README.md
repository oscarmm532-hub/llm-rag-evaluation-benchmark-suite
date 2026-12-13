# Automated LLM & RAG Evaluation Benchmark Suite

An automated AI Engineering evaluation framework built with **Python**, **Scikit-Learn**, **Pandas**, and **Matplotlib** that benchmarks Retrieval-Augmented Generation (RAG) architectures across **Faithfulness**, **Context Precision (MAP@K)**, **Answer Relevance**, and **Latency-Quality-Cost Pareto Frontiers**.

## RAG Evaluation & Benchmarking Architecture
```mermaid
flowchart LR
    A["Golden Technical QA Dataset<br/>Queries & Ground-Truth Docs"] --> B["Candidate RAG Pipelines<br/>Naive • Sliding • Hybrid+Rerank"]
    B --> C["RAGAS-Style Metric Engine<br/>Faithfulness • Precision • Relevance"]
    B --> D["Systems Telemetry Profiler<br/>P95 Latency (ms) & Cost/1k"]
    C --> E["Pareto Frontier Analyzer<br/>Quality vs. Latency & Cost Trade-off"]
    D --> E
```

## RAG Quality Triad & Pareto Frontier Report
<img width="434" height="167" alt="image" src="https://github.com/user-attachments/assets/f20a6e7c-02b7-459e-abca-0848a675dcf9" />


## Project Structure
* `src/rag_evaluator.py` — Evaluates four distinct RAG and LLM pipeline architectures against a curated technical QA benchmark, computing lexical-claim grounding (`Faithfulness`), retrieval ranking (`Context Precision`), TF-IDF cosine query alignment (`Answer Relevance`), harmonic composite RAG scores, and latency-cost Pareto frontiers exported to `rag_evaluation_benchmark_report.png`.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Hallucination & Grounding Audit:** Quantifies claim-level support against retrieved context chunks to penalize ungrounded generations (`Unconstrained High-Temp LLM`) despite fluent phrasing.
* **Harmonic Composite Scoring:** Aggregates Faithfulness, Context Precision, and Answer Relevance into a single balanced quality score that exposes retrieval bottlenecks (`Naive Top-1 Dense`).
* **Systems Cost-Latency Optimization:** Maps P95 inference latency and inference token cost per 1,000 queries against quality gains to identify Pareto-optimal architectures for production deployment.

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/llm-rag-evaluation-benchmark-suite.git](https://github.com/oscarmm532-hub/llm-rag-evaluation-benchmark-suite.git)
cd llm-rag-evaluation-benchmark-suite
pip install -r requirements.txt
python src/rag_evaluator.py
```
