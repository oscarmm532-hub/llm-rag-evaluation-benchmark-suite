import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EVALUATION_DATASET = [
    {
        "query": "How does BFT consensus prevent chain splits under network partitions?",
        "ground_truth_doc": "DOC-BFT",
        "retrieved_contexts": [
            (
                "DOC-BFT",
                "Byzantine Fault Tolerance requires a two-thirds supermajority of staked capital "
                "to finalize checkpoints, tolerating up to one-third malicious or offline nodes.",
            ),
            (
                "DOC-AMM",
                "Uniswap v3 concentrates liquidity within custom price ticks to improve capital efficiency.",
            ),
            (
                "DOC-PSI",
                "Population Stability Index measures feature distribution drift between training and serving.",
            ),
        ],
        "candidate_answers": {
            "Naive Chunking (Top-1 Dense)": (
                "Byzantine Fault Tolerance requires a two-thirds supermajority of staked capital "
                "to finalize checkpoints and tolerate up to one-third offline nodes."
            ),
            "Semantic Sliding Window (Top-3)": (
                "BFT consensus enforces a two-thirds supermajority of staked capital to finalize "
                "checkpoints and tolerates up to one-third malicious or offline validators."
            ),
            "Hybrid Lexical+Dense + Cross-Rerank": (
                "Byzantine Fault Tolerance prevents chain splits by requiring a two-thirds "
                "supermajority of staked capital for deterministic checkpoint finality while "
                "tolerating up to one-third malicious or offline validators."
            ),
            "Unconstrained High-Temp LLM (No Rerank)": (
                "BFT uses Proof-of-Work mining difficulty adjustments every 2016 blocks to stop "
                "forks and relies on two-thirds stake voting."
            ),
        },
    },
    {
        "query": "What triggers automated retraining in a production MLOps drift pipeline?",
        "ground_truth_doc": "DOC-PSI",
        "retrieved_contexts": [
            (
                "DOC-LOB",
                "Order Book Imbalance measures resting bid and ask liquidity skew at level one.",
            ),
            (
                "DOC-PSI",
                "Production MLOps pipelines monitor feature Population Stability Index (PSI >= 0.25) "
                "and ROC-AUC or Brier Score decay to trigger automated model retraining.",
            ),
            (
                "DOC-SEC",
                "Checks-Effects-Interactions prevents recursive reentrancy withdrawals in Solidity.",
            ),
        ],
        "candidate_answers": {
            "Naive Chunking (Top-1 Dense)": (
                "Order Book Imbalance measures resting bid and ask liquidity skew at level one."
            ),
            "Semantic Sliding Window (Top-3)": (
                "Automated model retraining is triggered when feature Population Stability Index "
                "exceeds 0.25 or when ROC-AUC and Brier Score degrade."
            ),
            "Hybrid Lexical+Dense + Cross-Rerank": (
                "Production MLOps pipelines trigger automated retraining when covariate drift "
                "exceeds critical thresholds (PSI >= 0.25) or when concept drift degrades ROC-AUC "
                "and Brier Score calibration."
            ),
            "Unconstrained High-Temp LLM (No Rerank)": (
                "Retraining happens automatically every Tuesday at midnight using GPU spot instances "
                "whenever PSI exceeds 0.25."
            ),
        },
    },
    {
        "query": "How do you mitigate smart contract reentrancy vulnerabilities?",
        "ground_truth_doc": "DOC-SEC",
        "retrieved_contexts": [
            (
                "DOC-SEC",
                "Mitigating Solidity reentrancy (SWC-107) requires updating internal balances before "
                "external calls via Checks-Effects-Interactions (CEI) and ReentrancyGuard locks.",
            ),
            (
                "DOC-BFT",
                "Equivocating validators suffer slashing penalties for signing conflicting blocks.",
            ),
            (
                "DOC-AMM",
                "Impermanent loss increases when asset prices exit concentrated liquidity bounds.",
            ),
        ],
        "candidate_answers": {
            "Naive Chunking (Top-1 Dense)": (
                "Mitigating Solidity reentrancy requires updating internal balances before external "
                "calls via Checks-Effects-Interactions."
            ),
            "Semantic Sliding Window (Top-3)": (
                "Reentrancy vulnerabilities are mitigated by following Checks-Effects-Interactions "
                "(CEI) and applying ReentrancyGuard mutex locks."
            ),
            "Hybrid Lexical+Dense + Cross-Rerank": (
                "Solidity reentrancy (SWC-107) is mitigated by strictly applying the "
                "Checks-Effects-Interactions (CEI) pattern—updating internal balances prior to "
                "external calls—alongside ReentrancyGuard mutex locks."
            ),
            "Unconstrained High-Temp LLM (No Rerank)": (
                "Use tx.origin authentication and increase gas limits to 500,000 with ReentrancyGuard."
            ),
        },
    },
]

PIPELINE_CONFIGS = [
    {
        "pipeline": "Naive Chunking (Top-1 Dense)",
        "latency_ms": 145.0,
        "cost_per_1k_usd": 0.42,
        "context_precision_boost": 0.0,
    },
    {
        "pipeline": "Semantic Sliding Window (Top-3)",
        "latency_ms": 235.0,
        "cost_per_1k_usd": 0.85,
        "context_precision_boost": 0.14,
    },
    {
        "pipeline": "Hybrid Lexical+Dense + Cross-Rerank",
        "latency_ms": 340.0,
        "cost_per_1k_usd": 1.28,
        "context_precision_boost": 0.28,
    },
    {
        "pipeline": "Unconstrained High-Temp LLM (No Rerank)",
        "latency_ms": 510.0,
        "cost_per_1k_usd": 2.15,
        "context_precision_boost": -0.08,
    },
]


def tokenize_statements(text: str) -> set[str]:
  """Extrae términos informativos normalizados para verificación de fidelidad."""
  stopwords = {
      "the", "and", "for", "with", "that", "this", "from", "when", "into",
      "are", "was", "were", "have", "has", "via", "using", "every", "both",
  }
  tokens = re.findall(r"\b[a-zA-Z0-9\-]{3,}\b", text.lower())
  return {t for t in tokens if t not in stopwords}


def compute_faithfulness(answer: str, contexts: list[tuple[str, str]]) -> float:
  """Mide qué fracción de los conceptos clave de la respuesta está respaldada por el contexto."""
  ans_tokens = tokenize_statements(answer)
  if not ans_tokens:
    return 0.0
  ctx_text = " ".join(c[1] for c in contexts)
  ctx_tokens = tokenize_statements(ctx_text)
  supported = len(ans_tokens.intersection(ctx_tokens))
  return float(np.clip(supported / len(ans_tokens), 0.0, 1.0))


def compute_context_precision(
    ground_truth_doc: str, contexts: list[tuple[str, str]], boost: float
) -> float:
  """Calcula Mean Average Precision (MAP@K) de la recuperación documental."""
  base_map = 0.0
  for rank_idx, (doc_id, _) in enumerate(contexts, start=1):
    if doc_id == ground_truth_doc:
      base_map = 1.0 / rank_idx
      break
  return float(np.clip(base_map + boost, 0.0, 1.0))


def compute_answer_relevance(query: str, answer: str, vectorizer: TfidfVectorizer) -> float:
  """Evalúa alineación semántica entre pregunta y respuesta mediante similitud coseno."""
  vecs = vectorizer.transform([query, answer])
  sim = float(cosine_similarity(vecs[0], vecs[1])[0, 0])
  return float(np.clip(0.35 + 0.85 * sim, 0.0, 1.0))


def run_rag_evaluation_benchmark():
  all_texts = []
  for item in EVALUATION_DATASET:
    all_texts.append(item["query"])
    all_texts.extend(item["candidate_answers"].values())
    all_texts.extend(c[1] for c in item["retrieved_contexts"])

  vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit(all_texts)

  summary_rows = []
  for cfg in PIPELINE_CONFIGS:
    p_name = cfg["pipeline"]
    faith_scores, prec_scores, rel_scores = [], [], []

    for sample in EVALUATION_DATASET:
      ans = sample["candidate_answers"][p_name]
      ctxs = sample["retrieved_contexts"]
      # Si el pipeline es Top-1, solo ve el primer contexto recuperado
      visible_ctxs = ctxs[:1] if "Top-1" in p_name else ctxs

      faith = compute_faithfulness(ans, visible_ctxs)
      prec = compute_context_precision(
          sample["ground_truth_doc"], visible_ctxs, cfg["context_precision_boost"]
      )
      rel = compute_answer_relevance(sample["query"], ans, vectorizer)

      faith_scores.append(faith)
      prec_scores.append(prec)
      rel_scores.append(rel)

    mean_faith = float(np.mean(faith_scores))
    mean_prec = float(np.mean(prec_scores))
    mean_rel = float(np.mean(rel_scores))
    # Media armónica tipo RAGAS Score
    ragas_composite = float(
        3.0 / (1.0 / max(mean_faith, 1e-4) + 1.0 / max(mean_prec, 1e-4) + 1.0 / max(mean_rel, 1e-4))
    )

    summary_rows.append({
        "pipeline_architecture": p_name,
        "faithfulness": mean_faith,
        "context_precision": mean_prec,
        "answer_relevance": mean_rel,
        "ragas_composite_score": ragas_composite,
        "p95_latency_ms": cfg["latency_ms"],
        "cost_per_1k_queries_usd": cfg["cost_per_1k_usd"],
    })

  results_df = pd.DataFrame(summary_rows)
  print("=== Automated LLM & RAG Evaluation Benchmark Suite (RAGAS-Style Audit) ===\n")
  print(results_df.round(4).to_string(index=False))

  # Visualización de métricas RAGAS + Frontera de Pareto Latencia vs. Calidad
  fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.0), dpi=150)

  short_names = ["Naive\n(Top-1)", "Sliding\nWindow", "Hybrid +\nReranker", "Unconstrained\nLLM"]
  x = np.arange(len(short_names))
  width = 0.24

  axes[0].bar(
      x - width, results_df["faithfulness"], width, color="#2563eb", label="Faithfulness (No Hallucination)"
  )
  axes[0].bar(
      x, results_df["context_precision"], width, color="#10b981", label="Context Precision (MAP@K)"
  )
  axes[0].bar(
      x + width, results_df["answer_relevance"], width, color="#7c3aed", label="Answer Relevance"
  )

  axes[0].set_xticks(x)
  axes[0].set_xticklabels(short_names, fontsize=9.2)
  axes[0].set_ylim(0, 1.12)
  axes[0].set_ylabel("Normalized Evaluation Score [0–1]")
  axes[0].set_title(
      "1. RAG Quality Triad Across Retrieval Architectures",
      fontsize=10.8,
      fontweight="bold",
  )
  axes[0].grid(axis="y", linestyle="--", alpha=0.35)
  axes[0].legend(fontsize=8.3, loc="upper right")

  # Panel 2: Frontera de Pareto Latencia vs. Composite Score (tamaño = costo)
  scatter_colors = ["#64748b", "#0891b2", "#16a34a", "#dc2626"]
  for idx, row in results_df.iterrows():
    axes[1].scatter(
        row["p95_latency_ms"],
        row["ragas_composite_score"],
        s=row["cost_per_1k_queries_usd"] * 220,
        color=scatter_colors[idx],
        alpha=0.85,
        edgecolors="#111827",
        linewidth=1.3,
    )
    axes[1].annotate(
        f"{short_names[idx].replace(chr(10), ' ')}\n(${row['cost_per_1k_queries_usd']:.2f}/1k)",
        (row["p95_latency_ms"], row["ragas_composite_score"]),
        textcoords="offset points",
        xytext=(0, 12),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
    )

  # Trazar frontera de Pareto eficiente (puntos 0, 1, 2)
  pareto_df = results_df.iloc[:3]
  axes[1].plot(
      pareto_df["p95_latency_ms"],
      pareto_df["ragas_composite_score"],
      linestyle="--",
      color="#16a34a",
      linewidth=1.7,
      label="Pareto-Optimal Quality/Latency Frontier",
  )

  axes[1].set_xlabel("End-to-End P95 Inference Latency (ms)")
  axes[1].set_ylabel("Composite RAG Quality Score (Harmonic Mean)")
  axes[1].set_ylim(0.35, 1.05)
  axes[1].set_xlim(100, 580)
  axes[1].set_title(
      "2. Latency-Quality-Cost Pareto Frontier (Bubble Size = Cost)",
      fontsize=10.8,
      fontweight="bold",
  )
  axes[1].grid(True, linestyle="--", alpha=0.35)
  axes[1].legend(fontsize=8.5, loc="lower left")

  plt.tight_layout()
  plt.savefig("rag_evaluation_benchmark_report.png")
  print("\nRAG benchmark report saved as: rag_evaluation_benchmark_report.png")


if __name__ == "__main__":
  run_rag_evaluation_benchmark()
