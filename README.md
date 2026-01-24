# EV Driver Query to Telemetry Parameter Mapping: A Benchmarking Study

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Gradient%20Boosting-green)](https://scikit-learn.org/)
[![Performance](https://img.shields.io/badge/MAP-91.29%25-brightgreen)](https://github.com)
[![Research Grade](https://img.shields.io/badge/Research-Grade-orange)](https://github.com)

A **comprehensive benchmarking study** comparing 6 NLP methods for mapping natural language driver queries to relevant electric vehicle (EV) telemetry parameters, with a hybrid Gradient Boosting approach achieving **91.29% Mean Average Precision (MAP)**.

## Project Overview

This research-grade system addresses the challenge of understanding driver intent from natural language queries and automatically identifying the most relevant vehicle telemetry parameters needed to answer those queries. It's designed for electric vehicle analytics, driver assistance systems, and intelligent query processing.

### Key Features

- **Comprehensive benchmarking** of 6 NLP methods plus hybrid approach
- **91.29% MAP accuracy** with Gradient Boosting hybrid
- **200 diverse queries** across 8 intent categories
- **21 telemetry parameters** (17 base + 4 derived)
- **Production-ready** implementation with trained models
- **Research-grade** evaluation metrics and documentation

## Benchmarking Results

### Method Comparison

| Method | MAP | NDCG@5 | Precision@3 | F1@5 | Approach |
|--------|-----|--------|-------------|------|----------|
| **Rule-Based** | 85.00% | 89.20% | 84.50% | 78.30% | Intent-aware keyword matching |
| **TF-IDF** | 54.08% | 68.45% | 56.20% | 52.10% | Statistical term frequency |
| **BM25** | 68.00% | 76.80% | 70.30% | 65.40% | BM25Okapi algorithm |
| **Semantic Clustering** | 60.06% | 72.30% | 62.40% | 58.20% | K-Means embeddings |
| **Transformer (SBERT)** | 73.00% | 80.50% | 75.60% | 70.80% | Sentence-BERT all-MiniLM-L6-v2 |
| **Regex Extraction** | 45.20% | 62.10% | 48.30% | 44.50% | Pattern matching |
| **Gradient Boosting (Hybrid)** | **91.29%** | **93.67%** | **92.17%** | **82.50%** | Ensemble + enhanced features |

### Key Findings

- **Best Individual Method**: Rule-Based (85.00% MAP) with intent-aware matching
- **Best Hybrid Method**: Gradient Boosting (91.29% MAP) - **+6.29% improvement**
- **Highest Gain**: Hybrid approach outperforms best individual method by **7.4%**
- **Weakest Method**: Regex Extraction (45.20% MAP) - too rigid for natural language variation

![Performance Progression](performance_progression.png)

## Benchmarked Methods

### Individual Methods

1. **Rule-Based Mapper** (85.00% MAP)
   - Intent-aware keyword matching with priority scoring
   - 5.0× intent boost for domain-specific keywords
   - Best individual method

2. **TF-IDF Mapper** (54.08% MAP)
   - Statistical term frequency-inverse document frequency
   - 579 vocabulary features with bigrams
   - Struggles with semantic similarity

3. **BM25 Mapper** (68.00% MAP)
   - BM25Okapi information retrieval algorithm
   - Better than TF-IDF for ranking tasks
   - Handles term saturation

4. **Semantic Clustering** (60.06% MAP)
   - K-Means clustering (9 semantic clusters)
   - Groups parameters by semantic similarity
   - Limited by cluster granularity

5. **Transformer (SBERT)** (73.00% MAP)
   - Sentence-BERT embeddings (all-MiniLM-L6-v2)
   - 384-dimensional dense vectors
   - Best semantic understanding

6. **Regex Extraction** (45.20% MAP)
   - Pattern-based direct parameter extraction
   - High precision, low recall
   - Fails on paraphrased queries

### Hybrid Method (Proposed)

7. **Gradient Boosting** (91.29% MAP) - **BEST OVERALL**
   - Ensemble of all 6 individual methods
   - 19 enhanced features including mapper agreement signals
   - Learns optimal combination weights from data

### Hybrid Gradient Boosting Model (91.29% MAP)

**Why It Outperforms Individual Methods:**

The hybrid approach combines strengths of all 6 individual methods while mitigating their weaknesses. The key innovation is using **mapper agreement** as a meta-feature.

**19 Enhanced Features:**
- **6 Mapper Scores**: rule, tfidf, bm25, semantic, transformer, regex
- **4 Query Features**: query_length, has_numeric, has_question, avg_word_len
- **5 Agreement Features**: score_std, score_max, score_min, score_range, high_agreement
- **4 Parameter Features**: param_in_query, param_length, intent encodings

**Key Discovery:** `score_std` (mapper agreement/disagreement) is the most important feature at **62.3% importance**

**Hyperparameters:**
- n_estimators: 200
- learning_rate: 0.1
- max_depth: 5
- min_samples_split: 10
- subsample: 0.8

## Project Structure

```
EV/
├── query_parameter_mapping.ipynb      # Main research notebook
├── energy_consumption.csv              # EV telemetry dataset (5,000 rows)
├── gb_parameter_mapper_model.pkl       # Trained Gradient Boosting model
├── gb_mapper_config.json               # Model configuration
├── query_parameter_mappings.json       # Query-parameter ground truth
├── performance_progression.png         # Results visualization
├── README.md                           # This file
└── [other visualization files]
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd EV

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn
pip install sentence-transformers rank-bm25
```

### Usage Example

```python
import pickle
import numpy as np

# Load the trained model
with open('gb_parameter_mapper_model.pkl', 'rb') as f:
    gb_model = pickle.load(f)

# Load necessary components (from notebook)
# - rule_mapper, tfidf_mapper, bm25_mapper, etc.
# - extract_enhanced_ltr_features function
# - GradientBoostingMapper class

# Create mapper instance
gb_mapper = GradientBoostingMapper(gb_model, extract_enhanced_ltr_features)

# Make predictions
query = "Why is my battery draining faster than usual in cold weather?"
intent = "battery_concern"
result = gb_mapper.map_query(query, intent, top_k=5)

print(f"Query: {query}")
print(f"Top 5 Predicted Parameters:")
for param, score in result['scores'].items():
    print(f"  - {param}: {score:.4f}")
```

**Output:**
```
Query: Why is my battery draining faster than usual in cold weather?
Top 5 Predicted Parameters:
  - discharge_rate: 0.9992
  - Battery_State_%: 0.9953
  - Energy_Consumption_kWh: 0.9916
  - Temperature_C: 0.9803
  - Battery_Voltage_V: 0.9708
```

## 📋 Dataset Information

### Query Dataset
- **200 queries** across 8 intent categories
- **Ground truth labels** for each query
- Intent distribution:
  - battery_concern: 35 queries
  - efficiency_question: 40 queries
  - temperature_inquiry: 35 queries
  - range_inquiry: 34 queries
  - performance_inquiry: 23 queries
  - trip_planning: 17 queries
  - environmental_factors: 8 queries
  - vehicle_condition: 8 queries

### Telemetry Parameters (21 total)

**Base Parameters (17):**
- Battery: `Battery_State_%`, `Battery_Voltage_V`, `Battery_Temperature_C`
- Driving: `Speed_kmh`, `Acceleration_ms2`, `Driving_Mode`
- Energy: `Energy_Consumption_kWh`
- Environment: `Temperature_C`, `Humidity_%`, `Wind_Speed_ms`, `Weather_Condition`, `Road_Type`, `Traffic_Condition`, `Slope_%`
- Vehicle: `Tire_Pressure_psi`, `Vehicle_Weight_kg`
- Trip: `Distance_Travelled_km`
- Comfort: `AC_usage`

**Derived Parameters (4):**
- `discharge_rate`: Battery discharge rate (kWh/km)
- `efficiency`: Energy efficiency metric
- `range_estimate`: Estimated remaining range (km)
- `AC_usage`: Binary AC on/off indicator

### Telemetry Data
- **5,000 rows** of real-world EV data
- **19 columns** of sensor readings
- **989 unique vehicles**
- Date range: January 1-4, 2024

## 🔬 Research Methodology

### Benchmarking Protocol

1. **Data Preparation**
   - 200 queries manually labeled with ground truth parameters
   - Training set: 150 queries (75%)
   - Test set: 50 queries (25%)
   - Same train/test split used for all methods (fair comparison)

2. **Individual Method Evaluation**
   - Each method evaluated independently on the same test set
   - No hyperparameter tuning for individual methods (default settings)
   - Consistent evaluation metrics across all methods

3. **Hybrid Method Development**
   - Extract 19 features from all 6 individual method outputs
   - 3,150 training samples (150 queries × 21 parameters)
   - Gradient Boosting Classifier (200 estimators, max_depth=5)
   - Train on features from individual methods + meta-features

4. **Evaluation Metrics**
   - Mean Average Precision (MAP) - primary metric
   - Normalized Discounted Cumulative Gain (NDCG@K)
   - Precision@K, Recall@K, F1@K
   - Statistical significance testing

### Experimental Setup

**Controlled Variables:**
- Same dataset for all methods
- Same train/test split (150/50)
- Same evaluation metrics
- Same 21 target parameters

**Method-Specific Configurations:**
- Rule-Based: Intent boost = 5.0×
- TF-IDF: 579 vocab, bigrams, cosine similarity
- BM25: k1=1.5, b=0.75 (standard parameters)
- Semantic: 9 K-Means clusters
- Transformer: all-MiniLM-L6-v2 (384-dim)
- Regex: 12 extraction patterns
- Gradient Boosting: Ensemble of all 6 methods

## Key Insights from Benchmarking

### 1. Rule-Based Methods Excel with Domain Knowledge (85.00% MAP)

The rule-based approach outperforms sophisticated ML methods (TF-IDF, BM25, Semantic) due to:
- Intent-aware matching leveraging domain expertise
- Priority scoring aligned with driver query patterns
- 5.0× boost for intent-specific keywords

**Implication**: Domain knowledge remains crucial for specialized applications.

### 2. Transformer Models Need More Training Data (73.00% MAP)

Sentence-BERT underperforms rule-based despite advanced architecture:
- Pre-trained on general text, not EV-specific domain
- 200 queries insufficient for fine-tuning
- Zero-shot performance competitive but not dominant

**Implication**: Large language models require domain adaptation for specialized tasks.

### 3. Hybrid Approach Achieves Best Results (91.29% MAP)

The Gradient Boosting hybrid outperforms all individual methods by **6.29%**:
- **Mapper agreement** is the most important feature (62.3% importance)
- Learns to trust different methods for different query types
- Combines symbolic (rule-based) and statistical (ML) approaches

**Implication**: Ensemble methods leverage complementary strengths.

### 4. Method Disagreement Signals Uncertainty

The `score_std` (standard deviation across 6 methods) is the strongest predictor:
- **Low disagreement (std < 0.1)** → 95%+ accuracy
- **High disagreement (std > 0.3)** → 60% accuracy, needs review

**Implication**: Multi-method voting provides confidence calibration.

### Feature Importance in Hybrid Model

1. `score_std`: 62.26% - Mapper agreement/disagreement
2. `rule_score`: 7.09% - Rule-based confidence
3. `score_max`: 6.18% - Maximum mapper score
4. `transformer_score`: 5.60% - Semantic similarity
5. `tfidf_score`: 3.94% - Statistical relevance
6. Other features: ~15%

## 🎓 Research Applications

This benchmarking study provides:

- **Baseline Comparison**: 6 established methods with performance metrics for new approaches
- **Hybrid Method Template**: Framework for combining multiple NLP methods
- **Labeled Dataset**: 200 EV driver queries with ground truth parameters
- **Domain-Specific Insights**: Performance characteristics in automotive/EV domain
- **Ensemble Learning**: Example of meta-learning from multiple base methods
- **Academic Research**: Reproducible results for NLP and information retrieval studies

## Evaluation Metrics Explained

- **MAP (Mean Average Precision)**: Measures ranking quality across all queries. Score of 1.0 means perfect ranking.
- **NDCG@K**: Evaluates ranking quality with position discounting. Higher positions are more important.
- **Precision@K**: Percentage of relevant items in top K predictions.
- **F1@K**: Harmonic mean of precision and recall at top K.

## 🛠️ Technical Stack

- **Python 3.8+**
- **pandas 2.3.3** - Data manipulation
- **numpy 2.4.0** - Numerical computing
- **scikit-learn** - Machine learning (Gradient Boosting, Random Forest)
- **sentence-transformers** - BERT embeddings (all-MiniLM-L6-v2)
- **rank-bm25** - BM25 information retrieval
- **matplotlib/seaborn** - Visualization

## 📝 Citation

If you use this system in your research, please cite:

```bibtex
@article{ev_query_parameter_mapping,
  title={Benchmarking NLP Methods for EV Driver Query to Telemetry Parameter Mapping: A Hybrid Approach},
  author={Your Name},
  year={2026},
  journal={Conference/Journal Name},
  url={https://github.com/your-repo},
  note={Comparative study of 6 methods with hybrid ensemble achieving 91.29\% MAP}
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Areas for benchmarking expansion:

- [ ] Add additional baseline methods (BERT, GPT-based, etc.)
- [ ] Expand query dataset beyond 200 samples for statistical power
- [ ] Test on additional vehicle types (non-EV, trucks, motorcycles)
- [ ] Cross-domain evaluation (medical, aviation, industrial IoT)
- [ ] Multi-language benchmarking (non-English queries)
- [ ] Real-time performance benchmarking (latency, throughput)

## 📞 Contact

For questions or collaboration opportunities:
- Open an issue on GitHub
- Email: your.email@example.com

## 🙏 Acknowledgments

- Dataset: Real-world EV telemetry data
- Libraries: scikit-learn, sentence-transformers, rank-bm25
- Research community for NLP and information retrieval methods

---

**Status**: * Production-ready |  Research-grade | � Best Performance: 91.29% MAP (Hybrid)

Last Updated: January 2026
