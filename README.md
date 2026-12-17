# Machine learning foundations

Projects on core ML ideas, each tied to a course: the
[Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction)
(DeepLearning.AI and Stanford), which I'm going back through as a refresher, and the
[Hugging Face LLM Course](https://huggingface.co/learn/llm-course). Each one applies the course's
main ideas to a public dataset, outside my work data, and writes up the decisions and takeaways.

These are lighter than my [main portfolio projects](https://marlondocouto.com): one notebook
each, honest baselines, a test set used once, and tests for the parts that could go wrong.
They use my own data and code, not the course's labs.

| Project | Course | Concepts | Data |
|---|---|---|---|
| [01 · Airbnb in Rio de Janeiro](01-rio-airbnb/) | ML Specialization 1 · Supervised learning | Linear regression, cost function, gradient descent, learning rate, feature scaling, polynomial features, overfitting, regularization, logistic regression, decision boundary, threshold | Inside Airbnb, OpenStreetMap |
| [02 · PII detector](02-pii-detector/) | Hugging Face LLM Course (in progress) | Regex and TF-IDF baselines, threshold for a target recall; next: fine-tuning, NER, LoRA | ai4privacy/pii-masking-200k |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r 01-rio-airbnb/requirements.txt -r 02-pii-detector/requirements.txt
```
