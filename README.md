# Next-Word Prediction using LSTM / GRU

A deep learning NLP project that predicts the next word of a sentence, trained on Shakespeare's *Hamlet*. It covers text preprocessing, sequence modelling with recurrent networks, and a Streamlit app where you type a phrase and get the predicted next word.

## Dataset
`hamlet.txt`: the text of *Hamlet* (about 30,000 words, taken from NLTK's Gutenberg corpus). After tokenisation the vocabulary has **4,818 words**.

## Approach
1. Lower-cased the text and tokenised it with the Keras `Tokenizer`.
2. Generated n-gram sequences from every line (each prefix of a line becomes a training example) and padded them to a fixed length of 14.
3. Used the first 13 tokens as input and the last token as the label (one-hot encoded), with an 80/20 train/validation split.
4. Built a stacked recurrent model: `Embedding(100)` → `LSTM(150)` → `Dropout` → `LSTM(100)` → `Dense(4818, softmax)`. The notebook also defines a GRU version of the same architecture.
5. Trained with Adam and categorical cross-entropy, using early stopping on validation loss (patience 3, best weights restored).
6. Saved the model and tokenizer so the app can load them.

## Run locally
Requires Python 3.9–3.11 (TensorFlow 2.15).

```bash
git clone https://github.com/karthikcompute/LSTM-GRU-End-to-End-Project.git
cd LSTM-GRU-End-to-End-Project
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Type a few words (for example `To be or not to`) and click **Predict Next Word**.

## Repository structure
| File | Purpose |
|---|---|
| `experiemnts.ipynb` | Preprocessing, model definition, training and sample predictions |
| `app.py` | Streamlit app |
| `next_word_lstm.h5` | Trained model used by the app |
| `next_word_lstm_model_with_early_stopping.h5` | Model saved with the early-stopping run |
| `tokenizer.pickle` | Saved tokenizer |
| `hamlet.txt` | Training text |

## Tech stack
Python, TensorFlow, Keras, NLTK, NumPy, Streamlit

## Limitations and next steps
- The model is trained on a single play, so it learns that text well but predicts poorly on new phrases: training accuracy rises while validation accuracy stays low (overfitting). Treat it as a demonstration of the NLP pipeline, not a general next-word model.
- Next steps: a larger corpus, stronger regularisation, a perplexity metric, and top-k word suggestions in the app.
- `nltk` is needed only to re-download the text in the notebook; `hamlet.txt` is already included.

---
Built by [Karthik T](https://www.linkedin.com/in/karthik-t-932564369/)
