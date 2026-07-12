# IMDB_movie_reviews using LSTM,GRU,RNN

## Project Architecture & Core Objective
The core objective of this project is to build an end-to-end Natural Language Processing (NLP) pipeline that ingests raw textual data (such as user reviews or comments), processes it through a vectorized mathematical pipeline, and classifies its emotional underlying sentiment using a trained Gated Recurrent Unit (GRU) model.

Instead of just keeping the model in a Jupyter Notebook, the project is fully wrapped and deployed into a production-ready web interface using Streamlit, allowing real-time, interactive predictions.

## Why Use a GRU (Gated Recurrent Unit)?
When dealing with text, traditional Machine Learning models (like Naive Bayes or Logistic Regression) treat text as a "bag of words," completely ignoring word order and context. While standard Recurrent Neural Networks (RNNs) remember order, they suffer from the Vanishing Gradient Problem—meaning they forget the beginning of a long sentence by the time they reach the end.

To solve this, we use a GRU, which is a specialized, optimized type of Recurrent Neural Network. Here is exactly why it is selected for deployment:
1. Sequential Context Tracking
Text isn't just a collection of words; the order matters. For example, in the phrase "I expected a good movie, but it was a complete disaster," a bag-of-words model might get confused by the word "good." A GRU processes words sequentially and maintains an internal hidden state, allowing it to understand that the word "but" completely shifts the sentiment.

2. The Gating Mechanism
A GRU uses two internal gates to control the flow of information:

Update Gate: Determines how much of the past historical data (words from earlier in the sentence) needs to be passed along to the future.

Reset Gate: Determines how much of the past information to forget or ignore (e.g., ignoring filler words and keeping only sentiment-heavy words).

3. Computationally Efficient for Deployment
While Long Short-Term Memory (LSTM) networks are also popular, GRUs are faster and more efficient.

LSTMs use 3 gates, whereas GRUs only use 2 gates.

Because a GRU has fewer parameters, it trains faster and uses significantly less memory and CPU power.

This makes a GRU the ideal choice for real-time web deployment via Streamlit, ensuring low latency (fast response times) when a user clicks "Predict".

## Understanding Model Accuracy vs. Loss
When presenting this project, evaluating performance using the right metrics is essential. Deep learning models evaluate themselves using two key metrics during training and validation:

1. Accuracy
What it represents: The percentage of text inputs that the model classified correctly (e.g., if your model achieves 88% validation accuracy, it correctly predicts the sentiment of 88 out of 100 new, unseen comments).

Why it matters: It is the most intuitive metric to show stakeholders or present on a resume to demonstrate how reliable the application is.

2. Loss (Binary Cross-Entropy)
What it represents: While accuracy looks at whether the prediction is right or wrong, loss measures how confident the model was in its prediction. It measures the distance between the model's probabilistic prediction (e.g., 85% chance of being positive) and the true label (100% positive).

Why it matters: During training, the optimization algorithm minimizes this loss function to fine-tune the GRU's internal weights, directly driving the accuracy upward.

##The End-to-End Deployment Pipeline
``` text
[ User Text Input ] 
       │
       ▼
[ Preprocessing Pipeline ] ──► (Tokenization & Padding to fixed length)
       │
       ▼
[ GRU Inference Engine ]   ──► (Loads .h5 model weights & predicts probability)
       │
       ▼
[ UI Logic Controller ]    ──► (Conditional map: Probability ──► Custom Alert UI)
```
Phase 1: The Preprocessing Engine
Before the model can evaluate text, the raw string must be prepared. The text passes through an explicit processing pipeline:

Tokenization: Splitting sentences into individual words and converting them into numerical integers based on a predefined vocabulary index.

Padding Sequences: Deep learning models require inputs of a fixed length. Short sentences are padded with zeros, and long sentences are truncated so they map perfectly into a uniform matrix shape.

Phase 2: Inference Engine (gru_sentiment_model.h5)
The application uses TensorFlow/Keras backend to load the compiled, pre-trained model weights stored in your .h5 file. The uniform matrix from the preprocessing stage is fed into the network, running it through the embedded GRU layers to output a continuous prediction probability between 0.0 and 1.0.

Phase 3: Streamlit Interface Deployment
The entire pipeline is driven by an interactive app.py frontend. When a user inputs a review:

The text is instantly captured by Streamlit's text component.

Explicit conditional if-else logic interprets the mathematical output score (e.g., if the score is greater than 0.5, classify as Positive; otherwise, Negative).

The final sentiment label is beautifully displayed using custom, clean UI alert cards to ensure a highly polished user experience.

## Local Setup & Execution Guide
Follow these steps to establish a clean, isolated execution environment and launch the interactive dashboard on your local machine.

Step 1: Clone or Set Up Your Project Directory
Ensure your project directory contains your app.py, gru_sentiment_model.h5, and requirements.txt files. Open this workspace in Visual Studio Code.

Step 2: Establish an Isolated Environment (Recommended)
Create and activate a dedicated virtual environment running Python 3.11:

```Bash
# Create a virtual environment named .venv
python -m venv .venv

# Activate the environment
# On Windows (Command Prompt):
.venv\Scripts\activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate
```
Step 3: Install Dependencies
Utilize the environment dependency manifest to automatically download and configure all necessary packages:

```Bash
pip install --upgrade pip
pip install -r requirements.txt
```
(Note: Ensure your manifest file is saved exactly as requirements.txt with no accidental double file extensions).

Step 4: Run the Streamlit Web Application
Execute the initialization script to run your application locally:

```Bash
streamlit run app.py
```

streamlit deployment: https://imdbmoviereviews-upqz4t4le4thnuqw9updcv.streamlit.app/
