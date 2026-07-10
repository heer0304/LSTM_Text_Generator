import numpy as np
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = tf.keras.models.load_model(
    "models/lstm_model.keras"
)

# Load tokenizer
with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load max length
with open("models/max_len.pkl", "rb") as f:
    max_sequence_len = pickle.load(f)

seed_text = input("Enter starting text: ")

next_words = 20

for _ in range(next_words):

    token_list = tokenizer.texts_to_sequences([seed_text])[0]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len - 1,
        padding='pre'
    )

    token_list = np.reshape(
        token_list,
        (token_list.shape[0], token_list.shape[1], 1)
    )

    predicted = np.argmax(
        model.predict(token_list, verbose=0),
        axis=-1
    )[0]

    output_word = ""

    for word, index in tokenizer.word_index.items():
        if index == predicted:
            output_word = word
            break

    seed_text += " " + output_word

print("\nGenerated Text:")
print(seed_text)