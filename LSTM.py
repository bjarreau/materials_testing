import numpy as np
import os
import random
import time
import pandas as pd
import tensorflow as tf
from PIL import Image
from matplotlib import pyplot as plt
from tensorflow import keras
from tensorflow.keras import metrics
from tensorflow.keras import backend as K
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.layers import Concatenate, LSTM, Dense, Bidirectional, Input, Dropout
from tensorflow.keras.wrappers.scikit_learn import KerasClassifier
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2, l1
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, classification_report


def summarize_diagnostics(history):
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.show()

def summarize_diagnostics(history):
    plt.plot(history.history['acc'], label='Training Accuracy')
    plt.plot(history.history['val_acc'], label='Validation Accuracy')
    plt.legend()
    plt.show()
    
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.show()
    
def convert_labels(labels):
    new_labels = []
    for label in labels:
        if label == "no hole centered":
            new_labels.append(0)
        elif label == "hole-filled centered":
            new_labels.append(1)
        elif label == "hole centered":
            new_labels.append(2)
        elif label == "no hole right":
            new_labels.append(3)
        elif label == "no hole shifted":
            new_labels.append(4)
        elif label == "hole filled right":
            new_labels.append(5)
        elif label == "hole filled shifted":
            new_labels.append(6)
        elif label == "hole right":
            new_labels.append(7)
        elif label == "hole shifted":
            new_labels.append(8)
    return np.asarray(new_labels)
          

data_dir = "C:/Users/bjarreau/Desktop/original/Phase STFTs Shifted/LSTM.csv"
batch_size = 32

df = pd.read_csv(data_dir)
df = df.drop('Unnamed: 0', axis=1)

block_size = 15
max = len(df)/15
index = np.random.choice(np.arange(0, int(max)), int(max), replace=False)
num_samples = len(index)

df = [df.iloc[int(x*15):int(x*15)+block_size] for x in index]
df = pd.concat(df)

print(len(df))

labels = convert_labels(df['Experiment'])

# remove things that correspond to the label, acoustic path length
df = df.drop('Experiment', axis=1)

for i in range(0,200):
    field = "{}".format(i)
    df[field] = df[field]/df[field].max()

print(df.head(15))

split1 = int(0.6*len(df))
split2 = int(0.8*len(df))

# This needs to select 17 samples at a time at random from the df
x_train_step = df[:split1].astype(np.float32)
x_test_step = df[split1:split2].astype(np.float32)
x_val_step = df[split2:].astype(np.float32)

y_train_step = labels[:split1][::15]
y_test_step = labels[split1:split2][::15]
y_val_step = labels[split2:][::15]

print(y_test_step)

# How do we shape this???
x_train_step = x_train_step.values.reshape(int(x_train_step.shape[0]/15), 15, 200)
x_test_step = x_test_step.values.reshape(int(x_test_step.shape[0]/15), 15, 200)
x_val_step = x_val_step.values.reshape(int(x_val_step.shape[0]/15), 15, 200)

rec_in = Input(shape=(15, 200))
rec_1 = LSTM(units=100, return_sequences=True, name="LSTM_1")(rec_in)
rec_2 = LSTM(units=80, name="LSTM_2")(rec_1)
rec_4 = Dropout(0.5)(rec_2)
rec_5 = Dense(90, activation="sigmoid")(rec_4)
output = Dense(9, activation="softmax")(rec_5)

model = Model(inputs=[rec_in], outputs=[output])
model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=0.0005), metrics=["acc"])
callback = keras.callbacks.EarlyStopping(
    monitor='loss', patience=3, min_delta=0.00001)
history = model.fit([x_train_step], y_train_step, validation_data=(
    [x_val_step], y_val_step), batch_size=batch_size, callbacks=[callback], epochs=100)
model.summary()
model.save('lstm_amp_model.h5')
summarize_diagnostics(history)

#keras.utils.plot_model(model, to_file="lstm_model.png",
#                       show_shapes=True, show_layer_names=True)

_, acc = model.evaluate(x_test_step, y_test_step, verbose=0)
print('Accuracy > %.3f' % (acc * 100.0))


pred_classes = np.argmax(model.predict(x_test_step, verbose=0), axis=-1)
print(pred_classes)
print(y_test_step)

print(classification_report(y_test_step, pred_classes))

#df = pd.DataFrame(columns=["Actual", "Prediction", "Error (%)"])
#actual = []
#preds = []
#for (real, p) in zip(y_test, pred):
#    actual.append(real*factor)
#    preds.append(p*factor)
#
#print(r2_score(np.asarray(actual), np.asarray(preds)))
#
#m, b = np.polyfit(actual, preds, 1)
#
#plt.scatter(actual, preds)
#plt.plot(actual, m*actual+b)
#plt.show()

#acc on lstm tf fn phase: 100%
