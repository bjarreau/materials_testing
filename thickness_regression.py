import numpy as np
import os
import random
import time
import numpy
import cv2
import pandas as pd
import tensorflow as tf
from PIL import Image
from matplotlib import pyplot as plt
from tensorflow import keras 
from tensorflow.keras import metrics
from tensorflow.keras import backend as K
from tensorflow.keras.models import load_model
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Dropout, Flatten, Activation
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D,Flatten,Dense,Activation,Dropout
from tensorflow.keras.wrappers.scikit_learn import KerasClassifier
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import StratifiedKFold, train_test_split
from kerastuner import RandomSearch

def makeModel(init_mode='uniform', conv_act_func='relu'):
    model = keras.models.Sequential([
    keras.layers.Conv2D(64, (5, 5), (1, 1), padding="Same", activation=conv_act_func, kernel_initializer=init_mode), #4
    keras.layers.Conv2D(64, (5, 5), (1, 1), padding="Same", activation=conv_act_func), #4
    keras.layers.MaxPooling2D((2,2)),
    keras.layers.Conv2D(64, (3, 3), (1, 1), padding="Same", activation=conv_act_func), #4
    keras.layers.Conv2D(96, (3, 3), (1, 1), padding="Same", activation=conv_act_func), #4
    keras.layers.MaxPooling2D((2,2)),
    keras.layers.Flatten(),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(450, activation=conv_act_func),
    keras.layers.Dense(1, activation='tanh') # this says "do regression"
    ])
    model.compile(loss='mean_absolute_percentage_error', optimizer=Adam(lr=5e-4)) #
    return model
    
def build_model(hp):
    model = keras.Sequential([
    keras.layers.Conv2D(
        filters=64,
        kernel_size=5,
        activation='relu',
        padding='same'),
    keras.layers.Conv2D(
        filters=hp.Int('conv_1_filter', min_value=32, max_value=64, step=1),
        kernel_size=5,
        activation='relu',
        padding='same'),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(
        filters=hp.Int('conv_2_filter', min_value=64, max_value=128, step=1),
        kernel_size=3,
        activation='relu',
        padding='same'
    ),
    keras.layers.Conv2D(
       filters=hp.Int('conv_3_filter', min_value=64, max_value=128, step=1),
       kernel_size=3,
      activation='relu',
      padding='same'
    ),
    keras.layers.MaxPooling2D((2, 2)),
    # adding flatten layer    
    keras.layers.Flatten(),
    # adding dense layer    
    keras.layers.Dropout(0.5),
    keras.layers.Dense(
        units=442,
        activation='relu'
    ),
    # output layer    
    keras.layers.Dense(1, activation='relu')
    ])
    #compilation of model
    model.compile(optimizer=Adam(lr=5e-4), loss='mean_absolute_percentage_error')
    return model
    
def summarize_diagnostics(history):
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.show()

def split_data(df, data_type, specimen_type):
    images = []
	# loop over the indexes of the houses
    #subdata = df.loc[df['File'].str.contains(specimen_type)]
    subdata = df.loc[df['Acoustic Information'] == data_type]
    return subdata
    
def load_images(df):
    images = []
    for i in df["File"].values:
        image = cv2.imread(i)
        row,col,ch= image.shape
        if row > 80:
            half = int(row/2)
            image = image[(half-40):(half+40), 0:11]

        #im = np.empty(image.shape, np.uint8)
        #noisy = cv2.randu(im,(-10),(10)) + image
        images.append(image)
    return np.array(images)
        
data_dir = "./Thickness/Hole"
specimen_type = "preprocessed" #options Hole, No Hole, Combined
data_type = "Combined STFTs" #options Phase, Amplitude, Transfer Fn Amplitude, Transfer Fn Phase, STFT TF Combined, STFT Combined

batch_size = 16 #630

df = pd.read_csv("{}/DataFrame.csv".format(data_dir))

# read the csv to a dataframe
# get all entries you care about based on specimen_type and data_type
# create datasets by splitting train and test_dir
# associate each file to the path length

main_ds = split_data(df, data_type, specimen_type)
#extra_ds = split_data(df, "No Hole", data_type)
#extra_ds.loc[extra_ds['Specimen Type'] == "No Hole", "Disc Height"] = 0
#main_ds = main_ds.append(extra_ds, ignore_index = True)
images = load_images(main_ds)

(train_ds, val_ds, train_images, val_images) = train_test_split(main_ds, images, test_size=0.4, random_state=42)
(val_ds, test_ds, val_images, test_images) = train_test_split(val_ds, val_images, test_size=0.5, random_state=42)

print("{} train images, {} test images, {} validation images".format(len(train_images), len(test_images), len(val_images)))

maxLen = train_ds["Path Length"].max()
train_labels = train_ds["Path Length"]/maxLen
test_labels = test_ds["Path Length"]/maxLen
val_labels = val_ds["Path Length"]/maxLen

train_images = train_images/255.0
val_images = val_images/255.0
test_images = test_images/255.0

print("{} train labels, {} test labels, {} validation labels".format(len(train_labels), len(test_labels), len(val_labels)))

model = makeModel()

# tuner = RandomSearch(build_model, objective='val_loss', max_trials = 10)
# tuner.search(x=train_images, y=train_labels, epochs=15, validation_data=(val_images, val_labels))

# model=tuner.get_best_models(num_models=1)[0]
# model.summary()

callback = keras.callbacks.EarlyStopping(monitor='loss', patience=3, min_delta=0.001)
history = model.fit(x=train_images, y=train_labels, validation_data=(val_images, val_labels), callbacks=[callback], epochs=100)

model.summary()
model.save('fft_tx_amp_model.h5')
              
preds = model.predict(test_images)
preds = preds.flatten()
diff = preds - test_labels
percentDiff = (diff / test_labels) * 100
absPercentDiff = np.abs(percentDiff)

mean = np.mean(absPercentDiff)
std = np.std(absPercentDiff)

for pred, act in zip(preds, test_labels):
    print("Predicted {} Actual {}".format(pred*maxLen, act*maxLen))

# finally, show some statistics on our model
print("[INFO] avg. path height: {}, std height: {}".format(
	df["Disc Height"].mean(), df["Disc Height"].std()))
print("[INFO] mean: {:.2f}%, std: {:.2f}%".format(mean, std))          
              
summarize_diagnostics(history)

test_labels = test_labels*maxLen
preds = preds*maxLen
plt.scatter(test_labels, preds)
z = np.polyfit(test_labels, preds, 1)
p = np.poly1d(z)
plt.plot(test_labels, p(test_labels))
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.show()

#On independent dataset, 
#the Hole phase model obtains only an accuracy of 50.37%
#the Hole amplitude model obtains only an accuracy of 99.26%
#the Hole tx amplitude model obtains only an accuracy of 99.26%
#the Hole tx phase model obtains only an accuracy of 95.56%

#On independent dataset,
#the No Hole phase model obtains only an accuracy of 42.223%
#the No Hole amplitude model obtains only an accuracy of 97.04%
#the No Hole tx amplitude model obtains only an accuracy of 96.29%
#the No Hole tx phase model obtains only an accuracy of 98.52%
