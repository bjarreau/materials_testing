import numpy as np
import os
import random
import time
import cv2
import numpy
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
    keras.layers.Conv2D(64, (3, 3), (1, 1), activation=conv_act_func, padding="Same", kernel_initializer=init_mode), #4
    keras.layers.MaxPooling2D((2,2)),
    keras.layers.Conv2D(64, (2, 2), (1, 1), activation=conv_act_func, padding="Same"), #4
    keras.layers.MaxPooling2D((2,2)),
    keras.layers.Conv2D(32, (2, 2), (1, 1), activation=conv_act_func, padding="Same"), #4
    keras.layers.Flatten(),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(93, activation=conv_act_func), #240
    keras.layers.Dense(5, activation='softmax') #for n labels
    ])
    model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=0.0005), metrics=['acc']) #
    return model
    
def build_model(hp):
    model = keras.Sequential([
    keras.layers.Conv2D(
        filters=hp.Int('conv_1_filter', min_value=32, max_value=128, step=2),
        kernel_size=hp.Choice('conv_1_kernel', values = [3,5]),
        activation='relu'),
    keras.layers.Conv2D(
        filters=hp.Int('conv_2_filter', min_value=32, max_value=128, step=1),
        kernel_size=hp.Choice('conv_2_kernel', values = [2, 3]),
        activation='relu'
    ),
    # adding flatten layer    
    keras.layers.Flatten(),
    # adding dense layer    
    keras.layers.Dropout(0.5),
    keras.layers.Dense(
        units=hp.Int('dense_1_units', min_value=100, max_value=300),
        activation='relu'
    ),
    # output layer    
    keras.layers.Dense(3, activation='softmax')
    ])
    #compilation of model
    model.compile(optimizer=keras.optimizers.Adam(hp.Choice('learning_rate', values=[5e-3, 1e-3, 5e-4, 1e-4])),
              loss='sparse_categorical_crossentropy',
              metrics=['acc'])
    return model
    
def summarize_diagnostics(history):
    plt.plot(history.history['acc'], label='Training Accuracy')
    plt.plot(history.history['val_acc'], label='Validation Accuracy')
    plt.legend()
    plt.show()
    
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
    
def make_labels(v):
    if v < 10:
        return 0
    elif v < 40:
        return 1
    elif v < 100:
        return 2
    elif v < 200:
        return 3
    else:
        return 4
    
def load_images(df):
    images = []
    for i in df["File"].values:
        image = cv2.imread(i)
        row,col,ch= image.shape
        if row > 80:
            half = int(row/2)
            image = image[(half-40):(half+40), 0:11]

        im = np.empty(image.shape, np.uint8)
        noisy = cv2.randu(im,(-10),(10)) + image
        images.append(noisy)
    return np.array(images)
        
data_dir = "./Thickness/Hole"
specimen_type = "preprocessed" #options Hole, No Hole, Combined
data_type = "Amplitude STFTs" #options Phase, Amplitude, Transfer Fn Amplitude, Transfer Fn Phase, STFT TF Combined, STFT Combined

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
train_labels = np.array(list(map(make_labels, train_ds["Path Length"])))
test_labels = np.array(list(map(make_labels, test_ds["Path Length"])))
val_labels = np.array(list(map(make_labels, val_ds["Path Length"])))

train_images = train_images/255.0
val_images = val_images/255.0
test_images = test_images/255.0
  
print(np.unique(train_labels))

model = makeModel()

# tuner = RandomSearch(build_model, objective='val_acc', max_trials = 20)
# tuner.search(train_ds, epochs=5, validation_data=val_ds)

# model=tuner.get_best_models(num_models=1)[0]
# model.summary()

# strtkFold = StratifiedKFold(n_splits=5)
# kfold = strtkFold.split(image_batch, labels_batch)
# scores = []
# inv_scores = []
# for k, (train, test) in enumerate(kfold):
    # print("Training on {} and Testing with {}".format(len(image_batch.numpy()[test, :]), len(image_batch.numpy()[train, :])))
    # model = makeModel()
    # callback = keras.callbacks.EarlyStopping(monitor='loss', patience=1, min_delta=0.001)
    # model.fit(image_batch.numpy()[test, :], labels_batch.numpy()[test], callbacks=[callback], epochs=15)
    # _, acc = model.evaluate(image_batch.numpy()[train, :], labels_batch.numpy()[train], verbose=0)
    # scores.append(acc)
    # print("Fold {}, Accuracy {}".format(k+1, acc))
    
    # inv_model = makeModel()
    # print("Training on {} and Testing with {}".format(len(image_batch.numpy()[train, :]), len(image_batch.numpy()[test, :])))
    # inv_model.fit(image_batch.numpy()[train, :], labels_batch.numpy()[train], callbacks=[callback], epochs=15)
    # _, acc = inv_model.evaluate(image_batch.numpy()[test, :], labels_batch.numpy()[test], verbose=0)
    # inv_scores.append(acc)
    # print("Fold {}, Accuracy {}".format(k+1, acc))


# print("Cross fold validation accuracy {} +/- {}".format(np.mean(scores), np.std(scores)))
# print("Inv Cross fold validation accuracy {} +/- {}".format(np.mean(inv_scores), np.std(inv_scores)))

# names = ['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4', 'Fold 5']

# plt.figure(figsize=(9, 2))
# plt.subplot(121)
# plt.bar(names, inv_scores)
# plt.title("Large Training Set")
# plt.subplot(122)
# plt.bar(names, scores)
# plt.title("Small Training Set")
# plt.show()

callback = keras.callbacks.EarlyStopping(monitor='loss', patience=2, min_delta=0.001)
history = model.fit(x=train_images, y=train_labels, validation_data=(val_images, val_labels), callbacks=[callback], epochs=100)

model.summary()
model.save('fft_tx_amp_model.h5')
    
total_acc = 0    
for i in range(0, 3):             
    _, acc = model.evaluate(x=test_images, y=test_labels, verbose=0)
    total_acc = total_acc + acc

print('> %.3f' % (total_acc/3 * 100.0))
summarize_diagnostics(history)

#On independent dataset,
#the combined phase model obtains only an accuracy of 32.22%
#the combined amplitude model obtains only an accuracy of 92.96%
#the combined tx amplitude model obtains only an accuracy of 97.037%
#the combined tx phase model obtains only an accuracy of 94.81%
