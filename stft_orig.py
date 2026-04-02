import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import cm
import numpy as np
import pandas as pd 
from PIL import Image
import os
import scipy as sp
from scipy.stats import linregress
from scipy import signal
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)
import random

#try with angle
def make_fft_transfer_fn(data):
    global f
    time_span = data["Time"].max() - data["Time"].min()
    channel_a = data["Channel 1"]*1000               #This data tends to be in Volts
    channel_b = data["Channel 2"]*1000               #But more often than not, Channel B is mV so let's scale up
    N=len(data)
    sample_rate = time_span/(N-1)
    t = np.arange(N)*sample_rate
    
    f = np.fft.fftfreq(N, sample_rate)
    f = f[0:int(len(f)/2)]
    
    A = np.fft.fft(channel_a)
    B = np.fft.fft(channel_b)
    tf = []
    for val_a, val_b in zip(A,B):
        if np.abs(val_b) >= 1:
            tf.append(val_a/val_b)
        else:
            tf.append(val_a*val_b)
    tf = np.array(tf)
    tf = np.unwrap(np.angle(tf))
    tf = tf[1:len(f)]
    f = f[1:len(f)]
    return tf
    
def make_fft_amp_transfer_fn(data):
    global f
    time_span = data["Time"].max() - data["Time"].min()
    channel_a = data["Channel 1"]
    channel_b = data["Channel 2"] 
    N=len(data)
    sample_rate = time_span/(N-1)
    t = np.arange(N)*sample_rate
    
    f = np.fft.fftfreq(N, sample_rate)
    f = f[0:int(len(f)/2)]
    
    A = np.fft.fft(channel_a)
    B = np.fft.fft(channel_b)
    tf = []
    for val_a, val_b in zip(A,B):
        if np.abs(val_b) >= 1:
            tf.append(val_a/val_b)
        else:
            tf.append(val_a*val_b)
    tf = np.array(tf)
    tf = np.abs(tf)
    tf = tf
    tf = tf[1:len(f)]
    f = f[1:len(f)]
    
    # plt.plot(f, np.abs(A[1:len(f)+1]), color="blue")
    # plt.plot(f, np.abs(B[1:len(f)+1]), color="red")
    # plt.plot(f, tf, color="yellow")
    # plt.show()
    return tf
    
def make_fft_combined_transfer_fn(data):
    global f
    time_span = data["Time"].max() - data["Time"].min()
    channel_a = data["Channel 1"]
    channel_b = data["Channel 2"] 
    N=len(data)
    sample_rate = time_span/(N-1)
    t = np.arange(N)*sample_rate
    
    f = np.fft.fftfreq(N, sample_rate)
    f = f[0:int(len(f)/2)]
    
    A = np.fft.fft(channel_a)
    B = np.fft.fft(channel_b)
    tf = []
    for val_a, val_b in zip(A,B):
        if np.abs(val_b) >= 1:
            tf.append(val_a/val_b)
        else:
            tf.append(val_a*val_b)
    tf = np.array(tf)
    tf = np.abs(tf)*np.unwrap(np.angle(tf))
    tf = tf
    tf = tf[1:len(f)]
    f = f[1:len(f)]
    
    # plt.plot(f, np.abs(A[1:len(f)+1]), color="blue")
    # plt.plot(f, np.abs(B[1:len(f)+1]), color="red")
    # plt.plot(f, tf, color="yellow")
    # plt.show()
    return tf

categories = ["thick", "med", "thin"]
prefix = "hole"
category = "five_MHz_6_mm_plate_2_mm_hole_preprocessed"

def make_bulk(category, prefix, sample):
    for thickness in categories:
        neg_3 = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-neg-3-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1])
        neg_2 = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-neg-2-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1])
        neg_1 = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-neg-1-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1])
        neg_0_5 = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-neg-0-5-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1])
        zero = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-0-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1]) 
        half = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-0-5-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1])
        one = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-1-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1])
        one_5 = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-1-5-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1])
        two = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-2-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1])
        three = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-3-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1])
        four = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-4-cm.csv_{}.csv".format(category, thickness, prefix, sample), skiprows=[1])
        
        neg_3_fft = make_fft_transfer_fn(neg_3)
        neg_2_fft = make_fft_transfer_fn(neg_2)
        neg_1_fft = make_fft_transfer_fn(neg_1)
        neg_0_5_fft = make_fft_transfer_fn(neg_0_5)
        zero_fft = make_fft_transfer_fn(zero)
        half_fft = make_fft_transfer_fn(half)
        one_fft = make_fft_transfer_fn(one)
        one_5_fft = make_fft_transfer_fn(one_5)
        two_fft = make_fft_transfer_fn(two)
        three_fft = make_fft_transfer_fn(three)
        four_fft = make_fft_transfer_fn(four)

        data = {"-3": neg_3_fft, "-2": neg_2_fft, "-1": neg_1_fft, "-0.5": neg_0_5_fft, "0": zero_fft, "0.5": half_fft, "1": one_fft, "1.5": one_5_fft, "2": two_fft, "3": three_fft, "4": four_fft}
        df = pd.DataFrame(data, index=f)
        df = df.head(40)
        d = pd.DataFrame(np.zeros((40, 11)), columns=df.columns)
        d = pd.concat([d, df], ignore_index=True, axis=0)
        d = d.reset_index(drop=True)
        d=(d/d.max().max())*255
        
        d.to_csv("{}/STFTs/Phase STFTs/{}/{}-{}.csv".format(category, thickness, prefix, sample), header=False, index=False)
        img = Image.fromarray(np.uint8(d) , 'L')
        img.save("{}/STFTs/Phase STFTs/{}/{}-{}.png".format(category, thickness, prefix, sample))
        
        neg_3_fft = make_fft_amp_transfer_fn(neg_3)
        neg_2_fft = make_fft_amp_transfer_fn(neg_2)
        neg_1_fft = make_fft_amp_transfer_fn(neg_1)
        neg_0_5_fft = make_fft_amp_transfer_fn(neg_0_5)
        zero_fft = make_fft_amp_transfer_fn(zero)
        half_fft = make_fft_amp_transfer_fn(half)
        one_fft = make_fft_amp_transfer_fn(one)
        one_5_fft = make_fft_amp_transfer_fn(one_5)
        two_fft = make_fft_amp_transfer_fn(two)
        three_fft = make_fft_amp_transfer_fn(three)
        four_fft = make_fft_amp_transfer_fn(four)

        data = {"-3": neg_3_fft, "-2": neg_2_fft, "-1": neg_1_fft, "-0.5": neg_0_5_fft, "0": zero_fft, "0.5": half_fft, "1": one_fft, "1.5": one_5_fft, "2": two_fft, "3": three_fft, "4": four_fft}
        df = pd.DataFrame(data, index=f)
        df = df.head(40)
        d = pd.DataFrame(np.zeros((40, 11)), columns=df.columns)
        d = pd.concat([d, df], ignore_index=True, axis=0)
        d = d.reset_index(drop=True)
        d=(d/d.max().max())*255
        
        d.to_csv("{}/STFTs/Amplitude STFTs/{}/{}-{}.csv".format(category, thickness, prefix, sample), header=False, index=False)
        img = Image.fromarray(np.uint8(d) , 'L')
        img.save("{}/STFTs/Amplitude STFTs/{}/{}-{}.png".format(category, thickness, prefix, sample))
        
        neg_3_fft = make_fft_combined_transfer_fn(neg_3)
        neg_2_fft = make_fft_combined_transfer_fn(neg_2)
        neg_1_fft = make_fft_combined_transfer_fn(neg_1)
        neg_0_5_fft = make_fft_combined_transfer_fn(neg_0_5)
        zero_fft = make_fft_combined_transfer_fn(zero)
        half_fft = make_fft_combined_transfer_fn(half)
        one_fft = make_fft_combined_transfer_fn(one)
        one_5_fft = make_fft_combined_transfer_fn(one_5)
        two_fft = make_fft_combined_transfer_fn(two)
        three_fft = make_fft_combined_transfer_fn(three)
        four_fft = make_fft_combined_transfer_fn(four)

        data = {"-3": neg_3_fft, "-2": neg_2_fft, "-1": neg_1_fft, "-0.5": neg_0_5_fft, "0": zero_fft, "0.5": half_fft, "1": one_fft, "1.5": one_5_fft, "2": two_fft, "3": three_fft, "4": four_fft}
        df = pd.DataFrame(data, index=f)
        df = df.head(40)
        d = pd.DataFrame(np.zeros((40, 11)), columns=df.columns)
        d = pd.concat([d, df], ignore_index=True, axis=0)
        d = d.reset_index(drop=True)
        d=(d/d.max().max())*255
        
        d.to_csv("{}/STFTs/Combined STFTs/{}/{}-{}.csv".format(category, thickness, prefix, sample), header=False, index=False)
        img = Image.fromarray(np.uint8(d) , 'L')
        img.save("{}/STFTs/Combined STFTs/{}/{}-{}.png".format(category, thickness, prefix, sample))
    

def make_bulk_samples(category, prefix, sample):
    for thickness in categories:
        neg_3 = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-neg-3-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1])
        neg_2 = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-neg-2-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1])
        neg_1 = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-neg-1-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1])
        neg_0_5 = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-neg-0-5-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1])
        zero = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-0-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1]) 
        half = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-0-5-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1])
        one = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-1-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1])
        one_5 = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-1-5-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1])
        two = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-2-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1])
        three = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-3-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1])
        four = pd.read_csv("C:/Users/bjarreau/Desktop/{}/{}/{}-4-cm.csv_{}.csv".format(category, thickness, prefix, random.randint(0, 79)), skiprows=[1])
        
        neg_3_fft = make_fft_transfer_fn(neg_3)
        neg_2_fft = make_fft_transfer_fn(neg_2)
        neg_1_fft = make_fft_transfer_fn(neg_1)
        neg_0_5_fft = make_fft_transfer_fn(neg_0_5)
        zero_fft = make_fft_transfer_fn(zero)
        half_fft = make_fft_transfer_fn(half)
        one_fft = make_fft_transfer_fn(one)
        one_5_fft = make_fft_transfer_fn(one_5)
        two_fft = make_fft_transfer_fn(two)
        three_fft = make_fft_transfer_fn(three)
        four_fft = make_fft_transfer_fn(four)

        data = {"-3": neg_3_fft, "-2": neg_2_fft, "-1": neg_1_fft, "-0.5": neg_0_5_fft, "0": zero_fft, "0.5": half_fft, "1": one_fft, "1.5": one_5_fft, "2": two_fft, "3": three_fft, "4": four_fft}
        df = pd.DataFrame(data, index=f)
        df = df.head(40)
        d = pd.DataFrame(np.zeros((40, 11)), columns=df.columns)
        d = pd.concat([d, df], ignore_index=True, axis=0)
        d = d.reset_index(drop=True)
        d=(d/d.max().max())*255
        
        d.to_csv("{}/STFTs/Extra/Phase STFTs/{}/{}-{}.csv".format(category, thickness, prefix, sample), header=False, index=False)
        img = Image.fromarray(np.uint8(d) , 'L')
        img.save("{}/STFTs/Extra/Phase STFTs/{}/{}-{}.png".format(category, thickness, prefix, sample))
        
        neg_3_fft = make_fft_amp_transfer_fn(neg_3)
        neg_2_fft = make_fft_amp_transfer_fn(neg_2)
        neg_1_fft = make_fft_amp_transfer_fn(neg_1)
        neg_0_5_fft = make_fft_amp_transfer_fn(neg_0_5)
        zero_fft = make_fft_amp_transfer_fn(zero)
        half_fft = make_fft_amp_transfer_fn(half)
        one_fft = make_fft_amp_transfer_fn(one)
        one_5_fft = make_fft_amp_transfer_fn(one_5)
        two_fft = make_fft_amp_transfer_fn(two)
        three_fft = make_fft_amp_transfer_fn(three)
        four_fft = make_fft_amp_transfer_fn(four)

        data = {"-3": neg_3_fft, "-2": neg_2_fft, "-1": neg_1_fft, "-0.5": neg_0_5_fft, "0": zero_fft, "0.5": half_fft, "1": one_fft, "1.5": one_5_fft, "2": two_fft, "3": three_fft, "4": four_fft}
        df = pd.DataFrame(data, index=f)
        df = df.head(40)
        d = pd.DataFrame(np.zeros((40, 11)), columns=df.columns)
        d = pd.concat([d, df], ignore_index=True, axis=0)
        d = d.reset_index(drop=True)
        d=(d/d.max().max())*255
        
        d.to_csv("{}/STFTs/Extra/Amplitude STFTs/{}/{}-{}.csv".format(category, thickness, prefix, sample), header=False, index=False)
        img = Image.fromarray(np.uint8(d) , 'L')
        img.save("{}/STFTs/Extra/Amplitude STFTs/{}/{}-{}.png".format(category, thickness, prefix, sample))
        
        neg_3_fft = make_fft_combined_transfer_fn(neg_3)
        neg_2_fft = make_fft_combined_transfer_fn(neg_2)
        neg_1_fft = make_fft_combined_transfer_fn(neg_1)
        neg_0_5_fft = make_fft_combined_transfer_fn(neg_0_5)
        zero_fft = make_fft_combined_transfer_fn(zero)
        half_fft = make_fft_combined_transfer_fn(half)
        one_fft = make_fft_combined_transfer_fn(one)
        one_5_fft = make_fft_combined_transfer_fn(one_5)
        two_fft = make_fft_combined_transfer_fn(two)
        three_fft = make_fft_combined_transfer_fn(three)
        four_fft = make_fft_combined_transfer_fn(four)

        data = {"-3": neg_3_fft, "-2": neg_2_fft, "-1": neg_1_fft, "-0.5": neg_0_5_fft, "0": zero_fft, "0.5": half_fft, "1": one_fft, "1.5": one_5_fft, "2": two_fft, "3": three_fft, "4": four_fft}
        df = pd.DataFrame(data, index=f)
        df = df.head(40)
        d = pd.DataFrame(np.zeros((40, 11)), columns=df.columns)
        d = pd.concat([d, df], ignore_index=True, axis=0)
        d = d.reset_index(drop=True)
        d=(d/d.max().max())*255
        
        d.to_csv("{}/STFTs/Extra/Combined STFTs/{}/{}-{}.csv".format(category, thickness, prefix, sample), header=False, index=False)
        img = Image.fromarray(np.uint8(d) , 'L')
        img.save("{}/STFTs/Extra/Combined STFTs/{}/{}-{}.png".format(category, thickness, prefix, sample))

for sample in range(0, 80):
    make_bulk(category, prefix, sample)

for sample in range(0, 200):
    make_bulk_samples(category, prefix, sample)