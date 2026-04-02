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


#try with angle
def get_phase_data(data):
    global f
    time_span = data["Time"].max() - data["Time"].min()
    channel_a = data["Channel 1"]               #This data tends to be in Volts
    channel_b = data["Channel 2"]               #But more often than not, Channel B is mV so let's scale up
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
    
def get_amp_data(data):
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
    
def get_comb_data(data):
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

def get_vals(root,sample, prefix):
    neg_3 = pd.read_csv("{}/{}-neg-3-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1])
    neg_2 = pd.read_csv("{}/{}-neg-2-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1])
    neg_1 = pd.read_csv("{}/{}-neg-1-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1])
    neg_0_5 = pd.read_csv("{}/{}-neg-0-5-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1])
    zero = pd.read_csv("{}/{}-0-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1]) 
    half = pd.read_csv("{}/{}-0-5-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1])
    one = pd.read_csv("{}/{}-1-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1])
    center = pd.read_csv("{}/{}-1-5-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1])
    two = pd.read_csv("{}/{}-2-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1])
    three = pd.read_csv("{}/{}-3-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1])
    four = pd.read_csv("{}/{}-4-cm.csv_{}.csv".format(root, prefix, sample), skiprows=[1])
    
    neg_3_p_tx = get_phase_data(neg_3)
    neg_3_a_tx = get_amp_data(neg_3)
    neg_3_c_tx = neg_3_p_tx*neg_3_a_tx
    
    neg_2_p_tx = get_phase_data(neg_2)
    neg_2_a_tx = get_amp_data(neg_2)
    neg_2_c_tx = neg_2_p_tx*neg_2_a_tx
    
    neg_1_p_tx = get_phase_data(neg_1)
    neg_1_a_tx = get_amp_data(neg_1)
    neg_1_c_tx = neg_1_p_tx*neg_1_a_tx
    
    neg_0_5_p_tx = get_phase_data(neg_0_5)
    neg_0_5_a_tx = get_amp_data(neg_0_5)
    neg_0_5_c_tx = neg_0_5_p_tx*neg_0_5_a_tx
    
    zero_p_tx = get_phase_data(zero)
    zero_a_tx = get_amp_data(zero)
    zero_c_tx = zero_p_tx*zero_a_tx
    
    half_p_tx = get_phase_data(half)
    half_a_tx = get_amp_data(half)
    half_c_tx = half_p_tx*half_a_tx
    
    one_p_tx = get_phase_data(one)
    one_a_tx = get_amp_data(one)
    one_c_tx = one_p_tx*one_a_tx
    
    center_p_tx = get_phase_data(center)
    center_a_tx = get_amp_data(center)
    center_c_tx = center_p_tx*center_a_tx
    
    two_p_tx = get_phase_data(two)
    two_a_tx = get_amp_data(two)
    two_c_tx = two_p_tx*two_a_tx
    
    three_p_tx = get_phase_data(three)
    three_a_tx = get_amp_data(three)
    three_c_tx = three_p_tx*three_a_tx
    
    four_p_tx = get_phase_data(four)
    four_a_tx = get_amp_data(four)
    four_c_tx = four_p_tx*four_a_tx
    
    amp_tx_data = {
    "Tx Amplitude at 4": four_a_tx, 
    "Tx Amplitude at 3": three_a_tx, 
    "Tx Amplitude at 2": two_a_tx, 
    "Tx Amplitude at 1.5": center_a_tx, 
    "Tx Amplitude at 1": one_a_tx, 
    "Tx Amplitude at 0.5": half_a_tx, 
    "Tx Amplitude at 0": zero_a_tx, 
    "Tx Amplitude at -0.5": neg_0_5_a_tx, 
    "Tx Amplitude at -1": neg_1_a_tx, 
    "Tx Amplitude at -2": neg_2_a_tx, 
    "Tx Amplitude at -3": neg_3_a_tx}
    
    phase_tx_data = { 
    "Tx Phase at 4": four_p_tx, 
    "Tx Phase at 3": three_p_tx, 
    "Tx Phase at 2": two_p_tx, 
    "Tx Phase at 1.5": center_p_tx, 
    "Tx Phase at 1": one_p_tx, 
    "Tx Phase at 0.5": half_p_tx, 
    "Tx Phase at 0": zero_p_tx, 
    "Tx Phase at -0.5": neg_0_5_p_tx, 
    "Tx Phase at -1": neg_1_p_tx, 
    "Tx Phase at -2": neg_2_p_tx, 
    "Tx Phase at -3": neg_3_p_tx}
    
    comb_tx_data = { 
    "Tx Comb at 4": four_c_tx, 
    "Tx Comb at 3": three_c_tx, 
    "Tx Comb at 2": two_c_tx, 
    "Tx Comb at 1.5": center_c_tx, 
    "Tx Comb at 1": one_c_tx, 
    "Tx Comb at 0.5": half_c_tx, 
    "Tx Comb at 0": zero_c_tx, 
    "Tx Comb at -0.5": neg_0_5_c_tx, 
    "Tx Comb at -1": neg_1_c_tx, 
    "Tx Comb at -2": neg_2_c_tx, 
    "Tx Comb at -3": neg_3_c_tx}
   
    amp_tx_df = pd.DataFrame(amp_tx_data, index=f)
    amp_tx_df = amp_tx_df.head(40)
    d = pd.DataFrame(np.zeros((40, 11)), columns=amp_tx_df.columns)
    amp_tx_df = pd.concat([d, amp_tx_df], ignore_index=True, axis=0)
    amp_tx_df = amp_tx_df.reset_index(drop=True)
    amp_tx_df=(amp_tx_df/amp_tx_df.max().max())*255
   
    phase_tx_df = pd.DataFrame(phase_tx_data, index=f)
    phase_tx_df = phase_tx_df.head(40)
    d = pd.DataFrame(np.zeros((40, 11)), columns=phase_tx_df.columns)
    phase_tx_df = pd.concat([d, phase_tx_df], ignore_index=True, axis=0)
    phase_tx_df = phase_tx_df.reset_index(drop=True)
    phase_tx_df=(phase_tx_df/phase_tx_df.max().max())*255
    
    comb_tx_df = pd.DataFrame(comb_tx_data, index=f)
    comb_tx_df = comb_tx_df.head(40)
    d = pd.DataFrame(np.zeros((40, 11)), columns=comb_tx_df.columns)
    comb_tx_df = pd.concat([d, comb_tx_df], ignore_index=True, axis=0)
    comb_tx_df = comb_tx_df.reset_index(drop=True)
    comb_tx_df=(comb_tx_df/comb_tx_df.max().max())*255
    return amp_tx_df, phase_tx_df, comb_tx_df
    

amp_tx_df = pd.DataFrame()
phase_tx_df = pd.DataFrame()
comb_tx_df = pd.DataFrame()
root = "C:/Users/bjarreau/Desktop/five_MHz_6_mm_plate_1_7_mm_hole_preprocessed"
category = "thin"
for sample in range(0, 80):
    prefix = "hole"
    amp_tx_vals, phase_tx_vals, comb_tx_vals = get_vals("{}/{}".format(root, category), sample, prefix)
    amp_tx_vals["Label"] = 0.68
    phase_tx_vals["Label"] = 0.68
    comb_tx_vals["Label"] = 0.68
    amp_tx_df = pd.concat([amp_tx_df, amp_tx_vals])
    phase_tx_df = pd.concat([phase_tx_df, phase_tx_vals])
    comb_tx_df = pd.concat([comb_tx_df, comb_tx_vals])
        
category = "med-thick"
for trial in range(1, 5):
    for sample in range(1, 16):
        prefix = "hole"
        amp_tx_vals, phase_tx_vals, comb_tx_vals = get_vals("{}/{}".format(root, category), sample, prefix)
        amp_tx_vals["Label"] = 3
        phase_tx_vals["Label"] = 3
        comb_tx_vals["Label"] = 3
        amp_tx_df = pd.concat([amp_tx_df, amp_tx_vals])
        phase_tx_df = pd.concat([phase_tx_df, phase_tx_vals])
        comb_tx_df = pd.concat([comb_tx_df, comb_tx_vals])
        
category = "med"
for trial in range(1, 5):
   for sample in range(1, 16):
       prefix = "hole"
       amp_tx_vals, phase_tx_vals, comb_tx_vals = get_vals("{}/{}".format(root, category), sample, prefix)
       amp_tx_vals["Label"] = 1.3
       phase_tx_vals["Label"] = 1.3
       comb_tx_vals["Label"] = 1.3
       amp_tx_df = pd.concat([amp_tx_df, amp_tx_vals])
       phase_tx_df = pd.concat([phase_tx_df, phase_tx_vals])
       comb_tx_df = pd.concat([comb_tx_df, comb_tx_vals])

amp_tx_df = amp_tx_df.reset_index(drop=True)
amp_tx_df.to_csv("{}/Amplitude_Tx.csv".format(root))

phase_tx_df = phase_tx_df.reset_index(drop=True)
phase_tx_df.to_csv("{}/Phase_Tx.csv".format(root))

comb_tx_df = comb_tx_df.reset_index(drop=True)
comb_tx_df.to_csv("{}/Comb_Tx.csv".format(root))