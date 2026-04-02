import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import cm
import numpy as np
import pandas as pd 
import math
from PIL import Image
import os
import scipy as sp
from scipy.stats import linregress
from scipy import signal
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)

def find_path(dist):
    return 2*math.pi*dist/wavelength
    
def find_height(experiment, plate):
    disc = 0
    if experiment == "thin" or experiment == "Thin":
        disc = 0.68
    elif experiment == "thick":
        disc = 6.46
    elif experiment == "med-thick":
        disc = 3
    elif experiment == "med":
        disc = 1.32
    elif experiment == "Thick":
        disc = 4.5
    length = plate + disc
    return length, disc
    

# for dir in Thickness, we will create a dataframe
df = pd.DataFrame(columns = ['File', 'Specimen Type', 'Acoustic Information', 'Set', 'Path Length', 'Height', "Disc Height"])
parent = "C:/Users/bjarreau/Desktop/five_MHz_6_mm_plate_6_mm_hole_preprocessed/STFTs"
category = "6 MM Hole"
plate = 6
wavelength = 0.07 #5 MHz in air
for datatype in next(os.walk(parent))[1]:
    print(datatype)
    if datatype == "Extra":
        for subtype in next(os.walk("{}/{}".format(parent, datatype)))[1]:
            print(" -- {}".format(subtype))
            for experiment in next(os.walk("{}/{}/{}".format(parent, datatype, subtype)))[1]:
                for file in next(os.walk("{}/{}/{}/{}".format(parent, datatype, subtype, experiment)))[2]:
                    if ".png" in file:
                        filename = "{}/{}/{}/{}/{}".format(parent, datatype, subtype, experiment, file)
                        height, disc_height = find_height(experiment, plate)
                        path_length = find_path(disc_height)
                        df = df.append({"File" : filename, "Specimen Type" : category, "Acoustic Information" : subtype, "Set" : "Test", "Path Length" : path_length, "Height" : height, "Disc Height" : disc_height}, ignore_index = True)
    else:
        print(" -- {}".format(datatype))
        for experiment in next(os.walk("{}/{}".format(parent, datatype)))[1]:
            for file in next(os.walk("{}/{}/{}".format(parent, datatype, experiment)))[2]:
                if ".png" in file:
                    filename = "{}/{}/{}/{}".format(parent, datatype, experiment, file)
                    print(filename)
                    height, disc_height = find_height(experiment, plate)
                    path_length = find_path(disc_height)
                    df = df.append({"File" : filename, "Specimen Type" : category, "Acoustic Information" : datatype, "Set" : "Train", "Path Length" : path_length, "Height" : height, "Disc Height" : disc_height}, ignore_index = True)

parent = "C:/Users/bjarreau/Desktop/five_MHz_6_mm_plate_2_mm_hole_preprocessed/STFTs"
category = "2 MM Hole"
for datatype in next(os.walk(parent))[1]:
    print(datatype)
    if datatype == "Extra":
        for subtype in next(os.walk("{}/{}".format(parent, datatype)))[1]:
            print(" -- {}".format(subtype))
            for experiment in next(os.walk("{}/{}/{}".format(parent, datatype, subtype)))[1]:
                for file in next(os.walk("{}/{}/{}/{}".format(parent, datatype, subtype, experiment)))[2]:
                    if ".png" in file:
                        filename = "{}/{}/{}/{}/{}".format(parent, datatype, subtype, experiment, file)
                        height, disc_height = find_height(experiment, plate)
                        path_length = find_path(disc_height)
                        df = df.append({"File" : filename, "Specimen Type" : category, "Acoustic Information" : subtype, "Set" : "Test", "Path Length" : path_length, "Height" : height, "Disc Height" : disc_height}, ignore_index = True)
    else:
        print(" -- {}".format(datatype))
        for experiment in next(os.walk("{}/{}".format(parent, datatype)))[1]:
            for file in next(os.walk("{}/{}/{}".format(parent, datatype, experiment)))[2]:
                if ".png" in file:
                    filename = "{}/{}/{}/{}".format(parent, datatype, experiment, file)
                    print(filename)
                    height, disc_height = find_height(experiment, plate)
                    path_length = find_path(disc_height)
                    df = df.append({"File" : filename, "Specimen Type" : category, "Acoustic Information" : datatype, "Set" : "Train", "Path Length" : path_length, "Height" : height, "Disc Height" : disc_height}, ignore_index = True)

parent = "C:/Users/bjarreau/Desktop/five_MHz_6_mm_plate_1_7_mm_hole_preprocessed/STFTs"
category = "1.7 MM Hole"
for datatype in next(os.walk(parent))[1]:
    print(datatype)
    if datatype == "Extra":
        for subtype in next(os.walk("{}/{}".format(parent, datatype)))[1]:
            print(" -- {}".format(subtype))
            for experiment in next(os.walk("{}/{}/{}".format(parent, datatype, subtype)))[1]:
                for file in next(os.walk("{}/{}/{}/{}".format(parent, datatype, subtype, experiment)))[2]:
                    if ".png" in file:
                        filename = "{}/{}/{}/{}/{}".format(parent, datatype, subtype, experiment, file)
                        height, disc_height = find_height(experiment, plate)
                        path_length = find_path(disc_height)
                        df = df.append({"File" : filename, "Specimen Type" : category, "Acoustic Information" : subtype, "Set" : "Test", "Path Length" : path_length, "Height" : height, "Disc Height" : disc_height}, ignore_index = True)
    else:
        print(" -- {}".format(datatype))
        for experiment in next(os.walk("{}/{}".format(parent, datatype)))[1]:
            for file in next(os.walk("{}/{}/{}".format(parent, datatype, experiment)))[2]:
                if ".png" in file:
                    filename = "{}/{}/{}/{}".format(parent, datatype, experiment, file)
                    print(filename)
                    height, disc_height = find_height(experiment, plate)
                    path_length = find_path(disc_height)
                    df = df.append({"File" : filename, "Specimen Type" : category, "Acoustic Information" : datatype, "Set" : "Train", "Path Length" : path_length, "Height" : height, "Disc Height" : disc_height}, ignore_index = True)


parent = "C:/Users/bjarreau/Desktop/Thickness/Hole"
wavelength = 0.86 #400 KHz in air
for datatype in next(os.walk(parent))[1]:
    print(datatype)
    if datatype == "Extra":
        for subtype in next(os.walk("{}/{}".format(parent, datatype)))[1]:
            print(" -- {}".format(subtype))
            for experiment in next(os.walk("{}/{}/{}".format(parent, datatype, subtype)))[1]:
                for file in next(os.walk("{}/{}/{}/{}".format(parent, datatype, subtype, experiment)))[2]:
                    if ".png" in file:
                        filename = "{}/{}/{}/{}/{}".format(parent, datatype, subtype, experiment, file)
                        height, disc_height = find_height(experiment, plate)
                        path_length = find_path(disc_height)
                        df = df.append({"File" : filename, "Specimen Type" : category, "Acoustic Information" : subtype, "Set" : "Test", "Path Length" : path_length, "Height" : height, "Disc Height" : disc_height}, ignore_index = True)
    else:
        print(" -- {}".format(datatype))
        for experiment in next(os.walk("{}/{}".format(parent, datatype)))[1]:
            for file in next(os.walk("{}/{}/{}".format(parent, datatype, experiment)))[2]:
                if ".png" in file:
                    filename = "{}/{}/{}/{}".format(parent, datatype, experiment, file)
                    print(filename)
                    height, disc_height = find_height(experiment, plate)
                    path_length = find_path(disc_height)
                    df = df.append({"File" : filename, "Specimen Type" : category, "Acoustic Information" : datatype, "Set" : "Train", "Path Length" : path_length, "Height" : height, "Disc Height" : disc_height}, ignore_index = True)


    
df = df.reset_index(drop=True)
df.to_csv("{}/DataFrame.csv".format(parent))