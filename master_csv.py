import numpy as np
import pandas as pd
import os

root = "C:/Users/bjarreau/Desktop/original"
df = pd.DataFrame()

def getThickness(category):
    if category == "thin":
        return 0.68
    elif category == "thick":
        return 6.46
    elif category == "med":
        return 1.32
    else:
        return 2.6
        
def getPathLength(experiment, category):
    if experiment == "one_MHz_6_mm_plate_2_mm_hole_preprocessed" or experiment == "one_MHz_6_mm_plate_6_mm_hole_preprocessed" or experiment == "one_MHz_6_mm_plate_1mm_hole_preprocessed":
        if category == "thin":
            return 12.95
        elif category == "thick":
            return 122.998
        elif category == "med":
            return 25.13
        elif category == "med-thick":
            return 257.04
        else:
            return 0.0
    elif experiment == "five_MHz_6_mm_plate_6_mm_hole_preprocessed" or experiment == "five_MHz_6_mm_plate_2_mm_hole_preprocessed" or experiment == "five_MHz_6_mm_plate_1mm_hole_preprocessed":
        if category == "thin":
            return 64.736
        elif category == "thick":
            return 614.99
        elif category == "med":
            return 125.66
        elif category == "med-thick":
            return 51.41
        else:
            return 0.0
    else:
        return 0.0
        
def getHole(experiment):
    if experiment == "one_MHz_6_mm_plate_2_mm_hole_preprocessed": 
        return 2.17
    elif experiment == "one_MHz_6_mm_plate_6_mm_hole_preprocessed":
        return 6.47
    elif experiment == "five_MHz_6_mm_plate_6_mm_hole_preprocessed": 
        return 6.47
    elif experiment == "five_MHz_6_mm_plate_2_mm_hole_preprocessed":
        return 2.17
    elif experiment == "one_MHz_6_mm_plate_1mm_hole_preprocessed":
        return 1.29
    elif experiment == "five_MHz_6_mm_plate_1mm_hole_preprocessed":
        return 1.29
    else:
        return 0.0

for count, collection in enumerate(os.listdir(root)):
    for count, category in enumerate(os.listdir("{}/{}".format(root, collection))):
        print("{}/{}/{}".format(root, collection, category))
        if os.path.isdir("{}/{}/{}".format(root, collection, category)):
            for file in next(os.walk("{}/{}/{}".format(root, collection, category)))[2]:
                if file.endswith("png"):
                    data = {"Data Type": collection, "Experiment": category, "Path": "{}/{}/{}/{}".format(root, collection, category, file)}
                    df = df.append(data, ignore_index=True)
            
df.to_csv("{}/CNN.csv".format(root))
        
#for csv in next(os.walk("{}/CSVs".format(root)))[2]:
#    print("{}/{}/{}".format(root, path, csv))
#    sub_data = pd.read_csv("{}/{}/{}".format(root, path, csv))
#    sub_data["Thickness"] = getThickness(sub_data["Category"].unique()[0])
#    sub_data["Acoustic Path Length"] = getPathLength(sub_data["Experiment"].unique()[0], sub_data["Category"].unique()[0])
#    sub_data["Hole Diameter"] = getHole(sub_data["Experiment"].unique()[0])
#    sub_data = sub_data.reset_index(drop=True)
