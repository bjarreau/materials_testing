import struct
import numpy
import argparse
from os import walk
import pandas as pd
from collections import namedtuple
from PIL import Image

HeaderInfo = namedtuple("HeaderInfo", "data_offset count")
NavInfo = namedtuple("NavInfo", "systTime lat lon knots cog td1 td2 heading portStartLat portStartLon portEndLat portEndLon stbdStartLat stbdStartLon stbdEndLat stbdEndLon active laybackX laybackY laybackEnabled internalDistance")


def readMST(parent, filename):
    fp = open("{}/{}".format(parent, filename), 'rb')
    mstl = struct.unpack('4s', bytearray(fp.read(4)))
    offset = struct.unpack('I', fp.read(4))
    fp.seek(offset[0])
    count = struct.unpack('h', fp.read(2))

    navPointers = []
    timePointers = []
    sonarPointers = []
    fathometerPointers = []
    leftCPointers = []
    rightCPointers = []

    for i in range(count[0]):
        tag = struct.unpack('h', fp.read(2))
        dt = struct.unpack('h', fp.read(2))
        count = struct.unpack('I', fp.read(4))
        data_offset = struct.unpack('I', fp.read(4))

        if tag[0] == 308:
            navPointers.append(HeaderInfo(data_offset[0], count[0]))
        elif tag[0] == 298:
            sonarPointers.append(HeaderInfo(data_offset[0], count[0]))
        elif tag[0] == 296:
            fathometerPointers.append(HeaderInfo(data_offset[0], count[0]))
        elif tag[0] == 260:
            NumSamples = data_offset[0]
        elif tag[0] == 262:
            timePointers.append(data_offset[0])
        elif tag[0] == 299:
            leftCPointers.append(HeaderInfo(data_offset[0], count[0]))
        elif tag[0] == 300:
            rightCPointers.append(HeaderInfo(data_offset[0], count[0]))
        elif tag[0] == 259:
            NumLines = data_offset[0]

    time_df = pd.DataFrame(columns=["Ellapsed", "Secs", "Min", "Hours",
                           "Day", "Month", "Year", "Weekday", "Julian Day", "ISDST"])
    for p in timePointers:
        fp.seek(p)
        ellapsed = struct.unpack("l", fp.read(4))[0]
        tm_sec = struct.unpack("h", fp.read(2))[0]
        tm_min = struct.unpack("h", fp.read(2))[0]
        tm_hour = struct.unpack("h", fp.read(2))[0]
        tm_mday = struct.unpack("h", fp.read(2))[0]
        tm_mon = struct.unpack("h", fp.read(2))[0]
        tm_year = struct.unpack("h", fp.read(2))[0]
        tm_wday = struct.unpack("h", fp.read(2))[0]
        tm_yday = struct.unpack("h", fp.read(2))[0]
        tm_isdst = struct.unpack("h", fp.read(2))[0]
        time_df = time_df.append({"Ellapsed": ellapsed, "Secs": tm_sec, "Min": tm_min, "Hours": tm_hour, "Day": tm_mday,
                                  "Month": tm_mon, "Year": tm_year, "Weekday": tm_wday, "Julian Day": tm_yday, "ISDST": tm_isdst}, ignore_index=True)
        # form time object??
    time_df.to_csv("20151101_SN01393_{}_Times.csv".format(filename))

    nav_df = pd.DataFrame(
        columns=["Time", "lat", "lon", "td1", "td2", "Heading", "internal dist"])
    for p in navPointers:
        fp.seek(p.data_offset)

        for i in range(p.count):
            systTime = struct.unpack("I", fp.read(4))[0]
            lat = struct.unpack("f", fp.read(4))[0]/60
            lon = struct.unpack("f", fp.read(4))[0]/60
            knots = struct.unpack("f", fp.read(4))
            cog = struct.unpack("f", fp.read(4))
            td1 = struct.unpack("f", fp.read(4))[0]
            td2 = struct.unpack("f", fp.read(4))[0]
            heading = struct.unpack("f", fp.read(4))[0]
            portStartLat = struct.unpack("f", fp.read(4))[0]/60
            portStartLon = struct.unpack("f", fp.read(4))[0]/60
            portEndLat = struct.unpack("f", fp.read(4))[0]/60
            portEndLon = struct.unpack("f", fp.read(4))[0]/60
            stbdStartLat = struct.unpack("f", fp.read(4))[0]/60
            stbdStartLon = struct.unpack("f", fp.read(4))[0]/60
            stbdEndLat = struct.unpack("f", fp.read(4))[0]/60
            stbdEndLon = struct.unpack("f", fp.read(4))[0]/60
            active = struct.unpack("h", fp.read(2))
            laybackX = struct.unpack("f", fp.read(4))
            laybackY = struct.unpack("f", fp.read(4))
            laybackEnabled = struct.unpack("h", fp.read(2))
            internalDistance = struct.unpack("f", fp.read(4))[0]
            nav_df = nav_df.append({"Time": systTime, "lat": lat, "lon": lon, "td1": td1, "td2": td2,
                                    "Heading": heading, "internal dist": internalDistance}, ignore_index=True)
    nav_df.to_csv("20151101_SN01393_{}_Nav.csv".format(filename))

    sonar_df = pd.DataFrame(columns=["Time", "altitude"])
    for p in sonarPointers:
        fp.seek(p.data_offset)
        for i in range(p.count):
            systTime = struct.unpack("I", fp.read(4))[0]
            rangeCode = struct.unpack("h", fp.read(2))
            active = struct.unpack("h", fp.read(2))
            rangeDelay = struct.unpack("h", fp.read(2))
            altitude = struct.unpack("h", fp.read(2))[0]

            lrgrLeft = []
            for i in range(8):
                lrgrLeft.append(struct.unpack("h", fp.read(2))[
                                0])  # short[NUM_GAINPTS]

            lrgrRight = []
            for i in range(8):
                lrgrRight.append(struct.unpack("h", fp.read(2))[
                    0])  # short[NUM_GAINPTS]

            sonar_df = sonar_df.append(
                {"Time": systTime, "altitude": altitude}, ignore_index=True)
    sonar_df.to_csv("20151101_SN01393_{}_Sonar.csv".format(filename))

    fathom_df = pd.DataFrame(columns=["Time", "altitude", "waterdepth"])
    for p in fathometerPointers:
        fp.seek(p.data_offset)
        for i in range(p.count):
            systTime = struct.unpack("I", fp.read(4))[0]
            waterDepth = struct.unpack("f", fp.read(4))[0]
            altitude = struct.unpack("f", fp.read(4))[0]
            fathom_df = fathom_df.append(
                {"Time": systTime, "altitude": altitude, "waterdepth": waterDepth}, ignore_index=True)
    fathom_df.to_csv("20151101_SN01393_{}_Fathometry.csv".format(filename))

    LeftChannel = []
    for p in leftCPointers:
        fp.seek(p.data_offset)
        LeftChannel = bytearray(struct.unpack(
            ">{}s".format(p.count), fp.read(p.count))[0])
    LeftChannel.reverse()

    RightChannel = []
    for p in rightCPointers:
        fp.seek(p.data_offset)
        RightChannel = bytearray(struct.unpack(
            ">{}s".format(p.count), fp.read(p.count))[0])
    RightChannel.reverse()

    image = Image.frombytes("L", (NumSamples, NumLines), bytes(LeftChannel))
    port = numpy.asarray(image)

    image = Image.frombytes("L", (NumSamples, NumLines), bytes(RightChannel))
    stbd = numpy.asarray(image)

    stbd = numpy.fliplr(stbd)
    full = numpy.concatenate((port, stbd), axis=1)
    image = Image.fromarray(full, "L")
    image.save("imagery/{}.png".format(filename), "PNG")


for (dirpath, dirnames, filenames) in walk('D:/NOMWC DATA/MOD 1/20151101_SN01393/SIDESCAN/393'):
    for file in filenames:
        if file.endswith(".mst"):
            readMST(dirpath, file)
