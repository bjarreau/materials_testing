import numpy as np
import matplotlib.pyplot as plt # library for plotting

t = np.arange(0.0, 2.1, 0.01)
vals = []
for i in t:
	vals.append(np.exp(-2*i)*np.sin(10*np.pi*i))
    
t2 = np.arange(0.0, 2.1, 0.01)
vals2 = []
for i in t2:
	vals2.append(np.exp(-0.5*i)*np.sin(10*np.pi*i))


plt.plot(t,vals) # plot using pyplot library from matplotlib package
plt.plot(t2, vals2, color="red") # plot using pyplot library from matplotlib package
plt.title('Sine wave -2 decay') # plot title
plt.xlabel('Time (s)') # x-axis label
plt.ylabel('Amplitude') # y-axis label
plt.show() # display the figure

f = np.fft.fftfreq(len(vals), 0.01)
FFT = np.fft.fft(vals)
f2 = np.fft.fftfreq(len(vals2), 0.01)
FFT2 = np.fft.fft(vals2)
plt.plot(f2, np.abs(FFT2)*np.abs(FFT2), color="red") # plot using pyplot library from matplotlib package
plt.plot(f, np.abs(FFT)*np.abs(FFT)) # plot using pyplot library from matplotlib package
plt.title('Sine wave -2 decay') # plot title
plt.xlabel('Time (s)') # x-axis label
plt.ylabel('Amplitude') # y-axis label
plt.show() # display the figure