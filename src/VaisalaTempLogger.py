#%%
import serial
import re

# %%
ser = serial.serial_for_url('COM8', do_not_open=True)
ser.baudrate=4800
ser.bytesize=7
ser.parity='E'
ser.stopbits=1
ser.xonxoff=False
ser.rtscts=False
ser.dsrdtr=False
ser.timeout=1.0  # without this, read(1024) blocks forever waiting for a full
                 # 1024 bytes -- the Vaisala's reply is much shorter, so it
                 # never arrives and the read never returns
ser.open()

ser.write(b'ECHO OFF\r\n')
ser.write(b'UNIT M\r\n')
ser.write(b'UNIT P Pa\r\n')
ser.write(b'FILT EXT 0.03\r\n')
ser.write(b'AVRG \r\n 5\r\n') #AVRG seems funky on the vaisala. It ignores the input and then asks for an input hence the input on new line
ser.write(b'form 7.4 "P=" P 3.4 " T=" T 3.4 " RH=" RH \r \n')

ser.write(b'SEND\r\n')
msg = ser.read(1024).decode('ascii')
print(msg)
P = re.findall("P=\s.-?[\d\.]*",msg)
T = re.findall("T=\s.-?[\d\.]*",msg)
RH = re.findall("RH=\s.-?[\d\.]*",msg)
if not ( len(P)==1 & len(T)==1 & len(RH)==1 ):
    print("Warning: cannot read environmentals in '%s'"%msg)
print([float(re.search("-?[\d\.]+",P[0]).group(0)),float(re.search("-?[\d\.]+",T[0]).group(0)),float(re.search("-?[\d\.]+",RH[0]).group(0))])
#%%
ser.close()



# %%
