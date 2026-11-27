"""
Continuous Vaisala environmental logger (temperature/pressure/humidity).

Samples the Vaisala instrument on COM8 once a minute and appends each
reading as an ASCII line to a per-day file, written to both of BASE_DIRS
independently (the second is a legacy path kept for continuity with older
records). Files are organized as:

    <base_dir>\\YYYYMM\\ENVLOG_220_B247_YYYYMMDD.dat

(month directories, one file per day, created as needed). Each file's
first line is a column header; the file is opened/written/closed on every
sample rather than kept open, so a day rollover or a transient network
hiccup on one of the destinations can't leave a handle open on the wrong
file, corrupt data, or stop the other destination from logging.

Usage:
    python VaisalaContinuousLogger.py
"""
import serial
import re
import time
import datetime
import os

COM_PORT = 'COM8'
# written to both, independently -- the second is a legacy path kept for
# continuity with older records; same YYYYMM/filename convention in both
BASE_DIRS = [
    r'U:\TEMPLOG',
    r'L:\internal\697\Power\T-RH records 218\T-RH 220-B247',
]
SAMPLE_PERIOD_S = 60

HEADER = '#{:>18} {:>12} {:>10} {:>10} {:>10} {:>10}\n'.format(
    'py_timestamp', 'date', 'time', 'Temp/degC', 'Press/Pa', 'RHumi/%')


def open_instrument():
    ser = serial.serial_for_url(COM_PORT, do_not_open=True)
    ser.baudrate = 4800
    ser.bytesize = 7
    ser.parity = 'E'
    ser.stopbits = 1
    ser.xonxoff = False
    ser.rtscts = False
    ser.dsrdtr = False
    ser.timeout = 5.0  # ceiling for read_until() in read_sample() below --
                       # the instrument's internal averaging (AVRG 5) can
                       # take a few seconds after SEND before it finishes
                       # transmitting a reply
    ser.open()

    ser.write(b'ECHO OFF\r\n')
    ser.write(b'UNIT M\r\n')
    ser.write(b'UNIT P Pa\r\n')
    ser.write(b'FILT EXT 0.03\r\n')
    ser.write(b'AVRG \r\n 5\r\n')  # AVRG seems funky on the vaisala -- it
                                   # ignores the input and then asks for one,
                                   # hence the input on its own line
    ser.write(b'form 7.4 "P=" P 3.4 " T=" T 3.4 " RH=" RH \r \n')
    return ser


def read_sample(ser):
    """Query the instrument once; returns (press, temp, rhumi) or None if
    the reply couldn't be parsed (logged, cycle skipped -- not fatal).

    The instrument appears to keep streaming readings on its own between
    polls (continuous/RUN output mode), not just in response to SEND -- over
    a 60s gap that backlog piles up in the serial buffer, so a read can pull
    out several concatenated readings. Flushing right before polling
    discards the stale backlog. Its internal averaging (AVRG 5) can also
    take a few seconds after SEND before the reply is fully transmitted, so
    read_until() waits for a complete, newline-terminated line (up to
    ser.timeout) rather than guessing a fixed delay -- taking the last
    *complete* (P, T, RH all present) reading found handles whatever still
    comes through if more than one line arrives."""
    ser.reset_input_buffer()
    ser.write(b'SEND\r\n')
    msg = ser.read_until(b'\n', size=1024).decode('ascii', errors='replace')
    P = re.findall("P=\s.-?[\d\.]*", msg)
    T = re.findall("T=\s.-?[\d\.]*", msg)
    RH = re.findall("RH=\s.-?[\d\.]*", msg)
    n_complete = min(len(P), len(T), len(RH))
    if n_complete == 0:
        print(f"Warning: cannot read environmentals in '{msg}'")
        return None
    press = float(re.search("-?[\d\.]+", P[n_complete - 1]).group(0))
    temp = float(re.search("-?[\d\.]+", T[n_complete - 1]).group(0))
    rhumi = float(re.search("-?[\d\.]+", RH[n_complete - 1]).group(0))
    return press, temp, rhumi


def write_sample(now, press, temp, rhumi):
    now_dt = datetime.datetime.fromtimestamp(now)
    yyyymm = now_dt.strftime('%Y%m')
    yyyymmdd = now_dt.strftime('%Y%m%d')
    date_str = now_dt.strftime('%Y/%m/%d')
    time_str = now_dt.strftime('%H:%M:%S')
    line = f'{now:18.3f} {date_str:>12} {time_str:>10} {temp:10.4f} {press:10.4f} {rhumi:10.4f}\n'

    # each destination is independent -- one being unreachable (e.g. a
    # network drive momentarily down) shouldn't stop the other from logging
    for base_dir in BASE_DIRS:
        try:
            daydir = os.path.join(base_dir, yyyymm)
            os.makedirs(daydir, exist_ok=True)
            fn = os.path.join(daydir, f'ENVLOG_220_B247_{yyyymmdd}.dat')
            is_new = not os.path.exists(fn)
            with open(fn, 'a') as f:
                if is_new:
                    f.write(HEADER)
                f.write(line)
        except OSError as e:
            print(f'Warning: could not write to {base_dir} ({e}) -- skipping this destination')


def main():
    ser = open_instrument()
    print(f'Logging {COM_PORT} to {BASE_DIRS} every {SAMPLE_PERIOD_S} s -- Ctrl+C to stop')
    try:
        while True:
            now = time.time()
            try:
                sample = read_sample(ser)
                if sample is not None:
                    write_sample(now, *sample)
                    print(f'{datetime.datetime.fromtimestamp(now)}  P={sample[0]:.3f}  T={sample[1]:.3f}  RH={sample[2]:.3f}')
            except (serial.SerialException, OSError) as e:
                print(f'Warning: communication error ({e}) -- skipping this sample')
            time.sleep(SAMPLE_PERIOD_S)
    except KeyboardInterrupt:
        print('Stopped')
    finally:
        ser.close()


if __name__ == '__main__':
    main()
