"""
Generates a 3-panel chart (Temp/Press/RHumi vs time) from the last 72 hours
of VaisalaContinuousLogger.py's log files, and saves it to C:\\tempchart as
one of chart-1.png .. chart-5.png, rotating through the five names each
cycle. Rotating names (rather than always overwriting one file) is
specifically so a Windows slideshow screensaver pointed at C:\\tempchart
notices the update -- some slideshow implementations cache a file by name
and won't refresh in place if it's silently replaced.

Usage:
    python VaisalaChartGenerator.py
"""
import os
import time
import datetime

import numpy as np
import matplotlib
matplotlib.use('Agg')  # headless -- this only ever writes PNG files
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

SOURCE_BASE_DIR = r'U:\TEMPLOG'
CHART_DIR = r'C:\tempchart'
N_CHART_FILES = 5
LOOKBACK_HOURS = 72
REGEN_PERIOD_S = 300  # regenerate every 5 minutes


def _day_log_path(day):
    yyyymm = day.strftime('%Y%m')
    yyyymmdd = day.strftime('%Y%m%d')
    return os.path.join(SOURCE_BASE_DIR, yyyymm, f'ENVLOG_220_B247_{yyyymmdd}.dat')


def load_last_hours(hours):
    """Reads whichever daily log files overlap the lookback window (handles
    day/month boundaries), filters to the last `hours`, and returns parallel
    arrays sorted by time."""
    now = time.time()
    cutoff = now - hours * 3600
    start_day = datetime.datetime.fromtimestamp(cutoff).date()
    end_day = datetime.datetime.fromtimestamp(now).date()

    ts, temp, press, rhumi = [], [], [], []
    day = start_day
    while day <= end_day:
        fn = _day_log_path(day)
        if os.path.exists(fn):
            with open(fn) as f:
                for line in f:
                    if line.startswith('#') or not line.strip():
                        continue
                    try:
                        parts = line.split()
                        t = float(parts[0])  # py_timestamp date time Temp Press RHumi
                        if t < cutoff:
                            continue
                        ts.append(t)
                        temp.append(float(parts[3]))
                        press.append(float(parts[4]))
                        rhumi.append(float(parts[5]))
                    except (ValueError, IndexError):
                        continue  # malformed line -- skip rather than fail the whole chart
        day += datetime.timedelta(days=1)

    order = np.argsort(ts)
    return (np.array(ts)[order], np.array(temp)[order],
            np.array(press)[order], np.array(rhumi)[order])


def make_chart(out_path):
    ts, temp, press, rhumi = load_last_hours(LOOKBACK_HOURS)
    if len(ts) == 0:
        print(f'Warning: no data found in the last {LOOKBACK_HOURS}h -- skipping chart')
        return False

    times = [datetime.datetime.fromtimestamp(t) for t in ts]

    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(times, temp, 'r-')
    ax[0].set_ylabel('Temp / degC')
    ax[1].plot(times, press, 'b-')
    ax[1].set_ylabel('Press / Pa')
    ax[2].plot(times, rhumi, 'g-')
    ax[2].set_ylabel('RHumi / %')
    ax[2].set_xlabel('Time')
    for a in ax:
        a.grid(True, alpha=0.3)

    ax[2].xaxis.set_major_locator(mdates.AutoDateLocator())
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))
    fig.autofmt_xdate()

    now_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    fig.suptitle(f'Room 220-B247 -- last {LOOKBACK_HOURS}h (updated {now_str})')
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return True


def main():
    os.makedirs(CHART_DIR, exist_ok=True)
    i = 0
    print(f'Generating a chart every {REGEN_PERIOD_S}s into {CHART_DIR}, '
          f'rotating through chart-1.png .. chart-{N_CHART_FILES}.png -- Ctrl+C to stop')
    try:
        while True:
            i = i % N_CHART_FILES + 1
            out_path = os.path.join(CHART_DIR, f'chart-{i}.png')
            try:
                if make_chart(out_path):
                    print(f'{datetime.datetime.now()}  wrote {out_path}')
            except OSError as e:
                print(f'Warning: could not write {out_path} ({e})')
            time.sleep(REGEN_PERIOD_S)
    except KeyboardInterrupt:
        print('Stopped')


if __name__ == '__main__':
    main()
