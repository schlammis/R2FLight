"""
Standalone connectivity check for the R2FLight measurement instruments --
checks the signal generators (33500B) and DAQ973A DVM (VISA/USB-TMC),
independently of running the full R2FLight.pyw GUI app.

Usage:
    python CheckInstrumentConnectivity.py
"""
import pyvisa


def check_visa():
    print('--- VISA / USB-TMC instruments (signal generators, DAQ973A) ---')
    try:
        rm = pyvisa.ResourceManager()
    except Exception as e:
        print(f'Could not create a VISA ResourceManager: {e}')
        return
    try:
        resources = rm.list_resources()
    except Exception as e:
        print(f'Could not list VISA resources: {e}')
        rm.close()
        return
    if not resources:
        print('No VISA resources found.')
    for r in resources:
        try:
            inst = rm.open_resource(r, open_timeout=3000)
            idn = inst.query('*IDN?')
            print(f'{r}: OK -- {idn.strip()}')
            inst.close()
        except Exception as e:
            print(f'{r}: FAILED -- {e}')
    rm.close()


if __name__ == '__main__':
    check_visa()
