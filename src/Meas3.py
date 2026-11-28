
from PyQt5.QtCore import (
QObject,
pyqtSignal,
pyqtSlot)

import time
import os
import threading
import traceback
import numpy as np
import pyvisa
import R2FLightAux
import CustomData
import re


class TZASaturated(Exception):
    """Raised when a fetched V3 waveform indicates saturation -- either no
    fluctuation (TZA/DVM input pinned at a rail) or a DVM overload code
    (value pinned at an absurd magnitude instead of a real reading)."""
    def __init__(self, value):
        self.value = value
        super().__init__(f'V3 appears saturated (value={value:.6g})')


class Meas(QObject):
    finished = pyqtSignal()
    dataReady  = pyqtSignal(CustomData.NPoints)
    dataSetReady  = pyqtSignal(CustomData.FourChannels)
    vSet  = pyqtSignal(complex, complex)
    tzaSaturated = pyqtSignal(float)  # V3 ptp, in volts -- picked up on the GUI thread

    # a saturated/pinned channel reads an essentially constant value -- but
    # so does a genuinely well-balanced V3 (the bridge is *supposed* to null
    # it close to zero). Peak-to-peak alone can't tell those apart, so
    # "no fluctuation" only counts as saturation when the level is ALSO
    # sitting near the rail rather than near zero -- V3_FULLSCALE matches
    # the ACQ3:VOLT 0.3 range programmed onto V3's channel in precmd().
    V3_SATURATION_PTP = 0.001
    V3_FULLSCALE = 0.3
    V3_SATURATION_LEVEL_FRAC = 0.5

    # the DVM reports an out-of-range/overload reading as a huge sentinel
    # value (observed ~1e17 on this hardware) instead of a real voltage --
    # V3's full-scale is 0.3 V, so anything even remotely this large can only
    # be an overload code, never a genuine reading
    V3_OVERFLOW_ABS = 1e6

    def __init__(self,mutex,parent,NDpts):
        super(QObject, self).__init__()
        self.NDpts = NDpts  # number of points in one full ellipse sweep (one switch position)
        self.Npts = 2*NDpts # NDpts points in switch position A, then NDpts more in switch position B
        self.par =parent
        self.isidle =True
        self.mutex       = mutex
        self.co=-1
        self.runt = time.time()
        self.fsig = 1000
        self.fsamp = int(800000/16)
        self.maxco=1200*2
        self._stop_requested = False
        self.modulation = True
        self._connect_to_instruments()
        self.oldf=-1
        self.precmd()

    def _connect_to_instruments(self):
        """Open the VISA resources with a hard watchdog timeout. Some VISA
        backends let open_resource() hang indefinitely if an instrument is
        in a wedged state (e.g. after a prior I/O fault) -- a resource's own
        .timeout only bounds reads/writes *after* it's open, not the open()
        call itself. Running the connection attempt in a background thread
        and joining with a timeout guarantees this fails loudly and
        promptly instead of freezing the GUI thread forever (Meas() is
        always constructed on the GUI thread, before moveToThread())."""
        result = {}

        def _open_with_retry(rm, name, max_attempts=3, delay=1.0):
            """Retry a VisaIOError on open() a few times -- covers a
            transient USB enumeration timing glitch. Won't help if the
            instrument's own USB/remote-interface state is genuinely
            wedged (that needs a physical power cycle of the instrument,
            not just the PC), but costs nothing to try first."""
            for attempt in range(1, max_attempts + 1):
                try:
                    return rm.open_resource(name)
                except pyvisa.errors.VisaIOError as e:
                    if attempt == max_attempts:
                        raise
                    self.par.myprint(f'  open_resource({name}) failed ({e}), retrying '
                                      f'({attempt}/{max_attempts})...')
                    time.sleep(delay)

        def _connect():
            try:
                rm = pyvisa.ResourceManager()
                sg1_pattern = "^USB.*:MY62.*"
                dvm_pattern = "^USB.*:MY59.*"
                sg1_candidates = []
                dvm_candidates = []
                for i in rm.list_resources():
                    if re.search(sg1_pattern, i):
                        sg1_candidates.append(i)
                    elif re.search(dvm_pattern, i):
                        dvm_candidates.append(i)

                # the same physical instrument can enumerate under more than
                # one USB interface number (observed on this hardware: the
                # DVM shows up as both USB0::...MY59012404... and
                # USB1::...MY59012404..., same serial) -- picking whichever
                # duplicate happened to come last in list_resources() was
                # nondeterministic and could land on an interface that can't
                # act as bus controller, raising VI_ERROR_NCIC on *TRG.
                # De-duplicate and always prefer the lowest USB bus number.
                def _usb_bus_num(resource_str):
                    m = re.match(r'^USB(\d+)', resource_str)
                    return int(m.group(1)) if m else 999

                sg1_unique = sorted(dict.fromkeys(sg1_candidates), key=_usb_bus_num)
                dvm_unique = sorted(dict.fromkeys(dvm_candidates), key=_usb_bus_num)
                if len(sg1_unique) > 1:
                    self.par.myprint(f'WARNING: signal generator matched multiple VISA resources '
                                      f'{sg1_unique} -- using {sg1_unique[0]}')
                if len(dvm_unique) > 1:
                    self.par.myprint(f'WARNING: DVM matched multiple VISA resources '
                                      f'{dvm_unique} -- using {dvm_unique[0]}')
                sg1_name = sg1_unique[0] if sg1_unique else ''
                dvm_name = dvm_unique[0] if dvm_unique else ''

                # open_resource('') on a not-found instrument can also hang
                # on some backends -- fail fast instead
                if not sg1_name:
                    raise RuntimeError(f'signal generator not found (no VISA resource matching {sg1_pattern!r})')
                if not dvm_name:
                    raise RuntimeError(f'DVM not found (no VISA resource matching {dvm_pattern!r})')
                result['rm']  = rm
                result['sg1'] = _open_with_retry(rm, sg1_name)
                result['dvm'] = _open_with_retry(rm, dvm_name)
            except Exception as e:
                # don't leave a half-open session behind (e.g. sg1 opened
                # fine but dvm failed) -- an unclosed VISA session can
                # itself cause the next connection attempt to fail with
                # a controller-arbitration error (VI_ERROR_NCIC) or similar
                for key in ('sg1', 'dvm', 'rm'):
                    obj = result.get(key)
                    if obj is not None:
                        try:
                            obj.close()
                        except Exception:
                            pass
                result['error'] = e

        t = threading.Thread(target=_connect, daemon=True)
        t.start()
        t.join(timeout=10.0)
        if t.is_alive():
            raise RuntimeError('Timed out connecting to instruments after 10 s -- '
                                'an instrument may be in a stuck state (try power-cycling it)')
        if 'error' in result:
            raise result['error']
        self.rm, self.sg1, self.dvm = result['rm'], result['sg1'], result['dvm']

    def _scpi_write(self, instrument, name, cmd):
        instrument.write(cmd)

    # any DC offset on V1/V2 drives a steady DC current through the IVD
    # windings (and DUT/REF) that a sine wave alone wouldn't -- self-heating
    # that a pure-AC measurement never accounts for. Zeroed and verified by
    # readback once at the start of every measurement (see precmd) rather
    # than just commanded and trusted, since this hasn't been checked for
    # as long as this rig only used resistors/capacitors with no IVD in the
    # path, and a leftover offset from some earlier, unrelated session
    # sitting in the generator's own memory would otherwise go unnoticed.
    _DC_OFFSET_WARN_V = 1e-4

    def precmd(self):
        self._scpi_write(self.sg1, 'sg1', 'UNIT:ANGL DEG')
        self._scpi_write(self.sg1, 'sg1', 'VOLT:UNIT VPP')
        self._scpi_write(self.sg1, 'sg1', 'SOUR1:VOLT:OFFS 0')
        self._scpi_write(self.sg1, 'sg1', 'SOUR2:VOLT:OFFS 0')
        self._scpi_write(self.sg1, 'sg1', 'SOUR1:FUNC SIN')
        self._scpi_write(self.sg1, 'sg1', 'SOUR2:FUNC SIN')
        self._scpi_write(self.sg1, 'sg1', 'OUTP1 ON')
        self._scpi_write(self.sg1, 'sg1', 'OUTP2 ON')
        off1 = float(self.sg1.query('SOUR1:VOLT:OFFS?'))
        off2 = float(self.sg1.query('SOUR2:VOLT:OFFS?'))
        if abs(off1) > self._DC_OFFSET_WARN_V or abs(off2) > self._DC_OFFSET_WARN_V:
            self.par.myprint(f'WARNING: nonzero DC offset read back from the signal generator -- '
                              f'V1 offset={off1*1000:.3f} mV, V2 offset={off2*1000:.3f} mV -- '
                              f'this drives a steady DC current through the IVD/DUT/REF path '
                              f'and will self-heat them; check the front panel/SCPI state')
        else:
            self.par.myprint(f'DC offset verified near zero: V1 offset={off1*1000:.4f} mV, '
                              f'V2 offset={off2*1000:.4f} mV')
        self.dvm.timeout=25000
        self._scpi_write(self.dvm, 'dvm', 'FORM3 REAL')
        #self.dvm.write('ACQ3:VOLT 3,DIFF,AC,TIME,(@101:102)')
        #self.dvm.write('ACQ3:VOLT 0.3,DIFF,AC,TIME,(@103:104)')
        self._scpi_write(self.dvm, 'dvm', 'ACQ3:VOLT 3,DIFF,DC,TIME,(@101:102)')
        self._scpi_write(self.dvm, 'dvm', 'ACQ3:VOLT 0.3,DIFF,DC,TIME,(@103)')

        self.sampcount = self.par.cfg.getintkey('SAMPCOUNT')
        self.settle_time = self.par.cfg.getfloatkey('SETTLE')
        self.save_raw = bool(self.par.cfg.getintkey('SAVERAW'))
        self._scpi_write(self.dvm, 'dvm', 'SAMP3:RATE {0:8.2f},(@101:103)'.format(self.fsamp))
        self._scpi_write(self.dvm, 'dvm', 'SAMP3:COUN {0},(@101:103)'.format(self.sampcount))
        self._scpi_write(self.dvm, 'dvm', 'INP3:COUP DC,(@101:103)')
        # all three channels (101:103) currently watch the same bus-trigger
        # event independently. The alternative below -- 101/102 slaving
        # directly off 103's own trigger, per the DAQM909A manual's
        # (@<channel>) master-channel trigger source -- would likely be
        # tighter than three independent bus-trigger detectors, eliminating
        # whatever propagation-path skew exists between them, but is not
        # currently enabled. Either way, a constant skew between V3 and
        # V1/V2 is absorbed by the complex K, so this only matters for
        # jitter, not for the measured ratio.
        self._scpi_write(self.dvm, 'dvm', 'TRIG3:SOUR BUS,(@101:103)')
        #self._scpi_write(self.dvm, 'dvm', 'TRIG3:SOUR (@103),(@101:102)')

    def write1dbg(self,ostr,debug=False):
        self.sg1.write(ostr)
        if debug:
            print(ostr)
        time.sleep(0.001)
 
    def storeV(self,V1c_straight,V1c_cross,V2c,dV1_straight,dV1_cross,fsig,g1,g2,modulation=True):
        if self.isidle:
            # separate centers for the two switch states -- straight and
            # cross don't necessarily null at the same V1 (see the 11/24
            # "two V1 centers" discussion), so each is driven and nulled
            # independently instead of forcing one compromise value
            self.V1c_straight=V1c_straight
            self.V1c_cross=V1c_cross
            self.V2c=V2c
            # ellipse semi-major axis, in volts, for each switch state --
            # the caller derives these from a *fractional* MODDEPTH times
            # that state's own |V1c|, so the relative dither is the same for
            # both states even though V1c_straight and V1c_cross need not
            # have the same magnitude. Meas3 itself just uses whichever
            # already-computed volts figure applies (see prepForMeas).
            self.dV1_straight = dV1_straight
            self.dV1_cross = dV1_cross
            self.fsig = fsig
            self.g1 = g1
            self.g2 = g2
            self.modulation = modulation

    def prepForMeas(self):
        # straight is co<NDpts, cross is co>=NDpts (see the ROUT switch
        # just below) -- each half is driven around its own center, with
        # its own (volts) dither amplitude -- see storeV
        V1c = self.V1c_straight if self.co < self.NDpts else self.V1c_cross
        dV1 = self.dV1_straight if self.co < self.NDpts else self.dV1_cross
        if self.co==0:
            self.par.myprint("V1(straight)= {0:8.3f}  V1(cross)= {1:8.3f}  V2={2:8.3f} "
                              "moddepth(major axis): straight={3:9.6f} V  cross={4:9.6f} V  "
                              "f={5:8.5f} kHz".format(
                              self.V1c_straight, self.V1c_cross, self.V2c,
                              self.dV1_straight, self.dV1_cross, self.fsig/1000))
        if self.co<self.NDpts:
            self.dvm.write('ROUT:OPEN (@211,248)')
            self.dvm.write('ROUT:CLOS (@218,241)') # 8->1 1->4
            #pass
        else:
            self.dvm.write('ROUT:OPEN (@218,241)')
            self.dvm.write('ROUT:CLOS (@211,248)') # 1->1 8->4
            #pass
        if self.modulation:
            # V2 (the C_REF branch) is held perfectly constant; V1 (the
            # Z_DUT branch) traces the small ellipse that gives eta1/eta3
            # enough independent variation for the regression fit.
            ang = (self.co%self.NDpts)/self.NDpts*2*np.pi
            a = dV1       # semi-major axis, this switch state's own dither amplitude
            b = dV1*0.5   # semi-minor axis, same 2:1 ratio as before (was 0.6/1.2)
            theta = 30/180*np.pi
            self.V1 = V1c+np.exp(1j*theta)*(a*np.cos(ang)+1j*b*np.sin(ang))
        else:
            self.V1 = V1c
        self.V2 = self.V2c
        V1amp   = np.abs(self.V1)
        V2amp   = np.abs(self.V2)
        V1phase = np.angle(self.V1)/np.pi*180
        V2phase = np.angle(self.V2)/np.pi*180
        # sent to 6 decimals (1 uV in Vpp), not the old 4 (0.1 mV) -- a
        # 0.0012 V-ish dither only had a handful of representable levels at
        # 4 decimals. The readback check right below (co==0 only) reports
        # whether the generator actually honors this finer step or just
        # quantizes back to its old resolution regardless of what's sent.
        self.write1dbg('SOUR1:VOLT {0:10.6f}'.format(V1amp))
        self.write1dbg('SOUR2:VOLT {0:10.6f}'.format(V2amp))
        self.write1dbg('SOUR1:FREQ {0:8.4f}'.format(self.fsig))
        self.write1dbg('SOUR2:FREQ {0:8.4f}'.format(self.fsig))
        self.write1dbg('PHAS:SYNC')
        self.write1dbg('SOUR1:PHASE {0:8.4f}'.format(V1phase))
        self.write1dbg('SOUR2:PHASE {0:8.4f}'.format(V2phase))
        V1=float(self.sg1.query('SOUR1:VOLT?'))
        V2=float(self.sg1.query('SOUR2:VOLT?'))
        phase1=float(self.sg1.query('SOUR1:PHASE?'))
        phase2=float(self.sg1.query('SOUR2:PHASE?'))
        if self.co == 0:
            self.par.myprint(f'Generator amplitude resolution check: sent V1={V1amp:.6f} Vpp, '
                              f'read back {V1:.6f} Vpp (|sent-readback|={abs(V1 - V1amp):.3g} V '
                              f'-- compare against the old 1e-4 V/4-decimal step size)')
        self.V1rb = V1 * np.exp(1j*phase1/180*np.pi)
        self.V2rb = V2 * np.exp(1j*phase2/180*np.pi)
        self.vSet.emit(self.V1rb, self.V2rb)
        ret=self.sg1.query('SYSTem:ERRor?')
        retval = int(ret.split(',')[0])
        if retval!=0:
            self.par.myprint(f'Error: {ret}')


        
    def sendtrig(self):
        self.dvm.write('INIT3 (@101:103)')# %%
        self.dvm.write('*TRG')

    def _wait(self, duration):
        """Sleeps for `duration` seconds, polling _stop_requested so an abort
        isn't delayed by a long wait."""
        t_end = time.time() + duration
        while time.time() < t_end:
            if self._stop_requested:
                break
            time.sleep(0.01)

    @pyqtSlot()
    def start(self):
        self.isidle=False
        start = time.time()
        ref_type, ref_value = CustomData.IMPEDANCE_PRESETS[self.par.cfg.getstrkey('REFPRESET')]
        my_config = CustomData.NPointsConfig(
            fsig=self.fsig,
            fsamp=self.fsamp,
            g1=self.g1,
            g2=self.g2,
            N=self.Npts,
            Nhars=self.par.cfg.getintkey('NHARS'),
            ref_type=ref_type,
            ref_value=ref_value,
            modulation=self.modulation
        )
        self._stop_requested = False
        self._daq_armed = False
        self._point_failed = False
        self.rawN = CustomData.NPoints(my_config)
        for self.co in range(self.Npts):
            if self._stop_requested:
                break
            self._last_ch = None
            try:
                self.prepForMeas()
                # let the relay switch and the signal generator's amplitude/phase
                # step settle before triggering, so that transient doesn't leak
                # into the acquired data
                self._wait(self.settle_time)
                if self._stop_requested:
                    break
                self.sendtrig()
                self._daq_armed = True
                # the DAQ needs sampcount/fsamp seconds to actually finish
                # acquiring; fetching before that returns stale/incomplete
                # data (and the resulting bad fit just gets retried forever
                # by goagain(), since the mismatch never goes away on its
                # own) -- so derive the wait from the real acquisition time
                # instead of assuming it, with a margin for trigger/VISA
                # overhead, never less generous than the old fixed 1.0 s
                acq_time = self.sampcount / self.fsamp
                # plain time.sleep, NOT self._wait(): once sendtrig() has
                # fired, the instrument is committed to acquiring for this
                # long, and we're committed to reading it back below
                # regardless of _stop_requested (see comment there) -- an
                # early exit here would call getvals() before the
                # instrument has actually finished acquiring, fetching
                # incomplete data, which is itself liable to error/beep
                time.sleep(max(1.0, acq_time * 1.2 + 0.3))
                self._daq_armed = False
                # deliberately NOT checking _stop_requested here: once
                # sendtrig() has fired, the instrument has already been
                # told to acquire. Bailing out now would leave it having
                # triggered with nobody ever reading the result back, which
                # can leave the digitizer in a state that errors/beeps on
                # the next session. Always read back what it collected --
                # the loop still exits promptly on the *next* iteration's
                # top-of-loop check, a moment after this fetch completes.
                self.getvals()
            except TZASaturated as e:
                # V3 is saturated (pinned flat, or an overload code) -- the
                # fit on this cycle would be garbage regardless of how many
                # more points we take, so discard it immediately, drop the
                # TZA gain a notch, and let goagain() start a fresh cycle at
                # the lower gain.
                self._daq_armed = False
                self._handle_tza_saturation(e.value)
                self._point_failed = True
                break
            except Exception:
                # Don't let one bad point (glitchy sample, VISA hiccup, fit
                # that fails to converge) take down an unattended overnight
                # run -- log it verbosely and abort just this cycle; goagain()
                # picks back up with a fresh cycle.
                self._daq_armed = False
                self._log_point_failure()
                self._point_failed = True
                break
        self.isidle = True
        if not self._stop_requested and not self._point_failed:
            try:
                self.rawN.calc()
                self.dataReady.emit(self.rawN)
            except Exception:
                self._log_point_failure(where='calc() after full cycle')
        self._close_instruments()
        self.finished.emit()

    def _close_instruments(self):
        """Explicitly release the VISA sessions at the end of every cycle.
        goagain() constructs a brand-new Meas() (hence brand-new VISA
        sessions to the same two instruments) every single cycle; relying
        on Python garbage collection to close the previous ones isn't
        prompt or guaranteed, especially with PyQt object lifetimes
        involved (moveToThread/deleteLater). Sessions piling up over a long
        run risks exactly the kind of controller-arbitration error
        (VI_ERROR_NCIC) seen in practice."""
        for attr in ('sg1', 'dvm'):
            res = getattr(self, attr, None)
            if res is not None:
                try:
                    res.close()
                except Exception:
                    pass
        rm = getattr(self, 'rm', None)
        if rm is not None:
            try:
                rm.close()
            except Exception:
                pass

    def _log_point_failure(self, where=None):
        tb = traceback.format_exc()
        switch = 'straight' if self.co < self.NDpts else 'cross'
        label = where or f'point co={self.co} ({switch})'
        self.par.myprint(f'Measurement failed at {label} -- aborting this cycle, retrying next cycle:')
        for name, ch in zip(('ch1', 'ch2', 'ch3'), self._last_ch or ()):
            arr = np.asarray(ch, dtype=float)
            nbad = int(np.sum(~np.isfinite(arr)))
            finite = arr[np.isfinite(arr)]
            if finite.size:
                self.par.myprint(f'  {name}: n={arr.size} nonfinite={nbad} '
                                  f'min={finite.min():.6g} max={finite.max():.6g} mean={finite.mean():.6g}')
            else:
                self.par.myprint(f'  {name}: n={arr.size} nonfinite={nbad} (all non-finite)')
        for l in tb.rstrip().splitlines():
            self.par.myprint('  ' + l)

    def _handle_tza_saturation(self, value):
        # Runs on the worker thread -- log here (myprint just appends to a
        # list/file, thread-safe), but leave the actual gain change to the
        # GUI thread via the queued tzaSaturated signal, since it touches
        # the TZA gain radio buttons.
        switch = 'straight' if self.co < self.NDpts else 'cross'
        self.par.myprint(f'V3 saturated at co={self.co} ({switch}) '
                          f'-- discarding this cycle and reducing TZA gain')
        self.tzaSaturated.emit(value)

    @pyqtSlot()
    def stop(self):
        self._stop_requested = True
        if self._daq_armed:
            try:
                self.dvm.write('ABOR3,(@101:103)')
                self.dvm.write('*CLS')   # flush output queue so next session starts clean
            except Exception:
                pass

    def getvals(self):
        # Matrix-switch routing (see prepForMeas's ROUT commands): in the
        # "straight" state, @101 carries row4 (the SOUR2/constant branch)
        # and @102 carries row1 (the SOUR1/modulated branch); "cross" swaps
        # them. ch1 must consistently track the SOUR1-modulated branch (the
        # whole eta1/eta3 regression assumes ch1 is the one being dithered
        # and servo-adjusted), so the FETCH assignment below is the
        # opposite of the straight/cross condition's naive @101->ch1 guess.
        if self.co<self.NDpts:
            ch2=self.dvm.query_binary_values('FETCH3? (@101)',  datatype='f', is_big_endian=True)
            ch1=self.dvm.query_binary_values('FETCH3? (@102)',  datatype='f', is_big_endian=True)
        else:
            ch1=self.dvm.query_binary_values('FETCH3? (@101)',  datatype='f', is_big_endian=True)
            ch2=self.dvm.query_binary_values('FETCH3? (@102)',  datatype='f', is_big_endian=True)
        ch3=self.dvm.query_binary_values('FETCH3? (@103)',  datatype='f', is_big_endian=True)
        self._last_ch = (ch1, ch2, ch3)  # for diagnostics if setPoint's fit fails below

        v3maxabs = float(np.max(np.abs(ch3)))
        if v3maxabs > self.V3_OVERFLOW_ABS:
            switch = 'straight' if self.co < self.NDpts else 'cross'
            self.par.myprint(f'V3 OVERFLOW at co={self.co} ({switch}): max|V3|={v3maxabs:.6g} '
                              f'(DVM overload code, not a real reading)')
            # don't let the overload code reach setPoint()/the fit -- it would
            # poison this cycle's eta3/R and, worse, feed a garbage mratio1
            # into the "adjust V1 (null eta3)" feedback, which then walks V1
            # further off null every cycle instead of recovering
            raise TZASaturated(v3maxabs)

        v3ptp = float(np.ptp(ch3))
        v3level = float(np.mean(np.abs(ch3)))
        if (v3ptp < self.V3_SATURATION_PTP
                and v3level > self.V3_FULLSCALE * self.V3_SATURATION_LEVEL_FRAC):
            switch = 'straight' if self.co < self.NDpts else 'cross'
            self.par.myprint(f'V3 NO FLUCTUATION at co={self.co} ({switch}): ptp={v3ptp:.6g} V, '
                              f'level={v3level:.6g} V (pinned near the rail, not a real reading)')
            raise TZASaturated(v3ptp)

        # ch3 reused as the 4th channel arg -- CustomData.FourChannels still
        # expects 4 channels, but that slot was never actually read by any
        # eta1/eta3/regression computation even when it held real channel
        # 104 data, so a harmless duplicate keeps CustomData.py untouched
        self.rawN.setPoint(self.co,ch1,ch2,ch3,ch3,self.V1rb,self.V2rb,time.time())
        self.dataSetReady.emit(self.rawN.Data[self.co])
        if self.save_raw and (self.co == self.NDpts-1 or self.co == self.Npts-1):
            self._saveRawPoint(ch1,ch2,ch3)

    def _saveRawPoint(self,ch1,ch2,ch3):
        """Dump the raw (unfitted) samples of one point per completed ellipse,
        for offline noise analysis."""
        fn = 'raw3ch' + time.strftime('%H%M%S') + '.npy'
        np.save(os.path.join(self.par.yyyymmdir, fn), np.vstack((ch1,ch2,ch3)))
