import os,sys
import re
import subprocess
import traceback
import ctypes
import datetime
import time

import pyvisa

import mplwidget
import numpy as np
from matplotlib.colors import to_rgb, LinearSegmentedColormap
from matplotlib.lines import Line2D
import spectral3
from Meas3 import Meas
import CustomData
import R2FConfig
import R2FLightAux
from TZA import TZA
import mystat

from PyQt5.QtCore import (
    Qt,
    QMutex,
    QThread,
    QTimer,
    pyqtSignal)

from PyQt5.QtGui import QColor, QPalette

from PyQt5.QtWidgets import (
    QApplication,
    QAction,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGridLayout,
    QWidget,
    QTabWidget,
    QSpacerItem,
    QSizePolicy,
    QStatusBar,
    QCheckBox,
    QDoubleSpinBox,
    QProgressBar,
    QRadioButton,
    QButtonGroup,
    QTextEdit,
    QLineEdit,
    QComboBox,
    QInputDialog,
    QStyleFactory,
)

# v1fit tab's "observed V1" scatter: dark red (oldest) -> white (most recent),
# so the order the points were collected in is visible at a glance
_V1_HISTORY_CMAP = LinearSegmentedColormap.from_list('v1_history_age', ['darkred', 'white'])


def _apply_dark_theme(app):
    """Dark palette for the whole Qt window (menus, tabs, buttons, spin
    boxes, ...), matching the dark_background plot theme in mplwidget.py.
    Native styles (e.g. 'windowsvista') mostly ignore QPalette, so switch to
    the cross-platform 'Fusion' style first -- that's what actually respects
    these colors."""
    app.setStyle(QStyleFactory.create('Fusion'))
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, Qt.white)
    palette.setColor(QPalette.ToolTipText, Qt.white)
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, Qt.black)
    # disabled widgets need their own, dimmer text color -- otherwise they'd
    # inherit the bright QPalette.Text/WindowText/ButtonText above and no
    # longer look disabled
    palette.setColor(QPalette.Disabled, QPalette.WindowText, QColor(127, 127, 127))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor(127, 127, 127))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(127, 127, 127))
    app.setPalette(palette)


def _git_version_info():
    """(short commit hash, dirty) for the checkout this file lives in, or
    ('unknown', None) if git isn't available or this isn't a checkout (e.g.
    a zipped release copy) -- recorded in run/raw file headers and the
    startup log so a given run can always be traced back to the exact code
    that took it, including whether that code had uncommitted changes.
    Needed because the October version of the balancing algorithm was never
    committed, which meant there was no way to revert to it once the
    November rewrite turned out worse for a few days."""
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', '--short=12', 'HEAD'],
            cwd=repo_dir, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
        # restricted to tracked *.py/*.pyw -- R2FLight.ini used to be tracked
        # too, and the program rewrites it every cycle (V1 centers,
        # moddepth), so an unrestricted `git status --porcelain` reported
        # "dirty" on every single run regardless of whether the CODE had
        # changed. The ini is untracked now (see .gitignore), but keep this
        # scoped to code anyway in case something else ever gets tracked
        # that the program itself writes to.
        dirty_out = subprocess.check_output(
            ['git', 'status', '--porcelain', '--untracked-files=no', '--', '*.py', '*.pyw'],
            cwd=repo_dir, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
        return commit, bool(dirty_out)
    except Exception:
        return 'unknown', None


class MainWindow(QMainWindow):
    stopDVM = pyqtSignal()

    # auto TZA-gain stepping: bump one gain step whenever V3's amplitude is
    # below this threshold (volts) on every point of a completed cycle, up
    # to gain index _TZA_AUTOSTEP_MAXGAIN (matches the highest gain offered
    # on the UI, V5 = 10 Mohm -- V6/x100,000 is deliberately never auto-selected)
    _TZA_AUTOSTEP_THRESHOLD = 0.3
    _TZA_AUTOSTEP_MAXGAIN = 5
    # floor on the per-cycle modulation-depth shrink factor (see onNewData's
    # auto-TZA block) -- never cut MODDEPTH by more than half in one step,
    # even if the exact factor needed to fit the next gain step is smaller.
    # An unbounded one-shot cut can crater the dither amplitude (seen once:
    # an 8x cut in a single step) badly enough that the eta1/eta3 regression
    # "adjust V1" depends on becomes noise-dominated and never converges --
    # capping it forces a gradual descent across several cycles instead.
    _MODDEPTH_SHRINK_FLOOR = 0.5
    # minimum ratio of the ellipse's actual spread in V3 to the fit
    # uncertainty of a single point's V3 phasor -- see onNewData's
    # auto-TZA block, which grows MODDEPTH back up (capped at the same
    # factor as _MODDEPTH_SHRINK_FLOOR, just inverted) whenever the
    # modulation falls below this multiple of the noise floor
    _MODDEPTH_MIN_SNR = 5.0
    # "adjust V1 (null eta3)" damping: only move this fraction of the way
    # from the current V1 to the freshly self-calibrated target each cycle,
    # instead of jumping straight there. Observed 11/24: with a full
    # one-step jump, V1 (hence V3/beta) didn't settle -- it walked steadily
    # in one direction over ~3-4 minutes until V3 hit the ADC rail and
    # overflowed, recovered, and repeated. A damped update still converges
    # to the same null (it's just a slower approach to the same fixed
    # point) but can't overshoot it in one step. 0.3 (first try) slowed the
    # walk-to-overflow from ~250s to ~560s but didn't stop it -- tightened
    # further here. That heavy damping was needed because the fit itself
    # was unreliable (ill-conditioned, see _V1_PROBE_SIZE_FRAC below) --
    # now that the probe keeps it well-conditioned, a more decisive
    # correction is safe again; loosened back up.
    _V1_ADJUST_DAMPING = 0.4
    # number of recent (V1, eta3_mean) cycles "adjust V1" fits through to
    # find the null, instead of deriving the correction from a single
    # cycle's eta1/mratio1 self-calibration -- see onNewData. The fit has
    # 6 real unknowns (see _fit_v1_history_2d), so this needs to be
    # comfortably more than that to stay well-conditioned.
    _V1_HISTORY_LEN = 10
    # "adjust V1" exploration probe: a pure gradient-following correction
    # only ever moves V1 toward wherever the current fit says the null is,
    # so cycle after cycle V1 just slides along whatever direction the
    # correction points -- it never has a reason to move perpendicular to
    # that. Confirmed 11/24: the v1fit tab's history points fell almost
    # exactly on a single line, so the 2x2 fit had essentially no
    # information about the perpendicular direction (a long, poorly-
    # conditioned valley instead of a well-pinned bowl). Adding a small,
    # steadily-rotating offset on top of each cycle's correction forces
    # real 2D coverage over time instead. _V1_PROBE_SIZE_FRAC is relative
    # to MODDEPTH (comparable to the ellipse's own dither, so it's not
    # adding materially more noise than the measurement already tolerates);
    # _V1_PROBE_ANGLE_STEP advances far enough each cycle to avoid falling
    # into a short repeating pattern.
    _V1_PROBE_SIZE_FRAC = 0.5
    _V1_PROBE_ANGLE_STEP = 100 / 180 * np.pi
    # the probe above is a FIXED size, so left alone it orbits the true
    # null forever at ~_V1_PROBE_SIZE_FRAC*MODDEPTH and never actually
    # settles there -- that's deliberate while conditioning is still
    # uncertain, but once a state has been exploring for a while there's
    # no need to keep probing at full strength. Each state's own probe
    # scale decays multiplicatively every cycle, down to a floor (never
    # fully to zero -- some ongoing exploration still protects against the
    # fit drifting back into a degenerate line), and resets to 1.0 whenever
    # its history resets (gain/moddepth change, or a new Start), since a
    # new regime needs fresh exploration.
    _V1_PROBE_DECAY = 0.95
    _V1_PROBE_MIN_FRAC = 0.1
    # MODDEPTH is a fraction of |V1| (each switch state's own V1 center),
    # not an absolute volts figure -- see the storeV call site below, which
    # multiplies it by that state's own |V1c| to get the actual ellipse
    # dither in volts. This keeps the *relative* dither the same across
    # comparisons with very different V1 magnitudes; before this, the same
    # absolute-volts floor/ceiling landed at ~1e-3 of V1 for some
    # comparisons and ~2e-3 for others, purely because V1 itself differed.
    #
    # absolute lower bound on MODDEPTH, enforced both on manual config-tab
    # edits and as the per-run auto-shrink floor (see _on_start_clicked) --
    # below this the dither is too small for the eta1/eta3 regression to see
    # over noise (confirmed 11/24, back when MODDEPTH was still in volts:
    # stuck at 0.00024 V -- 50x below the floor at the time -- produced a
    # degenerate, near-1D eta3 scatter and a wildly noisy fit)
    _MODDEPTH_ABS_MIN = 0.1 * R2FConfig.CFG.std['MODDEPTH']
    # the design operating point -- what every run/loop member starts at
    # (see _on_start_clicked), regardless of headroom. Equal to the shipped
    # default so a fresh ini needs no separate tuning. onNewData's auto-TZA
    # block only shrinks below this for a genuine fluctuation-headroom
    # problem (not a transient offset -- see CHANGE A there), and has a
    # safety net that restores back up to exactly this value once gain
    # maxes out and the design dither would fit (CHANGE B).
    _MODDEPTH_START_FRAC = R2FConfig.CFG.std['MODDEPTH']
    # upper bound on MODDEPTH -- deliberately a separate constant from
    # _MODDEPTH_START_FRAC (they used to be the same value/variable, which
    # meant the only way to give the auto-grow-back logic more headroom was
    # to also raise what every run starts at -- coupling two independent
    # decisions together and making the starting dither depend on whatever
    # the ceiling happened to be). Now the ceiling can sit above the design
    # point, giving onNewData's SNR-growth step room to grow MODDEPTH back
    # up past the design value after a shrink, while every run/loop member
    # still starts at exactly _MODDEPTH_START_FRAC -- so loop members see
    # identical starting dithers regardless of where the ceiling is set.
    _MODDEPTH_CEIL_FRAC = 0.002
    # how many consecutive cycles must have a stable TZA gain and a
    # well-centered (zero-straddling) ellipse before run*.dat/raw*.dat start
    # recording -- keeps the gain-hunting/servo burn-in out of the saved files
    _SETTLE_CYCLES_REQUIRED = 3
    # how many consecutive cycles CHANGE A may hold TZA gain for a
    # not-yet-centered V3 offset before giving up on it and falling back to
    # the original shrink-or-hold logic -- ~5 min at ~30 s/cycle, long
    # enough for "adjust V1" to null a real offset but short enough that a
    # stuck offset (AUTOV1 off, bad connection) doesn't block gain for a
    # whole run
    _OFFSET_HOLD_MAX_CYCLES = 10

    # gain to start every program run at, regardless of what was left over
    # in the ini from the previous session -- the bridge needs to be roughly
    # balanced before it's safe to run at higher gain, so always start low
    # (V3 = 100 kOhm) and let auto-step/the operator raise it from there
    _TZA_STARTUP_GAIN = 3

    # V2's starting amplitude and the |V1| ceiling used by the
    # balance-estimate loop are both hardware-range-dependent (tied to the
    # DVM's ACQ3:VOLT input range on channels 101/102) -- persisted in
    # R2FLight.ini (V2AMPSTART/V1AMPMAX) rather than hardcoded here, so they
    # can be retuned without a code change (see _compute_balance_v1v2())

    # default V1AMPMAX applied whenever the REF/DUT dropdown changes --
    # but only if the user hasn't already put their own V1AMPMAX in
    # R2FLight.ini (see CFG.was_explicitly_set and _apply_v1ampmax_default):
    # a fresh ini should pick up 6.2 V for whatever REF/DUT is chosen, but
    # once someone has hand-tuned it for their hardware, preset changes must
    # never silently clobber that again
    _V1AMPMAX_PRESET_DEFAULT = 6.2

    def __init__(self, mutex):
        super().__init__()
        self.quit = False
        self.loopfinished = False
        self._meas_running = False
        # True only once the user has clicked Start -- goagain() no-ops
        # until then, so nothing measures at program launch
        self._armed = False
        # True only while self.rData's fit actually corresponds to the cycle
        # currently being displayed -- cleared the moment a new cycle starts
        # collecting points, so stale fit overlays don't linger on screen.
        self._fit_is_current = False
        # live V1/V3/eta1/eta3 preview accumulated during current ellipse,
        # split by switch state, so the scatter tab looks the same whether a
        # measurement is in progress or complete
        self._partial_v1A = []
        self._partial_v1B = []
        self._partial_v3A = []
        self._partial_v3B = []
        self._partial_eta1A = []
        self._partial_eta1B = []
        self._partial_eta3A = []
        self._partial_eta3B = []
        self.mutex = mutex
        self.thread = QThread()
        self.cfg = R2FConfig.CFG()
        self.Npts = self.cfg.getintkey('NPTS')  # number of points in one full ellipse sweep (one switch position)
        self.fsig = self.cfg.getfloatkey('FSIG')
        self.v2ang = self.cfg.getfloatkey('V2ANG')  # V2 phase relative to V1, degrees (90 = pure quadrature)
        # separate V1 centers for the two switch states -- see the 11/24
        # "two V1 centers" discussion; each is independently nulled in
        # onNewData against its own switch state's eta3
        self.v1amp_straight = self.cfg.getfloatkey('V1AMP_STRAIGHT')  # volts
        self.v1ang_straight = self.cfg.getfloatkey('V1ANG_STRAIGHT')  # degrees
        self.v1amp_cross = self.cfg.getfloatkey('V1AMP_CROSS')
        self.v1ang_cross = self.cfg.getfloatkey('V1ANG_CROSS')
        self.v2amp = self.cfg.getfloatkey('V2AMPSTART')  # recomputed at Start by _compute_balance_v1v2()
        self.mytext = []
        self.mytextmaxlen = 1000
        self._pending_log_lines = []  # myprint() lines not yet written, if the .LOG file was locked
        self._settle_count = 0  # consecutive stable/well-centered cycles seen so far -- see _SETTLE_CYCLES_REQUIRED
        self._offset_hold_count = 0  # consecutive CHANGE A hold cycles so far -- see _OFFSET_HOLD_MAX_CYCLES
        self._moddepth_floor = 0.0  # never auto-shrink MODDEPTH below this -- set at Start, see _on_start_clicked
        # "adjust V1" windowed-fit history: straight and cross are nulled
        # independently (each against its own V1 center), since they
        # aren't guaranteed to agree on where the null actually is -- see
        # the 11/24 "two V1 centers" discussion, onNewData, and plotv1fit.
        # Both share one reset trigger (gain/moddepth changes the
        # V1->eta3_mean relationship itself for both states at once).
        self._v1_hist_V1_straight = []
        self._v1_hist_E3_straight = []
        self._v1_hist_V1_cross = []
        self._v1_hist_E3_cross = []
        self._v1_hist_key = None
        self._v1_fit_result_straight = None
        self._v1_fit_result_cross = None
        # exploration probe angles (see _V1_PROBE_SIZE_FRAC) -- opposite
        # phase between the two states, advanced each cycle in onNewData
        self._v1_probe_angle_straight = 0.0
        self._v1_probe_angle_cross = np.pi
        # probe scale (see _V1_PROBE_DECAY) -- decays from 1.0 toward
        # _V1_PROBE_MIN_FRAC as each state keeps exploring
        self._v1_probe_scale_straight = 1.0
        self._v1_probe_scale_cross = 1.0

        dummy_config = CustomData.NPointsConfig(1000, 800000, Nhars=self.cfg.getintkey('NHARS'))
        self.rData   = CustomData.NPoints(dummy_config)
        self.rSet    = CustomData.FourChannels(1000, 800000, 2, [], [], [], [], 0, 0, 0, ts=-1)
        self.allData = CustomData.DAQBuffer(1000, cols=12)

        self.t0 = time.time()
        self._refresh_date_dirs()
        # self.fn/self.rawfn are created by _create_run_files(), called when
        # the user clicks Start -- not here, so the filename timestamp
        # reflects when the measurement actually began, not program launch

        try:
            self.tza = TZA()
        except RuntimeError as e:
            self.tza = None
            print(f'TZA: {e}')

        self._setup_ui()
        self.myprint("Welcome to R2FNw")
        self._git_commit, self._git_dirty = _git_version_info()
        if self._git_dirty is None:
            self.myprint(f'WARNING: running from git commit {self._git_commit} -- dirty state '
                         f'unknown (git not found on PATH?); can\'t confirm this is committed code')
        elif self._git_dirty:
            self.myprint(f'WARNING: running from git commit {self._git_commit} WITH UNCOMMITTED '
                         f'CODE CHANGES -- this exact code can\'t be reproduced later from git '
                         f'alone; commit before starting a measurement campaign')
        else:
            self.myprint(f'Running from git commit {self._git_commit} (clean checkout)')
        if self.tza is None:
            self.myprint("WARNING: TZA amplifier not found on any COM port")
        self.myprint(f'auto-increase TZA gain: {"ON" if self.cbAutoTZA.isChecked() else "OFF"}')
        self.myprint("Select Reference/DUT above, then click Start")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self):
        self.setWindowTitle('R2FNw')

        # --- plot grids ---
        self.rawplots = np.empty((2, 2), dtype=object)
        for i in range(2):
            for j in range(2):
                self.rawplots[i, j] = mplwidget.MplWidget(rightax=False)

        self.scatterplots = np.empty((2, 2), dtype=object)
        for i in range(2):
            for j in range(2):
                self.scatterplots[i, j] = mplwidget.MplWidget(rightax=False)
                self.scatterplots[i, j].setfmt("%.5f", "%.6f")

        self.residualplots = np.empty((2, 2), dtype=object)
        for i in range(2):
            for j in range(2):
                self.residualplots[i, j] = mplwidget.MplWidget(rightax=False)

        self.resultplots = np.empty((2, 2), dtype=object)
        for i in range(2):
            for j in range(2):
                self.resultplots[i, j] = mplwidget.MplWidget(rightax=False)
                self.resultplots[i, j].setfmt("%.0f", "%.6f")

        # "adjust V1" windowed-fit diagnostic -- only the top row is used
        # (Real, Imaginary); see plotv1fit
        self.v1fitplots = np.empty((2, 2), dtype=object)
        for i in range(2):
            for j in range(2):
                self.v1fitplots[i, j] = mplwidget.MplWidget(rightax=False)
                self.v1fitplots[i, j].setfmt("%.5f", "%.6f")

        self.output = QTextEdit(self)
        self.output.resize(540, 200)
        self.output.setReadOnly(True)

        self.cfgWidget, self.cfgFields = self._build_config_widget()

        # --- menu bar ---
        file_menu = self.menuBar().addMenu('File')
        quit_action = QAction('Quit', self)
        quit_action.triggered.connect(self.finishUp)
        file_menu.addAction(quit_action)

        # --- side-panel controls ---
        vlayout = QVBoxLayout()
        vlayout.addItem(QSpacerItem(60, 20, QSizePolicy.Fixed, QSizePolicy.Fixed))

        self.buQuit = QPushButton("Quit")
        self.bufp   = QPushButton("f  +")
        self.bufm   = QPushButton("f  -")

        self.fstep = QDoubleSpinBox()
        self.fstep.setRange(0.001, 1000.0)
        self.fstep.setValue(1.0)
        self.fstep.setDecimals(3)
        self.fstep.setSuffix(' Hz')
        self.fstep.setPrefix('step: ')

        self.cbModOff = QCheckBox("modulation off")
        self.cbModOff.setChecked(bool(self.cfg.getintkey('MODOFF')))
        self.cbSaveRaw = QCheckBox("save raw points")
        self.cbSaveRaw.setChecked(bool(self.cfg.getintkey('SAVERAW')))
        self.cbAutoV1 = QCheckBox("adjust V1 (null eta3)")
        self.cbAutoV1.setChecked(bool(self.cfg.getintkey('AUTOV1')))
        self.cbAutoTZA = QCheckBox(f"auto-increase TZA gain (V3 < {self._TZA_AUTOSTEP_THRESHOLD:g} V)")
        self.cbAutoTZA.setChecked(bool(self.cfg.getintkey('AUTOTZA')))

        self.buStart = QPushButton("Start")
        self.buStop  = QPushButton("Stop")
        self.buStop.setEnabled(False)

        self.buSync = QPushButton("Sync")

        self.buPause = QPushButton("Pause")
        self.buPause.setCheckable(True)
        self.buPause.setEnabled(False)

        self.buReset = QPushButton("Reset Plots")

        vlayout.addWidget(self.buQuit)
        vlayout.addWidget(self.buStart)
        vlayout.addWidget(self.buStop)
        vlayout.addWidget(self.buSync)
        vlayout.addWidget(self.buPause)
        vlayout.addWidget(self.buReset)
        vlayout.addWidget(self.bufp)
        vlayout.addWidget(self.bufm)
        vlayout.addWidget(self.fstep)
        vlayout.addWidget(self.cbModOff)
        vlayout.addWidget(self.cbSaveRaw)
        vlayout.addWidget(self.cbAutoV1)
        vlayout.addWidget(self.cbAutoTZA)
        vlayout.addWidget(QLabel('current f (frozen):'))
        self.laf = QLabel()
        self._update_freq_label()
        vlayout.addWidget(self.laf)
        vlayout.addWidget(QLabel('current V2 (frozen):'))
        self.laa = QLabel()
        self._update_angle_label()
        vlayout.addWidget(self.laa)
        vlayout.addWidget(QLabel('current V1 (straight / cross):'))
        self.lav = QLabel()
        self._update_v1amp_label()
        vlayout.addWidget(self.lav)
        vlayout.addItem(QSpacerItem(60, 10, QSizePolicy.Fixed, QSizePolicy.Fixed))

        # --- TZA gain radio buttons ---
        vlayout.addWidget(QLabel('TZA gain:'))
        self._tza_gain_group = QButtonGroup(self)
        _tza_labels = {1: '1 k\u03a9', 2: '10 k\u03a9', 3: '100 k\u03a9',
                       4: '1 M\u03a9', 5: '10 M\u03a9'}
        for g in range(1, 6):
            rb = QRadioButton(f'V{g}  ({_tza_labels[g]})')
            self._tza_gain_group.addButton(rb, g)
            vlayout.addWidget(rb)
        self._tza_gain_group.idClicked.connect(self._on_tza_gain)
        # always start low, ignoring whatever gain was persisted from the
        # previous session -- see _TZA_STARTUP_GAIN
        self._apply_tza_gain(self._TZA_STARTUP_GAIN)

        vlayout.addItem(QSpacerItem(60, 10, QSizePolicy.Fixed, QSizePolicy.Fixed))

        # --- REF/DUT component selection (metadata + derived ratio only --
        # neither combo box drives any hardware; the physical component is
        # swapped by hand, this just records what's plugged in) ---
        vlayout.addWidget(QLabel('Reference:'))
        self.cbRef = QComboBox()
        self.cbRef.addItems(list(CustomData.IMPEDANCE_PRESETS.keys()))
        vlayout.addWidget(self.cbRef)

        vlayout.addWidget(QLabel('DUT:'))
        self.cbDut = QComboBox()
        self.cbDut.addItems(list(CustomData.IMPEDANCE_PRESETS.keys()))
        vlayout.addWidget(self.cbDut)

        vlayout.addWidget(QLabel('nominal ratio:'))
        self.laRatio = QLabel()
        vlayout.addWidget(self.laRatio)

        self.cbRef.currentTextChanged.connect(self._apply_ref_preset)
        self.cbDut.currentTextChanged.connect(self._apply_dut_preset)
        # set from the persisted selection with signals blocked (setCurrentText
        # would otherwise fire currentTextChanged only when the persisted value
        # differs from the combo's default first entry), then apply explicitly
        # exactly once below so init always logs/updates consistently
        self.cbRef.blockSignals(True)
        self.cbDut.blockSignals(True)
        self.cbRef.setCurrentText(self.cfg.getstrkey('REFPRESET'))
        self.cbDut.setCurrentText(self.cfg.getstrkey('DUTPRESET'))
        self.cbRef.blockSignals(False)
        self.cbDut.blockSignals(False)
        self._apply_ref_preset(self.cbRef.currentText())
        self._apply_dut_preset(self.cbDut.currentText())

        vlayout.addItem(QSpacerItem(60, 20, QSizePolicy.Fixed, QSizePolicy.Expanding))

        # --- main layout ---
        glayout = QHBoxLayout()
        glayout.addLayout(vlayout)
        self.tabWidget = MyTabWidget(self)
        glayout.addWidget(self.tabWidget)

        central_widget = QWidget()
        central_widget.setLayout(glayout)
        self.setCentralWidget(central_widget)

        # --- status bar ---
        self.progressBar = QProgressBar()
        self.progressBar.setMaximumWidth(400)
        self.progressBar.setRange(0, self.Npts * 2)
        self.progressBar.setValue(0)

        self.laStatusV = QLabel()

        sb_widget = QWidget()
        sb_layout = QHBoxLayout(sb_widget)
        sb_layout.setContentsMargins(0, 0, 0, 0)
        sb_layout.addWidget(self.progressBar)
        sb_layout.addWidget(self.laStatusV)

        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.addPermanentWidget(sb_widget)
        self.statusBar.showMessage('Welcome to R2FNw', 5000)

        # --- signals ---
        self.buQuit.clicked.connect(self.finishUp)
        self.buStart.clicked.connect(self._on_start_clicked)
        self.buStop.clicked.connect(self._on_stop_clicked)
        self.buSync.clicked.connect(self._on_sync_clicked)
        self.buPause.toggled.connect(self._on_pause_toggled)
        self.buReset.clicked.connect(self._on_reset_clicked)
        self.bufp.clicked.connect(self.fp)
        self.bufm.clicked.connect(self.fm)
        self.cbModOff.toggled.connect(self._on_modoff_toggled)
        self.cbSaveRaw.toggled.connect(self._on_saveraw_toggled)
        self.cbAutoV1.toggled.connect(self._on_autov1_toggled)
        self.cbAutoTZA.toggled.connect(self._on_autotza_toggled)

        # keep-awake: an unattended overnight/multi-day run tripping the
        # screensaver or lock screen is a real failure mode. Runs
        # regardless of measurement state (idle at the config tab for a
        # while before Start is just as much at risk) -- see
        # _send_keepawake_keystroke.
        self._keepawake_timer = QTimer(self)
        self._keepawake_timer.setInterval(2 * 60 * 1000)
        self._keepawake_timer.timeout.connect(self._send_keepawake_keystroke)
        self._keepawake_timer.start()

    def _send_keepawake_keystroke(self):
        """Taps F15 (press+release) to reset Windows' idle timer, so it
        doesn't trip the screensaver/lock screen -- see the QTimer set up
        at the end of __init__. F15 (VK 0x7E) is unused by Windows and
        essentially every app, so this can't land as a real keystroke
        anywhere else, unlike e.g. shift or a mouse jiggle."""
        VK_F15 = 0x7E
        KEYEVENTF_KEYUP = 0x0002
        ctypes.windll.user32.keybd_event(VK_F15, 0, 0, 0)
        ctypes.windll.user32.keybd_event(VK_F15, 0, KEYEVENTF_KEYUP, 0)

    def _update_freq_label(self):
        self.laf.setText(f'{self.fsig:8.5f} Hz')
        self.cfg.setfloatkey('FSIG', self.fsig)

    def _update_angle_label(self):
        self.laa.setText(f'{self.v2amp:8.4f} V, {self.v2ang:8.4f} deg')
        self.cfg.setfloatkey('V2ANG', self.v2ang)

    def _v2_complex(self):
        return self.v2amp*np.exp(1j*np.deg2rad(self.v2ang))

    def _update_v1amp_label(self):
        V1c_straight = self.v1amp_straight*np.exp(1j*np.deg2rad(self.v1ang_straight))
        V1c_cross = self.v1amp_cross*np.exp(1j*np.deg2rad(self.v1ang_cross))
        self.lav.setText(
            f'straight: {V1c_straight.real:+8.4f}{V1c_straight.imag:+8.4f}j '
            f'({self.v1amp_straight:8.4f} V, {self.v1ang_straight:8.4f} deg)\n'
            f'cross:    {V1c_cross.real:+8.4f}{V1c_cross.imag:+8.4f}j '
            f'({self.v1amp_cross:8.4f} V, {self.v1ang_cross:8.4f} deg)')
        self.cfg.setfloatkey('V1AMP_STRAIGHT', self.v1amp_straight)
        self.cfg.setfloatkey('V1ANG_STRAIGHT', self.v1ang_straight)
        self.cfg.setfloatkey('V1AMP_CROSS', self.v1amp_cross)
        self.cfg.setfloatkey('V1ANG_CROSS', self.v1ang_cross)

    # keys whose value must come from CustomData.IMPEDANCE_PRESETS -- edited
    # here as free text too (this tab is a raw ini editor), so guard against
    # a typo silently breaking the REFPRESET/DUTPRESET lookups elsewhere
    _CFG_PRESET_KEYS = ('REFPRESET', 'DUTPRESET')

    @staticmethod
    def _cfg_key_kind(key):
        val = R2FConfig.CFG.std[key]
        if isinstance(val, float):
            return 'float'
        if isinstance(val, str):
            return 'str'
        return 'int'

    def _cfg_get(self, key):
        kind = self._cfg_key_kind(key)
        if kind == 'float':
            return self.cfg.getfloatkey(key)
        if kind == 'str':
            return self.cfg.getstrkey(key)
        return self.cfg.getintkey(key)

    def _build_config_widget(self):
        """Builds an editable form for the keys in R2FLight.ini."""
        widget = QWidget()
        form = QFormLayout()
        fields = {}
        for key in sorted(R2FConfig.CFG.std):
            edit = QLineEdit(str(self._cfg_get(key)))
            form.addRow(key, edit)
            fields[key] = edit
        save_btn = QPushButton('Save')
        save_btn.clicked.connect(self._save_config)
        form.addRow(save_btn)
        widget.setLayout(form)
        return widget, fields

    def _refresh_config_fields(self):
        for key, edit in self.cfgFields.items():
            edit.setText(str(self._cfg_get(key)))

    def _save_config(self):
        for key, edit in self.cfgFields.items():
            kind = self._cfg_key_kind(key)
            text = edit.text()

            if kind == 'str':
                if key in self._CFG_PRESET_KEYS and text not in CustomData.IMPEDANCE_PRESETS:
                    self.myprint(f'Config: "{key}" must be one of '
                                 f'{list(CustomData.IMPEDANCE_PRESETS)}, not saved')
                    continue
                self.cfg.setstrkey(key, text)
                self.cfg.mark_explicit(key)
                edit.setText(text)
                continue

            try:
                val = float(text) if kind == 'float' else int(text)
            except ValueError:
                what = 'a number' if kind == 'float' else 'an integer'
                self.myprint(f'Config: "{key}" must be {what}, not saved')
                continue
            if kind == 'float':
                if key == 'MODDEPTH':
                    # MODDEPTH is a fraction of |V1|, not absolute volts --
                    # see the class-level comment above _MODDEPTH_ABS_MIN
                    old_val = self.cfg.getfloatkey('MODDEPTH')
                    if val < self._MODDEPTH_ABS_MIN:
                        self.myprint(f'Config: MODDEPTH {val*100:.4f}% of |V1| is below the minimum '
                                     f'useful dither ({self._MODDEPTH_ABS_MIN*100:.4f}%) -- clamped up instead')
                        val = self._MODDEPTH_ABS_MIN
                    ceiling = self._moddepth_ceiling()
                    if val > ceiling:
                        self.myprint(f'Config: MODDEPTH {val*100:.4f}% of |V1| exceeds the '
                                     f'{ceiling*100:.4f}% ceiling -- clamped down instead')
                        val = ceiling
                    val = round(val, 6)
                    if val != old_val:
                        self.myprint(f'MODDEPTH manually changed from {old_val*100:.4f}% to '
                                     f'{val*100:.4f}% of |V1| (config tab)')
                self.cfg.setfloatkey(key, val)
            else:
                self.cfg.setintkey(key, val)
            self.cfg.mark_explicit(key)
            edit.setText(str(val))
        self.myprint('Config saved to R2FLight.ini')

    # ------------------------------------------------------------------
    # Measurement loop
    # ------------------------------------------------------------------

    def onNewData(self, MyData: CustomData.NPoints):
        self.rData = MyData
        self._fit_is_current = True
        if not self.rData.goodData:
            # _calc_no_modulation's degenerate case: "modulation off" and V3
            # showed no fluctuation to estimate gain from, so Res['Z'] and
            # everything derived from it (mratio1, R, alpha/beta, ...) is
            # NaN. Recording or displaying that would silently put garbage
            # in run*.dat and the result labels -- skip this cycle entirely.
            # goagain() still starts the next cycle regardless (it's driven
            # by the worker thread's finished signal, not by this method).
            self.myprint('WARNING: this cycle produced no usable result (modulation off, and '
                         'V3 showed no fluctuation to estimate gain from) -- skipping it')
            return
        prefactor, alpha_ppm, beta_ppm = self._ratio_prefactor_and_deviation(self.rData.Res["Z"])
        line = [self.rData.Res["ts"], self.rData.Res["fsig_fit"],
                np.real(self.rData.Res["mratio1"]), np.imag(self.rData.Res["mratio1"]),
                self.rData.Res["R"], self.rData.Res["tau"],
                np.real(self.rData.Res["Z"]), np.imag(self.rData.Res["Z"]),
                np.real(self.rData.Res["Y"]), np.imag(self.rData.Res["Y"]),
                alpha_ppm, beta_ppm]

        self._update_freq_label()   # fsig is frozen (from ini) -- just a readout, never reassigned
        self._update_angle_label()  # v2ang is frozen (from ini) -- just a readout, never reassigned

        if self.cbAutoV1.isChecked():
            # Straight and cross are nulled independently, each against its
            # own V1 center -- see the 11/24 "two V1 centers" discussion:
            # the two switch states aren't guaranteed to agree on where V1
            # should sit (confirmed in the log -- straight/cross eta3 means
            # sometimes differed in sign, not just magnitude), so forcing
            # one shared, averaged correction was chasing a moving
            # compromise that never settled. Each state directly models its
            # own eta3_mean as a function of its own V1, fit from the last
            # _V1_HISTORY_LEN real observations (see
            # _fit_v1_history_2d/_adjust_v1_state), and solves for where
            # that fit crosses zero.
            cur_gain = self.cfg.getintkey('TZAGAIN')
            cur_moddepth = self.cfg.getfloatkey('MODDEPTH')
            hist_key = (cur_gain, cur_moddepth)
            if hist_key != self._v1_hist_key:
                # gain/moddepth changes the V1->eta3_mean relationship
                # itself (for both states at once) -- old history points
                # from before the change would corrupt the fit
                self._v1_hist_V1_straight = []
                self._v1_hist_E3_straight = []
                self._v1_hist_V1_cross = []
                self._v1_hist_E3_cross = []
                self._v1_hist_key = hist_key
                # a new regime needs fresh exploration -- don't start it
                # already faded from whatever the previous regime decayed to
                self._v1_probe_scale_straight = 1.0
                self._v1_probe_scale_cross = 1.0

            # MODDEPTH is a fraction of |V1|, so the probe (added directly
            # to V1, in volts) needs each state's own |V1| to convert --
            # same reasoning as the storeV call site below.
            moddepth_frac = cur_moddepth
            probe_size_straight = self._V1_PROBE_SIZE_FRAC * moddepth_frac * self.v1amp_straight
            probe_size_cross = self._V1_PROBE_SIZE_FRAC * moddepth_frac * self.v1amp_cross
            probe_straight = probe_size_straight * self._v1_probe_scale_straight * np.exp(1j * self._v1_probe_angle_straight)
            probe_cross = probe_size_cross * self._v1_probe_scale_cross * np.exp(1j * self._v1_probe_angle_cross)
            self._v1_probe_angle_straight += self._V1_PROBE_ANGLE_STEP
            self._v1_probe_angle_cross += self._V1_PROBE_ANGLE_STEP
            self._v1_probe_scale_straight = max(self._v1_probe_scale_straight * self._V1_PROBE_DECAY,
                                                 self._V1_PROBE_MIN_FRAC)
            self._v1_probe_scale_cross = max(self._v1_probe_scale_cross * self._V1_PROBE_DECAY,
                                              self._V1_PROBE_MIN_FRAC)

            self._v1_fit_result_straight, self.v1amp_straight, self.v1ang_straight = \
                self._adjust_v1_state(self._v1_hist_V1_straight, self._v1_hist_E3_straight,
                                       self.v1amp_straight, self.v1ang_straight,
                                       np.mean(self.rData.eta3A), np.mean(self.rData.eta1A),
                                       self.rData.Res.get("mratio1A"), probe_straight)
            self._v1_fit_result_cross, self.v1amp_cross, self.v1ang_cross = \
                self._adjust_v1_state(self._v1_hist_V1_cross, self._v1_hist_E3_cross,
                                       self.v1amp_cross, self.v1ang_cross,
                                       np.mean(self.rData.eta3B), np.mean(self.rData.eta1B),
                                       self.rData.Res.get("mratio1B"), probe_cross)
        self._update_v1amp_label()

        # gain in effect for the cycle just completed -- captured before any
        # auto-step below, so the raw-file log line reflects the gain the
        # data was actually taken at, not a gain bumped after the fact
        tza_gain = self.cfg.getintkey('TZAGAIN')

        # centered on the ellipse's own mean -- the part that actually
        # carries the eta3 modulation signal, not inflated by whatever DC
        # offset "adjust V1 (null eta3)" hasn't fully nulled out yet
        v3 = self.rData.raw8[:, 2]
        v3_fluct = np.abs(v3 - np.mean(v3))
        v3_fluct_peak = np.max(v3_fluct)

        moddepth_before = self.cfg.getfloatkey('MODDEPTH')
        if self.cbAutoTZA.isChecked() and self.tza is not None:
            # Make sure the modulation is still statistically meaningful
            # before anything else: compare its actual spread in V3 against
            # the fit uncertainty of a single point's V3 phasor, propagated
            # from fit_sine_cplx's raw-sample residual noise through the
            # N-sample amplitude fit (Var(amplitude) ~ 2*sigma^2/N for an
            # unweighted cos+sin fit -- an approximation that ignores the
            # Hann window's ~1.5x efficiency loss, but the right order of
            # magnitude for this check). If the ellipse's spread is less
            # than _MODDEPTH_MIN_SNR times that noise floor, the eta1/eta3
            # regression can't see the modulation over the noise -- this is
            # exactly what produced the near-1D eta3 scatter and wildly
            # unstable fit diagnosed on 11/24. Grow MODDEPTH back up here,
            # regardless of the gain/headroom considerations below; if that
            # overshoots and risks saturating V3, the existing overflow
            # protection in Meas3.getvals() just drops gain a notch next
            # cycle, which is a safe, self-correcting outcome.
            v3_err_pt = np.mean([d.Data[2].c2 * np.sqrt(2.0 / len(d.Data[2].data))
                                  for d in self.rData.Data])
            if v3_err_pt > 0 and v3_fluct_peak < self._MODDEPTH_MIN_SNR * v3_err_pt:
                grow = min(self._MODDEPTH_MIN_SNR * v3_err_pt / v3_fluct_peak,
                           1.0 / self._MODDEPTH_SHRINK_FLOOR)
                ceiling = self._moddepth_ceiling()
                new_moddepth = min(moddepth_before * grow, ceiling)
                self.myprint(f'V3 modulation ({v3_fluct_peak:.3g} V) is below '
                              f'{self._MODDEPTH_MIN_SNR:g}x the single-point fit noise '
                              f'({v3_err_pt:.3g} V) -- the eta1/eta3 regression is noise-starved; '
                              f'increasing modulation depth from {moddepth_before*100:.4f}% to '
                              f'{new_moddepth*100:.4f}% of |V1|'
                              + (f' (capped at the {ceiling*100:.4f}% ceiling)'
                                 if moddepth_before * grow > ceiling else ''))
                self._set_moddepth(new_moddepth)
                # moddepth_before deliberately left at the pre-growth value:
                # it's what the just-acquired v3/v3_fluct data below actually
                # reflects, and moddepth_changed (further down) needs it to
                # still differ from the new ini value to reset the settle
                # gate for this cycle.

            # raw peak (offset + fluctuation) -- what actually risks the DVM
            # rail once gain goes up, regardless of how well-centered it is
            v3_peak = np.max(np.abs(v3))
            if tza_gain < self._TZA_AUTOSTEP_MAXGAIN and np.all(v3_fluct < self._TZA_AUTOSTEP_THRESHOLD):
                if v3_peak * 10 < self._TZA_AUTOSTEP_THRESHOLD:
                    self.myprint(f'V3 (centered) amplitude < {self._TZA_AUTOSTEP_THRESHOLD:g} V on all '
                                  f'points -- auto-increasing TZA gain')
                    self._apply_tza_gain(tza_gain + 1)
                    self._offset_hold_count = 0  # gain changed -- CHANGE A's hold no longer applies
                else:
                    # Peak headroom check failed -- bumping gain now would
                    # push V3 over threshold. Only the fluctuating part of
                    # V3 (v3_fluct) scales with modulation depth; the DC
                    # offset part doesn't (that's "adjust V1"'s job to null
                    # out). So: if fluctuation is a meaningful share of the
                    # peak, shrink the ellipse just enough that the next
                    # gain step (10x) would land at ~80% of threshold, to
                    # unblock reaching a higher gain. If the peak is mostly
                    # offset instead, shrinking modulation depth can't help
                    # -- hold gain and wait for the offset to converge, as
                    # before.
                    v3_offset = abs(np.mean(v3))
                    headroom = 0.8 * self._TZA_AUTOSTEP_THRESHOLD / 10 - v3_offset
                    # If the offset alone already eats a large part of the
                    # post-gain-step budget, shrinking MODDEPTH can't fix
                    # that -- the offset doesn't scale with modulation
                    # depth, so headroom computed from it is tiny/negative
                    # regardless of MODDEPTH, and the shrink below would
                    # just clip to _MODDEPTH_SHRINK_FLOOR for nothing (seen
                    # 28 Nov: a 0.032 V peak at V4, mostly a 0.025 V
                    # not-yet-nulled offset, halved MODDEPTH from 0.1% to
                    # 0.05% and it stayed there for the whole run). Hold
                    # gain instead and let "adjust V1" null the offset --
                    # only shrink when the offset is small and the
                    # *fluctuation* is actually what's blocking the step.
                    # Only held for up to _OFFSET_HOLD_MAX_CYCLES, though:
                    # if the offset never centers (AUTOV1 off, a bad
                    # connection, ...) this would otherwise block gain for
                    # the whole run with nothing but the log to show it --
                    # past the limit, fall back to the original
                    # shrink-or-hold logic below instead.
                    offset_dominant = v3_offset * 10 > 0.5 * 0.8 * self._TZA_AUTOSTEP_THRESHOLD
                    if offset_dominant:
                        self._offset_hold_count += 1
                    else:
                        self._offset_hold_count = 0

                    if offset_dominant and self._offset_hold_count <= self._OFFSET_HOLD_MAX_CYCLES:
                        self.myprint(f'V3 raw peak ({v3_peak:.4g} V) would exceed '
                                      f'{self._TZA_AUTOSTEP_THRESHOLD:g} V after the next gain step, but the '
                                      f'peak is mostly a not-yet-centered offset ({v3_offset:.4g} V) rather '
                                      f'than modulation depth -- holding TZA gain until it centers further, '
                                      f'without shrinking MODDEPTH (cycle {self._offset_hold_count}/'
                                      f'{self._OFFSET_HOLD_MAX_CYCLES})')
                    else:
                        if offset_dominant and self._offset_hold_count == self._OFFSET_HOLD_MAX_CYCLES + 1:
                            self.myprint(f'WARNING: V3 offset ({v3_offset:.4g} V) has not centered after '
                                          f'{self._OFFSET_HOLD_MAX_CYCLES} cycles (AUTOV1 is '
                                          f'{"checked" if self.cbAutoV1.isChecked() else "unchecked"}) -- '
                                          f'falling back to the previous shrink-or-hold behaviour')
                        if headroom > 0 and v3_fluct_peak > 0.1 * v3_peak:
                            k = min(headroom / v3_fluct_peak, 1.0)
                            k = max(k, self._MODDEPTH_SHRINK_FLOOR)
                            new_moddepth = max(moddepth_before * k, self._moddepth_floor)
                            if new_moddepth < moddepth_before * 0.99:
                                self.myprint(f'V3 raw peak ({v3_peak:.4g} V) would exceed '
                                              f'{self._TZA_AUTOSTEP_THRESHOLD:g} V after the next gain step -- '
                                              f'reducing modulation depth (major axis) from '
                                              f'{moddepth_before*100:.4f}% to {new_moddepth*100:.4f}% of |V1| '
                                              f'to allow a higher TZA gain next cycle')
                                self._set_moddepth(new_moddepth)
                            else:
                                self.myprint(f'V3 raw peak ({v3_peak:.4g} V) would exceed '
                                              f'{self._TZA_AUTOSTEP_THRESHOLD:g} V after the next gain step, but '
                                              f'modulation depth is already at its floor '
                                              f'({self._moddepth_floor*100:.4f}% of |V1|) -- holding TZA gain')
                        else:
                            self.myprint(f'V3 fluctuation is small but its raw peak ({v3_peak:.4g} V, likely a '
                                          f'not-yet-centered offset) would exceed {self._TZA_AUTOSTEP_THRESHOLD:g} V '
                                          f'after the next gain step -- holding TZA gain until it centers further')

        # Safety net: once TZA gain is maxed out, check whether the design
        # start value would fit now even though MODDEPTH was left below it
        # by an earlier cycle's headroom shrink (CHANGE A above keeps that
        # from happening for a transient offset, but a real
        # fluctuation-driven shrink at a lower gain can still leave
        # MODDEPTH below the design point once gain later reaches max).
        # Scales the measured fluctuation up by how much MODDEPTH would
        # grow and only restores if the projected peak still clears
        # threshold. Grows at most back to _MODDEPTH_START_FRAC, never
        # above it -- headroom above the design point is the SNR-growth
        # step's job (unchanged), not this one's.
        #
        # current (not just moddepth_before) must also still be below
        # START: if the SNR-growth step earlier this same cycle already
        # raised MODDEPTH (e.g. back up to/above the design value), this
        # safety net must not immediately undo that by resetting it down
        # to START. moddepth_before stays the basis for the projection,
        # though -- v3_fluct_peak was measured at moddepth_before, not at
        # whatever MODDEPTH is now.
        current_moddepth = self.cfg.getfloatkey('MODDEPTH')
        if (self.cbAutoTZA.isChecked() and self.tza is not None
                and self.cfg.getintkey('TZAGAIN') == tza_gain
                and tza_gain == self._TZA_AUTOSTEP_MAXGAIN
                and moddepth_before < 0.99 * self._MODDEPTH_START_FRAC
                and current_moddepth < 0.99 * self._MODDEPTH_START_FRAC):
            scale = self._MODDEPTH_START_FRAC / moddepth_before
            projected_peak = abs(np.mean(v3)) + v3_fluct_peak * scale
            if projected_peak < 0.8 * self._TZA_AUTOSTEP_THRESHOLD:
                self.myprint(f'MODDEPTH restored from {moddepth_before*100:.4f}% to the '
                              f'{self._MODDEPTH_START_FRAC*100:.4f}% design start value '
                              f'(projected V3 peak {projected_peak:.4g} V at the current gain)')
                self._set_moddepth(self._MODDEPTH_START_FRAC)

        self.allData.add_point(line)

        # "Settled" = TZA gain and modulation depth didn't just change AND
        # the ellipse straddles zero (its spread around the mean reaches
        # past the mean's own offset from zero) rather than sitting off to
        # one side -- burn-in (gain-hunting, moddepth-shrinking, "adjust V1"
        # still converging) fails one or more of these, so run*.dat/raw*.dat
        # skip it until several cycles in a row look good.
        gain_changed = self.cfg.getintkey('TZAGAIN') != tza_gain
        moddepth_changed = self.cfg.getfloatkey('MODDEPTH') != moddepth_before
        null_good = np.mean(v3).__abs__() < np.max(v3_fluct)
        if gain_changed or moddepth_changed or not null_good:
            self._settle_count = 0
        else:
            self._settle_count += 1
        settled = self._settle_count >= self._SETTLE_CYCLES_REQUIRED
        if settled and self._settle_count == self._SETTLE_CYCLES_REQUIRED:
            self.myprint('Bridge settled (TZA gain stable, ellipse well-centered) -- '
                          'now recording to run/raw files')

        if settled:
            try:
                with self._open_with_retry(os.path.join(self.yyyymmdir, self.fn), "a") as file:
                    oline = ''.join(f'{item:18.8f} ' for item in line) + '\n'
                    file.write(oline)
            except PermissionError as e:
                # a locked file (antivirus/backup scan, etc.) shouldn't be able
                # to take down an unattended run -- skip this line and keep
                # measuring rather than crashing the whole app
                self.myprint(f'WARNING: could not write to {self.fn} ({e}) -- skipping this line')

            # every individual point of the ellipse (both switch states, not
            # switch-averaged), tagged with which switch state it was taken in
            n = len(self.rData.ats)
            switch = (np.arange(n) >= n // 2).astype(float)  # 0 = straight, 1 = cross
            # column order: ts, fsig_fit, switch, V1, V2, V3, TZAgain -- same
            # positions (0-9) every existing RFL.py reads by index -- then
            # the new moddepth/V1sent columns appended at the end (10-12)
            dat = np.vstack((
                self.rData.ats,
                np.ones(n) * self.rData.Res["fsig_fit"],
                switch,
                np.real(self.rData.raw8[:, 0]), np.imag(self.rData.raw8[:, 0]),
                np.real(self.rData.raw8[:, 1]), np.imag(self.rData.raw8[:, 1]),
                np.real(self.rData.raw8[:, 2]), np.imag(self.rData.raw8[:, 2]),
                np.ones(n) * tza_gain,
                np.ones(n) * moddepth_before,
                np.real(self.rData.ctrl[:, 0]), np.imag(self.rData.ctrl[:, 0]))).T

            try:
                with self._open_with_retry(os.path.join(self.yyyymmdir, self.rawfn), "a") as file:
                    for l in dat:
                        # l[3:9] = V1/V2/V3 (Re/Im), l[9] = TZAgain, l[10:13]
                        # = moddepth/V1sent (Re/Im) -- see the dat/header
                        # comments above
                        s = (f'{l[0]:10.0f} {l[1]:18.8f} {l[2]:3.0f} '
                             + ''.join(f'{c:18.8f} ' for c in l[3:9])
                             + f'{l[9]:3.0f} '
                             + ''.join(f'{c:18.8f} ' for c in l[10:12])
                             + f'{l[12]:18.8f}' + '\n')
                        file.write(s)
            except PermissionError as e:
                self.myprint(f'WARNING: could not write to {self.rawfn} ({e}) -- skipping these lines')
        else:
            self.myprint(f'Still settling ({self._settle_count}/{self._SETTLE_CYCLES_REQUIRED} stable cycles) '
                          f'-- not yet recording to run/raw files')

        eta1A = np.mean(self.rData.eta1A)
        eta3A = np.mean(self.rData.eta3A)
        eta1B = np.mean(self.rData.eta1B)
        eta3B = np.mean(self.rData.eta3B)
        self.myprint('straight: eta1 = {0.real:+10.6f}{0.imag:+10.6f}j   eta3 = {1.real:+10.6f}{1.imag:+10.6f}j'.format(eta1A, eta3A))
        self.myprint('cross:    eta1 = {0.real:+10.6f}{0.imag:+10.6f}j   eta3 = {1.real:+10.6f}{1.imag:+10.6f}j'.format(eta1B, eta3B))
        self.myprint('R = {0:.12e} kOhm   tau = {1:.12e} ns   Z = {2.real:+.6e}{2.imag:+.6e}j Ohm'.format(
            self.rData.Res['R']/1e3, self.rData.Res['tau']*1e9, self.rData.Res['Z']))
        self.myprint(f'ratio = {self._format_prefactor(prefactor)} * (1 + alpha + j*beta)   '
                     f'alpha = {alpha_ppm:+.4f} ppm   beta = {beta_ppm:+.4f} ppm')
        g12 = self.rData.Res['g12']
        self.myprint(f'g12 = g1/g2 = {g12.real:.6f}{g12.imag:+.6f}j   '
                     f'(Re(g12)-1 = {(g12.real-1)*1e6:+.3f} ppm   Im(g12) = {g12.imag*1e6:+.3f} ppm)')
        self.replot()
        self.statusBar.showMessage('Data ready, now plotting', 5000)

    def onNewSet(self, MySet: CustomData.FourChannels):
        self.rSet = MySet
        self.progressBar.setValue(MySet.i + 1)
        if MySet.i == 0:
            self._fit_is_current = False
            self._partial_v1A = []
            self._partial_v1B = []
            self._partial_v3A = []
            self._partial_v3B = []
            self._partial_eta1A = []
            self._partial_eta1B = []
            self._partial_eta3A = []
            self._partial_eta3B = []
        # live, per-point preview of V1/V3 (phase-derotated against V2, the
        # constant channel, matching raw8) and eta1/eta3 (V1/V2, V3/V2) as
        # points stream in, ahead of the final switch-averaged/fit values --
        # split by switch state (first Npts points are switch A, next Npts
        # are switch B)
        Vc0 = MySet.Data[0].Vc
        Vc1 = MySet.Data[1].Vc
        if abs(Vc1) > 0:
            cf = np.exp(-1j * np.angle(Vc1))
            v1 = Vc0 * cf
            v3 = MySet.Data[2].Vc * cf
            eta1 = Vc0 / Vc1
            eta3 = MySet.Data[2].Vc / Vc1
            if MySet.i < self.Npts:
                self._partial_v1A.append(v1)
                self._partial_v3A.append(v3)
                self._partial_eta1A.append(eta1)
                self._partial_eta3A.append(eta3)
            else:
                self._partial_v1B.append(v1)
                self._partial_v3B.append(v3)
                self._partial_eta1B.append(eta1)
                self._partial_eta3B.append(eta3)
        # Skip the redraw if the active tab is "results" -- that plot reads
        # self.allData, which only gains a new row once per completed cycle
        # (onNewData), not per raw point, so redrawing it here would just
        # repeat the same plot ~Npts*2 times per cycle at growing cost (more
        # Allan-deviation/Savitzky-Golay work) as self.allData fills up.
        # "raw"/"scatter"/"residuals" all read self.rSet/the partial lists,
        # which genuinely change every point, so those still redraw live.
        if self.tabWidget.master.tabText(self.tabWidget.master.currentIndex()) != 'results':
            self.replot()

    def _on_pause_toggled(self, paused):
        if paused:
            self.buPause.setText("Resume")
            self.statusBar.showMessage('Paused — will stop after current ellipse')
            self.myprint('Paused')
        else:
            self.buPause.setText("Pause")
            self.statusBar.showMessage('Resuming...')
            self.myprint('Resumed')
            # if goagain was held back while paused, restart now
            if not self._meas_running:
                self.goagain()

    def _on_modoff_toggled(self, checked):
        self.cfg.setintkey('MODOFF', int(checked))

    def _on_saveraw_toggled(self, checked):
        self.cfg.setintkey('SAVERAW', int(checked))

    def _on_autov1_toggled(self, checked):
        self.cfg.setintkey('AUTOV1', int(checked))

    def _on_autotza_toggled(self, checked):
        self.cfg.setintkey('AUTOTZA', int(checked))
        self.myprint(f'auto-increase TZA gain: {"ON" if checked else "OFF"}')

    def _on_vset(self, V1, V2):
        self.laStatusV.setText(
            f'V1 = {V1.real:+8.4f}{V1.imag:+8.4f}j   V2 = {V2.real:+8.4f}{V2.imag:+8.4f}j')

    def goagain(self):
        self._meas_running = False
        if self.buPause.isChecked():
            return   # hold here; _on_pause_toggled will call goagain when resumed
        if self.quit:
            self._turn_off_signal_generator()
            self.loopfinished = True
            self.close()
            return
        if not self._armed:
            return   # stopped -- wait for Start (_on_start_clicked calls goagain())

        self._meas_running = True
        self.Npts = self.cfg.getintkey('NPTS')
        self.progressBar.setRange(0, self.Npts * 2)
        self.thread = QThread()
        try:
            self.mydvm = Meas(self.mutex, self, self.Npts)
        except Exception as e:
            self._meas_running = False
            self.myprint(f'Instrument error: {e}')
            for l in traceback.format_exc().rstrip().splitlines():
                self.myprint('  ' + l)
            self.statusBar.showMessage('Instrument error — retrying in 10 s', 10000)
            QTimer.singleShot(10000, self.goagain)
            return
        self.mydvm.moveToThread(self.thread)

        V1_straight = self.v1amp_straight*np.exp(1j*np.deg2rad(self.v1ang_straight))
        V1_cross = self.v1amp_cross*np.exp(1j*np.deg2rad(self.v1ang_cross))
        V2 = self._v2_complex()
        # MODDEPTH is a fraction of |V1|, not absolute volts -- multiply by
        # each switch state's own V1 amplitude so the *relative* dither is
        # the same for both, even when straight and cross don't share the
        # same |V1| (see the class-level comment above _MODDEPTH_ABS_MIN)
        moddepth_frac = self.cfg.getfloatkey('MODDEPTH')
        dV_straight = moddepth_frac * self.v1amp_straight
        dV_cross = moddepth_frac * self.v1amp_cross
        g1, g2 = 1, 1
        modulation = not self.cbModOff.isChecked()
        self.mydvm.storeV(V1_straight, V1_cross, V2, dV_straight, dV_cross,
                           self.fsig, g1, g2, modulation=modulation)

        self.mydvm.dataReady.connect(self.onNewData)
        self.mydvm.dataSetReady.connect(self.onNewSet)
        self.mydvm.vSet.connect(self._on_vset)
        self.mydvm.tzaSaturated.connect(self._on_tza_saturated)
        self.mydvm.finished.connect(self.thread.quit)
        self.mydvm.finished.connect(self.mydvm.deleteLater)
        self.thread.finished.connect(self.goagain)
        self.stopDVM.connect(self.mydvm.stop)
        self.thread.started.connect(self.mydvm.start)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    # ------------------------------------------------------------------
    # Frequency controls
    # ------------------------------------------------------------------

    def fp(self):
        self.fsig += self.fstep.value()
        self._update_freq_label()

    def fm(self):
        self.fsig -= self.fstep.value()
        self._update_freq_label()

    def _fit_v1_history_2d(self, v1_hist, e3_hist):
        """General real 2x2 linear fit of e3_hist (eta3 means) against
        v1_hist (that same state's V1 history):
            Re(eta3) = A*Re(V1) + B*Im(V1) + E
            Im(eta3) = C*Re(V1) + D*Im(V1) + F
        Unlike a single complex slope (eta3 = slope*V1 - c), this doesn't
        force Re(V1)/Im(V1) to couple into Re(eta3)/Im(eta3) through a pure
        rotation+scale -- it lets the data show whatever coupling actually
        exists (see the 11/24 "I don't think Re and Im are decoupled"
        discussion). V1_target is where the two solved lines (Re=0, Im=0)
        cross; how close to parallel they are is exactly the fit's
        conditioning, which is why plotv1fit draws both lines rather than
        just reporting the crossing point.

        Returns (V1s, E3s, (A,B,E), (C,D,F), V1_target), or None if there
        isn't enough history yet (need > 3 points for 3 unknowns per
        component to leave any residual degrees of freedom) or the 2x2
        system is exactly singular."""
        V1s = np.asarray(v1_hist)
        E3s = np.asarray(e3_hist)
        n = len(V1s)
        if n < 4:
            return None
        X = np.column_stack([V1s.real, V1s.imag, np.ones(n)])
        coeffs_re, *_ = np.linalg.lstsq(X, E3s.real, rcond=None)
        coeffs_im, *_ = np.linalg.lstsq(X, E3s.imag, rcond=None)
        A, B, E = coeffs_re
        C, D, F = coeffs_im
        try:
            x, y = np.linalg.solve(np.array([[A, B], [C, D]]), np.array([-E, -F]))
        except np.linalg.LinAlgError:
            return None
        return list(V1s), list(E3s), (A, B, E), (C, D, F), complex(x, y)

    def _adjust_v1_state(self, v1_hist, e3_hist, v1amp, v1ang, eta3_mean, eta1_mean, mratio1_state, probe):
        """One switch state's (straight or cross) windowed-fit V1 null
        step: appends (V1_old, eta3_mean) to v1_hist/e3_hist (mutated in
        place, trimmed to _V1_HISTORY_LEN), fits the general 2x2 model
        (_fit_v1_history_2d), and damps a step toward wherever that fit
        says eta3_mean=0, plus a small rotating exploration probe on top
        (see _V1_PROBE_SIZE_FRAC) so the history covers real 2D area
        instead of just the correction's own direction. Falls back to the
        original one-shot eta1/mratio1 self-calibration -- using this
        state's own eta1_mean/mratio1_state, not the combined one -- when
        there isn't enough history yet or the fit is degenerate. Returns
        (fit_result, new_v1amp, new_v1ang)."""
        V1_old = v1amp * np.exp(1j * np.deg2rad(v1ang))
        v1_hist.append(V1_old)
        e3_hist.append(eta3_mean)
        if len(v1_hist) > self._V1_HISTORY_LEN:
            v1_hist.pop(0)
            e3_hist.pop(0)

        fit_result = self._fit_v1_history_2d(v1_hist, e3_hist)
        if fit_result is not None:
            V1_target = fit_result[-1]
        elif mratio1_state is not None:
            V1_target = V1_old * (-mratio1_state / eta1_mean)
        else:
            # "modulation off" doesn't compute a per-switch-state mratio1
            # (see CustomData._calc_no_modulation) -- with neither a
            # history fit nor a one-shot fallback available, hold V1 this
            # cycle rather than erroring
            V1_target = V1_old

        # damped step toward V1_target rather than jumping straight there
        # (see _V1_ADJUST_DAMPING) -- same fixed point, gentler approach --
        # plus the exploration probe, which does NOT share that fixed
        # point (it's deliberate excitation, not correction)
        V1_new = V1_old + self._V1_ADJUST_DAMPING * (V1_target - V1_old) + probe
        return fit_result, np.abs(V1_new), np.degrees(np.angle(V1_new))

    def _moddepth_ceiling(self):
        """Upper bound on MODDEPTH (a fraction of |V1|) -- a single constant,
        since normalizing to V1's own size already removes the reason the
        old ceiling needed to depend on how large V1 was."""
        return self._MODDEPTH_CEIL_FRAC

    def _set_moddepth(self, value):
        """Set MODDEPTH (a fraction of |V1|), rounded to 6 decimal places.
        Unlike the old volts-based MODDEPTH, this isn't tied directly to the
        signal generator's own decimal precision (see Meas3.prepForMeas --
        it's sent to 6 decimals too, but only after being multiplied by
        |V1|), so round a bit finer than before to avoid that multiplication
        losing resolution for a small MODDEPTH on a large V1."""
        self.cfg.setfloatkey('MODDEPTH', round(value, 6))

    def _on_tza_gain(self, gain_id):
        self._apply_tza_gain(gain_id)

    def _apply_tza_gain(self, gain_id):
        """Set the TZA to gain_id, updating the device, the radio buttons,
        and the persisted config -- shared by manual radio-button clicks,
        the auto-gain-step-up/down paths, and the startup gain reset, so
        every gain change (whatever triggers it) logs the same way."""
        old_gain = self.cfg.getintkey('TZAGAIN')
        self.cfg.setintkey('TZAGAIN', gain_id)
        btn = self._tza_gain_group.button(gain_id)
        if btn is not None:
            btn.setChecked(True)
        if self.tza is not None:
            self.tza.set_gain(gain_id)
            if gain_id != old_gain:
                self.myprint(f'TZA gain changed: V{old_gain} -> V{gain_id} ({TZA.GAINDICT[gain_id]})')
            else:
                self.myprint(f'TZA gain confirmed at V{gain_id} ({TZA.GAINDICT[gain_id]}), unchanged')
        else:
            self.myprint(f'TZA not connected -- gain change to V{gain_id} not applied to hardware')

    def _apply_ref_preset(self, label):
        """Persist the reference-component selection and refresh the derived
        ratio label. No hardware push -- the component is swapped by hand;
        this only feeds Yref (via REFPRESET, read fresh each cycle in
        Meas3.start()) and the run*.dat header."""
        self.cfg.setstrkey('REFPRESET', label)
        ref_type, ref_value = CustomData.IMPEDANCE_PRESETS[label]
        self.myprint(f'Reference set to {label} ({ref_type}, {ref_value:.6g})')
        self._update_ratio_label()
        self._apply_v1ampmax_default()

    def _apply_dut_preset(self, label):
        """Persist the DUT-component selection. Metadata/logging + the
        derived ratio only -- the measurement itself doesn't need the DUT's
        nominal value, only the reference's (see _apply_ref_preset)."""
        self.cfg.setstrkey('DUTPRESET', label)
        dut_type, dut_value = CustomData.IMPEDANCE_PRESETS[label]
        self.myprint(f'DUT set to {label} ({dut_type}, {dut_value:.6g})')
        self._update_ratio_label()
        self._apply_v1ampmax_default()

    def _apply_v1ampmax_default(self):
        """Set V1AMPMAX to _V1AMPMAX_PRESET_DEFAULT whenever REF/DUT changes
        -- unless the user has already put their own V1AMPMAX in
        R2FLight.ini (directly, or via the config tab), in which case that
        value is left alone for good (see CFG.was_explicitly_set)."""
        if self.cfg.was_explicitly_set('V1AMPMAX'):
            return
        if self.cfg.getfloatkey('V1AMPMAX') != self._V1AMPMAX_PRESET_DEFAULT:
            self.cfg.setfloatkey('V1AMPMAX', self._V1AMPMAX_PRESET_DEFAULT)
            self.myprint(f'V1AMPMAX set to the default {self._V1AMPMAX_PRESET_DEFAULT:g} V for this REF/DUT pair')

    def _update_ratio_label(self):
        # magnitude only (matches the plain "10:1"-style comparison ratio) --
        # via the impedance-based prefactor, not a raw value ratio, since
        # comparing an R's Ohms directly to a C's Farads is meaningless
        # (that was the bug: e.g. REF=1 MOhm vs DUT=10 pF showed "1e+17:1")
        prefactor = self._nominal_ratio_prefactor()
        self.laRatio.setText(f'{abs(prefactor):g}:1')

    def _compute_balance_v1v2(self):
        """Estimate a starting V1/V2 that nulls V3 (I_DUT = I_REF), from the
        nominal REF/DUT component values and fsig -- balance requires
        V1'/V2' = -Z_DUT/Z_REF (see derivation), and V1'~=V1, V2'~=V2 is a
        good enough starting approximation (the "adjust V1 (null eta3)"
        feedback refines it further from real data once cycles start).
        V2 starts at the V2AMPSTART ini setting; if that implies |V1| >
        V1AMPMAX, V2 is stepped down by 10x and V1 recomputed, until |V1| <
        V1AMPMAX. Both are hardware-range-dependent (the DVM's ACQ3:VOLT
        input range on channels 101/102), hence configurable rather than
        hardcoded."""
        ref_type, ref_value = CustomData.IMPEDANCE_PRESETS[self.cfg.getstrkey('REFPRESET')]
        dut_type, dut_value = CustomData.IMPEDANCE_PRESETS[self.cfg.getstrkey('DUTPRESET')]
        z_ref = CustomData.nominal_impedance(ref_type, ref_value, self.fsig)
        z_dut = CustomData.nominal_impedance(dut_type, dut_value, self.fsig)

        v1_max = self.cfg.getfloatkey('V1AMPMAX')
        v2amp = self.cfg.getfloatkey('V2AMPSTART')
        for _ in range(10):
            V2 = complex(v2amp, 0.0)
            V1 = -V2 * (z_dut / z_ref)
            if abs(V1) < v1_max:
                break
            v2amp /= 10.0
        else:
            self.myprint(f'WARNING: could not bring |V1| under {v1_max:g} V after 10 reductions '
                          f'of V2 -- using the last estimate anyway')

        self.v2amp = v2amp
        self.v2ang = 0.0
        # both switch states start from the same theoretical estimate --
        # only live data (onNewData's "adjust V1") is allowed to split them
        # apart from here
        self.v1amp_straight = self.v1amp_cross = abs(V1)
        self.v1ang_straight = self.v1ang_cross = np.degrees(np.angle(V1))
        self.myprint(f'Balance estimate: V1 = {V1.real:+.4f}{V1.imag:+.4f}j V '
                     f'({self.v1amp_straight:.4f} V, {self.v1ang_straight:.4f} deg)   '
                     f'V2 = {V2.real:+.4f}{V2.imag:+.4f}j V')
        self._update_v1amp_label()
        self._update_angle_label()

    def _nominal_ratio_prefactor(self):
        """The clean nominal design ratio (10, j, 0.1j, ... via
        CustomData.snap_ratio_prefactor) for the currently selected REF/DUT
        presets at the current fsig."""
        ref_type, ref_value = CustomData.IMPEDANCE_PRESETS[self.cfg.getstrkey('REFPRESET')]
        dut_type, dut_value = CustomData.IMPEDANCE_PRESETS[self.cfg.getstrkey('DUTPRESET')]
        z_ref = CustomData.nominal_impedance(ref_type, ref_value, self.fsig)
        z_dut_nominal = CustomData.nominal_impedance(dut_type, dut_value, self.fsig)
        return CustomData.snap_ratio_prefactor(z_dut_nominal / z_ref)

    def _ratio_prefactor_and_deviation(self, Z_measured):
        """Express Z_measured/Z_REF_nominal as prefactor*(1+alpha+j*beta):
        prefactor is the clean nominal design ratio, alpha/beta (ppm) are
        how far the actual measurement deviates from that nominal ratio."""
        ref_type, ref_value = CustomData.IMPEDANCE_PRESETS[self.cfg.getstrkey('REFPRESET')]
        z_ref = CustomData.nominal_impedance(ref_type, ref_value, self.fsig)
        prefactor = self._nominal_ratio_prefactor()

        measured_ratio = Z_measured / z_ref
        deviation = measured_ratio / prefactor - 1
        alpha_ppm = deviation.real * 1e6
        beta_ppm  = deviation.imag * 1e6
        return prefactor, alpha_ppm, beta_ppm

    @staticmethod
    def _format_prefactor(p):
        return f'{p.real:g}' if p.imag == 0 else f'{p.imag:g}j'

    @staticmethod
    def _open_with_retry(path, mode, max_attempts=5, delay=0.2):
        """Open path in mode (ascii text), retrying briefly on a transient
        PermissionError -- e.g. antivirus/backup software momentarily
        locking the file, which happened during an unattended overnight run
        and crashed the whole app on the first attempt. Raises the last
        PermissionError if it never clears."""
        for attempt in range(1, max_attempts + 1):
            try:
                return open(path, mode, encoding="ascii")
            except PermissionError:
                if attempt == max_attempts:
                    raise
                time.sleep(delay)

    def _refresh_date_dirs(self):
        """Recompute monthdir/yyyymmdir from the current date, creating them
        if needed. Called at __init__ and again at every Start (not just
        once at launch), so leaving the app running across midnight and
        then starting a new run doesn't keep writing into yesterday's
        folder. self.monthdir: where the .LOG file lives (one file per day,
        but not nested into a day subfolder -- easier to find/tail across a
        whole month). self.yyyymmdir: where run*.dat/raw*.dat/etc. go,
        nested per-day since there can be many of them."""
        tnow = time.localtime()
        self.monthdir = os.path.join(r'c:\DATA\R2F', time.strftime('%Y%m', tnow))
        if not os.path.isdir(self.monthdir):
            os.mkdir(self.monthdir)
        bd = os.path.join(self.monthdir, time.strftime('%Y%m%d', tnow))
        if not os.path.isdir(bd):
            os.mkdir(bd)
        self.yyyymmdir = bd

    def _create_run_files(self):
        """Create the timestamped run*.dat/raw*.dat files and write their
        headers. Called from _on_start_clicked so the filename timestamp
        reflects when the measurement actually began, not program launch."""
        self._refresh_date_dirs()
        tnow = time.localtime()
        self.fn    = 'run' + time.strftime('%H%M%S', tnow) + '.dat'
        self.rawfn = 'raw' + time.strftime('%H%M%S', tnow) + '.dat'
        self.cfg.save_copy(os.path.join(self.yyyymmdir, 'config' + time.strftime('%H%M%S', tnow) + '.ini'))

        ref_preset = self.cfg.getstrkey('REFPRESET')
        dut_preset = self.cfg.getstrkey('DUTPRESET')
        ref_type, ref_value = CustomData.IMPEDANCE_PRESETS[ref_preset]
        dut_type, dut_value = CustomData.IMPEDANCE_PRESETS[dut_preset]
        prefactor = self._nominal_ratio_prefactor()
        if self._git_dirty is None:
            git_clause = ' (dirty state unknown -- git unavailable)\n'
        elif self._git_dirty:
            git_clause = ' (UNCOMMITTED CODE CHANGES -- not reproducible from git alone)\n'
        else:
            git_clause = ' (clean checkout)\n'
        setup_header = (f'# {self.run_title}\n'
                         f'# git commit: {self._git_commit}' + git_clause
                         + f'# REF: {ref_preset} ({ref_type}, {ref_value:.6e})   '
                         f'DUT: {dut_preset} ({dut_type}, {dut_value:.6e}, nominal)   '
                         f'ratio: {abs(prefactor):g}:1   '
                         f'result = {self._format_prefactor(prefactor)}*(1+alpha+j*beta), '
                         f'alpha/beta in ppm\n'
                         f'# fsig_nominal = {self.fsig:.6f} Hz (signal generator setpoint; '
                         f'the fsig column below is the fitted frequency, per cycle)\n')

        with self._open_with_retry(os.path.join(self.yyyymmdir, self.fn), "w") as file:
            file.write(setup_header)
            file.write('#' + ''.join(f'{h:>18} ' for h in
                        ['ts', 'fsig_fit/Hz', 'Re(mratio1)', 'Im(mratio1)', 'R/Ohm', 'tau/s',
                         'Re(Z)', 'Im(Z)', 'Re(Y)', 'Im(Y)', 'alpha/ppm', 'beta/ppm']) + '\n')
        with self._open_with_retry(os.path.join(self.yyyymmdir, self.rawfn), "w") as file:
            file.write(setup_header)
            # V1/V2/V3/TZAgain stay at the SAME columns (3-9) RFL.py already
            # reads by fixed position (paperfiles, 202610, and any other
            # frozen copy) -- the new columns are appended at the end,
            # after TZAgain, instead of being inserted before V1 like the
            # first cut of this did, which silently shifted V1/V2/V3 over
            # and would have fed moddepth into RFL.py as Re(V1).
            file.write('#' + f'{"ts":>9} ' + f'{"fsig_fit/Hz":>18} ' + f'{"switch":>3} '
                        + ''.join(f'{h:>18} ' for h in
                        ['Re(V1)', 'Im(V1)', 'Re(V2)', 'Im(V2)', 'Re(V3)', 'Im(V3)'])
                        + f'{"TZAgain":>3} '
                        + ''.join(f'{h:>18} ' for h in ['moddepth', 'Re(V1sent)'])
                        + f'{"Im(V1sent)":>18}'
                        + '  (switch: 0=straight, 1=cross; TZAgain: 1-6 = V1-V6; moddepth = '
                          'fraction of |V1| commanded as this point\'s ellipse dither; V1sent = '
                          'generator readback of V1 actually sent for this point, including '
                          'dither -- NOT the switch-state center, which is the mean over all '
                          '8 points)\n')

    def _on_start_clicked(self):
        if self._armed:
            return

        title, ok = QInputDialog.getText(self, 'Run Title', 'Enter a title for this run:')
        if not ok:
            return
        self.run_title = title.strip()
        self._settle_count = 0
        self._offset_hold_count = 0
        # fresh windowed-fit history for the new run -- carrying over
        # points from whatever the bridge was doing before Start would mix
        # two different physical conditions into one fit
        self._v1_hist_V1_straight = []
        self._v1_hist_E3_straight = []
        self._v1_hist_V1_cross = []
        self._v1_hist_E3_cross = []
        self._v1_hist_key = None
        self._v1_probe_angle_straight = 0.0
        self._v1_probe_angle_cross = np.pi
        self._v1_probe_scale_straight = 1.0
        self._v1_probe_scale_cross = 1.0
        # auto-shrink (see onNewData's TZA auto-step) never takes MODDEPTH
        # below 10% of the shipped default -- keeps the ellipse from
        # collapsing to nothing, which would starve the eta1/eta3 regression
        # of the spread it needs for a good fit. Deliberately NOT 10% of
        # whatever MODDEPTH currently is: that value may itself already be
        # whatever a previous run's auto-shrink left behind (it persists to
        # the ini), which would let the floor ratchet down a little further
        # every time a new, unrelated measurement is started -- exactly what
        # silently happened across the 11/23 and 11/24 sessions, leaving
        # MODDEPTH stuck at ~50x below its floor (back when MODDEPTH was
        # still in absolute volts) with no way to recover without noticing
        # and manually overriding it.
        # (MODDEPTH itself is fully reset to _MODDEPTH_START_FRAC further
        # below, once V1's amplitude for this run is known -- see
        # _compute_balance_v1v2 and the MODDEPTH reset right after it.)
        self._moddepth_floor = self._MODDEPTH_ABS_MIN

        self._armed = True

        ref_preset = self.cfg.getstrkey('REFPRESET')
        dut_preset = self.cfg.getstrkey('DUTPRESET')
        ref_type, _ = CustomData.IMPEDANCE_PRESETS[ref_preset]
        dut_type, _ = CustomData.IMPEDANCE_PRESETS[dut_preset]
        banner = '#' * 70
        self.myprint(banner)
        self.myprint(f'Title: {self.run_title}')
        self.myprint(f'REF: {ref_preset} ({ref_type})   DUT: {dut_preset} ({dut_type})')
        self.myprint(banner)

        self._compute_balance_v1v2()
        # Reset MODDEPTH to the design start value, not whatever value
        # persisted in the ini from a previous run -- same reasoning as why
        # TZA gain always resets to _TZA_STARTUP_GAIN here rather than
        # carrying over. Without this, MODDEPTH can get stuck well below
        # where it could usefully be: confirmed 11/25 (back when MODDEPTH
        # was still in absolute volts, so the ceiling varied by REF/DUT
        # pairing) -- a run left MODDEPTH shrunk to its floor, then a later
        # run started from that same stale, now-inappropriately-small value
        # and stayed there for its full ~30 minute duration, since the
        # SNR-growth safeguard below only grows MODDEPTH when the
        # regression is actually noise-starved, which it wasn't (gain had
        # room to compensate), so nothing ever pushed it back up on its
        # own. _moddepth_floor (not _MODDEPTH_ABS_MIN) is skipped here:
        # it's the shrink-for-headroom floor, not relevant until the TZA
        # auto-step logic actually needs to shrink again.
        #
        # Deliberately _MODDEPTH_START_FRAC here, not _moddepth_ceiling():
        # every run/loop member starts at the same fixed design point so
        # dithers are comparable across a loop, and only shrinks from there
        # if V3 headroom actually requires it this run -- whether a given
        # run needed to shrink (or how far) no longer depends on, or feeds
        # back into, what the *next* run starts at.
        start = self._MODDEPTH_START_FRAC
        old_moddepth = self.cfg.getfloatkey('MODDEPTH')
        if abs(old_moddepth - start) > 1e-6:
            self.myprint(f'MODDEPTH reset from {old_moddepth*100:.4f}% to the {start*100:.4f}% '
                         f'design start value (fraction of |V1|)')
            self._set_moddepth(start)
        self._create_run_files()
        self.buStart.setEnabled(False)
        self.buStop.setEnabled(True)
        self.buPause.setEnabled(True)
        self.cbRef.setEnabled(False)
        self.cbDut.setEnabled(False)
        self.myprint(f'Measurement started -- data: {os.path.join(self.yyyymmdir, self.fn)}   '
                     f'raw: {os.path.join(self.yyyymmdir, self.rawfn)}')
        self.statusBar.showMessage('Measurement running')
        self.goagain()

    def _on_sync_clicked(self):
        """Launch the configured sync script (SYNCSCRIPTDIR/SYNCSCRIPTNAME in
        the ini) via wscript.exe, without blocking the GUI on it."""
        script_dir = self.cfg.getstrkey('SYNCSCRIPTDIR')
        script_name = self.cfg.getstrkey('SYNCSCRIPTNAME')
        path = os.path.join(script_dir, script_name)
        try:
            subprocess.Popen(['wscript.exe', path], shell=False)
            self.myprint(f'Sync: launched {path}')
        except OSError as e:
            self.myprint(f'Sync: failed to launch {path} ({e})')

    def _on_stop_clicked(self):
        if not self._armed:
            return
        self._armed = False
        self.myprint('Stop requested -- will finish reading back the current point, then stop')
        self.statusBar.showMessage('Stopping...')
        if hasattr(self, 'mydvm'):
            # just the flag -- never write to self.mydvm.dvm/sg1 from this
            # (GUI) thread. The worker thread may be mid-VISA-call on that
            # same session at this exact moment; two threads issuing VISA
            # commands on one session concurrently can corrupt the command
            # stream and is a plausible cause of instrument errors/beeps.
            # Meas.start() already reads _stop_requested at safe checkpoints
            # and always finishes reading back a trigger it already sent.
            self.mydvm._stop_requested = True
        # reset pause state without triggering _on_pause_toggled (which would
        # log "Resumed" and re-call goagain() -- harmless since goagain()
        # now no-ops while not armed, but confusing in the log)
        self.buPause.blockSignals(True)
        self.buPause.setChecked(False)
        self.buPause.blockSignals(False)
        self.buPause.setText("Pause")
        self.buPause.setEnabled(False)
        self.buStart.setEnabled(True)
        self.buStop.setEnabled(False)
        self.cbRef.setEnabled(True)
        self.cbDut.setEnabled(True)

    def _on_reset_clicked(self):
        """Clears the accumulated results-tab history (f/alpha/beta/Allan
        deviation) -- e.g. to drop the initial gain-hunting/settling
        transient from the view. Doesn't touch run*.dat/raw*.dat (those
        already skip the burn-in on their own -- see the settle gate in
        onNewData) or interrupt a measurement in progress."""
        self.allData = CustomData.DAQBuffer(1000, cols=12)
        self.myprint('Results plot history reset')
        self.replot()

    def _on_tza_saturated(self, ptp):
        """Slot for Meas.tzaSaturated (queued across threads) -- the cycle
        that triggered this has already been discarded by Meas (dataReady
        wasn't emitted for it), so just drop the gain a notch here; goagain()
        starts the next cycle once Meas.finished fires."""
        current_gain = self.cfg.getintkey('TZAGAIN')
        if current_gain > 1:
            self._apply_tza_gain(current_gain - 1)
        else:
            self.myprint('TZA already at minimum gain (V1) -- cannot reduce further')

    # ------------------------------------------------------------------
    # Exit handling
    # ------------------------------------------------------------------

    def _turn_off_signal_generator(self):
        """Best-effort: turn off both signal-generator output channels.
        Only ever called from points where no measurement thread is active
        (see call sites), so it's safe to open a fresh VISA session here on
        the GUI thread without racing the worker's own session."""
        try:
            rm = pyvisa.ResourceManager()
            sg1_pattern = "^USB.*:MY62.*"
            candidates = sorted(i for i in rm.list_resources() if re.search(sg1_pattern, i))
            if not candidates:
                self.myprint('Quit: signal generator not found -- outputs not turned off')
                rm.close()
                return
            sg1 = rm.open_resource(candidates[0])
            try:
                sg1.write('OUTP1 OFF')
                sg1.write('OUTP2 OFF')
                self.myprint('Quit: signal generator outputs 1 and 2 turned off')
            finally:
                sg1.close()
            rm.close()
        except Exception as e:
            self.myprint(f'Quit: could not turn off signal generator outputs ({e})')

    def finishUp(self):
        self.quit = True
        if not self._armed:
            # Never started (or already stopped) -- goagain() isn't going to
            # fire again on its own to notice self.quit, so finalize directly
            # (mirrors what goagain() does once an in-flight cycle unwinds).
            self._turn_off_signal_generator()
            self.loopfinished = True
            self.close()
            return
        self.statusBar.showMessage('Finishing current point, then quitting...')
        self.myprint("Quit requested — will finish reading back the current point, then quit")
        # Set the flag directly on the worker — the signal/slot route doesn't
        # work here because the worker thread's event loop never runs while
        # start() is blocking in its for loop. Just the flag, though -- never
        # write to self.mydvm.dvm/sg1 from this (GUI) thread; see the same
        # note in _on_stop_clicked(). Meas.start() always finishes reading
        # back a trigger it already sent before checking this flag again.
        if hasattr(self, 'mydvm'):
            self.mydvm._stop_requested = True

    def closeEvent(self, event):
        if not self.loopfinished:
            self.statusBar.showMessage('Wait for graceful exit')
            self.myprint("Close event called, but loop not finished")
            self.quit = True
            event.ignore()
        else:
            self.statusBar.showMessage('Quitting')
            self.myprint("Quitting gracefully")
            event.accept()

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    @staticmethod
    def _clear_grid(plots):
        for i in range(2):
            for j in range(2):
                plots[i, j].canvas.ax1.cla()

    @staticmethod
    def _draw_grid(plots):
        for i in range(2):
            for j in range(2):
                plots[i, j].canvas.draw()

    @staticmethod
    def _shade_color(color, t):
        """Interpolates from a faint tint of `color` (t=0) to the full,
        saturated color (t=1) -- early points fade toward the dark-theme
        axes background (black) rather than toward white, so "faint early,
        bold late" still reads correctly; fading to white would instead
        make early points the brightest thing on screen."""
        base = np.array(to_rgb(color))
        bg = np.array(to_rgb('black'))
        alpha = 0.15 + 0.85 * t
        return tuple((1 - alpha) * bg + alpha * base)

    @staticmethod
    def _plot_switch_points(ax, ptsA, ptsB, color, filled=False, markersize=9):
        """Circles for switch position 0 (straight), squares for switch
        position 1 (cross) -- used for every switch-differentiated scatter
        series. Open (filled=False) for raw data, solid (filled=True) for a
        fitted/predicted overlay, so fit quality is visible at a glance.
        Each series is shaded light-to-dark by sweep order (first point
        lightest, last point full color), so the order is visible and a
        fitted point can be matched to its raw point by matching shade."""
        for pts, marker in ((ptsA, 'o'), (ptsB, 's')):
            n = len(pts)
            for i, p in enumerate(pts):
                t = i / (n - 1) if n > 1 else 1.0
                shade = MainWindow._shade_color(color, t)
                face = shade if filled else 'none'
                ax.plot(np.real(p), np.imag(p), marker=marker, linestyle='None',
                        markerfacecolor=face, markeredgecolor=shade, markersize=markersize)

    def plotraw(self):
        if self.rSet.ts <= 0:
            return
        self._clear_grid(self.rawplots)

        self.t = np.arange(len(self.rSet.Data[0].data))
        Vc  = self.rSet.Data[0].Vc
        phi = -np.angle(-1j * Vc)
        while phi < 0:
            phi += 2 * np.pi
        period = self.rSet.fsamp / self.rSet.fsig
        be1 = phi / (2 * np.pi) * period
        # be1 only phase-aligns within the first period; shift by whole
        # periods so the displayed window sits near the middle of the full
        # acquisition instead of always right at the start.
        n_shift = round((len(self.rSet.Data[0].data) / 2 - be1) / period)
        be = int(be1 + n_shift * period)
        en = int(period * 2) + be

        src0 = self.rSet.Data[0].data
        src1 = self.rSet.Data[1].data
        src2 = self.rSet.Data[2].data

        psa1, f1 = spectral3.mypsa(src0, 1 / self.rSet.fsamp)
        psa2, f2 = spectral3.mypsa(src1, 1 / self.rSet.fsamp)
        psa3, f3 = spectral3.mypsa(src2, 1 / self.rSet.fsamp)

        self.rawplots[0, 0].canvas.ax1.plot(self.t[be:en], self.rSet.Data[0].data[be:en], 'r.')
        self.rawplots[0, 1].canvas.ax1.plot(self.t[be:en], self.rSet.Data[1].data[be:en], 'g.')
        self.rawplots[1, 0].canvas.ax1.plot(self.t[be:en], self.rSet.Data[2].data[be:en], 'b.')
        self.rawplots[1, 1].canvas.ax1.plot(f1, psa1 , 'r-')
        self.rawplots[1, 1].canvas.ax1.plot(f2, psa2 ,   'g-')
        self.rawplots[1, 1].canvas.ax1.plot(f3, psa3,         'b-')
        # 'w-' (not 'k-'): a black fit overlay is invisible against the
        # dark-theme axes background
        self.rawplots[0, 0].canvas.ax1.plot(self.t[be:en], self.rSet.Data[0].fv[be:en], 'w-')
        self.rawplots[0, 1].canvas.ax1.plot(self.t[be:en], self.rSet.Data[1].fv[be:en], 'w-')
        self.rawplots[1, 0].canvas.ax1.plot(self.t[be:en], self.rSet.Data[2].fv[be:en], 'w-')
        self.rawplots[1, 1].canvas.ax1.set_xscale('log')
        self.rawplots[1, 1].canvas.ax1.set_yscale('log')
        self.rawplots[1, 1].canvas.ax1.set_title('PSA')
        self.rawplots[0, 0].canvas.ax1.set_title('V1 (raw)')
        self.rawplots[0, 1].canvas.ax1.set_title('V2 (raw)')
        self.rawplots[1, 0].canvas.ax1.set_title('V3 (raw)')

        self._draw_grid(self.rawplots)

    def plotresiduals(self):
        if self.rSet.ts <= 0:
            return
        self._clear_grid(self.residualplots)

        t = np.arange(len(self.rSet.Data[0].data))
        res0 = self.rSet.Data[0].data - self.rSet.Data[0].fv
        res1 = self.rSet.Data[1].data - self.rSet.Data[1].fv
        res2 = self.rSet.Data[2].data - self.rSet.Data[2].fv

        self.residualplots[0, 0].canvas.ax1.plot(t, res0, 'r-', linewidth=0.5)
        self.residualplots[0, 1].canvas.ax1.plot(t, res1, 'g-', linewidth=0.5)
        self.residualplots[1, 0].canvas.ax1.plot(t, res2, 'b-', linewidth=0.5)
        for (i, j), title in (((0, 0), 'V1 residual'), ((0, 1), 'V2 residual'), ((1, 0), 'V3 residual')):
            self.residualplots[i, j].canvas.ax1.set_xlabel('sample')
            self.residualplots[i, j].canvas.ax1.set_ylabel('residual')
            self.residualplots[i, j].canvas.ax1.set_title(title)

        psa1, f1 = spectral3.mypsa(res0, 1 / self.rSet.fsamp)
        psa2, f2 = spectral3.mypsa(res1, 1 / self.rSet.fsamp)
        psa3, f3 = spectral3.mypsa(res2, 1 / self.rSet.fsamp)
        self.residualplots[1, 1].canvas.ax1.plot(f1, psa1, 'r-')
        self.residualplots[1, 1].canvas.ax1.plot(f2, psa2, 'g-')
        self.residualplots[1, 1].canvas.ax1.plot(f3, psa3, 'b-')
        self.residualplots[1, 1].canvas.ax1.set_xscale('log')
        self.residualplots[1, 1].canvas.ax1.set_yscale('log')
        self.residualplots[1, 1].canvas.ax1.set_title('residual PSA')

        self._draw_grid(self.residualplots)

    @staticmethod
    def _add_marker_legend(ax, color, show_fit=False):
        """Small legend explaining what the markers on a switch-differentiated
        scatter panel mean: circle vs square is switch state (straight/cross),
        open vs filled is raw data vs a fitted overlay (only where both are
        plotted, e.g. eta1). Shown in a neutral gray outline so it doesn't
        itself look like a data point."""
        # '0.6' (not the old '0.4'): a dark gray that was a muted, neutral
        # mid-tone against a white background is too dim against the
        # dark-theme black background -- flipped to the lighter gray that
        # keeps the same "neutral, not a data point" contrast either way.
        handles = [
            Line2D([], [], marker='o', linestyle='None', markerfacecolor='none',
                   markeredgecolor='0.6', markersize=7, label='straight'),
            Line2D([], [], marker='s', linestyle='None', markerfacecolor='none',
                   markeredgecolor='0.6', markersize=7, label='cross'),
        ]
        if show_fit:
            handles.append(Line2D([], [], marker='o', linestyle='None', markerfacecolor='0.6',
                                   markeredgecolor='0.6', markersize=7, label='fit'))
        ax.legend(handles=handles, fontsize=7, loc='best', framealpha=0.7)

    def plotscatter(self):
        self._clear_grid(self.scatterplots)

        self.scatterplots[0, 0].canvas.ax1.set_xlabel('Re(V1)')
        self.scatterplots[0, 0].canvas.ax1.set_ylabel('Im(V1)')
        self.scatterplots[0, 0].canvas.ax1.set_title('V1 ellipse')
        self.scatterplots[0, 1].canvas.ax1.set_xlabel('Re(V3)')
        self.scatterplots[0, 1].canvas.ax1.set_ylabel('Im(V3)')
        self.scatterplots[0, 1].canvas.ax1.set_title('V3')
        self.scatterplots[1, 0].canvas.ax1.set_xlabel('Re(eta1)')
        self.scatterplots[1, 0].canvas.ax1.set_ylabel('Im(eta1)')
        self.scatterplots[1, 0].canvas.ax1.set_title("eta1 = V1'/V2'")
        self.scatterplots[1, 1].canvas.ax1.set_xlabel('Re(eta3)')
        self.scatterplots[1, 1].canvas.ax1.set_ylabel('Im(eta3)')
        self.scatterplots[1, 1].canvas.ax1.set_title("eta3 = V3'/V2'")

        # Raw points always come from the live per-point accumulator. It holds
        # exactly the most recently collected cycle's points whether that
        # cycle is still filling up or already finished, so the plot looks
        # the same regardless of how far along the measurement is.
        v1A,   v1B   = np.array(self._partial_v1A),   np.array(self._partial_v1B)
        v3A,   v3B   = np.array(self._partial_v3A),   np.array(self._partial_v3B)
        eta1A, eta1B = np.array(self._partial_eta1A), np.array(self._partial_eta1B)
        eta3A, eta3B = np.array(self._partial_eta3A), np.array(self._partial_eta3B)
        self._plot_switch_points(self.scatterplots[0, 0].canvas.ax1, v1A, v1B, 'm')
        self._add_marker_legend(self.scatterplots[0, 0].canvas.ax1, 'm')
        self._plot_switch_points(self.scatterplots[0, 1].canvas.ax1, v3A, v3B, 'c')
        self._add_marker_legend(self.scatterplots[0, 1].canvas.ax1, 'c')
        self._plot_switch_points(self.scatterplots[1, 0].canvas.ax1, eta1A, eta1B, 'r')
        self._plot_switch_points(self.scatterplots[1, 1].canvas.ax1, eta3A, eta3B, 'b')
        self._add_marker_legend(self.scatterplots[1, 1].canvas.ax1, 'b')

        # Fitted eta1 (solid symbols), so the regression's goodness of fit is
        # visible against the open (raw) eta1 symbols above. Two complex
        # points are the minimum needed to determine the fit, so this updates
        # live from partial data per switch state as soon as each has that
        # many -- it doesn't wait for the cycle (or even that switch state's
        # own sweep) to finish.
        mgain1A, mratio1A = R2FLightAux.fit_eta_regression(eta1A, eta3A)
        eta1A_fit = mgain1A*eta3A - mratio1A if mgain1A is not None else np.array([])
        mgain1B, mratio1B = R2FLightAux.fit_eta_regression(eta1B, eta3B)
        eta1B_fit = mgain1B*eta3B - mratio1B if mgain1B is not None else np.array([])
        self._plot_switch_points(self.scatterplots[1, 0].canvas.ax1, eta1A_fit, eta1B_fit, 'r', filled=True)
        self._add_marker_legend(self.scatterplots[1, 0].canvas.ax1, 'r', show_fit=True)

        # V1 ellipses (both switch states, top-left only, no ellipses
        # anywhere else) need a full switch-state sweep, so those still come
        # from the completed calc() result -- only shown while self.rData's
        # fit actually matches the points currently on screen, cleared as
        # soon as a new cycle starts collecting.
        if self.rData.Res['ts'] > 0 and self._fit_is_current:
            if self.rData.V1ElliA is not None:
                self.rData.V1ElliA.plot_elli(self.scatterplots[0, 0].canvas.ax1, ellipse_color='m')
            if self.rData.V1ElliB is not None:
                self.rData.V1ElliB.plot_elli(self.scatterplots[0, 0].canvas.ax1, ellipse_color='purple')

        if self.rData.Res['ts'] > 0:
            try:
                with self._open_with_retry(os.path.join(self.yyyymmdir, 'eta1.dat'), "w") as file:
                    np.savetxt(file, np.vstack((np.real(self.rData.eta1), np.imag(self.rData.eta1))).T)
                with self._open_with_retry(os.path.join(self.yyyymmdir, 'eta3.dat'), "w") as file:
                    np.savetxt(file, np.vstack((np.real(self.rData.eta3), np.imag(self.rData.eta3))).T)
                with self._open_with_retry(os.path.join(self.yyyymmdir, 'V1.dat'), "w") as file:
                    np.savetxt(file, np.vstack((np.real(self.rData.ave4[:, 0]), np.imag(self.rData.ave4[:, 0]))).T)
            except PermissionError as e:
                self.myprint(f'WARNING: could not write eta1.dat/eta3.dat/V1.dat ({e}) -- skipping this update')

        self._draw_grid(self.scatterplots)

    def plotresults(self):
        if self.rData.Res['ts'] <= 0:
            return
        data = self.allData.get_ordered_data()

        t     = data[:, 0] - self.t0
        f     = data[:, 1]
        alpha = data[:, 10]
        beta  = data[:, 11]

        self._clear_grid(self.resultplots)

        # 'wo' (not 'ko'): a black marker is invisible against the
        # dark-theme axes background
        self.resultplots[0, 0].canvas.ax1.plot(t, f,      'wo')
        self.resultplots[0, 0].canvas.ax1.set_ylabel('f / Hz')
        self.resultplots[0, 0].canvas.ax1.set_title('fitted frequency')
        self.resultplots[1, 0].canvas.ax1.plot(t, alpha, 'b.', alpha=0.5)
        self.resultplots[1, 0].canvas.ax1.set_ylabel('alpha / ppm')
        self.resultplots[1, 0].canvas.ax1.set_title('alpha')
        # matplotlib's plain 'g' is a dark green, hard to see against the
        # dark-theme black background -- 'lime' is a bright green instead
        self.resultplots[1, 1].canvas.ax1.plot(t, beta, '.', color='lime', alpha=0.5)
        self.resultplots[1, 1].canvas.ax1.set_ylabel('beta / ppm')
        self.resultplots[1, 1].canvas.ax1.set_title('beta')
        if len(alpha) >= 7:
            # Savitzky-Golay: window = odd number, ~20% of data, min 7
            wlen = max(7, len(alpha) // 5)
            if wlen % 2 == 0:
                wlen += 1
            wlen = min(wlen, len(alpha) if len(alpha) % 2 == 1 else len(alpha) - 1)
            from scipy.signal import savgol_filter
            smooth = savgol_filter(alpha, window_length=wlen, polyorder=2)
            self.resultplots[1, 0].canvas.ax1.plot(t, smooth, 'r-', linewidth=1.5)

        if len(alpha) > 3:
            # alpha/beta are already fractional (ppm) deviations, so their
            # Allan deviations are already in ppm -- no rescaling by a mean
            # needed (unlike the old R-based version, where R was absolute)
            s_a, ad_a, err_a = mystat.AllanDeviation(alpha)
            s_b, ad_b, err_b = mystat.AllanDeviation(beta)
            self.resultplots[0, 1].canvas.ax1.errorbar(s_a, ad_a, err_a, fmt='bo', label='alpha')
            self.resultplots[0, 1].canvas.ax1.errorbar(s_b, ad_b, err_b, fmt='o', color='lime', label='beta')
            self.resultplots[0, 1].canvas.ax1.set_xscale('log')
            self.resultplots[0, 1].canvas.ax1.set_yscale('log')
            self.resultplots[0, 1].canvas.ax1.set_xlabel('time / s')
            self.resultplots[0, 1].canvas.ax1.set_ylabel('rel. Allan dev. / ppm')
            self.resultplots[0, 1].canvas.ax1.set_title('Allan deviation')
            self.resultplots[0, 1].canvas.ax1.legend()

        self._draw_grid(self.resultplots)

    @staticmethod
    def _draw_null_line(ax, coeffs, xlim, color, label):
        """Draws the line p*x + q*y + r = 0 (one of the two "=0" contours
        from _fit_v1_history_2d) across xlim, in the (Re(V1), Im(V1))
        plane. Falls back to a vertical line if q is too small to divide by
        (the line is nearly vertical)."""
        p, q, r = coeffs
        xx = np.asarray(xlim, dtype=float)
        if abs(q) > 1e-12 * max(abs(p), 1e-30):
            ax.plot(xx, -(p * xx + r) / q, '-', color=color, label=label)
        elif abs(p) > 0:
            ax.axvline(-r / p, color=color, label=label)

    def _plot_v1_fit_row(self, row, fit_result, row_label):
        """Fills one row of the v1fit grid from a (V1s, E3s, (A,B,E),
        (C,D,F), V1_target) tuple as returned by _fit_v1_history_2d, or a
        placeholder if there isn't one yet. Both columns are a filled
        contour of |eta3_mean| (from the fitted model) over the (Re(V1),
        Im(V1)) plane -- a single color map reads at a glance as "which way
        is downhill", unlike two separately-plotted lines -- with the
        observed V1 history and the solved null (the map's minimum)
        overlaid. Column 0 is zoomed to the actual data, column 1 is zoomed
        out far enough to also show the solved null, however far outside
        the data that turns out to be. A long, narrow valley (rather than a
        round bowl) around the minimum *is* the fit's conditioning: it
        means the minimum is well-determined across the valley's short axis
        but poorly determined along its length, which is exactly what made
        the old per-component (Re-only/Im-only) view look like runaway
        extrapolation."""
        ax_zoom, ax_full = self.v1fitplots[row, 0].canvas.ax1, self.v1fitplots[row, 1].canvas.ax1
        for ax, title in ((ax_zoom, f'{row_label}: zoomed to data'),
                          (ax_full, f'{row_label}: full (incl. solved null)')):
            ax.set_xlabel('Re(V1) / V')
            ax.set_ylabel('Im(V1) / V')
            ax.set_title(title)

        if fit_result is None:
            for ax in (ax_zoom, ax_full):
                ax.text(0.5, 0.5, 'collecting history...', ha='center', va='center',
                        transform=ax.transAxes)
            return

        V1s, E3s, re_coeffs, im_coeffs, V1_target = fit_result
        V1s = np.asarray(V1s)
        xs, ys = V1s.real, V1s.imag
        xt, yt = V1_target.real, V1_target.imag
        A, B, E = re_coeffs
        C, D, F = im_coeffs

        pad_x = max(xs.max() - xs.min(), 1e-9) * 0.5
        pad_y = max(ys.max() - ys.min(), 1e-9) * 0.5
        zoom_xlim = (xs.min() - pad_x, xs.max() + pad_x)
        zoom_ylim = (ys.min() - pad_y, ys.max() + pad_y)
        full_xlim = (min(zoom_xlim[0], xt) - pad_x, max(zoom_xlim[1], xt) + pad_x)
        full_ylim = (min(zoom_ylim[0], yt) - pad_y, max(zoom_ylim[1], yt) + pad_y)

        for col, (ax, xlim, ylim) in enumerate(((ax_zoom, zoom_xlim, zoom_ylim),
                                                 (ax_full, full_xlim, full_ylim))):
            xx = np.linspace(xlim[0], xlim[1], 100)
            yy = np.linspace(ylim[0], ylim[1], 100)
            XX, YY = np.meshgrid(xx, yy)
            mag = np.hypot(A * XX + B * YY + E, C * XX + D * YY + F)
            ax.contourf(XX, YY, mag, levels=20, cmap='viridis')
            self._draw_null_line(ax, re_coeffs, xlim, 'white', 'Re(eta3)=0')
            self._draw_null_line(ax, im_coeffs, xlim, '0.3', 'Im(eta3)=0')
            # color encodes collection order (dark red = oldest, white = most
            # recent) so a trend/drift in the history is visible at a glance
            ax.scatter(xs, ys, c=np.arange(len(xs)), cmap=_V1_HISTORY_CMAP,
                       edgecolors='black', linewidths=0.4, label='observed V1')
            ax.plot([xt], [yt], '*', color='tab:orange', markersize=12, label='solved null')
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.legend(fontsize=6)

    def plotv1fit(self):
        """'v1fit' tab: the general 2x2 linear fit onNewData's "adjust V1"
        solves to find where eta3_mean=0, fit separately for each switch
        state (top row: straight, bottom row: cross) since they aren't
        guaranteed to agree on where the null actually is. See
        _plot_v1_fit_row/_fit_v1_history_2d for what each panel shows."""
        self._clear_grid(self.v1fitplots)
        self._plot_v1_fit_row(0, self._v1_fit_result_straight, 'straight')
        self._plot_v1_fit_row(1, self._v1_fit_result_cross, 'cross')
        self._draw_grid(self.v1fitplots)

    def showOutput(self):
        # Only stick to the bottom if the user was already there (reading
        # live updates); if they've scrolled up to read older lines, keep
        # their place instead of yanking them back down on every new line.
        scrollbar = self.output.verticalScrollBar()
        at_bottom = scrollbar.value() >= scrollbar.maximum() - 2
        old_value = scrollbar.value()
        self.output.setText('\n'.join(self.mytext))
        scrollbar.setValue(scrollbar.maximum() if at_bottom else old_value)

    def replot(self):
        """Redraws whichever data tab is currently active. Called on every
        incoming data point — must NOT touch the config tab, or it would
        overwrite in-progress edits there."""
        tat = self.tabWidget.master.tabText(self.tabWidget.master.currentIndex())
        if tat == 'raw':
            self.plotraw()
        elif tat == 'scatter':
            self.plotscatter()
        elif tat == 'residuals':
            self.plotresiduals()
        elif tat == 'results':
            self.plotresults()
        elif tat == 'v1fit':
            self.plotv1fit()
        elif tat == 'msg':
            self.showOutput()

    def _on_tab_changed(self, index):
        """Called only when the user switches tabs (not on every data point)."""
        tat = self.tabWidget.master.tabText(index)
        if tat == 'config':
            self._refresh_config_fields()
        else:
            self.replot()

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def myprint(self, newtext):
        n  = datetime.datetime.now()
        t  = time.time() - self.t0
        t1 = n.strftime('%H:%M:%S') + f' >{t:8.1f} < : ' + newtext
        t2 = n.strftime('%m/%d') + ' ' + t1 + '\n'
        fn = 'R2FLight_' + n.strftime('%m%d%Y') + '.LOG'
        if self.monthdir:
            # queue this line, then try to flush everything pending (this
            # line plus any earlier ones a lock held back) -- myprint() is
            # called constantly, from both threads, so a blocking retry
            # loop here (as used for the once-per-cycle run*.dat/raw*.dat
            # writes) would be disruptive; buffering and catching up on the
            # next call is non-blocking and eventually consistent, and
            # never loses a line even if e.g. a background robocopy job
            # holds the file locked for a while
            self._pending_log_lines.append(t2)
            try:
                with open(os.path.join(self.monthdir, fn), "a") as file:
                    file.writelines(self._pending_log_lines)
                self._pending_log_lines.clear()
            except PermissionError:
                pass
        self.mytext.append(t1)
        while len(self.mytext) > self.mytextmaxlen:
            self.mytext.pop(0)


class MyTabWidget(QWidget):
    def __init__(self, parent):
        super(QWidget, self).__init__(parent)
        self.master = QTabWidget()
        self.master.resize(300, 200)

        tablabels = ['raw', 'scatter', 'residuals', 'results', 'v1fit', 'msg', 'config']
        self.mytabs = [QWidget() for _ in tablabels]
        for tab, label in zip(self.mytabs, tablabels):
            self.master.addTab(tab, label)
        tabs_by_label = dict(zip(tablabels, self.mytabs))

        # tabs that are just a 2x2 grid of plots
        plot_groups = {
            'raw': parent.rawplots,
            'scatter': parent.scatterplots,
            'residuals': parent.residualplots,
            'results': parent.resultplots,
            'v1fit': parent.v1fitplots,
        }
        for label, plots in plot_groups.items():
            glayout = QGridLayout()
            tabs_by_label[label].setLayout(glayout)
            for i in range(2):
                for j in range(2):
                    glayout.addWidget(plots[i, j], i, j)

        msg_layout = QGridLayout()
        tabs_by_label['msg'].setLayout(msg_layout)
        msg_layout.addWidget(parent.output, 0, 0)

        config_layout = QGridLayout()
        tabs_by_label['config'].setLayout(config_layout)
        config_layout.addWidget(parent.cfgWidget, 0, 0)

        layout = QVBoxLayout(self)
        layout.addWidget(self.master)
        self.setLayout(layout)

        self.master.currentChanged.connect(parent._on_tab_changed)


def excepthook(exc_type, exc_value, exc_tb):
    tb  = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    now = datetime.datetime.now()
    print("error caught at", now)
    print("error message:\n", tb)
    try:
        banner = '!' * 70
        window.myprint(banner)
        window.myprint('UNHANDLED EXCEPTION -- quitting')
        for l in tb.rstrip().splitlines():
            window.myprint('  ' + l)
        window.myprint(banner)
        target_dir = window.yyyymmdir
    except Exception:
        target_dir = '.'
    fn = 'R2FNw_errlog_' + now.strftime('%Y%m%d_%H%M%S') + '.dat'
    with open(os.path.join(target_dir, fn), 'w') as fi:
        fi.write(f"error caught at {now}:\n")
        fi.write("error message:\n" + tb)
    app.quit()


if __name__ == '__main__':
    mutex = QMutex()
    myappid = 'r2fnw.measurement.app.1'
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
    app = QApplication(sys.argv)
    _apply_dark_theme(app)
    sys.excepthook = excepthook
    window = MainWindow(mutex)
    window.showMaximized()
    app.exec()
    sys.exit()
