
from PyQt5.QtWidgets import QWidget,QSizePolicy,QVBoxLayout,\
                        QHBoxLayout

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg,\
    NavigationToolbar2QT
from matplotlib import ticker

from matplotlib.figure import Figure

import matplotlib.pyplot as plt

# Dark theme for every embedded plot (not the surrounding Qt chrome, which
# stays native) -- easier on the eyes for long monitoring sessions in a dim
# lab. Applied once, before any Figure/Axes is created, so it's inherited by
# every MplCanvas automatically instead of needing to be set per-plot.
plt.style.use('dark_background')

plt.rcParams['axes.labelsize'] = 9    # Font size for x and y labels
plt.rcParams['axes.titlesize'] = 10   # Font size for subplot titles
plt.rcParams['xtick.labelsize'] = 7   # Font size for x-axis tick labels
plt.rcParams['ytick.labelsize'] = 7   # Font size for y-axis tick labels
plt.rcParams['legend.fontsize'] = 7
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linewidth'] = 0.5


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self,rightax=False,inset=False):
        self.fig = Figure(figsize=(4, 4))
        self.ax1 = self.fig.add_subplot(111)
        self.ax1.set_box_aspect(1)
        if rightax:
            self.bx1 = self.ax1.twinx()
        elif inset:
            self.bx1 = self.fig.add_axes((0.35, 0.6, 0.15, 0.15))
        FigureCanvasQTAgg.__init__(self, self.fig)
        FigureCanvasQTAgg.setSizePolicy(self,
                                    QSizePolicy.Expanding,
                                    QSizePolicy.Expanding)
        FigureCanvasQTAgg.updateGeometry(self)
        self.yfmt = "%.5f"
        self.xfmt = "%.0f"

    def setfmt(self,xfmt,yfmt):
        self.xfmt = xfmt
        self.yfmt = yfmt
   
    def draw(self):
        self.ax1.xaxis.set_major_formatter(ticker.FormatStrFormatter(self.xfmt))
        self.ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter(self.yfmt))
        # re-applied every draw(), not just at construction, since the
        # R2FLight.pyw plot*() methods call ax1.cla() before redrawing each
        # cycle -- cla() wipes any grid/style set earlier
        self.ax1.grid(True)
        self.fig.tight_layout()
        super(FigureCanvasQTAgg, self).draw()


class MplWidget(QWidget):
    def __init__(self, parent = None,rightax=False,navigator=False,inset=False):
        QWidget.__init__(self, parent)
        self.canvas = MplCanvas(rightax,inset)
        self.vbl = QVBoxLayout()
        self.hbl = QHBoxLayout()
        if navigator:
            self.ntb = NavigationToolbar2QT(self.canvas,parent)
            self.hbl.addWidget(self.ntb)
        self.vbl.addWidget(self.canvas)
        self.vbl.addLayout(self.hbl)
        self.setLayout(self.vbl)
    
    def setfmt(self,xfmt,yfmt):
        self.canvas.setfmt(xfmt,yfmt)
