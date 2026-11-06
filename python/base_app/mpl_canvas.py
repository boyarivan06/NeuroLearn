from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None, width=4, height=3, dpi=72, fig: Figure | None = None):
        self.fig = fig if fig is not None else Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        if parent:
            self.setParent(parent)