from PyQt5 import uic
from PyQt5.QtWidgets import QMainWindow, QVBoxLayout, QWidget, QApplication, QFileDialog
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PIL import Image
from neuro_lib.net import Net


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None, width=4, height=3, dpi=72, fig: Figure | None = None):
        self.fig = fig if fig is not None else Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        if parent:
            self.setParent(parent)


def img_to_data(img):
    pix = img.load()
    res = []
    for x in range(img.size[0]):
        for y in range(img.size[1]):
            res.append((pix[x, y][0] + pix[x, y][1] + pix[x, y][2]) / 3 / 255)
    return res


class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.net = None
        self.canvas = None
        self.setWindowTitle("Распознавание изображений")
        uic.loadUi("../QTwindows/untitled.ui", self)

        self.graph_widget = self.findChild(QWidget, "graph_widget")
        if not self.graph_widget:
            self.graph_widget = QWidget()
            self.setCentralWidget(self.graph_widget)

        layout = QVBoxLayout(self.graph_widget)
        layout.setContentsMargins(0, 0, 0, 0)

        # self.hidden_layers_spin.valueChanged.connect(self.on_params_changed)
        # self.neuron_layers_spin.valueChanged.connect(self.on_params_changed)
        # self.learning_rate_spin.valueChanged.connect(self.on_params_changed)
        self.learn_button.clicked.connect(self.start_learn)
        self.stop_learn = False
        self.stop_learn_button.clicked.connect((lambda _: setattr(self, 'stop_learn', True)))
        self.open_img_button.clicked.connect(self.open_img)

        # DATA INITIALIZATION
        self.good_images = [
            Image.open("../img/1.png"),
            Image.open("../img/2.png"),
            Image.open("../img/3.png"),
            Image.open("../img/4.png"),
            Image.open("../img/another/1_.png"),
            Image.open("../img/another/2_.png"),
            Image.open("../img/another/3_.png"),
            Image.open("../img/another/4_.png"),
        ]

        self.bad_images = [
            
        ]

        self.targets = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
        self.data = [img_to_data(img) for img in self.images]

        self.recreate_net(update_graph=True)

    def on_params_changed(self):

        self.recreate_net(update_graph=False)

    def recreate_net(self, update_graph: bool = False):
        if not self.data:
            return
        self.net = Net(
            len(self.data[0]),
            self.hidden_layers_spin.value(),
            self.neuron_layers_spin.value(),
            4,
            self.learning_rate_spin.value(),
        )
        if update_graph:
            self.update_graph()

    def update_graph(self):
        if not self.net:
            return


        if self.canvas:
            self.graph_widget.layout().removeWidget(self.canvas)
            self.canvas.setParent(None)
            self.canvas.deleteLater()
            self.canvas = None


        fig = self.net.make_graph(filter_edges=False)
        self.canvas = MplCanvas(self.graph_widget, width=4, height=3, dpi=72, fig=fig)
        self.graph_widget.layout().addWidget(self.canvas)
        self.canvas.draw()

    def start_learn(self):
        if not self.data:
            self.warn("Нет данных для обучения")
            return


        self.recreate_net(update_graph=False)

        iterations = self.iterations_spin.value()
        if iterations <= 0:
            self.warn("Число эпох должно быть больше нуля")
            return


        graph_step = max(1, iterations // 10)

        for i in range(iterations + 1):
            if self.stop_learn:
                self.stop_learn = False
                break


            self.epoch_label.setText(str(i))
            QApplication.processEvents()


            if i % graph_step == 0:
                self.update_graph()


            idx = i % len(self.data)
            self.net.learn(self.data[idx], self.targets[idx])

        self.epoch_label.setText("-")

    def warn(self, text):
        self.warning_label.setText(text)

    def open_img(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите файл",
            "",
            "*.png"
        )
        if not file_name:
            return
        img = Image.open(file_name)
        data = img_to_data(img)
        result = self.net.run(data)
        self.res_label.setText(f"Результат: {[round(e, 2) for e in result]}")