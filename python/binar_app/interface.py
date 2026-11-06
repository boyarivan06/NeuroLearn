from PyQt5 import uic
from PyQt5.QtWidgets import QMainWindow, QVBoxLayout, QWidget, QApplication, QFileDialog
from base_app.mpl_canvas import MplCanvas
from PIL import Image
from neuro_lib.net import Net

class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.operation = lambda a, b: int(a or b)
        self.net = None
        self.canvas = None
        self.setWindowTitle("Распознавание изображений")
        uic.loadUi("../QTwindows/binar_app.ui", self)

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
        self.open_img_button.clicked.connect(self.test_net)

        # DATA INITIALIZATION
        self.data = [
            [0,0],
            [0,1],
            [1,0],
            [1,1]
        ]

        self.targets = [[self.operation(pair[0], pair[1])] for pair in self.data]
        self.recreate_net(update_graph=True)

    def on_params_changed(self):

        self.recreate_net(update_graph=False)

    def recreate_net(self, update_graph: bool = False):
        if not self.data:
            return
        self.net = Net(
            2,
            self.hidden_layers_spin.value(),
            self.neuron_layers_spin.value(),
            1,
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


        graph_step = max(1, iterations // 20)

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

    def test_net(self):
        a,b = self.a_box.value(), self.b_box.value()
        res = self.net.run([a, b])
        self.res_label.setText(f"Результат: {round(res[0], 2)}")
