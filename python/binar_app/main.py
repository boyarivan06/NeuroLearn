import sys

from PyQt5 import QtWidgets

from binar_app.interface import App


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = App()
    window.show()
    app.exec_()


if __name__ == '__main__':
    main()