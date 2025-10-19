import sys
from PyQt5 import QtWidgets
from app import SpeechRecognitionApp


def main():
    qt_app = QtWidgets.QApplication(sys.argv)
    win = SpeechRecognitionApp()
    win.show()
    sys.exit(qt_app.exec_())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCaught Ctrl + C. Exiting")