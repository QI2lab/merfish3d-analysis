"""Public launcher for the datastore viewer."""

import os
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from qtpy.QtWidgets import QApplication


def _qt_application() -> "QApplication":
    """Use the same Qt application and VisPy canvas for all NDV windows."""
    from qtpy.QtWidgets import QApplication

    os.environ["NDV_GUI_FRONTEND"] = "qt"
    os.environ["NDV_CANVAS_BACKEND"] = "vispy"
    return cast("QApplication", QApplication.instance() or QApplication([]))


class DatastoreViewer:
    """View-only ndv/PyQt GUI for ist3d datastores."""

    def __init__(self, initial_path: Path | None = None) -> None:
        """
        Initialize a viewer launcher.

        Parameters
        ----------
        initial_path : Path | None
            Optional experiment root or datastore path opened at launch.
        """
        self.initial_path = initial_path

    def run(self) -> None:
        """Launch the viewer event loop."""
        run_viewer(self.initial_path)


def run_viewer(initial_path: Path | None = None) -> None:
    """
    Launch the view-only ndv/PyQt datastore viewer.

    Parameters
    ----------
    initial_path : Path | None
        Optional experiment root or datastore path opened at launch.
    """
    from ist3d.viewer.controller import DatastoreViewerWindow

    qt_app = _qt_application()
    qt_app.setQuitOnLastWindowClosed(True)
    window = DatastoreViewerWindow(initial_path)
    window.show()
    qt_app.exec()
