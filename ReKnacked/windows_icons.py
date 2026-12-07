
import sys
import ctypes
from ctypes import wintypes

APP_ID = 'Knacked.CharacterExtractor'


def configure_app_id():
    if sys.platform != 'win32':
        return
    fn = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
    fn.argtypes = [wintypes.LPCWSTR]
    fn.restype = ctypes.c_long
    fn(APP_ID)


class WindowsIcons:
    def __init__(self, window, assets):
        self.window, self.assets = window, assets
        
        self.handles = {}
        if sys.platform != 'win32':
            return
        self.user = ctypes.WinDLL('user32', use_last_error=True)
        self.user.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_int, ctypes.c_int, wintypes.UINT]
        self.user.LoadImageW.restype = wintypes.HANDLE
        self.user.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self.user.SendMessageW.restype = ctypes.c_ssize_t
        self.user.GetSystemMetrics.argtypes = [ctypes.c_int]
        self.user.GetSystemMetrics.restype = ctypes.c_int
        if hasattr(self.user, 'GetDpiForWindow'):
            self.user.GetDpiForWindow.argtypes = [wintypes.HWND]
            self.user.GetDpiForWindow.restype = wintypes.UINT
        if hasattr(self.user, 'GetSystemMetricsForDpi'):
            self.user.GetSystemMetricsForDpi.argtypes = [ctypes.c_int, wintypes.UINT]
            self.user.GetSystemMetricsForDpi.restype = ctypes.c_int

    def needs_refresh(self, message):
        if sys.platform != 'win32':
            return False
        try:
            msg = wintypes.MSG.from_address(int(message))
            return msg.message in (0x02E0, 0x031A, 0x001A)  
        except (TypeError, ValueError):
            return False

    def apply(self):
        if sys.platform != 'win32' or not self.window.isVisible():
            return
        hwnd = int(self.window.winId())
        dpi = self.user.GetDpiForWindow(hwnd) if hasattr(self.user, 'GetDpiForWindow') else 96
        dpi = dpi or 96
        def metric(i):
            return self.user.GetSystemMetricsForDpi(i, dpi) if hasattr(self.user, 'GetSystemMetricsForDpi') else self.user.GetSystemMetrics(i)
        for kind, file, mx, my in ((1, 'knacked.ico', 11, 12), (0, 'window_relic.ico', 49, 50)):
            width, height = metric(mx), metric(my)
            key = file, width, height
            if key not in self.handles:
                
                h = self.user.LoadImageW(None, str(self.assets / file), 1, width, height, 0x10)
                if h:
                    self.handles[key] = h
            if key in self.handles:
                
                self.user.SendMessageW(hwnd, 0x0080, kind, self.handles[key])
