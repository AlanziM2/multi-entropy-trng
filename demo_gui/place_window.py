"""Move and resize an X11 (XWayland) window by its title, using only the system libX11.

    python3 place_window.py "TRNG demo - live log" X Y WIDTH HEIGHT

Used by launch_demo.sh to put the live-log terminal on the left of the screen. Waits up to
5 seconds for the window to appear, and does nothing (exit code 1) if it never does.
"""
import ctypes
import ctypes.util
import sys
import time

title, x, y, w, h = sys.argv[1], *map(int, sys.argv[2:6])

lib = ctypes.util.find_library("X11")
if not lib:
    sys.exit(1)
X = ctypes.cdll.LoadLibrary(lib)
X.XOpenDisplay.restype = ctypes.c_void_p
X.XOpenDisplay.argtypes = [ctypes.c_char_p]
X.XDefaultRootWindow.restype = ctypes.c_ulong
X.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
X.XQueryTree.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong),
                         ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)), ctypes.POINTER(ctypes.c_uint)]
X.XFetchName.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_char_p)]
X.XMoveResizeWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint]
X.XFlush.argtypes = [ctypes.c_void_p]
X.XFree.argtypes = [ctypes.c_void_p]

dpy = X.XOpenDisplay(None)
if not dpy:
    sys.exit(1)


def find(win):
    name = ctypes.c_char_p()
    if X.XFetchName(dpy, win, ctypes.byref(name)) and name.value:
        found = name.value.decode("utf-8", "replace") == title
        X.XFree(name)
        if found:
            return win
    root, parent = ctypes.c_ulong(), ctypes.c_ulong()
    kids, n = ctypes.POINTER(ctypes.c_ulong)(), ctypes.c_uint()
    if not X.XQueryTree(dpy, win, ctypes.byref(root), ctypes.byref(parent), ctypes.byref(kids), ctypes.byref(n)):
        return None
    try:
        for i in range(n.value):
            hit = find(kids[i])
            if hit:
                return hit
    finally:
        if kids:
            X.XFree(kids)
    return None


for _ in range(50):
    win = find(X.XDefaultRootWindow(dpy))
    if win:
        X.XMoveResizeWindow(dpy, win, x, y, w, h)
        X.XFlush(dpy)
        sys.exit(0)
    time.sleep(0.1)
sys.exit(1)
