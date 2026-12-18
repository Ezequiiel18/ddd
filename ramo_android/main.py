# -*- coding: utf-8 -*-
"""Ramo de puntos - app Android (Kivy). Toca la pantalla para reiniciar la animación."""
import threading
import time

import numpy as np
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import Color, Rectangle
from kivy.graphics.texture import Texture
from kivy.uix.label import Label
from kivy.uix.widget import Widget

import ramo_puntos as rp

# --- Ajustes para móvil (súbelos si tu teléfono va sobrado) ---
GRID_W = 120        # celdas de ancho  (más = más detalle, más lento)
CELL_PX = 3         # píxeles por celda en la textura interna
QUALITY = 0.35      # multiplicador de puntos (1.0 = calidad PC)


class Canvas(Widget):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.texture = None
        self.rect = None
        self.latest = None          # último fotograma listo (bytes)
        self.t0 = time.perf_counter()
        self.running = True
        self.label = Label(text="Generando flores...", font_size="18sp")
        self.add_widget(self.label)
        self.bind(size=self._layout, pos=self._layout)
        threading.Thread(target=self._worker, daemon=True).start()
        Clock.schedule_interval(self._update, 1 / 30.0)

    def _layout(self, *_):
        self.label.center = self.center
        if self.rect is not None:
            self.rect.pos, self.rect.size = self.pos, self.size

    def _worker(self):
        w, h = Window.width, Window.height
        rp.CELLS_W = GRID_W
        rp.CELLS_H = max(8, int(round(GRID_W * h / float(w))))
        rp.CELL = CELL_PX
        rp.FOCAL = 440.0 * GRID_W / 180.0
        scene = rp.Scene(quality=QUALITY)
        self.size_px = (rp.CELLS_W * rp.CELL, rp.CELLS_H * rp.CELL)
        self.t0 = time.perf_counter()
        while self.running:
            t = (time.perf_counter() - self.t0) % rp.DURATION
            img = scene.frame(t)
            self.latest = np.ascontiguousarray(img[::-1]).tobytes()   # Kivy: origen abajo-izquierda
            time.sleep(0.001)

    def _update(self, _dt):
        if self.latest is None:
            return
        if self.texture is None:
            self.texture = Texture.create(size=self.size_px, colorfmt="rgb")
            self.texture.mag_filter = "nearest"
            self.remove_widget(self.label)
            with self.canvas:
                Color(1, 1, 1, 1)
                self.rect = Rectangle(texture=self.texture, pos=self.pos, size=self.size)
        self.texture.blit_buffer(self.latest, colorfmt="rgb", bufferfmt="ubyte")
        self.canvas.ask_update()

    def on_touch_down(self, touch):
        self.t0 = time.perf_counter()
        return True


class RamoApp(App):
    title = "Ramo de Puntos"

    def build(self):
        Window.clearcolor = (0.016, 0.016, 0.027, 1)
        self.view = Canvas()
        return self.view

    def on_stop(self):
        self.view.running = False


if __name__ == "__main__":
    RamoApp().run()
