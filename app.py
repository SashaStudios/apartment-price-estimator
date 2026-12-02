"""Локальная форма оценки квартиры по параметрам объекта и его расположению."""
import gzip
import math
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from catboost import CatBoostRegressor

# Порядок полей совпадает с порядком признаков при обучении CatBoost.
FIELDS = (
    ("Этаж", int), ("Этажей в доме", int), ("Комнат", int),
    ("Общая площадь, м²", float), ("Год постройки", int),
    ("Жилая площадь, м²", float), ("Площадь кухни, м²", float),
    ("Район", str), ("Метро", str), ("Жилой комплекс", str),
    ("Город", str), ("Улица", str),
)


def load_model():
    import tempfile
    import shutil

    # CatBoost принимает путь к CBM. Временная копия нужна только при загрузке.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "apartment.cbm"
        with gzip.open(Path(__file__).with_name("apartment.cbm.gz"), "rb") as src:
            with path.open("wb") as target:
                shutil.copyfileobj(src, target)
        model = CatBoostRegressor()
        model.load_model(str(path))
    return model


def estimate(model, inputs):
    values = []
    for (label, kind), raw in zip(FIELDS, inputs, strict=True):
        raw = raw.strip()
        if not raw:
            raise ValueError(f"Заполните поле «{label}».")
        if kind is str:
            values.append(raw)
            continue
        try:
            value = kind(raw.replace(",", "."))
        except ValueError:
            raise ValueError(f"Проверьте число в поле «{label}».") from None
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"В поле «{label}» требуется положительное число.")
        values.append(value)
    if values[0] > values[1]:
        raise ValueError("Этаж квартиры выше этажности дома.")
    if values[5] + values[6] > values[3]:
        raise ValueError("Жилая площадь и кухня вместе превышают общую площадь.")
    # Целевая переменная при обучении — логарифм полной цены в рублях.
    price = math.exp(model.predict([values])[0])
    return price, price / values[3]


def main():
    model = load_model()
    window = tk.Tk()
    window.title("Оценка стоимости квартиры")
    panel = ttk.Frame(window, padding=18)
    panel.pack(fill="both", expand=True)
    inputs = []
    for row, (label, _) in enumerate(FIELDS):
        ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", pady=3)
        entry = ttk.Entry(panel, width=30)
        entry.grid(row=row, column=1, padx=8)
        inputs.append(entry)
    result = tk.StringVar()

    def calculate():
        try:
            total, per_meter = estimate(model, [entry.get() for entry in inputs])
        except ValueError as exc:
            result.set("")
            messagebox.showerror("Проверьте параметры", str(exc))
            return
        result.set(f"{total:,.0f} ₽  ·  {per_meter:,.0f} ₽/м²".replace(",", " "))

    ttk.Button(panel, text="Рассчитать", command=calculate).grid(row=12, columnspan=2, pady=10)
    ttk.Label(panel, textvariable=result).grid(row=13, columnspan=2)
    window.mainloop()


if __name__ == "__main__":
    main()
