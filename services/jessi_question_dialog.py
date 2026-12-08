"""Notebook controls for generating a Jessi question import workbook."""

import asyncio
import os
from html import escape

import ipywidgets as widgets
from IPython.display import display

from .jessi_question_bank import JessiClient, generate


def show_question_dialog():
    url = widgets.Text(
        value=os.getenv("JESSI_API_URL") or "http://127.0.0.1:3100",
        description="URL API",
        layout=widgets.Layout(width="550px"),
    )
    username = widgets.Text(description="Username")
    password = widgets.Password(description="Password")
    mode = widgets.Dropdown(options=[("Jessi", "jessi"), ("Manual", "manual")], description="Login")
    domain = widgets.Text(description="Domain", placeholder="Opsional")
    connect = widgets.Button(description="Hubungkan", button_style="primary")
    refresh = widgets.Button(description="Refresh Vector DB", icon="refresh", disabled=True)
    store = widgets.Dropdown(description="Vector DB", layout=widgets.Layout(width="550px"))
    product = widgets.Dropdown(description="Produk", layout=widgets.Layout(width="550px"))
    checks = widgets.VBox()
    count = widgets.BoundedIntText(value=3, min=1, max=30, description="Soal per tipe")
    start = widgets.Button(description="Generate XLSX", button_style="success", disabled=True)
    stop_button = widgets.Button(description="Stop", button_style="warning", disabled=True)
    progress = widgets.IntProgress(min=0, max=1, description="Progres")
    activity = widgets.HTML('<progress aria-label="Sedang diproses"></progress>')
    activity.layout.display = "none"
    status = widgets.HTML()
    selection = widgets.VBox([
        refresh, store, product, widgets.Label("Tipe pertanyaan"), checks, count,
        widgets.HBox([start, stop_button]), progress, activity,
    ])
    selection.layout.display = "none"
    client = None
    stores = {}
    types = []
    stop = asyncio.Event()

    def tell(message):
        status.value = f'<div style="white-space:pre-wrap">{escape(message)}</div>'

    def update_start(_change=None):
        start.disabled = not (client and product.value and any(box.value for box in checks.children))

    def update_products(_change=None):
        selected = stores.get(store.value)
        product.options = [
            (f"{item['name']} ({item['code']})", item["id"])
            for item in selected["products"]
        ] if selected else []
        product.index = 0 if product.options else None
        update_start()

    def lock(locked):
        for control in (url, username, password, mode, domain, connect, store, product, count, *checks.children):
            control.disabled = locked
        refresh.disabled = locked or client is None
        if locked:
            start.disabled = True
        else:
            update_start()

    async def load(refreshing=False):
        nonlocal client, stores, types
        if not refreshing and (not username.value.strip() or not password.value):
            tell("Isi username dan password Jessi.")
            return
        lock(True)
        tell("Memuat Vector DB dan tipe pertanyaan Jessi…")
        candidate = None
        try:
            if refreshing:
                store_id, product_id = store.value, product.value
                checked = {item["code"] for item, box in zip(types, checks.children) if box.value}
                available, types = await asyncio.to_thread(client.load_catalog)
            else:
                store_id, product_id, checked = None, None, set()
                candidate = JessiClient(url.value)
                available, types = await asyncio.to_thread(
                    candidate.connect, username.value.strip(), password.value, mode.value, domain.value.strip(),
                )
                if client:
                    client.close()
                client, candidate = candidate, None
            stores = {item["id"]: item for item in available}
            store.options = [
                (f"{item['name']} ({len(item['products'])} produk, {item['chunk_count']} chunk)", item["id"])
                for item in available
            ]
            store.value = store_id if store_id in stores else (available[0]["id"] if available else None)
            boxes = []
            for item in types:
                box = widgets.Checkbox(
                    value=item["code"] in checked,
                    description=f"{item['code']} · {item['name']}", indent=False, layout=widgets.Layout(width="auto"),
                )
                box.observe(update_start, names="value")
                boxes.append(box)
            checks.children = boxes
            update_products()
            if product_id in {value for _, value in product.options}:
                product.value = product_id
            selection.layout.display = ""
            if not refreshing:
                progress.value = 0
                progress.bar_style = ""
            tell(f"{len(stores)} Vector DB dan {len(types)} tipe tersedia.")
        except (ValueError, RuntimeError) as error:
            tell(str(error))
        finally:
            if candidate:
                candidate.close()
            if not refreshing:
                password.value = ""
            lock(False)

    async def run():
        selected = [item for item, box in zip(types, checks.children) if box.value]
        selected_store = stores[store.value]
        selected_product = next(item for item in selected_store["products"] if item["id"] == product.value)
        lock(True)
        stop.clear()
        stop_button.disabled = False
        progress.max = count.value * len(selected)
        progress.value = 0
        progress.bar_style = ""
        tell("Memulai generasi…")
        activity.layout.display = ""
        def show_progress(completed, message):
            progress.value = completed
            tell(f"{completed}/{progress.max} soal lolos · {message}")

        try:
            tell("Memeriksa model chat untuk generasi…")
            agent = await asyncio.to_thread(client.create_agent)
            try:
                path, written, notices, raw_dir = await generate(
                    client, agent, selected_store, selected_product, selected, count.value, show_progress, stop,
                )
            finally:
                agent.client.close()
            progress.bar_style = "warning" if stop.is_set() or notices or not path else "success"
            if path:
                result = [f"{written}/{progress.max} soal tersimpan.", str(path)]
            elif written:
                result = [f"{written} soal lolos. XLSX gagal disimpan."]
            else:
                result = ["Belum ada soal valid untuk disimpan."]
            if raw_dir:
                result.append(f"Arsip respons mentah: {raw_dir}")
            if stop.is_set():
                result.insert(0, "Generasi dihentikan.")
            tell("\n".join([*result, *notices]))
        except Exception as error:
            progress.bar_style = "danger"
            tell(f"Generasi gagal. {error}")
        finally:
            activity.layout.display = "none"
            stop_button.disabled = True
            lock(False)

    def request_stop(_button):
        stop.set()
        stop_button.disabled = True
        tell("Menghentikan generasi dan menyiapkan penyimpanan soal yang sudah lolos…")

    store.observe(update_products, names="value")
    product.observe(update_start, names="value")
    connect.on_click(lambda _button: asyncio.create_task(load()))
    refresh.on_click(lambda _button: asyncio.create_task(load(refreshing=True)))
    start.on_click(lambda _button: asyncio.create_task(run()))
    stop_button.on_click(request_stop)
    display(widgets.VBox([url, username, password, mode, domain, connect, selection, status]))
